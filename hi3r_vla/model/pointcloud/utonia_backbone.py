"""Hi3R-VLA wrapper that instruments the unchanged Utonia PTv3 stages."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from hi3r_vla.utils.torch_utils import flash_attn_supported

from hi3r_vla.model.ptv3.model import Block, GridPooling, PointTransformerV3
from hi3r_vla.model.ptv3.structure import Point

from ..attention import PackedAttentionMemory, pack_valid_tokens
from ..configuration_hi3r_vla import Hi3RVLAConfig
from ..tensor_structures import PointFeatureLevel, PointFeaturePyramid
from ..topology import ENCODER_STAGE_NAMES
from .image_adapters import UtoniaImageAdapters
from .image_pooling import segment_mean
from .text_adapters import PointTextAdaLN, PointTextCrossAttention, TextAttentionPool


@dataclass(frozen=True)
class _PointMemoryTensors:
    """Point-memory tensors captured before host metadata finalization."""

    name: str
    feat: Tensor
    coord: Tensor
    batch_offsets: Tensor


def _finalize_memories(
    memories: tuple[_PointMemoryTensors, ...],
) -> tuple[PointFeatureLevel, ...]:
    """Transfer all FlashAttention maximum lengths to the host in one batch."""

    # Every level retains one boundary per sample, so offsets stack as [L,B+1]
    # even though the number of points differs across pyramid levels.
    batch_offsets = torch.stack([memory.batch_offsets for memory in memories])
    max_points = torch.diff(batch_offsets, dim=1).amax(dim=1)
    host_max_points = max_points.detach().cpu().tolist()
    return tuple(
        PointFeatureLevel(
            name=memory.name,
            feat=memory.feat,
            coord=memory.coord,
            batch_offsets=memory.batch_offsets,
            max_points=int(level_max_points),
        )
        for memory, level_max_points in zip(
            memories, host_max_points, strict=True
        )
    )


class Hi3RUtonia(PointTransformerV3):
    """Utonia encoder-decoder with separate image attributes and residual adapters.

    The inherited ``embedding``, ``enc`` and ``dec`` modules retain the exact
    pretrained parameter names and tensor shapes of the base implementation.
    Stage boundaries carry image attributes and optional pooled text; AdaLN
    modules follow the existing LayerNorms inside each transformer block.
    ``shuffle_orders`` randomizes the serialization orders (also inside every
    ``GridPooling``) during training only, so evaluation is deterministic.
    """

    def __init__(
        self,
        config: Hi3RVLAConfig,
        *,
        shuffle_orders: bool = True,
    ) -> None:
        patch_size = (config.ptv3_patch_size,) * 5
        decoder_patch_size = (config.ptv3_patch_size,) * 4
        memory_levels = config.point_memory_levels
        uses_decoder = config.uses_point_decoder
        super().__init__(
            in_channels=config.ptv3_in_channels,
            stride=config.ptv3_stride,
            enc_depths=config.ptv3_enc_depths,
            enc_channels=config.ptv3_enc_channels,
            enc_num_head=config.ptv3_enc_num_heads,
            enc_patch_size=patch_size,
            dec_depths=config.ptv3_dec_depths,
            dec_channels=config.ptv3_dec_channels,
            dec_num_head=config.ptv3_dec_num_heads,
            dec_patch_size=decoder_patch_size,
            # flash-attn kernels need sm_80+: pre-Ampere GPUs take PTv3's dense patch-attention path.
            enable_flash=config.ptv3_enable_flash and flash_attn_supported(),
            shuffle_orders=shuffle_orders,
            enc_mode=not uses_decoder,
            traceable=True,
            attn_drop=0.1,
            proj_drop=0.1,
            drop_path=0.0,
            rope_base=config.ptv3_rope_base,
            rope_coord_scale=config.ptv3_rope_coord_scale,
            cpe_pre_norm=config.ptv3_cpe_pre_norm,
        )
        self.memory_levels = memory_levels
        self.uses_decoder = uses_decoder
        self.point_text_conditioning = config.point_text_conditioning
        self.image_injection_mode = config.image_injection_mode
        self.image_adapters = UtoniaImageAdapters(
            tuple(config.ptv3_enc_channels),
            tuple(config.ptv3_dec_channels),
            config.image_feature_dim,
            image_injection_mode=config.image_injection_mode,
        )
        self.text_adapters = nn.ModuleDict()
        if self.point_text_conditioning == "cross_attention":
            for name, block in self.named_modules():
                if isinstance(block, Block):
                    self.text_adapters[name.replace(".", "_")] = PointTextCrossAttention(
                        point_channels=block.channels,
                        text_channels=config.controller_hidden_size,
                        hidden_size=config.controller_hidden_size,
                        num_heads=config.controller_num_heads,
                        dropout=config.controller_dropout,
                    )
        self.text_pooler = None
        if self.point_text_conditioning == "adaln":
            self.text_pooler = TextAttentionPool(
                config.controller_hidden_size, config.controller_num_heads
            )
            blocks = [module for module in self.modules() if isinstance(module, Block)]
            for block in blocks:
                for norm in (block.norm1, block.norm2):
                    norm.add(
                        PointTextAdaLN(block.channels, config.controller_hidden_size),
                        name="text_adaln",
                    )

    def _point_input(
        self,
        points: Tensor,
        npoints_in_batch: Tensor,
        grid_size: float,
    ) -> Point:
        expected_channels = self.embedding.in_channels
        if points.ndim != 2 or points.shape[1] != expected_channels:
            raise ValueError(
                f"points must have shape [N,{expected_channels}], got {tuple(points.shape)}."
            )
        counts = npoints_in_batch.to(device=points.device, dtype=torch.long)
        offset = counts.cumsum(dim=0)
        batch = torch.arange(counts.numel(), device=points.device).repeat_interleave(counts)
        return Point(
            coord=points[:, :3],
            grid_size=grid_size,
            offset=offset,
            batch=batch,
            feat=points,
        )

    def _adapter_enabled(self, name: str) -> bool:
        adapters = (
            self.image_adapters.encoder
            if name.startswith("E")
            else self.image_adapters.decoder
        )
        return name in adapters

    def _add_image_residual(self, point: Point, name: str) -> Point:
        if "image_feat" not in point:
            raise RuntimeError(f"Missing image_feat at Utonia adapter {name}.")
        adapters = (
            self.image_adapters.encoder
            if name.startswith("E")
            else self.image_adapters.decoder
        )
        point.feat = point.feat + adapters[name](point.image_feat)
        if "sparse_conv_feat" in point:
            point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point

    def _add_text_residual(
        self,
        point: Point,
        block_name: str,
        point_cu_seqlens: Tensor,
        point_max_seqlen: int,
        text: PackedAttentionMemory,
    ) -> Point:
        """Add text conditioning after one point transformer block."""

        point.feat = point.feat + self.text_adapters[block_name](
            point.feat, point_cu_seqlens, point_max_seqlen, text,
        )
        if "sparse_conv_feat" in point:
            point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point

    def _run_stage(
        self, point: Point, modules: dict[str, nn.Module], stage_prefix: str,
        conditions: dict[str, Tensor], text: PackedAttentionMemory | None,
    ) -> Point:
        # Pooling creates new Point objects, so attach the pooled AdaLN
        # text condition at each stage.
        for key, value in conditions.items():
            point[key] = value
        if self.text_adapters:
            # Blocks keep the stage's point layout: one host sync per stage.
            point_cu_seqlens = torch.cat(
                (point.offset.new_zeros(1), point.offset)
            ).to(dtype=torch.int32)
            point_max_seqlen = int(torch.diff(point_cu_seqlens).max().item())
        for name, module in modules.items():
            point = module(point)
            if self.text_adapters and isinstance(module, Block):
                point = self._add_text_residual(
                    point, f"{stage_prefix}_{name}", point_cu_seqlens, point_max_seqlen, text,
                )
        return point

    @staticmethod
    def _memory(name: str, point: Point) -> _PointMemoryTensors:
        batch_offsets = torch.cat([point.offset.new_zeros(1), point.offset])
        return _PointMemoryTensors(
            name=name,
            # Controller memories are float32 even when PTv3 runs under autocast.
            feat=point.feat.float(),
            coord=point.coord,
            batch_offsets=batch_offsets,
        )

    def forward(
        self,
        points: Tensor,
        npoints_in_batch: Tensor,
        image_feat: Tensor | None = None,
        *,
        grid_size: float | None = None,
        text_memory: Tensor | None = None,
        text_is_pad: Tensor | None = None,
    ) -> PointFeaturePyramid:
        """Run the selected Utonia topology and return its requested memories.

        With text conditioning enabled, pass the text memory and its padding mask.
        """

        if self.image_injection_mode != "none" and image_feat is None:
            raise ValueError("An image feature is required for image-conditioned injection modes.")
        uses_text = self.point_text_conditioning != "none"
        has_text = text_memory is not None and text_is_pad is not None
        if uses_text != has_text:
            raise ValueError(
                "Text memory with its padding mask is required exactly when point text "
                "conditioning is enabled."
            )
        conditions: dict[str, Tensor] = {}
        if self.text_pooler is not None:
            conditions["text_condition"] = self.text_pooler(text_memory, text_is_pad)
        # Valid text tokens [T,C] are packed once for every cross-attention block.
        packed_text = (
            pack_valid_tokens(text_memory, text_is_pad) if self.text_adapters else None
        )
        if image_feat is not None and (
            image_feat.ndim != 2 or image_feat.shape[0] != points.shape[0]
        ):
            raise ValueError("image_feat must have shape [N,image_feature_dim] aligned with input points.")
        grid_size = 0.01 if grid_size is None else float(grid_size)
        shuffle_orders = self.shuffle_orders and self.training
        for module in self.modules():
            if isinstance(module, GridPooling):
                module.shuffle_orders = shuffle_orders
        point = self._point_input(points, npoints_in_batch, grid_size)
        point = self.embedding(point)
        if image_feat is not None and self.image_injection_mode != "none":
            point.image_feat = image_feat
            if self._adapter_enabled("E0"):
                point = self._add_image_residual(point, "E0")
            if self.image_injection_mode == "input":
                point.pop("image_feat")

        point.serialization(order=self.order, shuffle_orders=shuffle_orders)
        point.sparsify()
        memories_by_name: dict[str, _PointMemoryTensors] = {}
        for stage_index, stage_name in enumerate(ENCODER_STAGE_NAMES):
            stage = getattr(self.enc, f"enc{stage_index}")
            modules = dict(stage.named_children())
            if stage_index > 0:
                parent_image = point["image_feat"] if "image_feat" in point else None
                point = modules.pop("down")(point)
                if parent_image is not None:
                    if self.image_injection_mode != "encoder_decoder":
                        point.pooling_parent.pop("image_feat")
                    point.image_feat = segment_mean(
                        parent_image, point.pooling_inverse, point.coord.shape[0]
                    )
                    if self._adapter_enabled(stage_name):
                        point = self._add_image_residual(point, stage_name)
            point = self._run_stage(
                point, modules, f"enc_enc{stage_index}", conditions, packed_text,
            )
            if stage_name in self.memory_levels:
                memories_by_name[stage_name] = self._memory(stage_name, point)

        if self.image_injection_mode == "encoder":
            point.pop("image_feat")

        if self.uses_decoder:
            for stage_index in reversed(range(self.num_stages - 1)):
                stage = getattr(self.dec, f"dec{stage_index}")
                modules = dict(stage.named_children())
                point = modules.pop("up")(point)
                stage_name = f"D{stage_index}"
                if self._adapter_enabled(stage_name):
                    point = self._add_image_residual(point, stage_name)
                point = self._run_stage(
                    point, modules, f"dec_dec{stage_index}", conditions, packed_text,
                )
                if stage_name in self.memory_levels:
                    memories_by_name[stage_name] = self._memory(stage_name, point)

        missing = tuple(
            name for name in self.memory_levels if name not in memories_by_name
        )
        if missing:
            raise RuntimeError(f"Utonia did not produce point memories {missing}.")
        pending_levels = tuple(
            memories_by_name[name] for name in self.memory_levels
        )
        levels = _finalize_memories(pending_levels)
        return PointFeaturePyramid(
            levels=levels,
            batch_size=int(npoints_in_batch.numel()),
        )


__all__ = ["Hi3RUtonia", "_finalize_memories"]
