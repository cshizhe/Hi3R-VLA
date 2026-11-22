"""Frozen SigLIP2 vision trunk exposing selected patch-token layers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig
from transformers.models.siglip.modeling_siglip import (
    SiglipEncoder,
    SiglipTextEmbeddings,
    SiglipVisionEmbeddings,
)


def siglip_module_config(config: dict[str, Any], config_class):
    """Build a HF SigLIP tower config from its serialized dict with SDPA attention."""

    module_config = config_class.from_dict(config)
    module_config._attn_implementation = "sdpa"
    return module_config


def resolve_block_indices(block_indices: Sequence[int], depth: int) -> tuple[int, ...]:
    """Map possibly negative block indices to sorted zero-based indices."""

    resolved = tuple(index % depth for index in block_indices)
    if any(not -depth <= index < depth for index in block_indices) or list(resolved) != sorted(
        set(resolved)
    ):
        raise ValueError(
            f"SigLIP block indices {tuple(block_indices)} must be unique, increasing in depth, "
            f"and within [-{depth}, {depth})."
        )
    return resolved


@torch.no_grad()
def reset_siglip_position_ids(module: nn.Module) -> None:
    """Rebuild the non-persistent ``position_ids`` buffers of SigLIP embeddings.

    They are absent from ``model.safetensors``, and Transformers materializes
    non-persistent buffers of meta-device models with ``torch.empty_like``.
    """

    for child in module.modules():
        if isinstance(child, (SiglipVisionEmbeddings, SiglipTextEmbeddings)):
            ids = child.position_ids
            child.position_ids = torch.arange(ids.shape[-1], device=ids.device).expand(1, -1)


class SigLIPVisualTrunk(nn.Module):
    """Frozen SigLIP vision tower without its MAP pooling head.

    Child names match the ``vision_model.*`` keys of an official ``SiglipModel``
    checkpoint (minus ``head.*``). ``forward`` returns one map ``[M,C_v,Hg,Wg]``
    per selected block, where ``Hg = H // patch_size`` and tokens are row-major
    (SigLIP has no class token). The final block's output passes through the
    pretrained ``post_layernorm``, so index ``-1`` equals HF ``last_hidden_state``.
    Inputs other than the native resolution use bicubically interpolated
    position embeddings.
    """

    def __init__(
        self,
        vision_config: dict[str, Any],
        block_indices: Sequence[int] = (-1,),
        image_size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        config = siglip_module_config(vision_config, SiglipVisionConfig)
        self.patch_size = config.patch_size
        self.hidden_size = config.hidden_size
        self.native_size = (config.image_size, config.image_size)
        self.image_size = tuple(image_size or self.native_size)
        self.grid_size = tuple(size // self.patch_size for size in self.image_size)
        self.depth = config.num_hidden_layers
        self.block_indices = resolve_block_indices(block_indices, self.depth)
        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self._freeze()

    def _freeze(self) -> None:
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        """Keep the frozen trunk in evaluation mode."""

        return nn.Module.train(self, False)

    @torch.no_grad()
    def forward(self, images: Tensor) -> tuple[Tensor, ...]:
        """Run ``[M,3,H,W]`` images in ``[-1,1]`` through the selected blocks."""

        if tuple(images.shape[-2:]) != self.image_size:
            raise ValueError(f"SigLIP visual trunk requires {self.image_size} inputs.")
        images = images.to(self.embeddings.patch_embedding.weight.dtype)
        hidden = self.embeddings(
            images, interpolate_pos_encoding=self.image_size != self.native_size
        )
        outputs = []
        for index, layer in enumerate(self.encoder.layers[: self.block_indices[-1] + 1]):
            hidden = layer(hidden, None)
            if index in self.block_indices:
                outputs.append(
                    self.post_layernorm(hidden) if index == self.depth - 1 else hidden
                )
        return tuple(
            output.unflatten(1, self.grid_size).permute(0, 3, 1, 2) for output in outputs
        )


__all__ = [
    "SigLIPVisualTrunk",
    "reset_siglip_position_ids",
    "resolve_block_indices",
    "siglip_module_config",
]
