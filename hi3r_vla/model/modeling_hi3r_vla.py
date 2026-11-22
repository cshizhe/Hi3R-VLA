"""Hi3R-VLA: SigLIP2 text/image features, Utonia point memories, flow-matching actions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from transformers.modeling_outputs import ModelOutput
from transformers.modeling_utils import PreTrainedModel

from hi3r_vla.constants import POINT_VISIBILITY
from hi3r_vla.utils.torch_utils import flash_attn_supported
from hi3r_vla.utils.xyz_geometry import XYZNormalization

from .configuration_hi3r_vla import Hi3RVLAConfig
from .controller.action_denoiser import PointActionDenoiser
from .controller.flow_matching import (
    mask_invalid_action_dimensions,
    masked_velocity_loss,
    sample_flow_matching_batch,
)
from .controller.image_memory import ControllerImageMemory
from .controller.sampling import euler_flow_sample
from .pointcloud.point_pyramid import PointFeatureProjector
from .pointcloud.utonia_backbone import Hi3RUtonia
from .tensor_structures import (
    CameraBatch,
    Hi3RVLABatch,
    PointCloudBatch,
    PointFeaturePyramid,
)
from .topology import point_memory_channels
from .vision import (
    SIGLIP_TOKENIZER_DIR,
    SigLIPPerceptionEncoder,
    SigLIPTextEncoder,
    load_siglip_checkpoint,
    load_siglip_tokenizer,
    reset_siglip_position_ids,
)
from .vision.point_image_fusion import fuse_camera_features_to_points
from .vision.point_projection import build_point_camera_projections


@dataclass
class Hi3RVLAModelOutput(ModelOutput):
    """Stable output container shared by training and sampling paths."""

    loss: Tensor | None = None
    action_loss: Tensor | None = None
    prepended_xyz_loss: Tensor | None = None
    xyz_loss: Tensor | None = None
    rotation_loss: Tensor | None = None
    open_loss: Tensor | None = None
    other_loss: Tensor | None = None
    # Sampled arm-major actions [B,A,T,D] (normalized).
    actions: Tensor | None = None


class Hi3RVLAModel(PreTrainedModel):
    """Compose SigLIP2 features, Utonia point memories, and flow action control."""

    config_class = Hi3RVLAConfig
    base_model_prefix = "hi3r_vla"
    _can_compile_fullgraph = False
    # Keep the point encoder and flow controller in float32 when a checkpoint is
    # materialized with ``dtype=torch.bfloat16``.  The controller locally casts
    # only FlashAttention Q/K/V to bfloat16; see ``FlashAttention.forward``.
    _keep_in_fp32_modules_strict = [
        "point_backbone",
        "point_feature_projector",
        "controller_image_memory",
        "action_denoiser",
    ]

    def _init_weights(self, module: nn.Module) -> None:
        """Preserve initialization owned by each Hi3R-VLA child module.

        ``post_init`` is retained for Transformers model metadata.  SigLIP2,
        Utonia, adapters, and the controller initialize their own parameters.
        """

        return

    def __init__(self, config: Hi3RVLAConfig) -> None:
        super().__init__(config)
        if config.siglip_text_config is None or config.siglip_vision_config is None:
            raise ValueError(
                "Hi3R-VLA requires siglip_text_config/siglip_vision_config; "
                "the training script copies them from the SigLIP2 checkpoint."
            )
        self.text_encoder = SigLIPTextEncoder(
            config.siglip_text_config,
            d_model=config.controller_hidden_size,
            trainable_layers=config.text_trainable_layers,
        )
        self.perception_encoder = (
            SigLIPPerceptionEncoder(
                config.siglip_vision_config,
                hidden_size=config.image_feature_dim,
                block_indices=config.siglip_visual_block_indices,
                image_size=config.image_input_size,
            )
            if config.uses_visual_trunk
            else None
        )
        self.point_backbone = Hi3RUtonia(self.config)
        self.point_feature_projector = PointFeatureProjector(
            point_memory_channels(config.ptv3_enc_channels, config.ptv3_dec_channels),
            config.controller_hidden_size,
            config.point_memory_levels,
        )
        # Selected camera patch tokens appended to the controller text memory.
        self.controller_image_memory = (
            ControllerImageMemory(
                config.controller_hidden_size,
                None if config.controller_image_cameras == "all" else config.controller_image_cameras,
                (
                    config.controller_image_max_cameras
                    if config.controller_image_cameras == "all"
                    else len(config.controller_image_cameras)
                ),
                config.controller_image_token_grid,
                patch_size=config.image_patch_size,
            )
            if config.controller_image_cameras
            else None
        )
        self.action_denoiser = PointActionDenoiser(
            action_dim=config.max_action_dim,
            state_dim=config.max_state_dim if config.use_robot_state else 0,
            hidden_size=config.controller_hidden_size,
            num_heads=config.controller_num_heads,
            num_blocks=config.controller_num_blocks,
            mlp_ratio=config.controller_mlp_ratio,
            dropout=config.controller_dropout,
            point_memory_mode=config.point_memory_mode,
            controller_position_encoding=config.controller_position_encoding,
            controller_rope_base=config.controller_rope_base,
            controller_rope_coord_scale=config.controller_rope_coord_scale,
            controller_point_value_position=config.controller_point_value_position,
            controller_position_num_frequencies=config.controller_position_num_frequencies,
            controller_position_min_wavelength=config.controller_position_min_wavelength,
            controller_position_max_wavelength=config.controller_position_max_wavelength,
            action_chunk_size=config.action_chunk_size,
            max_num_arms=config.max_num_arms,
        )
        # Transformers populates composite-model metadata such as
        # ``all_tied_weights_keys`` here.  ``from_pretrained`` needs that
        # metadata when it materializes checkpoint keys from the meta device.
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> "Hi3RVLAModel":
        """Load checkpoint weights and rebuild the encoder's runtime-only state.

        Transformers constructs ``from_pretrained`` models on the meta device and
        materializes non-persistent buffers (SigLIP2 ``position_ids``) with
        ``torch.empty_like`` after loading weights; rebuild them and reload the
        SigLIP2 tokenizer saved beside the weights. Reapply text
        trainability and the frozen visual trunk, as loading can replace
        parameters and their requires_grad flags. The checkpoint must hold every
        parameter of the configured architecture: ``_init_weights`` is a no-op, so
        Transformers would leave a missing key as uninitialized memory.
        """
        model, loading_info = super().from_pretrained(*args, **kwargs, output_loading_info=True)
        missing, unexpected = loading_info["missing_keys"], loading_info["unexpected_keys"]
        if missing or unexpected:
            raise RuntimeError(
                "Hi3R-VLA checkpoint does not match the configured architecture: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}."
            )
        path = args[0] if args else kwargs["pretrained_model_name_or_path"]
        model.text_encoder.tokenizer = load_siglip_tokenizer(Path(path) / SIGLIP_TOKENIZER_DIR)
        reset_siglip_position_ids(model)
        model.text_encoder.configure_trainable_layers(model.config.text_trainable_layers)
        if model.perception_encoder is not None:
            model.perception_encoder.trunk._freeze()
        return model

    def save_pretrained(self, save_directory: str | Path, *args, **kwargs) -> None:
        """Save the composite model and the SigLIP2 tokenizer beside it."""

        super().save_pretrained(save_directory, *args, **kwargs)
        self.text_encoder.tokenizer.save_pretrained(Path(save_directory) / SIGLIP_TOKENIZER_DIR)

    def to(self, *args, **kwargs) -> "Hi3RVLAModel":
        """Move the model while preserving float32 point and flow computation."""

        model = super().to(*args, **kwargs)
        model.point_backbone.to(dtype=torch.float32)
        model.point_feature_projector.to(dtype=torch.float32)
        model.action_denoiser.to(dtype=torch.float32)
        if model.controller_image_memory is not None:
            model.controller_image_memory.to(dtype=torch.float32)
        return model

    def load_frozen_vl_checkpoint(self, checkpoint_path: str | Path):
        """Load the official SigLIP2 weights, keeping the fresh Hi3R-VLA projections."""

        return load_siglip_checkpoint(
            self.text_encoder,
            self.perception_encoder.trunk if self.perception_encoder is not None else None,
            checkpoint_path,
        )

    def load_utonia_checkpoint(self, checkpoint_path: str | Path):
        """Load released Utonia weights into the six-channel xyzrgb point stem."""

        state_dict = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )["state_dict"]
        del state_dict["embedding.mask_token"]
        stem_key = "embedding.stem.linear.weight"
        state_dict[stem_key] = state_dict[stem_key][:, :6]
        return self.point_backbone.load_state_dict(state_dict, strict=False)

    def _make_batch(self, kwargs: dict[str, Any]) -> Hi3RVLABatch:
        """Build and validate the packed batch emitted by the collator.

        Robot tensors are arm-major (``Hi3RVLABatch``). Single-arm batches
        may arrive in the legacy layout ``actions [B,T,D]``, ``states [B,S]``
        without ``arm_ids``; they are lifted to one arm slot 0 here.
        """

        points = kwargs["points"]
        batch_size = int(kwargs["npoints_in_batch"].numel())
        actions, action_is_pad, states = (
            kwargs.get(key) for key in ("actions", "action_is_pad", "states")
        )
        arm_ids = kwargs.get("arm_ids")
        if arm_ids is None:
            arm_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=points.device)
            num_arms = torch.ones(batch_size, dtype=torch.long, device=points.device)
            if actions is not None:
                actions, action_is_pad = actions[:, None], action_is_pad[:, None]
            if states is not None:
                states = states[:, None]
        else:
            num_arms = kwargs["num_arms"]
        point_counts = kwargs["npoints_in_batch"].to(device=points.device, dtype=torch.long)
        cameras = None
        if self.config.uses_visual_trunk:
            camera_counts = kwargs["ncameras_in_batch"].to(
                device=points.device, dtype=torch.long
            )
            # Training batches carry the dataset's precomputed point_visibility;
            # the inference processor sends live depth instead.
            cameras = CameraBatch(
                rgb_images=kwargs["rgb_images"],
                intrinsics=kwargs["intrinsics"],
                camera_from_point=kwargs["camera_from_point"],
                ncameras_in_batch=camera_counts,
                depth_images=kwargs.get("depth_images"),
                depth_is_valid=kwargs.get("depth_is_valid"),
                point_visibility=kwargs.get(POINT_VISIBILITY),
            )
        points_batch = PointCloudBatch(
            points=points,
            npoints_in_batch=point_counts,
        )
        instructions = kwargs["instruction"]
        xyz_normalization = None
        if self.config.uses_xyz_normalization or "action_xyz_mean" in kwargs:
            if "action_xyz_mean" not in kwargs or "action_xyz_std" not in kwargs:
                raise ValueError("Spatial encoding requires action_xyz_mean/std from the collator or processor.")
            xyz_normalization = XYZNormalization(
                action_xyz_mean=kwargs["action_xyz_mean"],
                action_xyz_std=kwargs["action_xyz_std"],
                state_xyz_mean=kwargs.get("state_xyz_mean"),
                state_xyz_std=kwargs.get("state_xyz_std"),
            )
        batch = Hi3RVLABatch(
            cameras=cameras,
            points=points_batch,
            instructions=tuple(instructions),
            states=states,
            actions=actions,
            action_is_pad=action_is_pad,
            arm_ids=arm_ids,
            num_arms=num_arms,
            xyz_normalization=xyz_normalization,
            is_success=kwargs.get("is_success"),
        )
        batch.validate(require_cameras=self.config.uses_visual_trunk)
        return batch

    def _encode_observation(
        self, batch: Hi3RVLABatch
    ) -> tuple[Tensor, Tensor, PointFeaturePyramid]:
        """Encode the controller context memory, input points, and cached Utonia memories.

        The returned memory holds the text tokens followed by the selected
        cameras' image tokens when ``controller_image_cameras`` is set; its mask
        uses ``True`` for padding.
        """

        cameras = batch.cameras
        camera_feature_maps = None
        if self.perception_encoder is not None:
            if cameras is None:
                raise RuntimeError("The configured visual path requires camera inputs.")
            (
                camera_feature_maps,
                input_from_image,
                content_box_xyxy,
            ) = self.perception_encoder(cameras.rgb_images)
        if self.config.image_injection_mode == "none":
            points = batch.points.points
            point_counts = batch.points.npoints_in_batch
            point_image_features = None
        else:
            projections = build_point_camera_projections(
                batch.points.points,
                batch.points.point_offsets,
                cameras.camera_offsets,
                cameras.camera_from_point,
                cameras.intrinsics,
                image_size=tuple(cameras.rgb_images.shape[-2:]),
                depth_images=cameras.depth_images,
                depth_is_valid=cameras.depth_is_valid,
                point_visibility=cameras.point_visibility,
                input_from_image=input_from_image,
                content_box_xyxy=content_box_xyxy,
                depth_abs_tolerance=self.config.visibility_abs_tolerance,
                depth_rel_tolerance=self.config.visibility_rel_tolerance,
            )
            fusion = fuse_camera_features_to_points(
                camera_feature_maps,
                projections,
                input_size=self.config.image_input_size,
                patch_size=self.config.image_patch_size,
            )
            # Points without a visible camera keep zero image features, so every
            # variant consumes the same point geometry as image_injection_mode="none".
            point_counts = batch.points.npoints_in_batch
            points = batch.points.points
            point_image_features = fusion.point_image_features
        # Global Trainer autocast may run the frozen encoders in bfloat16.
        # The point-conditioned flow controller uses float32 memories and only
        # temporarily casts Q/K/V inside its FlashAttention kernels.
        text_memory, text_is_pad = self.text_encoder(batch.instructions)
        text_memory = text_memory.float()
        # By default Utonia runs in float32. With ``ptv3_bf16_autocast`` its
        # linears/attention run in bf16; the CPE sparse convs run on float32
        # features (TF32 when enabled; see ``FP32SubMConv3d``).
        # Point inputs stay float32 and returned memories are float32 either way.
        with torch.autocast(
            device_type=points.device.type,
            dtype=torch.bfloat16,
            # Pre-Ampere GPUs (V100) only emulate bf16: Utonia stays float32 there.
            enabled=self.config.ptv3_bf16_autocast and flash_attn_supported(points.device),
        ):
            backbone_kwargs = {"grid_size": self.config.voxel_size}
            if self.config.point_text_conditioning != "none":
                backbone_kwargs.update(
                    text_memory=text_memory,
                    text_is_pad=text_is_pad,
                )
            pyramid = self.point_backbone(
                points.float(),
                point_counts,
                (
                    point_image_features.float()
                    if point_image_features is not None
                    else None
                ),
                **backbone_kwargs,
            )
        with torch.autocast(device_type=points.device.type, enabled=False):
            pyramid = self.point_feature_projector(pyramid)
            if self.controller_image_memory is not None:
                # Utonia above conditions on text alone; the controller reads
                # text and image tokens through one cross attention.
                image_tokens, image_is_pad = self.controller_image_memory(
                    camera_feature_maps, cameras.camera_offsets, content_box_xyxy
                )
                text_memory = torch.cat((text_memory, image_tokens), dim=1)
                text_is_pad = torch.cat((text_is_pad, image_is_pad), dim=1)
        return text_memory, text_is_pad, pyramid

    def _forward_loss(
        self,
        batch: Hi3RVLABatch,
        text_memory: Tensor,
        text_is_pad: Tensor,
        pyramid: PointFeaturePyramid,
        *,
        valid_action_dim: Tensor,
    ) -> Hi3RVLAModelOutput:
        if batch.actions is None or batch.action_is_pad is None:
            raise ValueError("Loss forward requires actions and action_is_pad.")
        # Unsuccessful samples carry no action loss: treating their steps as
        # padding removes them from both numerator and denominator, as if the
        # successful subset were collated alone.
        action_is_pad = batch.action_is_pad
        if batch.is_success is not None:
            action_is_pad = action_is_pad | ~batch.is_success[:, None, None]
        flow = sample_flow_matching_batch(
            batch.actions,
            alpha=self.config.noise_beta_alpha,
            beta=self.config.noise_beta_beta,
        )
        noisy_actions = mask_invalid_action_dimensions(
            flow.noisy_actions, valid_action_dim
        )
        conditioning = self.action_denoiser.prepare_conditioning(
            text_memory,
            text_is_pad,
            pyramid,
        )
        velocity = self.action_denoiser(
            noisy_actions,
            flow.time,
            conditioning,
            states=batch.states,
            arm_ids=batch.arm_ids,
            num_arms=batch.num_arms,
            xyz_normalization=batch.xyz_normalization,
        )
        # Arms fold into the step axis: the loss averages over valid arm-steps.
        action_loss, group_losses = masked_velocity_loss(
            velocity.flatten(1, 2),
            flow.velocity.flatten(1, 2),
            action_is_pad.flatten(1, 2),
            valid_action_dim,
            self.config.action_loss_groups,
            self.config.action_loss_weights,
        )
        return Hi3RVLAModelOutput(loss=action_loss, action_loss=action_loss, **group_losses)

    def forward(self, **kwargs) -> Hi3RVLAModelOutput:
        """Run a loss forward when actions are present, otherwise sample actions.

        Sampled ``actions`` are arm-major ``[B,A,T,D]``.
        """

        valid_action_dim = kwargs.pop("valid_action_dim")
        action_noise_generator = kwargs.pop("action_noise_generator", None)
        # Training samples are checked by the RGB-D dataset; skip this device sync there.
        if (
            not self.training
            and self.config.controller_position_encoding != "none"
            and bool((valid_action_dim < 3).any())
        ):
            raise ValueError("Spatial encoding requires at least three valid action dimensions for xyz.")
        batch = self._make_batch(kwargs)
        text_memory, text_is_pad, pyramid = self._encode_observation(batch)
        if batch.actions is not None:
            return self._forward_loss(
                batch,
                text_memory,
                text_is_pad,
                pyramid,
                valid_action_dim=valid_action_dim,
            )
        actions = self.sample_actions(
            text_memory=text_memory,
            text_is_pad=text_is_pad,
            point_pyramid=pyramid,
            states=batch.states,
            arm_ids=batch.arm_ids,
            num_arms=batch.num_arms,
            xyz_normalization=batch.xyz_normalization,
            valid_action_dim=valid_action_dim,
            generator=action_noise_generator,
        )
        return Hi3RVLAModelOutput(actions=actions)

    @torch.no_grad()
    def sample_actions(
        self,
        *,
        text_memory: Tensor,
        text_is_pad: Tensor,
        point_pyramid: PointFeaturePyramid,
        states: Tensor | None = None,
        arm_ids: Tensor,
        num_arms: Tensor,
        xyz_normalization: XYZNormalization | None = None,
        valid_action_dim: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample normalized ``actions [B,A,T,D]`` from observation memories."""
        return euler_flow_sample(
            self.action_denoiser,
            (
                text_memory.shape[0],
                arm_ids.shape[1],
                self.config.action_chunk_size,
                self.config.max_action_dim,
            ),
            point_pyramid=point_pyramid,
            text_memory=text_memory,
            text_is_pad=text_is_pad,
            states=states,
            arm_ids=arm_ids,
            num_arms=num_arms,
            xyz_normalization=xyz_normalization,
            valid_action_dim=valid_action_dim,
            num_steps=self.config.num_denoise_steps,
            device=text_memory.device,
            dtype=text_memory.dtype,
            generator=generator,
        )


__all__ = ["Hi3RVLAModel", "Hi3RVLAModelOutput"]
