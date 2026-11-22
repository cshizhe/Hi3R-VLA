"""Configuration contract for the Hi3R-VLA model."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from transformers.configuration_utils import PretrainedConfig

from .topology import POINT_MEMORY_LEVELS, POINT_MEMORY_MODE_LEVELS
from .vision.vision_trunk import resolve_block_indices

# Logged action-loss groups; each name is a ``Hi3RVLAModelOutput`` field.
ACTION_LOSS_GROUP_NAMES = ("prepended_xyz_loss", "xyz_loss", "rotation_loss", "open_loss", "other_loss")


def _as_tuple(value: Sequence[int], name: str) -> tuple[int, ...]:
    """Convert a serialized list/tuple to a validated integer tuple."""

    try:
        result = tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a sequence of integers.") from exc
    if not result:
        raise ValueError(f"{name} must not be empty.")
    return result


class Hi3RVLAConfig(PretrainedConfig):
    """Serializable architecture and data contract for Hi3R-VLA.

    Defaults describe the released model; the remaining options are the
    architecture ablations.

    ``image_injection_mode`` controls where aggregated SigLIP2 image features
    are added to the PTv3 point encoder-decoder:

    - ``"none"``: no image features in the point backbone. Text features (and
      the controller image memory, if ``controller_image_cameras`` is set)
      remain active.
    - ``"input"``: inject only at ``E0``, the input-resolution adapter before
      the first point encoder stage.
    - ``"encoder"``: inject at ``E0`` and every encoder level ``E1``-``E4``
      (default).
    - ``"encoder_decoder"``: the encoder injection above plus decoder levels
      ``D3``-``D0``.

    After every encoder GridPooling, per-point image attributes are reduced by
    a parameter-free cluster mean.

    ``point_memory_mode`` controls which PTv3 point memory the action denoiser
    reads:

    - ``"d0"``: only ``D0``, the finest decoder memory.
    - ``"e4"``: an encoder-only Utonia and only ``E4``, the bottleneck memory.
    - ``"all_scales"``: cycle through ``E4 -> D3 -> D2 -> D1 -> D0`` once per
      controller block.
    - ``"all_scales_seq"``: contiguous coarse-to-fine groups of
      ``E4 -> D3 -> D2 -> D1 -> D0`` controller blocks (default).

    Modules unused by the selected modes are not constructed. Decoder image
    injection is incompatible with the encoder-only ``e4`` memory mode.

    The projected robot state enters the controller as one token per arm,
    prepended to that arm's action tokens. ``max_num_arms`` sets the arm-major
    action contract: batches carry ``actions [B,A,T,D]``, ``action_is_pad
    [B,A,T]`` (True = invalid), ``states [B,A,S]``, ``arm_ids [B,A]`` and
    ``num_arms [B]``; a single-arm robot is always arm slot 0. With
    ``max_num_arms > 1`` the controller adds a learned arm embedding to every
    state and action token and attends jointly over the arms of a sample, while
    padded arm slots are excluded from self-attention.

    ``point_text_conditioning`` selects none, a zero-initialized text
    cross-attention residual after every PTv3 block, or AdaLN at both
    normalizations of every block (default). The controller always applies self
    attention, text attention, point attention, and an FFN.
    ``controller_position_encoding`` selects none, MLP, or 3D RoPE (default)
    for self-attention and point cross-attention Q/K. Text attention has no
    spatial encoding. Both spatial modes use denormalized noisy action/state
    xyz and point xyz in the centered metric frame; flow inputs and targets
    stay normalized.

    MLP mode encodes xyz with a shared MLP over axial Fourier features
    ``sin/cos(2 pi x / lambda)``: ``controller_position_num_frequencies``
    wavelengths log-spaced from ``controller_position_max_wavelength`` to
    ``controller_position_min_wavelength`` (metres). RoPE mode rotates Q/K with
    ``omega_k = controller_rope_coord_scale * controller_rope_base^(-k/P)``
    rad/m, ``P = head_dim // 6`` frequencies per axis; the slowest frequency
    should not wrap over the workspace extent ``D``:
    ``base >= (coord_scale * D / pi)^(P / (P - 1))``.
    ``controller_point_value_position`` also adds point geometry to the point
    cross-attention values.

    The frozen text/image encoder is a fixed-resolution SigLIP2 checkpoint
    (``model_type: siglip``) named by ``siglip_model_name``. Its tower
    architectures are copied into ``siglip_text_config``/``siglip_vision_config``
    by the training script, so construction needs no checkpoint access.
    ``siglip_visual_block_indices`` selects vision blocks (negative values count
    from the end; ``(-1,)`` is the final post-LayerNorm patch feature), and
    ``siglip_input_size`` defaults to the native square size.
    ``text_trainable_layers`` fine-tunes the final text blocks; the resizer to
    the controller width is always trainable. ``image_feature_dim`` always
    equals ``controller_hidden_size`` (derived).

    ``controller_image_cameras`` lists local camera indices (positions in the
    dataset's ``select_video_keys``) whose fused patch maps are also exposed to
    the controller, or ``"all"`` for every camera of each sample in
    ``controller_image_max_cameras`` slots (default, 3 slots). Each map is
    cropped to the letterbox content, optionally pooled to
    ``controller_image_token_grid`` ``(h, w)`` tokens, offset by a learned
    camera-slot embedding, and concatenated after the text tokens. An empty
    value disables the path.

    PTv3 fields describe the Utonia backbone. Its patch attention uses axial 3D
    RoPE (``ptv3_rope_base``/``ptv3_rope_coord_scale``; defaults are the
    pretrained Utonia values). ``ptv3_cpe_pre_norm`` adds a LayerNorm before
    each block's CPE sparse conv. ``vl_checkpoint_path`` and
    ``ptv3_checkpoint_path`` are metadata for the explicit pretrained-weight
    loaders; constructing a config never performs I/O.
    """

    model_type = "hi3r_vla"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        action_chunk_size: int = 32,
        max_action_dim: int = 32,
        action_loss_groups: dict[str, list[int | None]] | None = None,
        action_loss_weights: list[float] | None = None,
        max_state_dim: int = 64,
        max_num_arms: int = 2,
        use_robot_state: bool = True,
        controller_hidden_size: int = 512,
        controller_num_heads: int = 8,
        controller_num_blocks: int = 15,
        controller_mlp_ratio: float = 4.0,
        controller_dropout: float = 0.1,
        text_trainable_layers: int = 0,
        siglip_model_name: str = "google/siglip2-so400m-patch16-256",
        siglip_input_size: Sequence[int] | None = None,
        siglip_visual_block_indices: Sequence[int] = (-1,),
        # Set by the training script from the SigLIP2 checkpoint's config.json.
        siglip_text_config: dict[str, Any] | None = None,
        siglip_vision_config: dict[str, Any] | None = None,
        image_injection_mode: str = "encoder",
        point_memory_mode: str = "all_scales_seq",
        point_text_conditioning: str = "adaln",
        controller_position_encoding: str = "rope",
        # A point-camera pair is visible when
        # abs(point_depth - sampled_depth) <= abs_tolerance + rel_tolerance * point_depth
        # (depth unit, normally metres).
        visibility_abs_tolerance: float = 0.02,
        visibility_rel_tolerance: float = 0.02,
        # PTv3 point-backbone architecture. Inputs are six-channel xyzrgb.
        ptv3_in_channels: int = 6,
        ptv3_stride: Sequence[int] = (2, 2, 2, 2),
        ptv3_enc_depths: Sequence[int] = (3, 3, 3, 12, 3),
        ptv3_enc_channels: Sequence[int] = (54, 108, 216, 432, 576),
        ptv3_enc_num_heads: Sequence[int] = (3, 6, 12, 24, 32),
        # 0 = GridUnpooling only, no decoder blocks.
        ptv3_dec_depths: Sequence[int] = (0, 0, 0, 0),
        ptv3_dec_channels: Sequence[int] = (108, 108, 216, 432),
        ptv3_dec_num_heads: Sequence[int] = (6, 6, 12, 24),
        ptv3_patch_size: int = 1024,
        # FlashAttention in Utonia PTv3 (pre-Ampere GPUs fall back to dense attention).
        ptv3_enable_flash: bool = True,
        # Run Utonia PTv3 under bf16 autocast (CPE sparse convs stay float32/TF32).
        ptv3_bf16_autocast: bool = True,
        ptv3_rope_base: float = 10.0,
        ptv3_rope_coord_scale: float = 1.0,
        ptv3_cpe_pre_norm: bool = False,
        voxel_size: float = 0.01,
        num_denoise_steps: int = 10,
        noise_beta_alpha: float = 1.5,
        noise_beta_beta: float = 1.0,
        vl_checkpoint_path: str | None = None,
        ptv3_checkpoint_path: str | None = None,
        controller_rope_base: float = 100.0,
        controller_rope_coord_scale: float = 50.0,
        controller_point_value_position: bool = False,
        controller_position_num_frequencies: int = 16,
        controller_position_min_wavelength: float = 0.02,
        controller_position_max_wavelength: float = 4.0,
        controller_image_cameras: Sequence[int] | str = "all",
        controller_image_max_cameras: int | None = 3,
        controller_image_token_grid: Sequence[int] | None = None,
        **kwargs,
    ) -> None:
        # Derived field serialized by save_pretrained; it comes back as a kwarg.
        kwargs.pop("image_feature_dim", None)
        super().__init__(**kwargs)

        if action_chunk_size <= 0 or max_action_dim <= 0 or max_state_dim <= 0:
            raise ValueError("Action/state sizes must be positive.")
        if max_num_arms <= 0:
            raise ValueError("max_num_arms must be positive.")
        if controller_hidden_size <= 0 or controller_num_heads <= 0:
            raise ValueError("Controller dimensions must be positive.")
        if controller_hidden_size % controller_num_heads != 0:
            raise ValueError("controller_hidden_size must be divisible by controller_num_heads.")
        if controller_num_blocks <= 0:
            raise ValueError("controller_num_blocks must be positive.")
        if controller_mlp_ratio <= 0 or controller_dropout < 0:
            raise ValueError("Controller MLP ratio must be positive and dropout non-negative.")

        siglip_blocks = _as_tuple(siglip_visual_block_indices, "siglip_visual_block_indices")
        siglip_size = (
            None if siglip_input_size is None
            else _as_tuple(siglip_input_size, "siglip_input_size")
        )

        if image_injection_mode not in {"none", "input", "encoder", "encoder_decoder"}:
            raise ValueError("image_injection_mode must be one of none, input, encoder, encoder_decoder.")
        if point_memory_mode not in POINT_MEMORY_MODE_LEVELS:
            raise ValueError(f"point_memory_mode must be one of {tuple(POINT_MEMORY_MODE_LEVELS)}.")
        if point_text_conditioning not in {"none", "cross_attention", "adaln"}:
            raise ValueError("point_text_conditioning must be one of none, cross_attention, adaln.")
        if controller_position_encoding not in {"none", "mlp", "rope"}:
            raise ValueError("controller_position_encoding must be one of none, mlp, rope.")
        if controller_position_encoding == "rope":
            from .rotary import RotaryEmbedding3D

            RotaryEmbedding3D(
                controller_hidden_size // controller_num_heads,
                controller_rope_base,
                controller_rope_coord_scale,
            )
        if controller_point_value_position and controller_position_encoding == "none":
            raise ValueError("controller_point_value_position requires MLP or RoPE position encoding.")
        if controller_position_encoding != "none" and (
            max_action_dim < 3 or (use_robot_state and max_state_dim < 3)
        ):
            raise ValueError("Query position encoding requires at least three action/state components.")
        if image_injection_mode == "encoder_decoder" and point_memory_mode == "e4":
            raise ValueError("image_injection_mode='encoder_decoder' requires a decoder point memory mode.")
        if visibility_abs_tolerance < 0 or visibility_rel_tolerance < 0:
            raise ValueError("Visibility tolerances must be non-negative.")
        if ptv3_in_channels != 6:
            raise ValueError("Hi3R-VLA point inputs must have six XYZRGB channels.")
        if ptv3_patch_size <= 0 or voxel_size <= 0:
            raise ValueError("PTv3 patch size and voxel size must be positive.")
        if ptv3_rope_base <= 0 or ptv3_rope_coord_scale <= 0:
            raise ValueError("PTv3 RoPE base and coordinate scale must be positive.")
        if num_denoise_steps <= 0:
            raise ValueError("Denoise steps must be positive.")
        if noise_beta_alpha <= 0 or noise_beta_beta <= 0:
            raise ValueError("Flow noise parameters are invalid.")
        if isinstance(controller_image_cameras, str):
            if controller_image_cameras != "all":
                raise ValueError("controller_image_cameras must be 'all' or camera indices.")
            image_cameras = "all"
            if controller_image_max_cameras is None or int(controller_image_max_cameras) <= 0:
                raise ValueError("controller_image_cameras='all' requires a positive controller_image_max_cameras.")
            controller_image_max_cameras = int(controller_image_max_cameras)
        else:
            image_cameras = (
                _as_tuple(controller_image_cameras, "controller_image_cameras")
                if controller_image_cameras else ()
            )
            if any(index < 0 for index in image_cameras) or len(set(image_cameras)) != len(image_cameras):
                raise ValueError("controller_image_cameras must be distinct non-negative camera indices.")
            # The slot count applies to 'all' only, so an `all` config can be
            # switched to explicit cameras (or off) by overriding the cameras alone.
            controller_image_max_cameras = None
        image_token_grid = (
            None if controller_image_token_grid is None
            else _as_tuple(controller_image_token_grid, "controller_image_token_grid")
        )
        if image_token_grid is not None and (len(image_token_grid) != 2 or min(image_token_grid) <= 0):
            raise ValueError("controller_image_token_grid must be two positive integers (h, w).")

        self.action_chunk_size = int(action_chunk_size)
        self.max_action_dim = int(max_action_dim)
        self.set_action_loss_weights(action_loss_weights)
        # Half-open action dimension slices used only for loss logging.
        self.action_loss_groups = action_loss_groups or {}
        if set(self.action_loss_groups) - set(ACTION_LOSS_GROUP_NAMES):
            raise ValueError(f"action_loss_groups names must be among {ACTION_LOSS_GROUP_NAMES}.")
        self.max_state_dim = int(max_state_dim)
        self.max_num_arms = int(max_num_arms)
        self.use_robot_state = bool(use_robot_state)
        self.controller_hidden_size = int(controller_hidden_size)
        self.controller_num_heads = int(controller_num_heads)
        self.controller_num_blocks = int(controller_num_blocks)
        self.controller_mlp_ratio = float(controller_mlp_ratio)
        self.controller_dropout = float(controller_dropout)

        self.image_feature_dim = self.controller_hidden_size
        self.text_trainable_layers = int(text_trainable_layers)
        self.siglip_model_name = siglip_model_name
        self.siglip_input_size = siglip_size
        self.siglip_visual_block_indices = siglip_blocks
        self.siglip_text_config = siglip_text_config
        self.siglip_vision_config = siglip_vision_config
        self.image_injection_mode = image_injection_mode
        self.point_memory_mode = point_memory_mode
        self.point_text_conditioning = point_text_conditioning
        self.controller_position_encoding = controller_position_encoding
        self.controller_rope_base = float(controller_rope_base)
        self.controller_rope_coord_scale = float(controller_rope_coord_scale)
        self.controller_point_value_position = bool(controller_point_value_position)
        self.controller_position_num_frequencies = int(controller_position_num_frequencies)
        self.controller_position_min_wavelength = float(controller_position_min_wavelength)
        self.controller_position_max_wavelength = float(controller_position_max_wavelength)
        self.controller_image_cameras = image_cameras
        self.controller_image_max_cameras = controller_image_max_cameras
        self.controller_image_token_grid = image_token_grid
        self.visibility_abs_tolerance = float(visibility_abs_tolerance)
        self.visibility_rel_tolerance = float(visibility_rel_tolerance)

        self.ptv3_in_channels = int(ptv3_in_channels)
        self.ptv3_stride = _as_tuple(ptv3_stride, "ptv3_stride")
        self.ptv3_enc_depths = _as_tuple(ptv3_enc_depths, "ptv3_enc_depths")
        self.ptv3_enc_channels = _as_tuple(ptv3_enc_channels, "ptv3_enc_channels")
        self.ptv3_enc_num_heads = _as_tuple(ptv3_enc_num_heads, "ptv3_enc_num_heads")
        self.ptv3_dec_depths = _as_tuple(ptv3_dec_depths, "ptv3_dec_depths")
        self.ptv3_dec_channels = _as_tuple(ptv3_dec_channels, "ptv3_dec_channels")
        self.ptv3_dec_num_heads = _as_tuple(ptv3_dec_num_heads, "ptv3_dec_num_heads")
        if len(self.ptv3_enc_depths) != 5 or len(self.ptv3_enc_channels) != 5:
            raise ValueError("PTv3 encoder configuration must contain five stages.")
        if len(self.ptv3_enc_num_heads) != 5 or len(self.ptv3_stride) != 4:
            raise ValueError("PTv3 encoder heads/stride must contain 5/4 entries.")
        if len(self.ptv3_dec_depths) != 4 or len(self.ptv3_dec_channels) != 4:
            raise ValueError("PTv3 decoder configuration must contain four stages.")
        if len(self.ptv3_dec_num_heads) != 4:
            raise ValueError("PTv3 decoder heads must contain four entries.")
        self.ptv3_patch_size = int(ptv3_patch_size)
        self.ptv3_enable_flash = bool(ptv3_enable_flash)
        self.ptv3_bf16_autocast = bool(ptv3_bf16_autocast)
        self.ptv3_rope_base = float(ptv3_rope_base)
        self.ptv3_rope_coord_scale = float(ptv3_rope_coord_scale)
        self.ptv3_cpe_pre_norm = bool(ptv3_cpe_pre_norm)
        self.voxel_size = float(voxel_size)

        self.num_denoise_steps = int(num_denoise_steps)
        self.noise_beta_alpha = float(noise_beta_alpha)
        self.noise_beta_beta = float(noise_beta_beta)
        self.vl_checkpoint_path = vl_checkpoint_path
        self.ptv3_checkpoint_path = ptv3_checkpoint_path
        # Transformers builds a default config (no SigLIP towers) for serialization diffs.
        if siglip_text_config is not None and siglip_vision_config is not None:
            self._validate_siglip()

    def _validate_siglip(self) -> None:
        """Check SigLIP2-dependent fields against the copied tower configs."""

        patch = self.siglip_vision_config["patch_size"]
        size = self.siglip_input_size
        if size is not None and (len(size) != 2 or any(item <= 0 or item % patch for item in size)):
            raise ValueError(f"siglip_input_size must be (H, W) with positive multiples of {patch}.")
        resolve_block_indices(self.siglip_visual_block_indices, self.siglip_vision_config["num_hidden_layers"])
        depth = self.siglip_text_config["num_hidden_layers"]
        if not 0 <= self.text_trainable_layers <= depth:
            raise ValueError(f"text_trainable_layers must be between 0 and {depth}.")

    def set_action_loss_weights(self, weights: Sequence[float] | None) -> None:
        """Set dimension weights, filling the unspecified suffix with ones."""

        values = [] if weights is None else [float(value) for value in weights]
        if len(values) > self.max_action_dim:
            raise ValueError("action_loss_weights cannot exceed max_action_dim.")
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("action_loss_weights must be finite and non-negative.")
        self.action_loss_weights = values + [1.0] * (self.max_action_dim - len(values))

    @property
    def uses_visual_trunk(self) -> bool:
        """Whether the SigLIP2 vision trunk is built and run.

        True for point image injection or for controller image tokens; camera
        inputs are produced and required exactly when this holds.
        """

        return self.image_injection_mode != "none" or bool(self.controller_image_cameras)

    @property
    def image_patch_size(self) -> int:
        """Patch size of the SigLIP2 vision tower."""

        return self.siglip_vision_config["patch_size"]

    @property
    def image_input_size(self) -> tuple[int, int]:
        """Letterboxed ``(H, W)`` input size of the SigLIP2 vision tower."""

        if self.siglip_input_size is not None:
            return tuple(self.siglip_input_size)
        size = self.siglip_vision_config["image_size"]
        return (size, size)

    @property
    def point_memory_levels(self) -> tuple[str, ...]:
        """Projected controller point memories in canonical order."""

        levels = POINT_MEMORY_MODE_LEVELS[self.point_memory_mode]
        return tuple(name for name in POINT_MEMORY_LEVELS if name in levels)

    @property
    def uses_xyz_normalization(self) -> bool:
        """Whether batches must carry action/state xyz affines (metric positions)."""

        return self.controller_position_encoding != "none"

    @property
    def uses_point_decoder(self) -> bool:
        """Whether this variant needs Utonia decoder memories."""

        return any(name.startswith("D") for name in self.point_memory_levels)


__all__ = ["ACTION_LOSS_GROUP_NAMES", "Hi3RVLAConfig"]
