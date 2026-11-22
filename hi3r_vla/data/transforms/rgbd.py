"""Pure tensor transforms for synchronized calibrated RGB-D observations."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torchvision.transforms.v2 import functional as tvF

from hi3r_vla.data.transforms.pointcloud import sample_color_operations

_IMAGE_COLOR_OPERATIONS = {
    "brightness": tvF.adjust_brightness,
    "contrast": tvF.adjust_contrast,
    "saturation": tvF.adjust_saturation,
}


@dataclass(frozen=True)
class RGBDAugmentationConfig:
    """Synchronized image/depth augmentation applied before reconstruction.

    ``crop_scale`` is the retained area fraction. Crops preserve the stored
    aspect ratio and are resized to ``output_size`` using pixel-center geometry.
    ``color_operations`` optionally holds a pre-sampled
    ``sample_color_operations`` list that replaces sampling from
    ``brightness``/``contrast``/``saturation``, so several observations can share
    one color transform; contrast still uses each image's own grayscale mean.
    """

    output_size: tuple[int, int] | None = None
    crop_scale: tuple[float, float] = (1.0, 1.0)
    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    depth_noise_std_m: float = 0.0
    color_operations: tuple[tuple[str, float], ...] | None = None

    @classmethod
    def from_value(
        cls,
        value: "RGBDAugmentationConfig | Mapping | None",
    ) -> "RGBDAugmentationConfig":
        if value is None:
            config = cls()
        elif isinstance(value, cls):
            config = value
        elif isinstance(value, Mapping):
            config = cls(**value)
        else:
            raise TypeError(
                "rgbd_augmentation must be a mapping, RGBDAugmentationConfig, or None."
            )

        output_size = config.output_size
        if isinstance(output_size, int):
            output_size = (output_size, output_size)
        elif output_size is not None:
            output_size = tuple(output_size)
        crop_scale = tuple(config.crop_scale)
        config = replace(config, output_size=output_size, crop_scale=crop_scale)
        config.validate()
        return config

    def validate(self) -> None:
        if self.output_size is not None:
            if len(self.output_size) != 2 or min(self.output_size) <= 0:
                raise ValueError("output_size must contain two positive integers.")
        if len(self.crop_scale) != 2:
            raise ValueError("crop_scale must contain its minimum and maximum.")
        if not (0 < self.crop_scale[0] <= self.crop_scale[1] <= 1):
            raise ValueError("crop_scale must satisfy 0 < min <= max <= 1.")
        for name in ("brightness", "contrast", "saturation"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1].")
        if self.depth_noise_std_m < 0:
            raise ValueError("depth_noise_std_m must be non-negative.")


def crop_resize_rgbd_camera(
    rgb: torch.Tensor,
    depth: torch.Tensor,
    depth_is_valid: torch.Tensor,
    intrinsics: torch.Tensor,
    *,
    crop_box: tuple[int, int, int, int],
    output_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop and resize one calibrated RGB-D view using pixel-center geometry.

    Args:
        rgb: RGB tensor with shape ``[3, H, W]`` and values in ``[0, 1]``.
        depth: Metric depth tensor with shape ``[H, W]``.
        depth_is_valid: Boolean depth mask with shape ``[H, W]``.
        intrinsics: OpenCV camera matrix with shape ``[3, 3]``.
        crop_box: ``(top, left, height, width)`` in input pixels.
        output_size: ``(height, width)`` of the returned view.

    Returns:
        Augmented RGB, depth, validity, intrinsics, and the transient 3x3 image
        transform. Dataset samples retain the updated intrinsics and do not
        expose the transient transform.
    """

    top, left, crop_height, crop_width = crop_box
    output_height, output_width = output_size
    rgb_crop = rgb[:, top : top + crop_height, left : left + crop_width]
    depth_crop = depth[top : top + crop_height, left : left + crop_width]
    valid_crop = depth_is_valid[top : top + crop_height, left : left + crop_width]
    rgb_out = F.interpolate(
        rgb_crop.unsqueeze(0),
        size=output_size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[0]
    depth_out = F.interpolate(
        depth_crop[None, None], size=output_size, mode="nearest-exact"
    )[0, 0]
    valid_out = F.interpolate(
        valid_crop[None, None].to(torch.float32),
        size=output_size,
        mode="nearest-exact",
    )[0, 0].to(torch.bool)

    scale_x = output_width / crop_width
    scale_y = output_height / crop_height
    image_transform = intrinsics.new_tensor(
        [
            [scale_x, 0.0, scale_x * (0.5 - left) - 0.5],
            [0.0, scale_y, scale_y * (0.5 - top) - 0.5],
            [0.0, 0.0, 1.0],
        ]
    )
    intrinsics_out = image_transform @ intrinsics
    return rgb_out, depth_out, valid_out, intrinsics_out, image_transform


def apply_image_color_operations(
    images: torch.Tensor, operations: Sequence[tuple[str, float]]
) -> torch.Tensor:
    """Apply sampled ``(name, factor)`` color-jitter operations in order to ``[..., 3, H, W]`` RGB in ``[0, 1]``."""

    for operation, factor in operations:
        images = _IMAGE_COLOR_OPERATIONS[operation](images, factor)
    return images.clamp(0, 1)


def augment_rgbd(
    rgb_images: torch.Tensor,
    depth_images: torch.Tensor,
    depth_is_valid: torch.Tensor,
    intrinsics: torch.Tensor,
    depth_range: torch.Tensor,
    config: RGBDAugmentationConfig,
    label_images: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Apply one synchronized random augmentation to a camera batch.

    Crop geometry and color-jitter factors/order are sampled once per observation
    and shared by all cameras. Depth noise realizations remain independent per
    pixel.

    Args:
        rgb_images: ``[C, 3, H, W]`` RGB values in ``[0, 1]``.
        depth_images: ``[C, H, W]`` metric depths in metres.
        depth_is_valid: ``[C, H, W]`` validity mask before augmentation.
        intrinsics: ``[C, 3, 3]`` source camera matrices.
        depth_range: ``[C, 2]`` near/far validity bounds in metres.
        config: Validated RGB-D augmentation configuration.
        label_images: Optional integer maps with shape ``[C,H,W]``. They use the
            same crop and nearest-neighbour resize as depth while retaining dtype.

    Returns:
        Augmented RGB, depth, validity, intrinsics, and optional label maps. The
        crop/resize matrix is intentionally consumed internally because the
        returned intrinsics already encode the image-space change.
    """

    _, _, input_height, input_width = rgb_images.shape
    if label_images is not None and label_images.shape != depth_images.shape:
        raise ValueError(
            "label_images and depth_images must have the same [C,H,W] shape."
        )
    output_size = config.output_size or (input_height, input_width)
    crop_fraction = random.uniform(*config.crop_scale)
    linear_scale = math.sqrt(crop_fraction)
    crop_height = max(1, min(input_height, round(input_height * linear_scale)))
    crop_width = max(1, min(input_width, round(input_width * linear_scale)))
    top = random.randint(0, input_height - crop_height)
    left = random.randint(0, input_width - crop_width)

    augmented_views = []
    for camera_index in range(rgb_images.shape[0]):
        augmented_views.append(
            crop_resize_rgbd_camera(
                rgb_images[camera_index],
                depth_images[camera_index],
                depth_is_valid[camera_index],
                intrinsics[camera_index],
                crop_box=(top, left, crop_height, crop_width),
                output_size=output_size,
            )
        )

    rgb_images = torch.stack([view[0] for view in augmented_views])
    depth_images = torch.stack([view[1] for view in augmented_views])
    depth_is_valid = torch.stack([view[2] for view in augmented_views])
    intrinsics = torch.stack([view[3] for view in augmented_views])
    if label_images is not None:
        label_dtype = label_images.dtype
        label_crop = label_images[
            :, top : top + crop_height, left : left + crop_width
        ]
        label_images = F.interpolate(
            label_crop[:, None].to(torch.float32),
            size=output_size,
            mode="nearest-exact",
        )[:, 0].to(label_dtype)

    color_operations = config.color_operations
    if color_operations is None:
        color_operations = sample_color_operations(
            config.brightness, config.contrast, config.saturation
        )
    rgb_images = apply_image_color_operations(rgb_images, color_operations)

    if config.depth_noise_std_m:
        noise = torch.randn_like(depth_images) * config.depth_noise_std_m
        depth_images = torch.where(depth_is_valid, depth_images + noise, depth_images)
    depth_is_valid = (
        depth_is_valid
        & torch.isfinite(depth_images)
        & (depth_images >= depth_range[:, :1, None])
        & (depth_images <= depth_range[:, 1:, None])
    )
    return rgb_images, depth_images, depth_is_valid, intrinsics, label_images


__all__ = [
    "RGBDAugmentationConfig",
    "apply_image_color_operations",
    "augment_rgbd",
    "crop_resize_rgbd_camera",
]
