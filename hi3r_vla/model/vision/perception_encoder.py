"""Trainable Hi3R-VLA projections on top of frozen SigLIP2 patch features."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .vision_trunk import SigLIPVisualTrunk


class LetterboxImagePreprocessor(nn.Module):
    """Letterbox RGB views into the ``(H, W)`` encoder input with explicit geometry."""

    def __init__(self, target_size: tuple[int, int]) -> None:
        super().__init__()
        self.target_size = tuple(target_size)

    @torch.no_grad()
    def forward(self, rgb_images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return encoder images, image transforms, and valid content boxes."""

        if rgb_images.ndim != 4 or rgb_images.shape[1] != 3:
            raise ValueError("rgb_images must have shape [C,3,H,W].")
        camera_count, _, height, width = rgb_images.shape
        target_height, target_width = self.target_size
        scale = min(target_height / height, target_width / width)
        resized_height = max(1, round(height * scale))
        resized_width = max(1, round(width * scale))
        pad_top = (target_height - resized_height) // 2
        pad_left = (target_width - resized_width) // 2

        # The exact per-axis resize ratio; it differs from ``scale`` when the
        # resized extent is rounded to an integer.
        scale_x = resized_width / width
        scale_y = resized_height / height
        geometry = (
            rgb_images if rgb_images.is_floating_point() else rgb_images.float()
        )
        input_from_image = geometry.new_tensor(
            [
                [scale_x, 0.0, scale_x * 0.5 - 0.5 + pad_left],
                [0.0, scale_y, scale_y * 0.5 - 0.5 + pad_top],
                [0.0, 0.0, 1.0],
            ]
        ).repeat(camera_count, 1, 1)
        content_box_xyxy = geometry.new_tensor(
            [pad_left, pad_top, pad_left + resized_width, pad_top + resized_height]
        ).repeat(camera_count, 1)

        if rgb_images.dtype == torch.uint8:
            rgb_images = rgb_images.float() / 255
        elif not rgb_images.is_floating_point():
            raise TypeError("rgb_images must be uint8 or floating point in [0,1].")
        resized = F.interpolate(
            rgb_images,
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).clamp(0, 1)
        normalized = resized * 2 - 1
        images = normalized.new_zeros(camera_count, 3, *self.target_size)
        images[
            ..., pad_top : pad_top + resized_height, pad_left : pad_left + resized_width
        ] = normalized
        return images, input_from_image, content_box_xyxy


class SigLIPPerceptionEncoder(nn.Module):
    """Fuse selected frozen SigLIP layers into one ``hidden_size`` view map.

    Returns camera features ``[C,hidden_size,Hg,Wg]``, the pixel transform from
    each original image to the letterboxed input, and the valid content boxes.
    RGB is normalized to ``[-1,1]`` as SigLIP expects.
    """

    def __init__(
        self,
        vision_config: dict[str, Any],
        hidden_size: int = 256,
        block_indices: Sequence[int] = (-1,),
        image_size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.trunk = SigLIPVisualTrunk(vision_config, block_indices, image_size)
        self.preprocessor = LetterboxImagePreprocessor(self.trunk.image_size)
        width = self.trunk.hidden_size
        num_layers = len(self.trunk.block_indices)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(num_layers)])
        self.projections = nn.ModuleList(
            [nn.Linear(width, hidden_size) for _ in range(num_layers)]
        )
        self.output_norm = nn.LayerNorm(hidden_size)

    def forward(self, rgb_images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return camera features, image transforms, and valid content boxes."""

        images, input_from_image, content_box_xyxy = self.preprocessor(rgb_images)
        projected = [
            projection(layer_norm(feature.permute(0, 2, 3, 1)))
            for feature, layer_norm, projection in zip(
                self.trunk(images), self.layer_norms, self.projections, strict=True
            )
        ]
        fused = self.output_norm(sum(projected) / len(projected))
        return fused.permute(0, 3, 1, 2).contiguous(), input_from_image, content_box_xyxy


__all__ = ["LetterboxImagePreprocessor", "SigLIPPerceptionEncoder"]
