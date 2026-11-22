"""Low-memory fusion of camera feature maps into packed point features."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .point_projection import PointCameraProjectionBatch


@dataclass(frozen=True)
class PointImageFusionResult:
    """Image features ``[N,D]`` and visibility metadata ``[N]`` for packed points."""

    point_image_features: Tensor
    has_visible_camera: Tensor


def fuse_camera_features_to_points(
    camera_feature_maps: Tensor,
    projections: PointCameraProjectionBatch,
    *,
    input_size: tuple[int, int],
    patch_size: int = 14,
) -> PointImageFusionResult:
    """Bilinearly sample visible camera features and mean-fuse them by point.

    The sampling grid uses points as an output axis for each camera, so each
    ``[D,Hf,Wf]`` camera map is passed to ``grid_sample`` only once. This avoids
    materializing a full feature map for every point-camera pair.

    Args:
        camera_feature_maps: Flattened camera maps with shape ``[C,D,Hf,Wf]``.
        projections: Packed point-camera pairs whose camera axis also has size
            ``C`` and whose point indices address an output of size ``N``.

    Sampling is performed in float32 when camera features use float16 or
    bfloat16. This preserves the sub-pixel coordinates produced by the float32
    camera geometry while gradients still flow to the original feature maps.
    """

    if camera_feature_maps.shape[0] != projections.num_cameras:
        raise ValueError("Feature-map camera count does not match projections.")
    feature_height, feature_width = camera_feature_maps.shape[-2:]
    input_height, input_width = input_size
    if input_height != feature_height * patch_size or input_width != feature_width * patch_size:
        raise ValueError(
            "input_size must equal feature_grid_size * patch_size for pixel-center sampling."
        )

    visible_camera_counts = projections.count_visible_cameras()
    has_visible_camera = visible_camera_counts > 0
    output_dtype = camera_feature_maps.dtype
    sampling_dtype = (
        torch.float32
        if output_dtype in {torch.float16, torch.bfloat16}
        else output_dtype
    )
    point_image_features = torch.zeros(
        projections.num_points,
        camera_feature_maps.shape[1],
        dtype=sampling_dtype,
        device=camera_feature_maps.device,
    )
    visible_pair_indices = projections.is_visible.nonzero(as_tuple=False).flatten()
    if visible_pair_indices.numel() == 0:
        return PointImageFusionResult(
            point_image_features.to(dtype=output_dtype),
            has_visible_camera,
        )

    visible_camera_indices = projections.camera_indices[visible_pair_indices]
    visible_point_indices = projections.point_indices[visible_pair_indices]
    input_xy = projections.input_xy[visible_pair_indices]
    with torch.autocast(device_type=camera_feature_maps.device.type, enabled=False):
        sampling_feature_maps = camera_feature_maps.to(dtype=sampling_dtype)
        input_xy = input_xy.to(dtype=sampling_dtype)
        normalized_grid = torch.stack(
            [
                2 * (input_xy[:, 0] + 0.5) / input_width - 1,
                2 * (input_xy[:, 1] + 0.5) / input_height - 1,
            ],
            dim=-1,
        )

        # Group the visible pairs by camera and place their coordinates along one
        # grid-sample output axis. Padded locations are computed but never gathered.
        pair_order = torch.argsort(visible_camera_indices, stable=True)
        sorted_camera_indices = visible_camera_indices[pair_order]
        sorted_point_indices = visible_point_indices[pair_order]
        visible_pairs_per_camera = torch.bincount(
            sorted_camera_indices, minlength=projections.num_cameras
        )
        camera_pair_offsets = torch.cat(
            [
                visible_pairs_per_camera.new_zeros(1),
                visible_pairs_per_camera.cumsum(0),
            ]
        )
        slots_within_camera = torch.arange(
            visible_pair_indices.numel(),
            device=camera_feature_maps.device,
            dtype=torch.long,
        ) - camera_pair_offsets[:-1].repeat_interleave(visible_pairs_per_camera)
        max_pairs_per_camera = int(visible_pairs_per_camera.max().item())
        camera_grids = normalized_grid.new_full(
            (projections.num_cameras, max_pairs_per_camera, 1, 2), 2.0
        )
        camera_grids[
            sorted_camera_indices, slots_within_camera, 0
        ] = normalized_grid[pair_order]

        sampled_feature_maps = F.grid_sample(
            sampling_feature_maps,
            camera_grids,
            mode="bilinear",
            # Border pixels lie up to half a patch outside the outermost patch
            # centers; clamp them to the edge features instead of blending zeros.
            padding_mode="border",
            align_corners=False,
        )
        sampled_features = sampled_feature_maps[
            sorted_camera_indices, :, slots_within_camera, 0
        ]
        point_image_features.index_add_(
            0, sorted_point_indices, sampled_features
        )
        point_image_features = point_image_features / visible_camera_counts.clamp_min(
            1
        ).to(dtype=sampling_dtype)[:, None]
    return PointImageFusionResult(
        point_image_features.to(dtype=output_dtype),
        has_visible_camera,
    )


__all__ = [
    "PointImageFusionResult",
    "fuse_camera_features_to_points",
]
