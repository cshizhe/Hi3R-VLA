"""Calibrated point projection and RGB-D visibility checks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PointCameraProjectionBatch:
    """Packed projections for all in-sample point-camera pairs.

    The pair axis has length ``sum(N_b * C_b)``. Each pair associates one
    flattened point with one flattened camera from the same batch sample.
    ``input_xy`` uses pixel-index coordinates in the resized, padded encoder
    input.
    """

    point_indices: Tensor
    camera_indices: Tensor
    input_xy: Tensor
    is_visible: Tensor
    num_points: int
    num_cameras: int

    def count_visible_cameras(self) -> Tensor:
        """Return one integer visible-camera count per flattened point."""

        return torch.bincount(
            self.point_indices[self.is_visible], minlength=self.num_points
        )


def _enumerate_point_camera_pairs(
    point_offsets: Tensor, camera_offsets: Tensor
) -> tuple[Tensor, Tensor]:
    """Enumerate point-major Cartesian pairs within each batch sample.

    Args:
        point_offsets: Cumulative point counts ``[B+1]``, starting at zero.
            Sample ``b`` owns global point indices in
            ``[point_offsets[b], point_offsets[b+1])``.
        camera_offsets: Cumulative camera counts ``[B+1]`` with the same batch
            convention.

    Returns:
        Two global index tensors ``[P]``, where
        ``P = sum_b(N_b * C_b)``. Within each sample, cameras vary fastest, so
        the pairs are ``(point_0, camera_0), ..., (point_0, camera_C-1),
        (point_1, camera_0), ...``.
    """

    # [B]: number of points/cameras owned by each packed sample.
    point_counts = torch.diff(point_offsets)
    camera_counts = torch.diff(camera_offsets)
    pair_counts = point_counts * camera_counts

    # [P]: batch owner of every output pair. pair_offsets [B+1] gives the
    # corresponding cumulative pair boundaries.
    batch_indices = torch.arange(
        point_counts.numel(), device=point_offsets.device, dtype=torch.long
    ).repeat_interleave(pair_counts)
    pair_offsets = torch.cat([pair_counts.new_zeros(1), pair_counts.cumsum(0)])

    # [P]: values restart at zero for each sample and range from 0 to N_b*C_b-1.
    local_pair_indices = torch.arange(
        batch_indices.numel(), device=point_offsets.device, dtype=torch.long
    ) - pair_offsets[:-1].repeat_interleave(pair_counts)
    cameras_per_pair = camera_counts[batch_indices]

    # Quotient selects the local point; remainder selects the local camera.
    # Adding the packed offsets converts both into global flattened indices.
    point_indices = point_offsets[batch_indices] + torch.div(
        local_pair_indices, cameras_per_pair, rounding_mode="floor"
    )
    camera_indices = camera_offsets[batch_indices] + torch.remainder(
        local_pair_indices, cameras_per_pair
    )
    return point_indices, camera_indices


def _sample_depth_at_nearest_pixel(
    depth_images: Tensor,
    image_xy: Tensor,
    image_xy_is_finite: Tensor,
    camera_indices: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample depth using nearest integer pixel-index coordinates."""

    height, width = depth_images.shape[-2:]
    safe_xy = torch.where(
        image_xy_is_finite[:, None], image_xy, torch.zeros_like(image_xy)
    )
    columns = torch.floor(safe_xy[:, 0] + 0.5).to(torch.long)
    rows = torch.floor(safe_xy[:, 1] + 0.5).to(torch.long)
    safe_columns = columns.clamp(0, width - 1)
    safe_rows = rows.clamp(0, height - 1)
    sampled_depth = depth_images[camera_indices, safe_rows, safe_columns]
    return sampled_depth, safe_rows, safe_columns


def build_point_camera_projections(
    points: Tensor,
    point_offsets: Tensor,
    camera_offsets: Tensor,
    camera_from_point: Tensor,
    intrinsics: Tensor,
    *,
    image_size: tuple[int, int] | None = None,
    depth_images: Tensor | None = None,
    depth_is_valid: Tensor | None = None,
    point_visibility: Tensor | None = None,
    input_from_image: Tensor | None = None,
    content_box_xyxy: Tensor | None = None,
    depth_abs_tolerance: float = 0.02,
    depth_rel_tolerance: float = 0.02,
) -> PointCameraProjectionBatch:
    """Project points into in-sample cameras and evaluate RGB-D visibility.

    A point-camera pair is visible when the point is in front of the camera,
    both image projections are finite and in bounds, and the pair passes the
    occlusion test. That test either samples ``depth_images`` and
    ``depth_is_valid`` at the nearest pixel and requires the observed depth to
    agree with the projected point depth (live RGB-D at inference), or reads
    the precomputed ``point_visibility`` ``[P]`` bool in the pair order of
    :func:`_enumerate_point_camera_pairs` (training; the dataset runs the same
    depth test once per frame). Exactly one of the two must be given.
    ``image_size`` is the ``(H, W)`` of the original images; it is required
    with ``point_visibility`` and defaults to the depth image size otherwise.
    ``input_from_image`` maps original pixel-index coordinates into the encoder
    input. ``content_box_xyxy`` contains half-open valid bounds and excludes
    centered padding. Both tensors have one entry per flattened camera.

    Camera geometry and depth comparisons always run in float32, including when
    the surrounding model forward uses mixed-precision autocast. Pixel-level
    visibility is too sensitive to safely compute with float16 or bfloat16.
    """

    has_depth = depth_images is not None and depth_is_valid is not None
    if has_depth == (point_visibility is not None):
        raise ValueError(
            "Provide either depth_images with depth_is_valid or point_visibility."
        )
    if image_size is None:
        if not has_depth:
            raise ValueError("image_size is required with point_visibility.")
        image_size = tuple(depth_images.shape[-2:])
    image_height, image_width = image_size
    num_points = points.shape[0]
    num_cameras = camera_from_point.shape[0]
    # Materialize only point-camera pairs belonging to the same batch sample.
    point_indices, camera_indices = _enumerate_point_camera_pairs(
        point_offsets, camera_offsets
    )

    with torch.autocast(device_type=points.device.type, enabled=False):
        points_fp32 = points.to(dtype=torch.float32)
        camera_from_point_fp32 = camera_from_point.to(dtype=torch.float32)
        intrinsics_fp32 = intrinsics.to(dtype=torch.float32)
        if input_from_image is None:
            input_from_image_fp32 = torch.eye(
                3, dtype=torch.float32, device=points.device
            ).repeat(num_cameras, 1, 1)
        else:
            input_from_image_fp32 = input_from_image.to(dtype=torch.float32)
        if content_box_xyxy is None:
            content_box_xyxy_fp32 = points_fp32.new_tensor(
                [0, 0, image_width, image_height]
            ).repeat(num_cameras, 1)
        else:
            content_box_xyxy_fp32 = content_box_xyxy.to(dtype=torch.float32)

        # Compose all camera-only transforms once. The six rows produce original
        # image and encoder-input homogeneous coordinates, each with shape [3]. For a
        # standard pinhole intrinsic matrix whose last row is [0,0,1], the third
        # original-image coordinate is also the point's camera-frame depth.
        image_from_point = torch.bmm(
            intrinsics_fp32, camera_from_point_fp32[:, :3, :]
        )
        input_from_point = torch.bmm(
            input_from_image_fp32, image_from_point
        )
        projection_from_point = torch.cat(
            [image_from_point, input_from_point],
            dim=1,
        )

        # Gather one [6,4] matrix per pair and project all pairs in one bmm. For
        # the usual N >> C regime this avoids three separate gathers and small
        # bmm calls.
        xyz = points_fp32[point_indices, :3]
        homogeneous_xyz = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=-1)
        projected = torch.bmm(
            projection_from_point[camera_indices], homogeneous_xyz.unsqueeze(-1)
        ).squeeze(-1)
        projected_image = projected[:, :3]
        projected_sam_input = projected[:, 3:]
        point_depth = projected_image[:, 2]
        image_xy = projected_image[:, :2] / projected_image[:, 2:3]
        input_xy = projected_sam_input[:, :2] / projected_sam_input[:, 2:3]

        image_xy_is_finite = torch.isfinite(image_xy).all(dim=-1)
        # Bounds use pixel footprints [-0.5, size - 0.5) in pixel-index
        # coordinates, matching nearest-pixel rounding. Edge pixel centers then
        # stay valid under float round-off and encoder-input downscaling.
        image_in_bounds = (
            image_xy_is_finite
            & (image_xy[:, 0] >= -0.5)
            & (image_xy[:, 0] < image_width - 0.5)
            & (image_xy[:, 1] >= -0.5)
            & (image_xy[:, 1] < image_height - 0.5)
        )
        content_box = content_box_xyxy_fp32[camera_indices] - 0.5
        input_in_bounds = (
            torch.isfinite(input_xy).all(dim=-1)
            & (input_xy[:, 0] >= content_box[:, 0])
            & (input_xy[:, 0] < content_box[:, 2])
            & (input_xy[:, 1] >= content_box[:, 1])
            & (input_xy[:, 1] < content_box[:, 3])
        )
        if has_depth:
            sampled_depth, rows, columns = _sample_depth_at_nearest_pixel(
                depth_images.to(dtype=torch.float32),
                image_xy,
                image_xy_is_finite,
                camera_indices,
            )
            sampled_depth_is_valid = (
                depth_is_valid[camera_indices, rows, columns]
                & torch.isfinite(sampled_depth)
                & (sampled_depth > 0)
            )
            depth_difference_is_valid = (point_depth - sampled_depth).abs() <= (
                depth_abs_tolerance
                + depth_rel_tolerance * point_depth.clamp_min(0)
            )
            surface_is_visible = sampled_depth_is_valid & depth_difference_is_valid
        else:
            if point_visibility.shape != point_indices.shape:
                raise ValueError(
                    "point_visibility must have one entry per in-sample point-camera pair."
                )
            surface_is_visible = point_visibility.to(dtype=torch.bool)
        # A pair contributes image features only when it is geometrically valid
        # and agrees with the observed RGB-D surface within the tolerance.
        is_visible = (
            (point_depth > 0)
            & image_in_bounds
            & input_in_bounds
            & surface_is_visible
        )
    return PointCameraProjectionBatch(
        point_indices=point_indices,
        camera_indices=camera_indices,
        input_xy=input_xy,
        is_visible=is_visible,
        num_points=num_points,
        num_cameras=num_cameras,
    )

__all__ = ["PointCameraProjectionBatch", "build_point_camera_projections"]
