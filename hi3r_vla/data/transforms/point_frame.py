"""Per-observation point geometry shared by the RGB-D dataset and the inference processor.

The training dataset and ``Hi3RVLAProcessor`` must produce the same point
frame from the same calibrated RGB-D views. Both call the functions here in the
same order: ``depth_validity`` -> reconstruction -> ``filter_frame_points``
(workspace, voxel grid, radius outliers) -> ``cap_points`` -> (training-only
z rotation) -> ``center_point_frame``. ``PointFrameConfig`` carries the
per-repository parameters and is serialized into the checkpoint's processor
contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import torch

from .pointcloud import remove_radius_outliers, voxelize_point_cloud

_WORKSPACE_KEYS = ("X_BBOX", "Y_BBOX", "Z_BBOX")


class EmptyWorkspaceError(ValueError):
    """No reconstructed RGB-D point falls inside the configured workspace."""


@dataclass(frozen=True)
class PointFrameConfig:
    """Geometry parameters of one repository's point frame.

    ``points_workspace`` is the open ``{X_BBOX, Y_BBOX, Z_BBOX}`` box in the
    dataset's world frame (``None`` keeps every point); ``radius_outlier_removal``
    holds the keyword arguments of ``remove_radius_outliers`` (``None`` skips
    it); ``output_size`` is the ``(H, W)`` every RGB-D view is resized to before
    reconstruction (``None`` keeps the stored size).
    """

    voxel_size: float
    max_npoints: int
    points_workspace: Mapping[str, Any] | None = None
    radius_outlier_removal: Mapping[str, Any] | None = None
    output_size: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if not (self.voxel_size > 0 and self.voxel_size < float("inf")):
            raise ValueError("voxel_size must be positive and finite.")
        if self.max_npoints <= 0:
            raise ValueError("max_npoints must be positive.")
        if self.points_workspace is not None:
            missing = [key for key in _WORKSPACE_KEYS if key not in self.points_workspace]
            if missing:
                raise ValueError(f"points_workspace is missing {missing}.")
        if self.output_size is not None:
            object.__setattr__(self, "output_size", tuple(int(size) for size in self.output_size))

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if value["output_size"] is not None:
            value["output_size"] = list(value["output_size"])
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PointFrameConfig":
        return cls(**value)


def depth_validity(
    depth_images: torch.Tensor, depth_range: torch.Tensor, camera_has_depth: torch.Tensor
) -> torch.Tensor:
    """``[C,H,W]`` bool: finite depth within each camera's ``[near, far]`` range.

    ``depth_range [C,2]`` is in metres; every pixel of a camera with
    ``camera_has_depth[c] = False`` (an RGB-only view) is invalid.
    """

    valid = (
        torch.isfinite(depth_images)
        & (depth_images >= depth_range[:, :1, None])
        & (depth_images <= depth_range[:, 1:, None])
    )
    valid[~camera_has_depth] = False
    return valid


def workspace_keep(points: torch.Tensor, workspace: Mapping[str, Any] | None) -> torch.Tensor:
    """Boolean mask of the ``[N,>=3]`` points strictly inside the workspace box."""

    keep = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
    if workspace is not None:
        for axis, key in enumerate(_WORKSPACE_KEYS):
            lower, upper = workspace[key]
            keep &= (points[:, axis] > lower) & (points[:, axis] < upper)
    return keep


def filter_frame_points(
    points: torch.Tensor,
    config: PointFrameConfig,
    radius_outlier_removal: Mapping[str, Any] | None | bool = False,
) -> torch.Tensor:
    """Workspace-crop, voxelize and outlier-filter world-frame ``[N,6]`` xyzrgb points.

    Raises ``EmptyWorkspaceError`` when the crop keeps nothing. Pass
    ``radius_outlier_removal`` to override the configured removal (``None``
    disables it); the default ``False`` keeps ``config.radius_outlier_removal``.
    """

    points = points[workspace_keep(points, config.points_workspace)]
    if points.shape[0] == 0:
        raise EmptyWorkspaceError("No RGB-D points remain after workspace filtering.")
    points = voxelize_point_cloud(points, config.voxel_size)
    outlier = config.radius_outlier_removal if radius_outlier_removal is False else radius_outlier_removal
    if outlier is not None:
        points = remove_radius_outliers(points, **outlier)
    return points


def cap_points(
    points: torch.Tensor,
    max_npoints: int,
    *aligned: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, ...]:
    """Randomly keep at most ``max_npoints`` rows of ``points`` and of every aligned tensor."""

    if points.shape[0] > max_npoints:
        indices = torch.randperm(points.shape[0], device=points.device, generator=generator)[:max_npoints]
        points, aligned = points[indices], tuple(tensor[indices] for tensor in aligned)
    return (points, *aligned)


def center_point_frame(
    points: torch.Tensor, rotation: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Center ``[N,6]`` xyzrgb points on their mean and map rgb to ``[-1, 1]``.

    ``rotation [3,3]`` is the world-to-point rotation already applied to
    ``points`` (training z augmentation; ``None`` is the identity). Returns the
    centered points and ``point_from_world [4,4]`` (rotation then translation
    by the negated center), the affine that moves world-frame quantities into
    the returned point frame.
    """

    point_center = points[:, :3].mean(dim=0)
    points = points.clone()
    points[:, :3] = points[:, :3] - point_center
    points[:, 3:6] = points[:, 3:6] * 2 - 1
    point_from_world = torch.eye(4, dtype=points.dtype, device=points.device)
    if rotation is not None:
        point_from_world[:3, :3] = rotation
    point_from_world[:3, 3] = -point_center
    return points, point_from_world


__all__ = [
    "EmptyWorkspaceError",
    "PointFrameConfig",
    "cap_points",
    "center_point_frame",
    "depth_validity",
    "filter_frame_points",
    "workspace_keep",
]
