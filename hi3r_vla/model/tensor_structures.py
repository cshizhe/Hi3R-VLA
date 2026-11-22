"""Dependency-light tensor structures shared by Hi3R-VLA modules."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from hi3r_vla.utils.xyz_geometry import XYZNormalization

from .topology import POINT_MEMORY_LEVELS


def _require_shape(value: Tensor, shape: tuple[int | None, ...], name: str) -> None:
    """Validate tensor rank and fixed dimensions while allowing variable axes."""

    if value.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(value.shape, shape, strict=True)
    ):
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}.")


def _offsets_from_counts(counts: Tensor, name: str) -> Tensor:
    """Derive canonical offsets from per-sample counts."""

    if counts.ndim != 1 or counts.dtype != torch.long:
        raise ValueError(f"{name} counts must be a one-dimensional torch.long tensor.")
    if counts.numel() == 0:
        raise ValueError(f"{name} counts must not be empty.")
    return torch.cat([counts.new_zeros(1), counts.cumsum(dim=0)])


@dataclass(frozen=True)
class CameraBatch:
    """Packed camera tensors for a batch of observations.

    Camera tensors use ``sum(C_b)`` as their first dimension. ``camera_offsets``
    is derived from ``ncameras_in_batch`` and maps that axis back to samples.
    The occlusion test takes either live ``depth_images`` with
    ``depth_is_valid`` (inference processor) or the dataset's precomputed
    ``point_visibility`` ``[sum(N_b * C_b)]`` bool in point-major,
    camera-fastest pair order (training); exactly one is set.
    """

    rgb_images: Tensor
    intrinsics: Tensor
    camera_from_point: Tensor
    ncameras_in_batch: Tensor
    depth_images: Tensor | None = None
    depth_is_valid: Tensor | None = None
    point_visibility: Tensor | None = None
    camera_offsets: Tensor = field(init=False)

    def __post_init__(self) -> None:
        offsets = _offsets_from_counts(self.ncameras_in_batch, "camera")
        object.__setattr__(self, "camera_offsets", offsets)

    def validate(self) -> None:
        """Validate shapes and packed camera indexing without moving tensors."""

        _require_shape(self.rgb_images, (None, 3, None, None), "rgb_images")
        camera_count, _, height, width = self.rgb_images.shape
        has_depth = self.depth_images is not None and self.depth_is_valid is not None
        if has_depth == (self.point_visibility is not None):
            raise ValueError(
                "CameraBatch needs either depth_images with depth_is_valid or point_visibility."
            )
        if has_depth:
            _require_shape(self.depth_images, (camera_count, height, width), "depth_images")
            _require_shape(
                self.depth_is_valid,
                (camera_count, height, width),
                "depth_is_valid",
            )
            if self.depth_is_valid.dtype != torch.bool:
                raise ValueError("depth_is_valid must use torch.bool with True meaning valid.")
        else:
            _require_shape(self.point_visibility, (None,), "point_visibility")
            if self.point_visibility.dtype != torch.bool:
                raise ValueError("point_visibility must use torch.bool with True meaning visible.")
        _require_shape(self.intrinsics, (camera_count, 3, 3), "intrinsics")
        _require_shape(
            self.camera_from_point,
            (camera_count, 4, 4),
            "camera_from_point",
        )
        if self.ncameras_in_batch.device != self.rgb_images.device:
            raise ValueError("ncameras_in_batch and camera tensors must share a device.")

    @property
    def batch_size(self) -> int:
        """Return the number of observation samples."""

        return int(self.ncameras_in_batch.numel())


@dataclass(frozen=True)
class PointCloudBatch:
    """Packed six-channel xyzrgb point clouds and their sample boundaries."""

    points: Tensor
    npoints_in_batch: Tensor
    point_offsets: Tensor = field(init=False)

    def __post_init__(self) -> None:
        offsets = _offsets_from_counts(self.npoints_in_batch, "point")
        object.__setattr__(self, "point_offsets", offsets)

    @property
    def point_batch(self) -> Tensor:
        """Sample index ``[N]`` of each packed point; computed on demand (syncs on CUDA)."""

        return torch.arange(
            self.npoints_in_batch.numel(), device=self.npoints_in_batch.device
        ).repeat_interleave(self.npoints_in_batch)

    def validate(self) -> None:
        """Validate the point-frame tensor and flattened indexing."""

        if self.points.ndim != 2 or self.points.shape[1] != 6:
            raise ValueError(
                "points must have shape [N,6] xyzrgb, "
                f"got {tuple(self.points.shape)}."
            )
        if self.npoints_in_batch.device != self.points.device:
            raise ValueError("npoints_in_batch and points must share a device.")

    @property
    def batch_size(self) -> int:
        """Return the number of point-cloud samples."""

        return int(self.npoints_in_batch.numel())


@dataclass(frozen=True)
class Hi3RVLABatch:
    """Model-facing batch with optional image-conditioned camera tensors.

    Robot tensors are arm-major: ``states [B,A,S]``, ``actions [B,A,T,D]``,
    ``action_is_pad [B,A,T]`` (True = invalid, whole padded arm slots included),
    ``arm_ids [B,A]`` (arm-embedding index, 0 for padded slots) and
    ``num_arms [B]`` (real slots per sample). ``is_success [B]`` (bool, True for
    a successful episode) masks the action loss when unsuccessful replays are
    loaded; ``None`` means every sample is successful.
    """

    cameras: CameraBatch | None
    points: PointCloudBatch
    instructions: tuple[str, ...]
    states: Tensor | None = None
    actions: Tensor | None = None
    action_is_pad: Tensor | None = None
    arm_ids: Tensor | None = None
    num_arms: Tensor | None = None
    xyz_normalization: XYZNormalization | None = None
    is_success: Tensor | None = None

    def validate(self, *, require_cameras: bool) -> None:
        """Validate cross-field batch size and action padding semantics."""

        self.points.validate()
        if self.cameras is None:
            if require_cameras:
                raise ValueError("Image-conditioned Hi3R-VLA requires camera tensors.")
        else:
            self.cameras.validate()
            if self.cameras.batch_size != self.points.batch_size:
                raise ValueError("Camera and point-cloud batches must have the same batch size.")
            if self.cameras.point_visibility is not None:
                num_pairs = int(
                    (self.points.npoints_in_batch * self.cameras.ncameras_in_batch).sum()
                )
                if self.cameras.point_visibility.numel() != num_pairs:
                    raise ValueError(
                        "point_visibility must have one entry per in-sample point-camera pair."
                    )
        if len(self.instructions) != self.points.batch_size:
            raise ValueError("There must be one instruction per batch element.")

        batch_size = self.points.batch_size
        if self.arm_ids is None or self.num_arms is None:
            raise ValueError("arm_ids and num_arms are required.")
        _require_shape(self.arm_ids, (batch_size, None), "arm_ids")
        _require_shape(self.num_arms, (batch_size,), "num_arms")
        num_arm_slots = self.arm_ids.shape[1]
        if self.states is not None:
            _require_shape(self.states, (batch_size, num_arm_slots, None), "states")
        if self.is_success is not None:
            _require_shape(self.is_success, (self.points.batch_size,), "is_success")
            if self.is_success.dtype != torch.bool:
                raise ValueError("is_success must use torch.bool with True meaning successful.")
        if self.actions is None:
            if self.action_is_pad is not None:
                raise ValueError("action_is_pad requires actions.")
            return
        _require_shape(
            self.actions,
            (batch_size, num_arm_slots, None, None),
            "actions",
        )
        if self.action_is_pad is None:
            raise ValueError("Training actions require action_is_pad.")
        _require_shape(
            self.action_is_pad,
            (batch_size, num_arm_slots, self.actions.shape[2]),
            "action_is_pad",
        )
        if self.action_is_pad.dtype != torch.bool:
            raise ValueError("action_is_pad must use torch.bool with True meaning invalid.")


@dataclass(frozen=True)
class PointFeatureLevel:
    """One immutable packed PTv3 feature level consumed by the controller.

    ``batch_offsets`` has shape ``[B+1]`` and delimits the flattened point axis;
    ``max_points`` is cached for FlashAttention's varlen launch metadata.
    """

    name: str
    feat: Tensor
    coord: Tensor
    batch_offsets: Tensor
    max_points: int

    def validate(self, batch_size: int | None = None) -> None:
        """Validate a level's feature/coordinate alignment and offsets."""

        _require_shape(self.feat, (None, None), f"{self.name}.feat")
        _require_shape(self.coord, (self.feat.shape[0], 3), f"{self.name}.coord")
        _require_shape(self.batch_offsets, (None,), f"{self.name}.batch_offsets")
        if batch_size is not None and self.batch_offsets.numel() != batch_size + 1:
            raise ValueError(f"{self.name}.batch_offsets has the wrong batch size.")
        if self.max_points <= 0:
            raise ValueError(f"{self.name}.max_points must be positive.")


@dataclass(frozen=True)
class PointFeaturePyramid:
    """Selected immutable feature levels in canonical coarse-to-fine order."""

    levels: tuple[PointFeatureLevel, ...]
    batch_size: int

    def validate(self) -> None:
        """Require a non-empty canonical subset and validate every selected level."""

        names = tuple(level.name for level in self.levels)
        expected = tuple(name for name in POINT_MEMORY_LEVELS if name in names)
        if not names or len(set(names)) != len(names) or names != expected:
            raise ValueError(
                "Point feature levels must be a non-empty canonical subset of "
                f"{POINT_MEMORY_LEVELS}."
            )
        if self.batch_size <= 0:
            raise ValueError("Point feature pyramid batch_size must be positive.")
        for level in self.levels:
            level.validate(self.batch_size)

    def level(self, name: str) -> PointFeatureLevel:
        """Return one memory by its canonical Utonia stage name."""

        for level in self.levels:
            if level.name == name:
                return level
        raise KeyError(f"Point-memory level {name!r} is not materialized.")


__all__ = [
    "CameraBatch",
    "Hi3RVLABatch",
    "PointCloudBatch",
    "PointFeatureLevel",
    "PointFeaturePyramid",
]
