"""LeRobot RGB-D reader and geometry pipeline for Hi3R-VLA."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.constants import ACTION, OBS_STATE
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

from hi3r_vla.constants import (
    CAMERA_FROM_POINT,
    INTRINSICS,
    POINT_FROM_WORLD,
    POINT_VISIBILITY,
    RGB_IMAGES,
)
from hi3r_vla.data.codecs.depth_video import DepthEncoding, decode_depth_frame
from hi3r_vla.data.robot.base import EEF_ROT_METADATA, LeRobotDatasetMixin
from hi3r_vla.data.robot.registry import register_robot_dataset
from hi3r_vla.data.transforms.arm_layout import (
    ArmLayout,
    dexjoco_arm_layout,
    dexsuite_arm_layout,
    robotwin2_arm_layout,
)
from hi3r_vla.data.transforms.point_frame import (
    EmptyWorkspaceError,
    PointFrameConfig,
    cap_points,
    center_point_frame,
    depth_validity,
    filter_frame_points,
)
from hi3r_vla.data.transforms.pointcloud import (
    apply_point_color_operations,
    camera_from_point_frame,
    reconstruct_point_cloud,
    rotate_state_action_around_z,
    sample_color_operations,
)
from hi3r_vla.data.transforms.rgbd import (
    RGBDAugmentationConfig,
    apply_image_color_operations,
    augment_rgbd,
)
from hi3r_vla.model.vision.point_projection import (
    build_point_camera_projections,
)
from hi3r_vla.utils.xyz_geometry import xyz_normalization_stats

_RGB_PREFIX = "observation.images."
_INTRINSICS_PREFIX = "observation.camera_intrinsics."
_CAMERA_FROM_WORLD_PREFIX = "observation.camera_from_world."
_DEPTH_RANGE_PREFIX = "observation.camera_depth_range."
_ACTION_IS_PAD = f"{ACTION}_is_pad"
_EPISODE_SUCCESS = "episode.success"
_POINT_CACHE_VERSION = 2
# Per-row change (rad for joints, normalized [0, 1] for grippers) below which a joint/gripper
# target counts as frozen (RoboTwin 2.0); official RoboTwin expert holds repeat targets exactly.
_FROZEN_TARGET_TOLERANCE = 1e-3


def _read_episode_success(repo_id: str, root: str | Path | None) -> dict[int, bool]:
    """Per-episode ``episode.success`` flag from the first row of each episode's parquet file.

    Returns an empty mapping for datasets without the column (every episode counts
    as successful).
    """

    meta = LeRobotDatasetMetadata(repo_id, root)
    if _EPISODE_SUCCESS not in meta.features:
        return {}
    return {
        episode: bool(
            pq.read_table(meta.root / meta.get_data_file_path(episode), columns=[_EPISODE_SUCCESS])
            .column(0)[0]
            .as_py()
        )
        for episode in range(meta.total_episodes)
    }


def _feature_is_depth(feature: dict) -> bool:
    info = feature.get("info") or {}
    return bool(info.get("is_depth_map", info.get("video.is_depth_map", False)))


def _camera_role_from_rgb_key(key: str) -> str:
    if not key.startswith(_RGB_PREFIX):
        raise ValueError(f"RGB key must start with {_RGB_PREFIX!r}: {key!r}.")
    role = key[len(_RGB_PREFIX) :]
    if not role or role.endswith("_depth"):
        raise ValueError(f"Invalid RGB camera key: {key!r}.")
    return role


def _depth_encoding_from_feature(feature: dict) -> DepthEncoding:
    """Build the local decoder configuration from persisted LeRobot metadata."""

    info = feature.get("info") or {}
    if not _feature_is_depth(feature):
        raise ValueError("Depth feature metadata must set is_depth_map=true.")
    depth_unit = info.get("depth_unit", "m")
    if depth_unit not in ("m", "mm"):
        raise ValueError(f"Unsupported persisted depth unit: {depth_unit!r}.")
    extra_options = info.get("video.extra_options") or {}
    encoding = DepthEncoding(
        depth_min=float(info.get("video.depth_min", 0.01)),
        depth_max=float(info.get("video.depth_max", 10.0)),
        shift=float(info.get("video.shift", 3.5)),
        use_log=bool(info.get("video.use_log", True)),
        pix_fmt=str(info.get("video.pix_fmt", "gray12le")),
        codec=str(info.get("video.codec", "hevc")),
        video_backend=str(info.get("video.video_backend", "pyav")),
        g=int(info.get("video.g", 2)),
        crf=int(info.get("video.crf", 30)),
        fast_decode=int(info.get("video.fast_decode", 0)),
        x265_params=str(extra_options.get("x265-params", "lossless=1:log-level=none")),
    )
    encoding.validate()
    return encoding


@register_robot_dataset("LeRobotRGBDDataset")
class LeRobotRGBDDataset(LeRobotDatasetMixin):
    """Read, augment, and reconstruct Hi3R-VLA RGB-D observations.

    RGB, depth, validity, intrinsics, points, state, action, and camera transforms
    are updated as one geometry contract. Final xyz points are expressed in a
    sample-specific centered point frame after dataset-level voxelization.
    ``camera_from_point`` maps that exact frame into OpenCV camera coordinates
    (x right, y down, z forward). ``point_from_world [4,4]`` maps the row's
    world frame (the frame of the stored state and camera poses) into it, so
    xyz-framed values outside the sample can be expressed in the same frame.
    Point xyz is measured in metres and point RGB is normalized to ``[-1, 1]``.
    Setting ``point_cache_dir`` enables lazy point caching; cache hits do not
    read depth videos. Every cache entry holds the points and their
    ``point_visibility [N, C]`` (camera ``c`` sees point ``n`` under the model's
    RGB-D tolerances, computed once per frame from depth), so points-only and
    image-injection runs share one namespace as long as
    ``set_visibility_tolerances`` matches. ``enable_camera_inputs`` adds the
    image-injection inputs ``rgb_images``, ``intrinsics`` and
    ``point_visibility`` to the samples, so cache hits decode only RGB.
    Without it no camera tensor is produced.
    A selected camera without a ``<role>_depth`` feature is RGB-only: it is
    treated as an RGB-D camera whose depth is entirely invalid, so it adds no
    points, its ``point_visibility`` column is ``False``, and its intrinsics /
    ``camera_from_point`` rows are identity placeholders. Its RGB view still
    reaches the model (controller image memory). Cache entries hold only the
    RGB-D cameras' visibility columns, so RGB-only cameras share the namespace.
    Every sample carries ``is_success`` (bool), the episode's ``episode.success``
    column (``True`` for datasets without it); ``False`` masks the sample's action
    loss. ``unsuccessful_episodes`` handles failed episodes:
    ``"drop"`` (default) removes them when the index is built, so ``episodes:
    null`` selects the successful replays; ``"mask"`` keeps them with
    ``is_success=False``; ``"train"`` keeps them with ``is_success=True``.
    Robot tensors are ``actions [T,D]`` / ``states [S]`` with one EEF pose at
    ``[0:7]``. A subclass with an ``arm_layout`` instead emits arm-major
    ``actions [A,T,D_arm]``, ``states [A,S_arm]``, ``action_is_pad [A,T]`` and
    ``arm_ids [A]`` (see ``DexjocoRGBDDataset``).
    """

    xyz_normalization_metadata = None
    # Per-arm split of the raw robot vectors; None keeps the single-vector layout.
    arm_layout: ArmLayout | None = None

    def split_arms(self, vector: torch.Tensor) -> torch.Tensor:
        """``[..., D]`` -> ``[A, ..., D_arm]`` per ``arm_layout`` (``A = 1`` without one)."""

        return vector[None] if self.arm_layout is None else self.arm_layout.split(vector)

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        unsuccessful_episodes: str = "drop",
        **kwargs,
    ) -> None:
        if unsuccessful_episodes not in ("drop", "mask", "train"):
            raise ValueError(
                f"unsuccessful_episodes must be drop, mask or train, got {unsuccessful_episodes!r}."
            )
        self.unsuccessful_episodes = unsuccessful_episodes
        self.episode_is_success = _read_episode_success(repo_id, root)
        if unsuccessful_episodes == "drop" and self.episode_is_success:
            candidates = sorted(self.episode_is_success) if episodes is None else episodes
            episodes = [episode for episode in candidates if self.episode_is_success[episode]]
        super().__init__(repo_id, root=root, episodes=episodes, **kwargs)

    def enable_spatial_geometry(self, *, include_state: bool) -> None:
        """Opt into per-sample xyz affines without changing normalized features."""

        self.xyz_normalization_metadata = xyz_normalization_stats(
            self.state_action_norm,
            is_action_eef=self.is_action_eef,
            is_delta_action=self.is_delta_action,
            include_state=include_state and bool(self.select_state_keys),
            prepend_next_state_xyz=self.prepend_next_state_xyz,
        )

    def set_visibility_tolerances(
        self, *, visibility_abs_tolerance: float, visibility_rel_tolerance: float
    ) -> None:
        """Set the model's RGB-D visibility tolerances (abs metres, rel fraction).

        The cached ``point_visibility`` depends on them, so the point cache
        namespace includes them. Call before loading samples.
        """

        self.visibility_tolerances = (
            float(visibility_abs_tolerance), float(visibility_rel_tolerance)
        )
        if self.point_cache_dir is not None:
            self._point_cache_namespace = self._build_point_cache_namespace()

    def enable_camera_inputs(self) -> None:
        """Opt into image-injection sample inputs: RGB views, intrinsics, and point visibility."""

        self.camera_inputs = True

    def set_feature_keys(
        self,
        video_keys: Sequence[str] | None = None,
        state_keys: Sequence[str] | None = None,
        action_keys: Sequence[str] | None = None,
        **kwargs,
    ) -> None:
        # (abs, rel) RGB-D visibility tolerances; the Hi3R-VLA config defaults.
        self.visibility_tolerances: tuple[float, float] = (0.02, 0.02)
        # Whether samples carry the image-injection inputs; see enable_camera_inputs.
        self.camera_inputs = False
        if self.image_transforms is not None:
            raise ValueError(
                "LeRobotRGBDDataset requires synchronized RGB-D augmentation; use "
                "rgbd_augmentation instead of the legacy RGB-only image_transforms."
            )

        self.rgbd_augmentation = RGBDAugmentationConfig.from_value(
            kwargs.get("rgbd_augmentation")
        )
        if self.image_size is not None:
            requested_size = (self.image_size, self.image_size)
            configured_size = self.rgbd_augmentation.output_size
            if configured_size not in (None, requested_size):
                raise ValueError(
                    "image_size and rgbd_augmentation.output_size disagree: "
                    f"{requested_size} versus {configured_size}."
                )
            self.rgbd_augmentation = replace(
                self.rgbd_augmentation, output_size=requested_size
            )
        # Geometry shared with the inference processor; see transforms/point_frame.py.
        self.point_frame = PointFrameConfig(
            voxel_size=float(kwargs.get("voxel_size", 0.01)),
            max_npoints=int(kwargs.get("max_npoints", 4096)),
            points_workspace=kwargs.get("points_workspace"),
            radius_outlier_removal=kwargs.get("point_radius_outlier_removal"),
            output_size=self.rgbd_augmentation.output_size,
        )
        self.augment_pc_rot = float(kwargs.get("augment_pc_rot", 0))
        point_cache_dir = kwargs.get("point_cache_dir")
        if point_cache_dir == "":
            raise ValueError("point_cache_dir must be a non-empty path or null.")
        self.point_cache_dir = (
            None if point_cache_dir is None else Path(point_cache_dir)
        )
        if self.augment_pc_rot < 0:
            raise ValueError("augment_pc_rot must be non-negative.")
        self._validate_point_cache_config()

        available_rgb_keys = [
            key
            for key in self.meta.video_keys
            if key.startswith(_RGB_PREFIX) and not _feature_is_depth(self.meta.features[key])
        ]
        self.select_video_keys = available_rgb_keys if video_keys is None else list(video_keys)
        unknown = sorted(set(self.select_video_keys) - set(available_rgb_keys))
        if unknown:
            raise ValueError(
                f"Selected RGB keys are absent or describe depth video: {unknown}. "
                f"Available RGB keys: {available_rgb_keys}."
            )
        if not self.select_video_keys:
            raise ValueError("At least one camera must be selected.")

        self.camera_roles = [
            _camera_role_from_rgb_key(key) for key in self.select_video_keys
        ]
        # RGB-only cameras (no <role>_depth feature) keep their RGB view but no
        # geometry; the per-camera key lists below cover the RGB-D cameras only,
        # in rgbd_camera_indices order (positions in select_video_keys).
        self.camera_has_depth = tuple(
            f"{_RGB_PREFIX}{role}_depth" in self.meta.features for role in self.camera_roles
        )
        self.rgbd_camera_indices = [
            index for index, has_depth in enumerate(self.camera_has_depth) if has_depth
        ]
        if not self.rgbd_camera_indices:
            raise ValueError("At least one selected camera must carry depth.")
        rgbd_roles = [self.camera_roles[index] for index in self.rgbd_camera_indices]
        self.select_depth_keys = [f"{_RGB_PREFIX}{role}_depth" for role in rgbd_roles]
        self.select_intrinsics_keys = [
            f"{_INTRINSICS_PREFIX}{role}" for role in rgbd_roles
        ]
        self.select_camera_from_world_keys = [
            f"{_CAMERA_FROM_WORLD_PREFIX}{role}" for role in rgbd_roles
        ]
        self.select_depth_range_keys = [
            f"{_DEPTH_RANGE_PREFIX}{role}" for role in rgbd_roles
        ]

        required_keys = (
            self.select_depth_keys
            + self.select_intrinsics_keys
            + self.select_camera_from_world_keys
            + self.select_depth_range_keys
        )
        missing = [key for key in required_keys if key not in self.meta.features]
        if missing:
            raise ValueError(f"RGB-D dataset is missing required camera features: {missing}.")

        camera_metadata = self.meta.info.get("pointact_camera") or {}
        transform_direction = camera_metadata.get("extrinsics_direction")
        if transform_direction not in (None, "world_to_camera"):
            raise ValueError(
                "Hi3R-VLA requires camera_from_world/world-to-camera transforms; "
                f"metadata declares {transform_direction!r}."
            )

        self._depth_encodings = {
            key: _depth_encoding_from_feature(self.meta.features[key])
            for key in self.select_depth_keys
        }
        self.select_state_keys = (
            [key for key in self.meta.features if key.startswith(OBS_STATE)]
            if state_keys is None
            else list(state_keys)
        )
        self.select_action_keys = (
            [key for key in self.meta.features if key.startswith(ACTION)]
            if action_keys is None
            else list(action_keys)
        )
        if not self.select_action_keys:
            raise ValueError("At least one action feature must be selected.")
        self.prepend_next_state_xyz = bool(kwargs.get("prepend_next_state_xyz", False))
        if self.prepend_next_state_xyz:
            if not (self.is_action_eef and self.is_delta_action and self.select_state_keys):
                raise ValueError("prepend_next_state_xyz requires EEF delta actions and selected EEF state.")
            self.next_state_xyz_normalization = xyz_normalization_stats(
                self.state_action_norm,
                is_action_eef=self.is_action_eef,
                is_delta_action=self.is_delta_action,
                include_state=False,
                prepend_next_state_xyz=True,
            )
        self.select_feature_keys = (
            self.select_video_keys
            + required_keys
            + self.select_state_keys
            + self.select_action_keys
        )
        self._validate_camera_shapes()
        self._point_cache_namespace = (
            self._build_point_cache_namespace()
            if self.point_cache_dir is not None
            else None
        )

    def _validate_camera_shapes(self) -> None:
            reference_hw = None
            for rgb_key in self.select_video_keys:
                rgb_shape = tuple(self.meta.features[rgb_key]["shape"])
                if len(rgb_shape) != 3 or rgb_shape[-1] != 3:
                    raise ValueError(f"RGB feature {rgb_key!r} must have shape [H,W,3].")
                # All views are stacked into one camera batch, RGB-only ones included.
                if reference_hw is None:
                    reference_hw = rgb_shape[:2]
                elif rgb_shape[:2] != reference_hw:
                    raise ValueError(
                        "Selected cameras must share one stored resolution before collation; "
                        f"got {reference_hw} and {rgb_shape[:2]}."
                    )
            camera_keys = zip(
                [self.select_video_keys[index] for index in self.rgbd_camera_indices],
                self.select_depth_keys,
                self.select_intrinsics_keys,
                self.select_camera_from_world_keys,
                self.select_depth_range_keys,
                strict=True,
            )
            for rgb_key, depth_key, intrinsics_key, transform_key, range_key in camera_keys:
                expected_shapes = {
                    intrinsics_key: (3, 3),
                    transform_key: (4, 4),
                    range_key: (2,),
                }
                for key, expected_shape in expected_shapes.items():
                    actual_shape = tuple(self.meta.features[key]["shape"])
                    if actual_shape != expected_shape:
                        raise ValueError(
                            f"Camera feature {key!r} must have shape {expected_shape}; "
                            f"got {actual_shape}."
                        )
                rgb_shape = tuple(self.meta.features[rgb_key]["shape"])
                depth_shape = tuple(self.meta.features[depth_key]["shape"])
                if len(depth_shape) != 3 or depth_shape[-1] != 1:
                    raise ValueError(f"Depth feature {depth_key!r} must have shape [H,W,1].")
                if rgb_shape[:2] != depth_shape[:2]:
                    raise ValueError(
                        f"RGB/depth resolution mismatch for {rgb_key!r}: "
                        f"{rgb_shape[:2]} versus {depth_shape[:2]}."
                    )

    def _validate_point_cache_config(self) -> None:
        """Require deterministic geometry for a reusable point cache."""

        if self.point_cache_dir is None:
            return
        if self.rgbd_augmentation.crop_scale != (1.0, 1.0):
            raise ValueError(
                "point_cache_dir requires rgbd_augmentation.crop_scale=[1.0, 1.0]."
            )
        if self.rgbd_augmentation.depth_noise_std_m != 0:
            raise ValueError(
                "point_cache_dir requires rgbd_augmentation.depth_noise_std_m=0."
            )

    def _build_point_cache_namespace(self) -> Path:
        """Return a geometry-specific cache namespace for this dataset."""

        payload = {
            "version": _POINT_CACHE_VERSION,
            "root": str(self.root),
            "repo_id": self.repo_id,
            # Only the RGB-D cameras shape the cached points and visibility columns.
            "video_keys": [self.select_video_keys[index] for index in self.rgbd_camera_indices],
            "output_size": self.point_frame.output_size,
            "points_workspace": self.point_frame.points_workspace,
            "voxel_size": self.point_frame.voxel_size,
            "point_radius_outlier_removal": self.point_frame.radius_outlier_removal,
            "data_contract": self.meta.info.get("pointact_data_contract"),
            # Entries also hold point_visibility, which depends on the tolerances.
            "camera_inputs": {
                "visibility_abs_tolerance": self.visibility_tolerances[0],
                "visibility_rel_tolerance": self.visibility_tolerances[1],
            },
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        repo_dir = self.repo_id.replace("/", "--")
        return self.point_cache_dir / repo_dir / digest

    def _point_cache_path(self, episode_index: int, frame_index: int) -> Path:
        return (
            self._point_cache_namespace
            / f"episode_{episode_index:06d}"
            / f"frame_{frame_index:06d}.pt"
        )

    def _load_cached_sample(
        self, path: Path
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return the cached ``{"points" [N,6], "point_visibility" [N,C_rgbd]}`` entry.

        The visibility is widened to ``[N, C]`` over all selected cameras;
        RGB-only columns are ``False``.
        """

        if not path.is_file():
            return None
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or POINT_VISIBILITY not in payload:
            raise ValueError(f"Point cache entry without point_visibility: {path}.")
        points, rgbd_visibility = payload["points"], payload[POINT_VISIBILITY]
        if not isinstance(points, torch.Tensor) or points.ndim != 2 or points.shape[1] != 6:
            raise ValueError(f"Invalid point cache entry: {path}.")
        if rgbd_visibility.shape != (points.shape[0], len(self.rgbd_camera_indices)):
            raise ValueError(f"Invalid point_visibility in point cache entry: {path}.")
        point_visibility = torch.zeros(
            points.shape[0], len(self.select_video_keys), dtype=torch.bool
        )
        point_visibility[:, self.rgbd_camera_indices] = rgbd_visibility.to(torch.bool)
        return points.to(torch.float32), point_visibility

    def _save_cached_sample(
        self, path: Path, points: torch.Tensor, point_visibility: torch.Tensor
    ) -> None:
        """Atomically publish CPU float32 points with the RGB-D cameras' bool visibility."""

        rgbd_visibility = point_visibility[:, self.rgbd_camera_indices]
        payload = {
            "points": points.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            POINT_VISIBILITY: rgbd_visibility.detach().to(device="cpu", dtype=torch.bool).contiguous(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        try:
            torch.save(payload, temporary_path)
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def _reconstruct_observation(
        self, rgb_images: torch.Tensor, depth_images: torch.Tensor,
        depth_is_valid: torch.Tensor, intrinsics: torch.Tensor, depth_range: torch.Tensor,
        camera_from_world: torch.Tensor, augmentation: RGBDAugmentationConfig,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Augment calibrated views and reconstruct world-frame xyzrgb points."""
        rgb_images, depth_images, depth_is_valid, intrinsics, _ = augment_rgbd(
            rgb_images, depth_images, depth_is_valid, intrinsics, depth_range, augmentation
        )
        points = reconstruct_point_cloud(
            rgb_images, depth_images, depth_is_valid, intrinsics, camera_from_world
        )
        return rgb_images, depth_images, depth_is_valid, intrinsics, points

    def _augment_point_colors(
        self, points: torch.Tensor, color_operations: tuple[tuple[str, float], ...]
    ) -> torch.Tensor:
        """Apply sampled color jitter to ``[N,6]`` xyzrgb (rgb in ``[0, 1]``)."""

        if not color_operations:
            return points
        colors, _ = apply_point_color_operations(
            points[:, 3:6].detach().cpu().numpy(), list(color_operations)
        )
        augmented = points.clone()
        augmented[:, 3:6] = torch.from_numpy(colors).to(points)
        return augmented

    def _point_visibility(
        self,
        points: torch.Tensor,
        camera_from_world: torch.Tensor,
        intrinsics: torch.Tensor,
        depth_images: torch.Tensor,
        depth_is_valid: torch.Tensor,
    ) -> torch.Tensor:
        """``[N, C]`` bool: camera ``c`` sees world-frame point ``n`` (the model's RGB-D test)."""

        num_points, num_cameras = points.shape[0], camera_from_world.shape[0]
        projections = build_point_camera_projections(
            points,
            torch.tensor([0, num_points]),
            torch.tensor([0, num_cameras]),
            camera_from_world,
            intrinsics,
            depth_images=depth_images,
            depth_is_valid=depth_is_valid,
            depth_abs_tolerance=self.visibility_tolerances[0],
            depth_rel_tolerance=self.visibility_tolerances[1],
        )
        # Pairs are point-major with cameras varying fastest.
        return projections.is_visible.reshape(num_points, num_cameras)

    def _rotate_point_frame(
        self, points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Apply the sampled global z rotation after voxelization and sampling."""

        if self.augment_pc_rot == 0:
            return points, torch.eye(3, dtype=points.dtype, device=points.device), 0.0

        angle = math.radians(random.uniform(-self.augment_pc_rot, self.augment_pc_rot))
        cosine, sine = math.cos(angle), math.sin(angle)
        rotation = points.new_tensor(
            [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]
        )
        rotated_points = points.clone()
        rotated_points[:, :3] = points[:, :3] @ rotation.T
        return rotated_points, rotation, angle

    def _finalize_point_frame(
        self,
        points: torch.Tensor,
        camera_from_world: torch.Tensor,
        item: dict,
        rotation: torch.Tensor,
        angle: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Center the rotated points and move the robot vectors into the same frame."""

        points, point_from_world = center_point_frame(points, rotation)
        camera_from_point = camera_from_point_frame(camera_from_world, point_from_world)
        if self.is_action_eef:
            self._transform_robot_coordinates(item, rotation, -point_from_world[:3, 3], angle)
        return points, camera_from_point, point_from_world

    def _transform_robot_coordinates(
        self,
        item: dict,
        rotation: torch.Tensor,
        point_center: torch.Tensor,
        angle: float,
    ) -> None:
        # Raw EEF position [0:3] and quaternion xyzw [3:7], before rotation conversion.
        state = item.get(OBS_STATE)
        action = item.get(ACTION)
        if angle:
            state, action = rotate_state_action_around_z(
                state,
                action,
                angle,
                is_delta_action=self.is_delta_action,
            )
        elif state is not None or action is not None:
            state = None if state is None else state.clone()
            action = None if action is None else action.clone()

        # Delta positions are vectors, so only absolute positions are centered.
        if state is not None:
            state[..., :3] = state[..., :3] - point_center
            item[OBS_STATE] = state
        if action is not None:
            if not self.is_delta_action:
                action[..., :3] = action[..., :3] - point_center
            item[ACTION] = action

    def _query_next_state_xyz(
        self, item: dict, action_indices: list[int], episode_index: int
    ) -> torch.Tensor:
        """Read ``[T,3]`` next saved EEF positions in the current row's world frame.

        Indices clamp within the episode, so the final real action uses its own
        state. Padded action timesteps keep their existing mask; repeated
        positions do not make them valid.
        """

        episode_end = self._episode_end(episode_index)
        indices = [min(index + 1, episode_end - 1) for index in action_indices]
        columns = self._hf_columns(
            [*self.select_state_keys, *self.future_world_keys]
        )[indices]
        xyz = torch.cat(
            [torch.stack(columns[key]) for key in self.select_state_keys], dim=-1
        )[..., :3]
        # [T,4,4] maps each future row's world frame into the current one.
        world_from_future = torch.stack(
            [
                self._world_from_future_world(
                    item, {key: columns[key][t] for key in self.future_world_keys}
                )
                for t in range(len(indices))
            ]
        ).to(xyz)
        return (
            torch.einsum("tij,tj->ti", world_from_future[:, :3, :3], xyz)
            + world_from_future[:, :3, 3]
        )

    def _episode_end(self, episode_index: int) -> int:
        """Row index one past the episode's last frame."""
        local_episode_index = (
            self.episode_from_index[episode_index]
            if self.episode_from_index is not None
            else episode_index
        )
        return int(self.episode_data_index["to"][local_episode_index].item())

    def __getitem__(self, idx: int, delta_indices: dict | None = None) -> dict:
        delta_indices = self.delta_indices if delta_indices is None else delta_indices
        if self.weight is not None:
            idx = random.randint(0, self.num_frames - 1)
        return self._load_sample(idx, delta_indices)

    def _camera_geometry(
        self, row: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(intrinsics [C,3,3], camera_from_world [C,4,4], depth_range [C,2])`` float32 of one frame.

        ``C`` runs over all selected cameras; RGB-only rows are identity
        matrices and a ``(0, 0)`` range (placeholders, never a valid depth).
        """

        num_cameras = len(self.select_video_keys)
        intrinsics = torch.eye(3).repeat(num_cameras, 1, 1)
        camera_from_world = torch.eye(4).repeat(num_cameras, 1, 1)
        depth_range = torch.zeros(num_cameras, 2)
        for tensor, keys in (
            (intrinsics, self.select_intrinsics_keys),
            (camera_from_world, self.select_camera_from_world_keys),
            (depth_range, self.select_depth_range_keys),
        ):
            tensor[self.rgbd_camera_indices] = torch.stack([row[key] for key in keys]).to(torch.float32)
        return intrinsics, camera_from_world, depth_range

    def _camera_from_world(self, row: dict) -> torch.Tensor:
        """``[num_cameras,4,4]`` float32 camera-from-world transforms of one frame."""

        return self._camera_geometry(row)[1]

    def _decode_rgb(self, row: dict, episode_index: int) -> torch.Tensor:
        """``[num_cameras, 3, H, W]`` float32 RGB in ``[0, 1]`` at the row's timestamp."""

        timestamp = float(row["timestamp"].item())
        rgb_by_key = self._query_videos(
            {key: [timestamp] for key in self.select_video_keys},
            episode_index,
        )
        return torch.stack(
            [rgb_by_key[key].to(dtype=torch.float32) for key in self.select_video_keys]
        )

    def _decode_rgb_views(
        self, row: dict, episode_index: int, color_operations: tuple[tuple[str, float], ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Augmented ``(rgb_images, intrinsics)`` of a cache hit, without touching depth."""

        rgb_images = self._decode_rgb(row, episode_index)
        intrinsics, _, depth_range = self._camera_geometry(row)
        # The cache fixes crop_scale=1 and no depth noise, so the resize and the
        # intrinsics transform match the cached geometry; depth is a placeholder.
        depth_images = torch.zeros(rgb_images.shape[0], *rgb_images.shape[-2:])
        rgb_images, _, _, intrinsics, _ = augment_rgbd(
            rgb_images,
            depth_images,
            torch.zeros_like(depth_images, dtype=torch.bool),
            intrinsics,
            depth_range,
            replace(self.rgbd_augmentation, color_operations=color_operations),
        )
        return rgb_images, intrinsics

    def _load_frame_points(
        self,
        row: dict,
        episode_index: int,
        frame_index: int,
        color_operations: tuple[tuple[str, float], ...] = (),
        with_views: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor]:
        """Return filtered, voxelized, outlier-removed ``[N,6]`` xyzrgb in the
        frame's own world frame, the camera inputs ``(rgb_images, intrinsics)``
        (``None`` unless ``enable_camera_inputs`` was called) and the ``[N, C]``
        point visibility. ``with_views=False`` returns no camera inputs, so a
        cache hit decodes no video (points-only callers).

        Reads the point cache when present; otherwise decodes RGB-D at this frame,
        reconstructs, filters, voxelizes, removes outliers, computes the
        visibility, and writes the cache when ``point_cache_dir`` is configured. ``row`` is that frame's
        ``hf_dataset`` row (timestamp and camera features). ``color_operations``
        is the color jitter: image-level without a cache; with a cache, cached
        points keep raw colors and are jittered after loading while the returned
        RGB views get the same operations. Raises ``EmptyWorkspaceError`` when
        the workspace crop is empty.
        """

        cache_path = (
            self._point_cache_path(episode_index, frame_index)
            if self.point_cache_dir is not None
            else None
        )
        if cache_path is not None:
            cached = self._load_cached_sample(cache_path)
            if cached is not None:
                points, point_visibility = cached
                camera_tensors = (
                    self._decode_rgb_views(row, episode_index, color_operations)
                    if self.camera_inputs and with_views
                    else None
                )
                return points, camera_tensors, point_visibility

        # shape=[num_cameras, 3, H, W], in [0, 1], float32
        rgb_images = self._decode_rgb(row, episode_index)
        # shape=[num_cameras, H, W], metric depth, float32; RGB-only cameras stay
        # zero and are marked invalid below, so they reconstruct no points.
        depth_images = torch.zeros(rgb_images.shape[0], *rgb_images.shape[-2:])
        for camera_index, depth_key in zip(self.rgbd_camera_indices, self.select_depth_keys, strict=True):
            video_path = self.root / self.meta.get_video_file_path(
                episode_index, depth_key
            )
            depth = decode_depth_frame(
                video_path,
                frame_index,
                encoding=self._depth_encodings[depth_key],
                output_unit="m",
            )
            depth_images[camera_index] = torch.from_numpy(np.asarray(depth)).to(torch.float32)

        # shape=[num_cameras, 3, 3] / [num_cameras, 4, 4] / [num_cameras, 2], float32
        intrinsics, camera_from_world, depth_range = self._camera_geometry(row)
        depth_is_valid = depth_validity(depth_images, depth_range, torch.tensor(self.camera_has_depth))
        augmentation = replace(
            self.rgbd_augmentation,
            color_operations=() if cache_path is not None else color_operations,
        )
        (
            rgb_images, depth_images, depth_is_valid, intrinsics, points,
        ) = self._reconstruct_observation(
            rgb_images, depth_images, depth_is_valid, intrinsics, depth_range,
            camera_from_world, augmentation,
        )
        points = filter_frame_points(points, self.point_frame)
        point_visibility = self._point_visibility(
            points, camera_from_world, intrinsics, depth_images, depth_is_valid
        )
        if cache_path is not None:
            self._save_cached_sample(cache_path, points, point_visibility)
            # Cached points are raw and jittered after loading; give the views
            # the same operations.
            rgb_images = apply_image_color_operations(rgb_images, color_operations)
        camera_tensors = (
            (rgb_images, intrinsics) if self.camera_inputs and with_views else None
        )
        return points, camera_tensors, point_visibility

    # Row columns that ``_world_from_future_world`` reads from the future row.
    future_world_keys: tuple[str, ...] = ()

    def _world_from_future_world(self, row: dict, future_row: dict) -> torch.Tensor:
        """``[4,4]`` map from the future frame's world frame to the current one.

        Identity for datasets with a fixed world frame (e.g. RLBench).
        """

        return torch.eye(4)

    def _load_sample(self, idx: int, delta_indices: dict) -> dict:
        """One training sample from row ``idx``; raises ``EmptyWorkspaceError`` when the crop is empty."""
        item = self.hf_dataset[idx]
        episode_index = int(item["episode_index"].item())
        frame_index = int(item["frame_index"].item())
        item, query_indices = self.query_action_chunk(
            item, idx, episode_index, delta_indices
        )
        self._aggregate_state_action(item)
        next_state_xyz = None
        if self.prepend_next_state_xyz:
            next_state_xyz = self._query_next_state_xyz(
                item, query_indices[self.select_action_keys[0]], episode_index
            )

        # shape=[num_cameras, 3, 3] / [num_cameras, 4, 4], float32, stored pixel frame
        _, camera_from_world, _ = self._camera_geometry(item)
        cache_path = (
            self._point_cache_path(episode_index, frame_index)
            if self.point_cache_dir is not None
            else None
        )
        # One color transform per sample: image-level without a cache, point-level after loading a cache.
        augmentation = self.rgbd_augmentation
        color_operations = tuple(
            sample_color_operations(
                augmentation.brightness, augmentation.contrast, augmentation.saturation
            )
        )
        points, camera_tensors, point_visibility = self._load_frame_points(
            item, episode_index, frame_index, color_operations
        )
        points, point_visibility = cap_points(
            points, self.point_frame.max_npoints, point_visibility
        )
        if cache_path is not None:
            # After subsampling: only the kept points need color jitter.
            points = self._augment_point_colors(points, color_operations)
        points, rotation, angle = self._rotate_point_frame(points)
        points, camera_from_point, point_from_world = self._finalize_point_frame(
            points, camera_from_world, item, rotation, angle
        )

        self.select_task_text(item, episode_index, idx)
        self.convert_eef_rotation(item)
        self.normalize_state_action(item)
        if next_state_xyz is not None:
            # All future positions use the current observation's augmented,
            # centered point frame. Prepend only after the original pose path.
            next_state_xyz = (
                next_state_xyz @ point_from_world[:3, :3].T + point_from_world[:3, 3]
            )
            stats = self.next_state_xyz_normalization
            next_state_xyz = (
                next_state_xyz - stats["action_xyz_mean"]
            ) / stats["action_xyz_std"]
            item[ACTION] = torch.cat((next_state_xyz, item[ACTION]), dim=-1)

        sample = {
            CAMERA_FROM_POINT: camera_from_point,
            POINT_FROM_WORLD: point_from_world,
            "points": points,
            "instruction": item["task"],
            "actions": item[ACTION],
            "action_is_pad": item[_ACTION_IS_PAD],
            "is_success": torch.tensor(
                self.unsuccessful_episodes == "train"
                or self.episode_is_success.get(episode_index, True)
            ),
        }
        if camera_tensors is not None:
            rgb_images, intrinsics = camera_tensors
            sample.update(
                {
                    RGB_IMAGES: rgb_images,
                    INTRINSICS: intrinsics,
                    POINT_VISIBILITY: point_visibility,
                }
            )
        if OBS_STATE in item:
            sample["states"] = item[OBS_STATE]
        if self.arm_layout is not None:
            # Arm-major robot tensors: the per-step mask covers every arm slot.
            sample["action_is_pad"] = item[_ACTION_IS_PAD][None].expand(item[ACTION].shape[0], -1)
            sample["arm_ids"] = torch.tensor(self.arm_layout.arm_ids, dtype=torch.long)
        if self.xyz_normalization_metadata is not None:
            for prefix in ("action", "state"):
                if (
                    f"{prefix}_xyz_mean" in self.xyz_normalization_metadata
                    and sample[f"{prefix}s"].shape[-1] < 3
                ):
                    raise ValueError(f"Spatial encoding requires three valid {prefix} components for xyz.")
            sample.update(self.xyz_normalization_metadata)
        return sample


@register_robot_dataset("RoboCasaRGBDDataset")
class RoboCasaRGBDDataset(LeRobotRGBDDataset):
    """RoboCasa RGB-D: 9D EEF/finger state, 13D action, cameras in the current base frame.

    The base velocity slice refers to raw quaternion actions, before rotation
    conversion, normalization, optional next-state prefixes and padding.
    """

    future_world_keys = ("observation.sim_world_from_base",)

    def _world_from_future_world(self, row: dict, future_row: dict) -> torch.Tensor:
        """Each RoboCasa frame uses its own robot base as world: chain through sim_world."""

        return (
            row["observation.base_from_sim_world"].to(torch.float64)
            @ future_row["observation.sim_world_from_base"].to(torch.float64)
        ).to(torch.float32)

    def _transform_robot_coordinates(self, item, rotation, point_center, angle) -> None:
        super()._transform_robot_coordinates(item, rotation, point_center, angle)
        if angle and ACTION in item:
            action = item[ACTION]
            action[..., 8:10] = action[..., 8:10] @ rotation[:2, :2].to(action).T


class ArmMajorRGBDDataset(LeRobotRGBDDataset):
    """RGB-D dataset whose robot vectors hold one EEF pose per arm (arm-major tensors).

    ``arm_layout_factory`` maps the raw state/action width to the ``ArmLayout``
    of the robot. The raw vectors are split per arm right after the temporal
    lookup, so centering, the z-rotation augmentation, rotation conversion,
    normalization and the next-state xyz prefix all act on every arm's
    ``[0:7]`` pose: ``states [A,D_arm]`` and ``actions [A,T,D_arm]`` before
    conversion.
    """

    arm_layout_factory = None

    def configure_eef_feature_metadata(self) -> None:
        """Patch the stored state/action width and motor names for every arm's quaternion.

        The mixin's version converts one quaternion at ``[3:7]``; arm-major
        vectors hold one per arm, at raw offset 3 of each arm's first slice.
        """

        self.arm_layout = type(self).arm_layout_factory(self.meta.features[ACTION]["shape"][0])
        if self.converted_rot_type == "quat":
            return
        rot_metadata = EEF_ROT_METADATA[self.converted_rot_type]
        quaternion_starts = sorted(arm[0][0] + 3 for arm in self.arm_layout.slices)
        for feature_key in (OBS_STATE, ACTION):
            feature = self.meta.features[feature_key]
            feature["shape"] = (feature["shape"][0] + len(quaternion_starts) * rot_metadata["shape_delta"],)
            motors = feature.get("names", {}).get("motors")
            if motors is None:
                continue
            rebuilt, cursor = [], 0
            for start in quaternion_starts:
                rebuilt += motors[cursor:start] + rot_metadata["motor_names"]
                cursor = start + 4
            feature["names"]["motors"] = rebuilt + motors[cursor:]

    def set_feature_keys(self, video_keys=None, state_keys=None, action_keys=None, **kwargs) -> None:
        super().set_feature_keys(video_keys, state_keys, action_keys, **kwargs)
        if self.arm_layout is None:
            # ``configure_eef_feature_metadata`` runs only for EEF datasets.
            self.arm_layout = type(self).arm_layout_factory(self.meta.features[ACTION]["shape"][0])
        # Per-arm width after rotation conversion (state and action share the layout).
        self.arm_vector_dim = self.arm_layout.arm_dim + (self.eef_rot_shape_delta() if self.is_action_eef else 0)

    def _aggregate_state_action(self, item: dict) -> None:
        super()._aggregate_state_action(item)
        if OBS_STATE in item:
            item[OBS_STATE] = self.arm_layout.split(item[OBS_STATE])
        item[ACTION] = self.arm_layout.split(item[ACTION])

    def _transform_robot_coordinates(self, item, rotation, point_center, angle) -> None:
        # Both arms share the base frame, so one center and one Rz apply per arm.
        # The quaternion helpers take 2-D input: fold [A,T,23] -> [A*T,23].
        action = item.get(ACTION)
        if action is not None:
            item[ACTION] = action.reshape(-1, action.shape[-1])
        super()._transform_robot_coordinates(item, rotation, point_center, angle)
        if action is not None:
            item[ACTION] = item[ACTION].reshape(action.shape)

    def _query_next_state_xyz(
        self, item: dict, action_indices: list[int], episode_index: int
    ) -> torch.Tensor:
        """``[A,T,3]`` next saved TCP positions per arm (fixed base frame)."""

        episode_end = self._episode_end(episode_index)
        indices = [min(index + 1, episode_end - 1) for index in action_indices]
        columns = self._hf_columns(list(self.select_state_keys))[indices]
        state = torch.cat(
            [torch.stack(columns[key]) for key in self.select_state_keys], dim=-1
        )
        return self.arm_layout.split(state)[..., :3]


@register_robot_dataset("DexjocoRGBDDataset")
class DexjocoRGBDDataset(ArmMajorRGBDDataset):
    """DexJoCo RGB-D: 23-D ``[tcp xyz, xyzw quat, hand16]`` (single arm, arm slot 0) or 46-D
    ``[right7, left7, right16, left16]`` (bimanual, arm 0 = right, arm 1 = left) in the fixed
    ``dexjoco_base`` frame."""

    arm_layout_factory = staticmethod(dexjoco_arm_layout)


@register_robot_dataset("DexsuiteRGBDDataset")
class DexsuiteRGBDDataset(ArmMajorRGBDDataset):
    """DexSuite RGB-D: one Franka arm (slot 0, id 0), ``[tcp xyz, xyzw quat, gripper]`` of 23-D (Allegro,
    16 joint angles), 9-D (UMI) or 8-D (Robotiq) in the ``dexsuite_robot_base`` frame."""

    arm_layout_factory = staticmethod(dexsuite_arm_layout)


@register_robot_dataset("RobotwinRGBDDataset")
class RobotwinRGBDDataset(ArmMajorRGBDDataset):
    """RoboTwin 2.0 RGB-D: 28-D ``[left14, right14]``, per arm ``[xyz, xyzw quat, gripper, joint0..5]``
    in the SAPIEN world frame. Slot 0 is the left arm, slot 1 the right arm; arm ids are ``(1, 0)``
    so that id 0 is the right arm as in DexJoCo."""

    arm_layout_factory = staticmethod(robotwin2_arm_layout)

    def frozen_action_steps(self, actions: np.ndarray) -> np.ndarray:
        """Steps whose gripper and joint targets (raw ``[7:14]`` of every arm) all change by less
        than ``_FROZEN_TARGET_TOLERANCE``. The EEF pose is excluded: it is measured and drifts
        by millimetres while the targets are frozen."""

        columns = np.concatenate([np.arange(arm[0][0] + 7, arm[0][1]) for arm in self.arm_layout.slices])
        return (np.abs(np.diff(actions[:, columns], axis=0)) < _FROZEN_TARGET_TOLERANCE).all(axis=1)
