"""Dependency-free reader for exported RLBench low-dimensional observations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


SUPPORTED_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class LowDimEpisode:
    """Numeric RLBench episode with calibrated OpenCV cameras.

    ``camera_from_world[t,c]`` maps RLBench world coordinates to an OpenCV
    camera frame (x right, y down, z forward).
    """

    gripper_pose: np.ndarray
    gripper_open: np.ndarray
    joint_velocities: np.ndarray
    camera_names: tuple[str, ...]
    camera_intrinsics: np.ndarray
    camera_from_world: np.ndarray
    camera_near_far: np.ndarray
    discovered_keyframe_ids: np.ndarray

    def __len__(self) -> int:
        return len(self.gripper_open)

    def camera_index(self, camera_name: str) -> int:
        try:
            return self.camera_names.index(camera_name)
        except ValueError as error:
            raise KeyError(
                f"Camera {camera_name!r} is not in exported cameras "
                f"{self.camera_names}."
            ) from error


def load_low_dim_episode(path: str | Path) -> LowDimEpisode:
    """Load and validate ``low_dim_obs.npz`` without pickle support."""

    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        version = int(np.asarray(archive["schema_version"]).item())
        if version != SUPPORTED_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported low_dim_obs.npz schema {version} in {path}; "
                f"expected {SUPPORTED_SCHEMA_VERSION}."
            )
        episode = LowDimEpisode(
            gripper_pose=np.asarray(archive["gripper_pose"], dtype=np.float32),
            gripper_open=np.asarray(archive["gripper_open"], dtype=np.float32),
            joint_velocities=np.asarray(
                archive["joint_velocities"], dtype=np.float32
            ),
            camera_names=tuple(str(name) for name in archive["camera_names"]),
            camera_intrinsics=np.asarray(
                archive["camera_intrinsics"], dtype=np.float32
            ),
            camera_from_world=np.asarray(
                archive["camera_from_world"], dtype=np.float32
            ),
            camera_near_far=np.asarray(
                archive["camera_near_far"], dtype=np.float32
            ),
            discovered_keyframe_ids=np.asarray(
                archive["discovered_keyframe_ids"], dtype=np.int64
            ),
        )

    num_frames = len(episode)
    num_cameras = len(episode.camera_names)
    expected_shapes = {
        "gripper_pose": (num_frames, 7),
        "gripper_open": (num_frames,),
        "camera_intrinsics": (num_frames, num_cameras, 3, 3),
        "camera_from_world": (num_frames, num_cameras, 4, 4),
        "camera_near_far": (num_frames, num_cameras, 2),
    }
    for field_name, expected_shape in expected_shapes.items():
        actual_shape = getattr(episode, field_name).shape
        if actual_shape != expected_shape:
            raise ValueError(
                f"Invalid {field_name} shape in {path}: {actual_shape}; "
                f"expected {expected_shape}."
            )
    if episode.joint_velocities.ndim != 2 or len(episode.joint_velocities) != num_frames:
        raise ValueError(
            f"Invalid joint_velocities shape in {path}: "
            f"{episode.joint_velocities.shape}."
        )
    if len(set(episode.camera_names)) != num_cameras:
        raise ValueError(f"Duplicate camera names in {path}: {episode.camera_names}")
    if not np.all(np.isfinite(episode.camera_intrinsics)):
        raise ValueError(f"Non-finite camera intrinsics in {path}.")
    if not np.all(np.isfinite(episode.camera_from_world)):
        raise ValueError(f"Non-finite camera transforms in {path}.")
    near = episode.camera_near_far[..., 0]
    far = episode.camera_near_far[..., 1]
    if np.any(near <= 0) or np.any(far <= near):
        raise ValueError(f"Invalid camera near/far planes in {path}.")
    return episode
