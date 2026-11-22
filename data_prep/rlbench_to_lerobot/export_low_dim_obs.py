#!/usr/bin/env python3
"""Export RLBench pickles to dependency-free ``low_dim_obs.npz`` files.

Run this one-time stage in the environment that can import the RLBench/PyRep
classes used by ``low_dim_obs.pkl``. RGB and depth images are not copied.
"""

from __future__ import annotations

import argparse
import pickle
import tempfile
from pathlib import Path
from typing import Any
from tqdm import tqdm

import numpy as np

from rlbench_utils.camera_depth_utils import extract_camera_info
from rlbench_utils.keysteps import discover_keyframes_from_arrays


SCHEMA_VERSION = 1
OUTPUT_NAME = "low_dim_obs.npz"
ALL_CAMERA_NAMES = (
    "front",
    "wrist",
    "left_shoulder",
    "right_shoulder",
    "overhead",
)


def find_episode_dirs(source_roots: list[Path]) -> list[Path]:
    """Find and de-duplicate episode directories below source roots."""

    episode_dirs: set[Path] = set()
    for source_root in source_roots:
        source_root = source_root.resolve()
        if not source_root.is_dir():
            raise NotADirectoryError(f"Source root does not exist: {source_root}")
        episode_dirs.update(path.parent for path in source_root.rglob("low_dim_obs.pkl"))
    return sorted(episode_dirs, key=str)


def _load_demo(episode_dir: Path) -> Any:
    with (episode_dir / "low_dim_obs.pkl").open("rb") as stream:
        return pickle.load(stream)


def _extract_camera_arrays(
    observations: Any,
    camera_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    intrinsics_frames = []
    camera_from_world_frames = []
    near_far_frames = []
    for observation in observations:
        camera_info = extract_camera_info(
            observation.misc,
            convert_camera=True,
            camera_names=camera_names,
        )
        intrinsics = []
        camera_from_world = []
        near_far = []
        for camera_name in camera_names:
            info = camera_info[camera_name]
            intrinsics.append(np.asarray(info["intrinsics"], dtype=np.float32))
            camera_to_world = np.asarray(info["extrinsics"], dtype=np.float64)
            camera_from_world.append(
                np.linalg.inv(camera_to_world).astype(np.float32)
            )
            near_far.append(
                np.asarray([info["near"], info["far"]], dtype=np.float32)
            )
        intrinsics_frames.append(intrinsics)
        camera_from_world_frames.append(camera_from_world)
        near_far_frames.append(near_far)
    return (
        np.asarray(intrinsics_frames, dtype=np.float32),
        np.asarray(camera_from_world_frames, dtype=np.float32),
        np.asarray(near_far_frames, dtype=np.float32),
    )


def export_episode(
    episode_dir: Path,
    *,
    camera_names: tuple[str, ...] = ALL_CAMERA_NAMES,
    overwrite: bool = False,
) -> Path:
    """Export one episode and return its ``low_dim_obs.npz`` path."""

    output_path = episode_dir / OUTPUT_NAME
    if output_path.exists() and not overwrite:
        return output_path
    observations = _load_demo(episode_dir)
    if len(observations) == 0:
        raise ValueError(f"Empty RLBench demonstration: {episode_dir}")

    gripper_pose = np.asarray(
        [observation.gripper_pose for observation in observations],
        dtype=np.float32,
    )
    gripper_open = np.asarray(
        [observation.gripper_open for observation in observations],
        dtype=np.float32,
    )
    joint_velocities = np.asarray(
        [observation.joint_velocities for observation in observations],
        dtype=np.float32,
    )
    if gripper_pose.shape != (len(observations), 7):
        raise ValueError(f"Unexpected gripper_pose shape: {gripper_pose.shape}")
    if joint_velocities.ndim != 2:
        raise ValueError(
            f"Unexpected joint_velocities shape: {joint_velocities.shape}"
        )

    intrinsics, camera_from_world, near_far = _extract_camera_arrays(
        observations,
        camera_names,
    )
    keyframe_ids = np.asarray(
        discover_keyframes_from_arrays(gripper_open, joint_velocities),
        dtype=np.int64,
    )

    # Publish only complete archives, so an interrupted export can be resumed.
    with tempfile.NamedTemporaryFile(dir=episode_dir, suffix=".npz", delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        np.savez_compressed(
            temporary_path,
            schema_version=np.asarray(SCHEMA_VERSION, dtype=np.int64),
            gripper_pose=gripper_pose,
            gripper_open=gripper_open,
            joint_velocities=joint_velocities,
            camera_names=np.asarray(camera_names),
            camera_intrinsics=intrinsics,
            camera_from_world=camera_from_world,
            camera_near_far=near_far,
            discovered_keyframe_ids=keyframe_ids,
        )
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        "--source-roots",
        dest="source_roots",
        type=Path,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        choices=ALL_CAMERA_NAMES,
        default=list(ALL_CAMERA_NAMES),
    )
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_episodes is not None and args.max_episodes < 0:
        raise ValueError("max-episodes must be non-negative.")
    episode_dirs = find_episode_dirs(args.source_roots)
    if args.max_episodes is not None:
        episode_dirs = episode_dirs[: args.max_episodes]
    if not episode_dirs:
        raise FileNotFoundError("No low_dim_obs.pkl files found below source roots.")
    camera_names = tuple(args.cameras)
    skipped = 0
    for episode_dir in tqdm(episode_dirs):
        skipped += int((episode_dir / OUTPUT_NAME).exists() and not args.overwrite)
        export_episode(
            episode_dir,
            camera_names=camera_names,
            overwrite=args.overwrite,
        )
    print(f"Exported {len(episode_dirs) - skipped} episodes; skipped {skipped} existing files.")


if __name__ == "__main__":
    main()
