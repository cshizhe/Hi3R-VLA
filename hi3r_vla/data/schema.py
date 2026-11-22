"""Schema for the dataset configuration."""

import os
from dataclasses import dataclass, field

import yaml


def expand_config_path(value: str | None) -> str | None:
    """Expand ``$VAR`` / ``${VAR}`` in a data-config path (``root``, ``state_action_norm_file``,
    ``point_cache_dir``), so one YAML serves every cluster: the launchers export the cluster's
    roots (``ROBOCASA_LEROBOT_ROOT`` in job_scripts/*/env.sh). An unset variable is an error rather
    than a silently literal ``${VAR}`` path.
    """
    if value is None or "$" not in value:
        return value
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"unset environment variable in data config path {value!r}")
    return expanded


@dataclass
class LerobotConfig:
    """Configuration for one LeRobot dataset.

    Attributes:
        repo_id: LeRobot repository identifier, also used as the dataset name.
        root: Optional data root; the dataset is read from ``root/repo_id``.
        episodes: Optional subset of episode indices to load.
        is_delta_action: Whether end-effector actions represent relative motion.
        prepend_next_state_xyz: Prepend the next saved state's absolute EEF xyz
            to RGB-D delta actions, repeating the current xyz at episode end.
        is_action_eef: Whether state/action pose fields describe an end effector;
            this enables pose conversion and point-cloud coordinate transforms.
        state_action_norm_file: Optional JSON statistics for state/action
            normalization.
        converted_rot_type: Target end-effector rotation representation. ``None``
            keeps quaternions; supported conversions are ``euler`` and ``rot6d``.
        select_video_keys: Ordered image/video feature keys exposed by the dataset.
            For ``LeRobotRGBDDataset``, list RGB keys such as
            ``observation.images.front``; paired depth and calibration keys are
            inferred and validated.
        select_action_keys: Ordered action feature keys concatenated into the model
            action vector.
        select_state_keys: Ordered state feature keys concatenated into the model
            state vector.
        weight: Optional dataset-length multiplier used for weighted resampling.
        points_workspace: Optional XYZ bounding-box mapping used to filter points
            in the dataset coordinate frame.
        max_npoints: Maximum number of points retained after subsampling.
        voxel_size: Dataset-level RGB-D voxel size in metres. RGB-D datasets
            aggregate xyzrgb points in this grid before the point cap.
        point_radius_outlier_removal: Optional radius-based outlier-removal
            mapping. It contains ``radius_m``, ``min_neighbors`` (excluding the
            query point), and ``min_remaining_points``. ``None`` disables it.
        point_cache_dir: Optional write-through cache root for processed RGB-D
            point clouds and their per-camera visibility. Missing frames are
            reconstructed and cached lazily; cached frames skip depth video
            reads. The namespace hashes the geometry settings and the model's
            visibility tolerances, so points-only and image-injection runs
            share one cache.
        unsuccessful_episodes: ``LeRobotRGBDDataset`` handling of episodes whose
            ``episode.success`` column is false (failed replays): ``"drop"``
            (default) removes them, ``"mask"`` keeps them with their action loss
            masked, ``"train"`` keeps them as ordinary training episodes.
        max_hold_frames: Optional cap on frozen-action runs inside action chunks.
            Runs of consecutive rows whose actions the dataset class reports as
            frozen (``frozen_action_steps``) contribute at most this many rows to
            any chunk: the first ``N - 1`` and the last row of the run. Every row
            stays a training sample. ``None`` disables it; RoboTwin 2.0 uses 4.
            Only dataset classes that implement ``frozen_action_steps`` support it.
        augment_pc_rot: Maximum absolute random z-axis rotation in degrees; zero
            disables point-cloud rotation augmentation.
        image_size: Optional square image size. ``LeRobotRGBDDataset`` applies
            it jointly to RGB/depth/validity and updates intrinsics.
        rgbd_augmentation: Optional synchronized crop/resize, color, and depth
            augmentation mapping used only by ``LeRobotRGBDDataset``.
        class_name: Registered robot dataset implementation to instantiate,
            including ``LeRobotRGBDDataset`` for task-instruction policies,
            ``RoboCasaRGBDDataset`` for RoboCasa24 data,
            ``DexjocoRGBDDataset`` for DexJoCo (arm-major state/action tensors,
            single-arm or bimanual) and ``DexsuiteRGBDDataset`` for DexSuite
            (arm-major, single arm).
    """

    repo_id: str
    root: str | None = None
    episodes: list[int] | None = None
    is_delta_action: bool = False
    prepend_next_state_xyz: bool = False
    is_action_eef: bool = True

    state_action_norm_file: str | None = None

    converted_rot_type: str | None = "rot6d"

    select_video_keys: list[str] | None = None
    select_action_keys: list[str] | None = None
    select_state_keys: list[str] | None = None
    weight: float | None = None

    points_workspace: dict | None = None
    max_npoints: int = 4096
    voxel_size: float = 0.01
    point_radius_outlier_removal: dict | None = None
    point_cache_dir: str | None = None
    unsuccessful_episodes: str = "drop"
    max_hold_frames: int | None = None
    augment_pc_rot: int = 0

    image_size: int | None = None
    rgbd_augmentation: dict | None = None

    class_name: str = "LeRobotRGBDDataset"


@dataclass
class DataConfig:
    """Top-level dataset configuration loaded from YAML.

    Attributes:
        lerobot_datasets: Robot datasets used for action supervision.

    Each YAML declares its complete ``lerobot_datasets`` list directly. Paths in
    dataset roots, statistics files and point-cache directories may use
    ``$VAR`` or ``${VAR}`` environment variables.
    """

    lerobot_datasets: list[LerobotConfig] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str) -> "DataConfig":
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        entries = raw.get("lerobot_datasets") or []

        for entry in entries:
            for key in ("root", "state_action_norm_file", "point_cache_dir"):
                if entry.get(key) is not None:
                    entry[key] = expand_config_path(entry[key])
        return cls(lerobot_datasets=[LerobotConfig(**e) for e in entries])
