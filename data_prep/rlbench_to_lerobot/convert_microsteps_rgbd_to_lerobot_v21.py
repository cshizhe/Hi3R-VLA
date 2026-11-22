"""Convert exported RLBench microsteps to key-step RGB-D LeRobot episodes.

This stage runs in the ``hi3r_vla`` environment and reads dependency-free
``low_dim_obs.npz`` files. RGB and table data use installed LeRobot 0.3.x;
single-channel depth videos and their metadata follow the LeRobot v3 contract.
RLBench object-handle masks use the shared Hi3R-VLA ``segmasks/`` LMDB contract.
Point clouds are deliberately reconstructed later rather than stored.
"""

from __future__ import annotations

import argparse
import inspect
import json
import pickle
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from hi3r_vla.data.codecs.depth_video import (
    DepthEncoding,
    decode_quantized_depth_frames,
    encode_depth_video,
)
from hi3r_vla.data.data_generation_schema.segmasks import (
    lmdb_key,
    open_lmdb,
    pack_segmasks,
    write_values,
)
from hi3r_vla.data.data_generation_schema.features import depth_encoding
from hi3r_vla.data.data_generation_schema.contract import DEPTH_FAR_M, DEPTH_NEAR_M
from hi3r_vla.utils.depth import get_real_metric_depth, image_to_float_array

from rlbench_utils.keysteps import (
    build_transition_frame_ids_from_keyframes,
)
from rlbench_utils.low_dim import LowDimEpisode, load_low_dim_episode
from rlbench_utils.rgbd_schema import STATE_NAMES, build_lerobot_features


DEPTH_RGB_SCALE_FACTOR = 2**24 - 1
RL_BENCH_MASK_NO_HIT = 2**24 - 1
MAX_STORED_MASK_ID = np.iinfo(np.uint16).max
ALL_CAMERA_NAMES = (
    "front",
    "wrist",
    "left_shoulder",
    "right_shoulder",
    "overhead",
)
DEFAULT_CAMERA_NAMES = ("front", "wrist", "left_shoulder", "right_shoulder")
TASKVAR_PATTERN = re.compile(r"(?P<task>[^+/\s]+)\+(?P<variation>\d+)")


@dataclass(frozen=True)
class SourceEpisode:
    """One selected source episode and its RLBench task identity."""

    episode_dir: Path
    task_name: str
    variation_id: int


def _numeric_suffix(path: Path, prefix: str) -> int:
    match = re.fullmatch(rf"{re.escape(prefix)}(\d+)", path.name)
    if match is None:
        raise ValueError(f"Expected {prefix}<integer>, got {path.name!r}.")
    return int(match.group(1))


def resolve_episode_dirs(
    input_dir: Path,
    *,
    episode_ids: list[int] | None,
    episode_limit: int | None,
) -> list[Path]:
    """Resolve numerically ordered episode directories from a variation path."""

    episodes_dir = (
        input_dir / "episodes" if (input_dir / "episodes").is_dir() else input_dir
    )
    if not episodes_dir.is_dir():
        raise FileNotFoundError(
            f"RLBench episodes directory does not exist: {episodes_dir}"
        )
    available = {
        _numeric_suffix(path, "episode"): path
        for path in episodes_dir.iterdir()
        if path.is_dir() and re.fullmatch(r"episode\d+", path.name)
    }
    if not available:
        raise FileNotFoundError(f"No episode<number> directories found in {episodes_dir}")
    if episode_ids is not None and len(episode_ids) != len(set(episode_ids)):
        raise ValueError("--episodes must contain distinct episode ids.")
    selected_ids = sorted(available) if episode_ids is None else sorted(episode_ids)
    missing = [episode_id for episode_id in selected_ids if episode_id not in available]
    if missing:
        raise FileNotFoundError(
            f"Requested source episodes do not exist in {episodes_dir}: {missing}"
        )
    if episode_limit is not None:
        if episode_limit <= 0:
            raise ValueError("episode_limit must be positive.")
        selected_ids = selected_ids[:episode_limit]
    return [available[episode_id] for episode_id in selected_ids]


def infer_task_and_variation(input_dir: Path) -> tuple[str, int]:
    """Infer task name and variation id from the canonical RLBench layout."""

    variation_dir = input_dir.parent if input_dir.name == "episodes" else input_dir
    return variation_dir.parent.name, _numeric_suffix(variation_dir, "variation")


def parse_taskvar(taskvar: str) -> tuple[str, int]:
    """Parse a taskvar string in the canonical ``task+variation`` format."""

    if not isinstance(taskvar, str):
        raise ValueError(f"Taskvar must be a string, got {type(taskvar).__name__}.")
    match = TASKVAR_PATTERN.fullmatch(taskvar)
    if match is None:
        raise ValueError(
            f"Invalid taskvar {taskvar!r}; expected TASK+VARIATION, "
            "for example 'pick_and_lift+0'."
        )
    return match.group("task"), int(match.group("variation"))


def resolve_taskvars(
    *,
    taskvar_file: Path | None,
    taskvars: Sequence[str] | None,
) -> list[tuple[str, int]]:
    """Load and validate taskvars from a JSON file or command-line values."""

    if taskvar_file is not None and taskvars is not None:
        raise ValueError("Use either --taskvar-file or --taskvars, not both.")
    if taskvar_file is None and taskvars is None:
        raise ValueError("One of --taskvar-file or --taskvars is required.")

    if taskvar_file is not None:
        with taskvar_file.expanduser().open(encoding="utf-8") as stream:
            values = json.load(stream)
        if not isinstance(values, list):
            raise ValueError(
                f"Taskvar file must contain a JSON list of strings: {taskvar_file}"
            )
    else:
        values = list(taskvars or ())

    if not values:
        raise ValueError("At least one taskvar must be provided.")
    parsed = [parse_taskvar(value) for value in values]
    if len(parsed) != len(set(parsed)):
        raise ValueError("Taskvars must identify distinct task/variation pairs.")
    return parsed


def build_input_dirs(
    input_dir: Path,
    *,
    taskvar_file: Path | None,
    taskvars: Sequence[str] | None,
) -> list[Path]:
    """Build variation directories below the RLBench microsteps root."""

    root = input_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"RLBench microsteps root does not exist: {root}")
    return [
        root / task_name / f"variation{variation_id}"
        for task_name, variation_id in resolve_taskvars(
            taskvar_file=taskvar_file,
            taskvars=taskvars,
        )
    ]


def resolve_source_episodes(
    input_dirs: Sequence[Path],
    *,
    episode_ids: list[int] | None,
    episode_limit: int | None,
) -> tuple[list[SourceEpisode], list[tuple[str, int]]]:
    """Resolve ordered episodes and task identities from multiple inputs.

    Input directory order is preserved, while episodes within each input are
    numerically ordered. Episode selection and limits apply independently to
    every input directory.
    """

    resolved_input_dirs = [path.expanduser().resolve() for path in input_dirs]
    if not resolved_input_dirs:
        raise ValueError("--input-dirs must contain at least one directory.")
    seen_input_dirs: set[Path] = set()
    duplicate_dirs: set[Path] = set()
    for input_dir in resolved_input_dirs:
        if input_dir in seen_input_dirs:
            duplicate_dirs.add(input_dir)
        seen_input_dirs.add(input_dir)
    if duplicate_dirs:
        formatted = ", ".join(str(path) for path in sorted(duplicate_dirs, key=str))
        raise ValueError(f"--input-dirs contains duplicate directories: {formatted}")

    source_episodes: list[SourceEpisode] = []
    task_variations: list[tuple[str, int]] = []
    for input_dir in resolved_input_dirs:
        task_variation = infer_task_and_variation(input_dir)
        if task_variation not in task_variations:
            task_variations.append(task_variation)
        for episode_dir in resolve_episode_dirs(
            input_dir,
            episode_ids=episode_ids,
            episode_limit=episode_limit,
        ):
            source_episodes.append(
                SourceEpisode(
                    episode_dir=episode_dir,
                    task_name=task_variation[0],
                    variation_id=task_variation[1],
                )
            )
    return source_episodes, task_variations


def load_instruction(episode_dir: Path) -> str:
    """Join all plain-string RLBench variation descriptions for one episode."""

    variation_dir = (
        episode_dir.parent.parent
        if episode_dir.parent.name == "episodes"
        else episode_dir.parent
    )
    description_path = episode_dir / "variation_descriptions.pkl"
    if not description_path.is_file():
        description_path = variation_dir / "variation_descriptions.pkl"
    with description_path.open("rb") as stream:
        instructions = pickle.load(stream)
    if not isinstance(instructions, (list, tuple)) or not instructions:
        raise ValueError(f"No task instructions found in {episode_dir}.")
    cleaned = []
    for instruction in instructions:
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"Invalid task instruction in {episode_dir}: {instruction!r}")
        cleaned.append(instruction.strip())
    return "<br>".join(cleaned)


def load_rgb(episode_dir: Path, camera_name: str, frame_id: int) -> np.ndarray:
    path = episode_dir / f"{camera_name}_rgb" / f"{frame_id}.png"
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def load_instance_mask(
    episode_dir: Path,
    camera_name: str,
    frame_id: int,
) -> np.ndarray:
    """Decode an RLBench RGB-coded PyRep object-handle map as ``uint16``."""

    path = episode_dir / f"{camera_name}_mask" / f"{frame_id}.png"
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint32)
    instance_ids = rgb[..., 0] + (rgb[..., 1] << 8) + (rgb[..., 2] << 16)
    instance_ids[instance_ids == RL_BENCH_MASK_NO_HIT] = 0
    max_id = int(instance_ids.max())
    if max_id > MAX_STORED_MASK_ID:
        raise ValueError(
            f"RLBench object handle {max_id} in {path} exceeds the uint16 "
            "segmentation-mask contract."
        )
    return instance_ids.astype(np.uint16)


def load_metric_depth(
    episode_dir: Path,
    camera_name: str,
    frame_id: int,
    *,
    near_m: float,
    far_m: float,
) -> np.ndarray:
    """Decode an RLBench normalized 24-bit RGB depth PNG to metres."""

    path = episode_dir / f"{camera_name}_depth" / f"{frame_id}.png"
    with Image.open(path) as image:
        normalized = image_to_float_array(
            np.asarray(image),
            scale_factor=DEPTH_RGB_SCALE_FACTOR,
        )
    return np.asarray(
        get_real_metric_depth(normalized, near_m, far_m),
        dtype=np.float32,
    )


def pose_with_gripper(low_dim: LowDimEpisode, frame_id: int) -> np.ndarray:
    """Return xyz, quaternion xyzw, and scalar gripper openness."""

    return np.concatenate(
        [
            low_dim.gripper_pose[frame_id],
            np.asarray([low_dim.gripper_open[frame_id]], dtype=np.float32),
        ]
    ).astype(np.float32, copy=False)


def camera_frame_fields(
    low_dim: LowDimEpisode,
    frame_id: int,
    camera_names: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], dict[str, tuple[float, float]]]:
    """Build camera fields for one numeric low-dimensional frame."""

    fields: dict[str, np.ndarray] = {}
    depth_ranges: dict[str, tuple[float, float]] = {}
    for camera_name in camera_names:
        camera_index = low_dim.camera_index(camera_name)
        source_near_m, source_far_m = (
            float(value)
            for value in low_dim.camera_near_far[frame_id, camera_index]
        )
        near_m = max(source_near_m, DEPTH_NEAR_M)
        far_m = min(source_far_m, DEPTH_FAR_M)
        if far_m <= near_m:
            raise ValueError(
                f"Invalid codec-safe depth range [{near_m}, {far_m}] for "
                f"camera={camera_name}, frame={frame_id}."
            )
        fields[f"observation.camera_intrinsics.{camera_name}"] = (
            low_dim.camera_intrinsics[frame_id, camera_index]
        )
        fields[f"observation.camera_from_world.{camera_name}"] = (
            low_dim.camera_from_world[frame_id, camera_index]
        )
        fields[f"observation.camera_depth_range.{camera_name}"] = np.asarray(
            [near_m, far_m], dtype=np.float32
        )
        depth_ranges[camera_name] = (source_near_m, source_far_m)
    return fields, depth_ranges


def inspect_source(
    episode_dir: Path,
    camera_names: tuple[str, ...],
) -> tuple[LowDimEpisode, int, int]:
    """Load numeric observations and validate selected image cameras."""

    low_dim_path = episode_dir / "low_dim_obs.npz"
    if not low_dim_path.is_file():
        raise FileNotFoundError(
            f"Missing {low_dim_path}. Run export_low_dim_obs.py in the RLBench "
            "environment before this converter."
        )
    low_dim = load_low_dim_episode(low_dim_path)
    for camera_name in camera_names:
        low_dim.camera_index(camera_name)
    shapes = {load_rgb(episode_dir, name, 0).shape for name in camera_names}
    if len(shapes) != 1:
        raise ValueError(f"Selected cameras have inconsistent RGB shapes: {shapes}")
    height, width, channels = shapes.pop()
    if channels != 3:
        raise ValueError(f"Expected three RGB channels, got {channels}.")
    return low_dim, height, width


def inspect_source_schema(
    source_episodes: Sequence[SourceEpisode],
    camera_names: tuple[str, ...],
) -> tuple[int, int]:
    """Validate that all sources share one camera/image feature schema."""

    image_height: int | None = None
    image_width: int | None = None
    for source in source_episodes:
        _, current_height, current_width = inspect_source(
            source.episode_dir, camera_names
        )
        if image_height is None or image_width is None:
            image_height, image_width = current_height, current_width
        elif (current_height, current_width) != (image_height, image_width):
            raise ValueError(
                f"Episode {source.episode_dir} (task={source.task_name!r}, "
                f"variation={source.variation_id}) resolution "
                f"{(current_height, current_width)} differs from "
                f"{(image_height, image_width)}."
            )
    if image_height is None or image_width is None:
        raise ValueError("No source episodes were selected.")
    return image_height, image_width


def validate_mask_sources(
    source_episodes: Sequence[SourceEpisode],
    camera_names: tuple[str, ...],
    *,
    keep_stop_action: bool,
) -> None:
    """Check all masks used by key-step observations before replacing output."""

    missing: list[Path] = []
    for source in source_episodes:
        low_dim = load_low_dim_episode(source.episode_dir / "low_dim_obs.npz")
        current_ids, _ = build_transition_frame_ids_from_keyframes(
            low_dim.discovered_keyframe_ids,
            len(low_dim),
            keep_stop_action=keep_stop_action,
        )
        for frame_id in current_ids:
            for camera_name in camera_names:
                path = source.episode_dir / f"{camera_name}_mask" / f"{frame_id}.png"
                if not path.is_file():
                    missing.append(path)
    if missing:
        preview = "\n".join(str(path) for path in missing[:10])
        suffix = "\n..." if len(missing) > 10 else ""
        raise FileNotFoundError(f"Missing RLBench key-step masks:\n{preview}{suffix}")


def create_dataset(
    args: argparse.Namespace,
    repo_dir: Path,
    features: dict[str, dict[str, object]],
) -> Any:
    """Create RGB/table storage through installed LeRobot 0.3.x."""

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    supported = set(inspect.signature(LeRobotDataset.create).parameters)
    kwargs = {
        "repo_id": args.repo_id,
        "root": repo_dir,
        "fps": args.fps,
        "robot_type": "franka",
        "features": features,
        "image_writer_processes": args.image_writer_processes,
        "image_writer_threads": args.image_writer_threads,
        "batch_encoding_size": 1,
    }
    return LeRobotDataset.create(
        **{key: value for key, value in kwargs.items() if key in supported}
    )


def depth_feature_key(camera_name: str) -> str:
    """Return the paired LeRobot camera feature name for depth."""

    return f"observation.images.{camera_name}_depth"


def pad_depth_frames(
    depth_frames: list[np.ndarray],
    minimum_frames: int,
    *,
    camera_name: str,
    episode_dir: Path,
) -> list[np.ndarray]:
    """Repeat the final depth frame so a video has a codec-safe minimum length."""

    if not depth_frames:
        raise ValueError(
            f"Episode {episode_dir} has no depth frames for camera={camera_name}."
        )
    target_length = max(len(depth_frames), minimum_frames)
    return [*depth_frames, *([depth_frames[-1]] * (target_length - len(depth_frames)))]


def write_episode_masks(
    mask_env: Any,
    episode_index: int,
    masks: list[dict[str, np.ndarray]],
) -> None:
    """Write one LMDB value for every converted frame of an episode."""

    write_values(
        mask_env,
        (
            (lmdb_key(episode_index, frame_index), pack_segmasks(frame_masks))
            for frame_index, frame_masks in enumerate(masks)
        ),
    )


def finalize_metadata(
    repo_dir: Path,
    *,
    camera_names: tuple[str, ...],
    image_height: int,
    image_width: int,
    encoding: DepthEncoding,
    task_variations: Sequence[tuple[str, int]],
    keep_stop_action: bool,
    min_depth_video_frames: int,
    write_masks: bool,
    num_episodes: int,
) -> None:
    """Add LeRobot depth features and Hi3R-VLA conversion metadata."""

    info_path = repo_dir / "meta" / "info.json"
    with info_path.open() as stream:
        info = json.load(stream)
    for camera_name in camera_names:
        depth_info = encoding.feature_info(depth_unit="m")
        depth_info.update(
            {
                "video.height": image_height,
                "video.width": image_width,
                "video.fps": info["fps"],
                "video.channels": 1,
            }
        )
        info["features"][depth_feature_key(camera_name)] = {
            "dtype": "video",
            "shape": [image_height, image_width, 1],
            "names": ["height", "width", "channels"],
            "info": depth_info,
        }
    info["total_videos"] += num_episodes * len(camera_names)
    info["pointact_camera"] = {
        "camera_names": list(camera_names),
        "rgb_key_template": "observation.images.{camera}",
        "depth_key_template": "observation.images.{camera}_depth",
        "intrinsics_key_template": "observation.camera_intrinsics.{camera}",
        "extrinsics_key_template": "observation.camera_from_world.{camera}",
        "depth_range_key_template": "observation.camera_depth_range.{camera}",
        "extrinsics_direction": "world_to_camera",
        "camera_axes": "OpenCV: x right, y down, z forward",
        "world_frame": "RLBench world",
    }
    info["pointact_keysteps"] = {
        "task_variations": [
            {"task": task_name, "variation": variation_id}
            for task_name, variation_id in task_variations
        ],
        "algorithm": "gripper-change/stable-stop/terminal heuristic",
        "transition": "current control frame to next keyframe absolute pose",
        "keep_terminal_self_transition": keep_stop_action,
        "min_depth_video_frames": min_depth_video_frames,
        "depth_padding": "repeat the final depth frame without adding dataset rows",
        "state_action_names": STATE_NAMES,
        "segmentation": {
            "written": write_masks,
            "storage": "segmasks LMDB",
            "key": "<episode>-<frame>",
            "codec": "msgpack+zlib",
            "dtype": "uint16",
            "id_semantics": "RLBench/PyRep object handle",
            "background_id": 0,
            "source_no_hit_id": RL_BENCH_MASK_NO_HIT,
            "camera_names": list(camera_names),
        },
    }
    with info_path.open("w") as stream:
        json.dump(info, stream, indent=4)
        stream.write("\n")


def convert(args: argparse.Namespace) -> Path:
    """Run dependency-free key-step RGB-D conversion."""

    input_dirs = build_input_dirs(
        args.input_dir,
        taskvar_file=args.taskvar_file,
        taskvars=args.taskvars,
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = (output_dir / args.repo_id).resolve()
    if repo_dir == output_dir or not repo_dir.is_relative_to(output_dir):
        raise ValueError(
            f"repo-id must resolve below output-dir; got {args.repo_id!r}."
        )
    source_root = args.input_dir.expanduser().resolve()
    if source_root.is_relative_to(repo_dir) or repo_dir.is_relative_to(source_root):
        raise ValueError("Output repository and source microsteps root must not overlap.")
    if repo_dir.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {repo_dir}. Pass --overwrite to replace it."
        )

    camera_names = tuple(args.cameras)
    if not camera_names or len(camera_names) != len(set(camera_names)):
        raise ValueError("--cameras must contain distinct camera names.")
    invalid_cameras = sorted(set(camera_names) - set(ALL_CAMERA_NAMES))
    if invalid_cameras:
        raise ValueError(
            f"Unsupported cameras {invalid_cameras}; choose from {ALL_CAMERA_NAMES}."
        )
    source_episodes, task_variations = resolve_source_episodes(
        input_dirs,
        episode_ids=args.episodes,
        episode_limit=args.episode_limit,
    )
    missing_low_dim = [
        source.episode_dir / "low_dim_obs.npz"
        for source in source_episodes
        if not (source.episode_dir / "low_dim_obs.npz").is_file()
    ]
    if missing_low_dim:
        preview = "\n".join(str(path) for path in missing_low_dim[:10])
        suffix = "\n..." if len(missing_low_dim) > 10 else ""
        raise FileNotFoundError(
            "Missing exported low-dimensional observations. Run "
            "export_low_dim_obs.py in the RLBench environment first:\n"
            f"{preview}{suffix}"
        )
    height, width = inspect_source_schema(source_episodes, camera_names)
    write_masks = not args.no_masks
    if write_masks:
        validate_mask_sources(
            source_episodes,
            camera_names,
            keep_stop_action=args.keep_stop_action,
        )

    encoding = depth_encoding()
    encoding.validate()
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    features = build_lerobot_features(
        camera_names,
        image_height=height,
        image_width=width,
    )
    dataset = create_dataset(args, repo_dir, features)
    mask_env = open_lmdb(repo_dir / "segmasks", readonly=False) if write_masks else None
    with tempfile.TemporaryDirectory(
        prefix=f".{repo_dir.name}.depth-",
        dir=output_dir,
    ) as staging_dir_str:
        staging_dir = Path(staging_dir_str)
        try:
            episode_iter = tqdm(
                enumerate(source_episodes),
                total=len(source_episodes),
                desc="Converting RLBench episodes",
                unit="episode",
            )
            for dataset_episode_index, source in episode_iter:
                episode_dir = source.episode_dir
                source_episode_id = _numeric_suffix(episode_dir, "episode")
                low_dim, current_height, current_width = inspect_source(
                    episode_dir, camera_names
                )
                if (current_height, current_width) != (height, width):
                    raise ValueError(
                        f"Episode {episode_dir} resolution "
                        f"{(current_height, current_width)} differs from "
                        f"{(height, width)}."
                    )
                current_ids, target_ids = build_transition_frame_ids_from_keyframes(
                    low_dim.discovered_keyframe_ids,
                    len(low_dim),
                    keep_stop_action=args.keep_stop_action,
                )
                instruction = load_instruction(episode_dir)
                episode_depth = {name: [] for name in camera_names}
                episode_masks: list[dict[str, np.ndarray]] = []

                for current_id, target_id in zip(current_ids, target_ids, strict=True):
                    camera_fields, depth_ranges = camera_frame_fields(
                        low_dim,
                        current_id,
                        camera_names,
                    )
                    frame: dict[str, np.ndarray] = {
                        "observation.state": pose_with_gripper(low_dim, current_id),
                        "action": pose_with_gripper(low_dim, target_id),
                        **camera_fields,
                    }
                    frame_masks: dict[str, np.ndarray] = {}
                    for camera_name in camera_names:
                        source_near_m, source_far_m = depth_ranges[camera_name]
                        rgb = load_rgb(episode_dir, camera_name, current_id)
                        if rgb.shape != (height, width, 3):
                            raise ValueError(
                                f"Unexpected RGB shape {rgb.shape} for "
                                f"{episode_dir}, camera={camera_name}, "
                                f"frame={current_id}."
                            )
                        frame[f"observation.images.{camera_name}"] = rgb
                        depth = load_metric_depth(
                            episode_dir,
                            camera_name,
                            current_id,
                            near_m=source_near_m,
                            far_m=source_far_m,
                        )
                        valid = (
                            np.isfinite(depth)
                            & (depth >= DEPTH_NEAR_M)
                            & (depth <= DEPTH_FAR_M)
                        )
                        episode_depth[camera_name].append(
                            np.where(valid, depth, encoding.depth_max).astype(
                                np.float32,
                                copy=False,
                            )
                        )
                        if mask_env is not None:
                            mask = load_instance_mask(
                                episode_dir,
                                camera_name,
                                current_id,
                            )
                            if mask.shape != (height, width):
                                raise ValueError(
                                    f"Unexpected mask shape {mask.shape} for "
                                    f"{episode_dir}, camera={camera_name}, "
                                    f"frame={current_id}."
                                )
                            frame_masks[camera_name] = mask
                    dataset.add_frame(frame, task=instruction)
                    if mask_env is not None:
                        episode_masks.append(frame_masks)

                dataset.save_episode()
                if mask_env is not None:
                    write_episode_masks(
                        mask_env,
                        dataset_episode_index,
                        episode_masks,
                    )
                for camera_name, depth_frames in episode_depth.items():
                    if len(depth_frames) != len(current_ids):
                        raise RuntimeError(
                            f"Depth/RGB-D frame count mismatch for {episode_dir}, "
                            f"camera={camera_name}: {len(depth_frames)} versus "
                            f"{len(current_ids)}."
                        )
                    depth_frames = pad_depth_frames(
                        depth_frames,
                        args.min_depth_video_frames,
                        camera_name=camera_name,
                        episode_dir=episode_dir,
                    )
                    expected_frame_count = max(
                        len(current_ids), args.min_depth_video_frames
                    )
                    if len(depth_frames) != expected_frame_count:
                        raise RuntimeError(
                            f"Padded depth frame count mismatch for {episode_dir}, "
                            f"camera={camera_name}: {len(depth_frames)} versus "
                            f"{expected_frame_count}."
                        )
                    if dataset.meta.video_path is None:
                        raise RuntimeError("LeRobot metadata does not define video_path.")
                    relative_path = dataset.meta.get_video_file_path(
                        ep_index=dataset_episode_index,
                        vid_key=depth_feature_key(camera_name),
                    )
                    depth_path = staging_dir / relative_path
                    expected_codes = encode_depth_video(
                        np.stack(depth_frames),
                        depth_path,
                        fps=args.fps,
                        encoding=encoding,
                        input_unit="m",
                    )
                    if args.verify_depth_roundtrip:
                        actual_codes = decode_quantized_depth_frames(depth_path)
                        if not np.array_equal(actual_codes, expected_codes):
                            raise RuntimeError(
                                f"Depth-code round trip failed for {depth_path}."
                            )
                episode_iter.set_postfix(
                    task=source.task_name,
                    variation=source.variation_id,
                    source_episode=source_episode_id,
                    transitions=len(current_ids),
                )
        finally:
            try:
                dataset.stop_image_writer()
            finally:
                if mask_env is not None:
                    mask_env.close()

        for staged_path in staging_dir.rglob("*.mp4"):
            destination = repo_dir / staged_path.relative_to(staging_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(staged_path, destination)

    finalize_metadata(
        repo_dir,
        camera_names=camera_names,
        image_height=height,
        image_width=width,
        encoding=encoding,
        task_variations=task_variations,
        keep_stop_action=args.keep_stop_action,
        min_depth_video_frames=args.min_depth_video_frames,
        write_masks=write_masks,
        num_episodes=len(source_episodes),
    )
    print(f"Dataset written to {repo_dir}")
    return repo_dir


def _positive_int(value: str) -> int:
    """Parse a strictly positive integer command-line value."""

    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        metavar="DIR",
    )
    taskvar_group = parser.add_mutually_exclusive_group(required=True)
    taskvar_group.add_argument("--taskvar-file", type=Path, metavar="JSON")
    taskvar_group.add_argument(
        "--taskvars",
        nargs="+",
        metavar="TASK+VARIATION",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=list(DEFAULT_CAMERA_NAMES),
        metavar="CAMERA",
    )
    parser.add_argument("--episodes", nargs="+", type=int)
    parser.add_argument("--episode-limit", type=int)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--keep-stop-action", action="store_true")
    parser.add_argument(
        "--min-depth-video-frames",
        type=_positive_int,
        default=3,
        metavar="N",
        help="Repeat the final depth frame until each depth video has N frames.",
    )
    parser.add_argument("--verify-depth-roundtrip", action="store_true")
    parser.add_argument(
        "--no-masks",
        action="store_true",
        help="Do not write the default segmasks/ LMDB from RLBench mask PNGs.",
    )
    parser.add_argument("--image-writer-processes", type=int, default=0)
    parser.add_argument("--image-writer-threads", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    convert(parse_args())
