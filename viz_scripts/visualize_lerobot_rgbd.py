#!/usr/bin/env python3
r"""Visualize Hi3R-VLA LeRobot RGB-D datasets: RoboCasa24, DexJoCo, DexSuite, RoboTwin 2.0, RLBench.

Run from the Hi3R-VLA repository root in the hi3r_vla Conda environment::

    conda activate "${CONDA_ENV:-hi3r_vla}"
    PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
      python viz_scripts/visualize_lerobot_rgbd.py \
      --dataset-root "$SCRATCH/datasets/robot_data/robocasa24/lerobot_rgbd/OpenDrawer" \
      --num-examples 4 \
      --output "$SCRATCH/robocasa24_rgbd_samples.html"

Set --dataset-root to one converted task repository or a parent containing
multiple repositories, for any of the supported datasets. Open the resulting
HTML file in a browser; it is self-contained and works offline. No simulator
or original HDF5 files are needed.

The report shows RGB, metric depth, instance masks and their persisted labels,
and interactive point clouds in the coordinate frame declared by the dataset
(for example, robot_base_per_frame for RoboCasa24). EEF positions and local
orientation axes (5 cm; X red, Y green, Z blue) overlay the clouds, with the
gripper state entries available on EEF hover; bimanual DexJoCo draws both arms
and omits hand joints. When a dataset stores absolute EEF goals, in ``action.absolute``
(RoboCasa24, DROID, DexJoCo) or in ``action`` itself when its pose names are ``goal_*``
(RoboTwin 2.0), each arm's next --action-horizon goal positions (colored by
gripper command when one exists; dashed axes on the current action's goal) and the
EEF positions reached after each of them (magenta, with goal-to-reached errors on
hover) are overlaid. Future poses are moved into the sampled frame with
``observation.sim_world_from_base``, else the inverse of
``observation.base_from_world``, else identity. Delta actions are not plotted.

Every reconstructed point is embedded in the report; the plot controls switch
between all points and a uniform random sample (redrawn on each click) of a
chosen size. Optional filters follow the training ``LeRobotRGBDDataset``
order: --workspace crops points to an axis-aligned box in the plotted frame with
the same strict bounds as ``points_workspace`` (drawn as a wireframe), then
--voxel-size averages xyzrgb per voxel, then --outlier-radius removes isolated
points. --seed controls random frame selection.

Arguments:
    --dataset-root PATH
        Required converted task repository or parent containing repositories.
        Each repository must provide meta/episodes.jsonl, RGB/depth videos and
        parquet data; without segmasks/ every pixel is shown as background (id 0).
    --num-examples N, --n N
        Number of randomly selected frames. Default: 8.
    --seed SEED
        Random sampling seed. Default: 7.
    --sample-points N
        Initial size of the in-browser random point sample. Default: 4096.
    --workspace XMIN XMAX YMIN YMAX ZMIN ZMAX
        Optional workspace box in the plotted frame; points outside it are
        removed before plotting and counting. Default: no crop.
    --voxel-size METRES
        Voxelize after the crop with ``voxel_size``: xyz and RGB are averaged per
        voxel and each voxel keeps the instance id of its first point (in camera
        then raster order). Default: no voxelization.
    --outlier-radius METRES, --outlier-min-neighbors K, --outlier-min-remaining N
        Radius outlier removal after voxelization, matching
        ``point_radius_outlier_removal`` (radius_m, min_neighbors,
        min_remaining_points). Enabled by --outlier-radius. Defaults: off, 2, 128.
    --action-horizon STEPS
        Number of absolute-action goals plotted from each sampled frame, when
        the dataset has absolute goals. Default: 50.
    --output REPORT.html
        Self-contained HTML output path. Default: $SCRATCH/lerobot_rgbd_samples.html
        or a temporary directory when SCRATCH is unset.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import random
import tempfile
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_CACHE_ROOT = Path(tempfile.gettempdir()) / "hi3r-vla-lerobot-rgbd-visualization"
(_CACHE_ROOT / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))

import av
import matplotlib
import numpy as np
import plotly.graph_objects as go
import pyarrow.parquet as pq
import torch
from plotly.offline import get_plotlyjs
from scipy.spatial.transform import Rotation

from hi3r_vla.data.codecs.depth_video import DepthEncoding, decode_depth_frames
from hi3r_vla.data.data_generation_schema.contract import camera_keys, contract_camera_names
from hi3r_vla.data.data_generation_schema.segmasks import open_lmdb, read_segmasks
from hi3r_vla.data.transforms.pointcloud import (
    reconstruct_point_cloud,
    remove_radius_outliers,
    voxelize_point_cloud,
    voxelize_point_cloud_representatives,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


INSTANCE_COLORS = (
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe",
    "#008080", "#e6beff", "#9a6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9",
)
BACKGROUND_COLOR = "#59636e"

# Browser-side point subsampling and recoloring. Full cloud arrays are cached from
# the traces flagged ``meta.cloud`` before the first restyle replaces them.
CLOUD_CONTROLS_JS = """
function cloudState(gd) {
  if (!gd._cloud) {
    const traces = [];
    gd.data.forEach((t, index) => {
      if (t.meta && t.meta.cloud) traces.push({index, x: t.x, y: t.y, z: t.z, rgb: t.marker.color, instance: t.meta.instance_color});
    });
    gd._cloud = {traces, total: traces.reduce((n, t) => n + t.x.length, 0), indices: null, color: 'rgb'};
  }
  return gd._cloud;
}
function sampleIndices(state, count) {
  count = Math.min(count, state.total);
  const order = new Int32Array(state.total);
  for (let i = 0; i < order.length; i++) order[i] = i;
  for (let i = 0; i < count; i++) {
    const j = i + Math.floor(Math.random() * (order.length - i));
    const swap = order[i]; order[i] = order[j]; order[j] = swap;
  }
  const chosen = order.slice(0, count).sort();
  const perTrace = [];
  let offset = 0, cursor = 0;
  for (const t of state.traces) {
    const end = offset + t.x.length, local = [];
    while (cursor < chosen.length && chosen[cursor] < end) local.push(chosen[cursor++] - offset);
    perTrace.push(local);
    offset = end;
  }
  return perTrace;
}
function drawCloud(gd, status) {
  const s = cloudState(gd);
  const pick = (values, idx) => idx ? idx.map(i => values[i]) : values;
  const update = {x: [], y: [], z: [], 'marker.color': []};
  s.traces.forEach((t, k) => {
    const idx = s.indices && s.indices[k];
    update.x.push(pick(t.x, idx)); update.y.push(pick(t.y, idx)); update.z.push(pick(t.z, idx));
    update['marker.color'].push(s.color === 'rgb' ? pick(t.rgb, idx) : t.instance);
  });
  Plotly.restyle(gd, update, s.traces.map(t => t.index));
  const shown = s.indices ? s.indices.reduce((n, idx) => n + idx.length, 0) : s.total;
  status.textContent = s.indices ? `showing a random ${shown.toLocaleString()} of ${s.total.toLocaleString()} points`
                                 : `showing all ${s.total.toLocaleString()} points`;
}
document.querySelectorAll('.cloud-controls').forEach(controls => {
  const gd = document.getElementById(controls.dataset.plot);
  const status = controls.querySelector('.cloud-status');
  const input = controls.querySelector('input');
  controls.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    const s = cloudState(gd), action = button.dataset.action;
    if (action === 'all') s.indices = null;
    else if (action === 'sample') s.indices = sampleIndices(s, Math.max(1, parseInt(input.value, 10) || 1));
    else s.color = action;
    const group = action === 'rgb' || action === 'instance' ? ['rgb', 'instance'] : ['all', 'sample'];
    group.forEach(name => controls.querySelector(`[data-action=${name}]`).classList.toggle('active', name === action));
    drawCloud(gd, status);
  });
  input.addEventListener('keydown', event => { if (event.key === 'Enter') controls.querySelector('[data-action=sample]').click(); });
});
"""


@dataclass(frozen=True)
class EpisodeRef:
    """One episode in a discovered task repository."""

    root: Path
    repo_name: str
    episode: int
    length: int
    tasks: tuple[str, ...]


@dataclass(frozen=True)
class FrameRef:
    """One selected dataset frame and its report ordering."""

    order: int
    episode_ref: EpisodeRef
    frame: int


@dataclass(frozen=True)
class PointFilters:
    """Optional training-style point filters, applied in dataset order."""

    workspace: np.ndarray | None  # shape=[3, 2], (lower, upper) per axis
    voxel_size: float | None
    outlier_radius: float | None
    outlier_min_neighbors: int
    outlier_min_remaining: int

    def describe(self) -> str:
        parts = []
        if self.workspace is not None:
            parts.append("workspace crop " + np.array2string(self.workspace, precision=3, separator=", "))
        if self.voxel_size is not None:
            parts.append(f"voxel {self.voxel_size:g} m")
        if self.outlier_radius is not None:
            parts.append(
                f"radius outliers (r={self.outlier_radius:g} m, min_neighbors={self.outlier_min_neighbors}, "
                f"min_remaining={self.outlier_min_remaining})"
            )
        return " → ".join(parts)

    def apply(
        self, points: np.ndarray, instance_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int]]]:
        """Filter ``[N, 6]`` xyzrgb points and their aligned ``[N]`` instance ids.

        Returns the filtered arrays and ``(stage, point count)`` pairs, starting
        with the reconstructed count.
        """

        stages = [("reconstructed", len(points))]
        if self.workspace is not None:
            # Strict bounds, matching transforms.point_frame.workspace_keep.
            keep = np.all((points[:, :3] > self.workspace[:, 0]) & (points[:, :3] < self.workspace[:, 1]), axis=1)
            points, instance_ids = points[keep], instance_ids[keep]
            if not len(points):
                raise ValueError("No points inside --workspace.")
            stages.append(("in workspace", len(points)))
        if self.voxel_size is not None:
            tensor = torch.from_numpy(points)
            # Both helpers order voxels by the same sorted key, so averaged rows and
            # first-point representatives align row by row.
            _, representatives = voxelize_point_cloud_representatives(tensor, self.voxel_size)
            points = voxelize_point_cloud(tensor, self.voxel_size).numpy()
            instance_ids = instance_ids[representatives.numpy()]
            stages.append(("voxels", len(points)))
        if self.outlier_radius is not None:
            _, kept = remove_radius_outliers(
                torch.from_numpy(points),
                radius_m=self.outlier_radius,
                min_neighbors=self.outlier_min_neighbors,
                min_remaining_points=self.outlier_min_remaining,
                return_indices=True,
            )
            kept = kept.numpy()
            points, instance_ids = points[kept], instance_ids[kept]
            stages.append(("after outlier removal", len(points)))
        return points, instance_ids, stages


def parse_args() -> argparse.Namespace:
    """Parse dataset discovery, sampling, and output options."""

    default_output = Path(os.environ.get("SCRATCH", tempfile.gettempdir())) / "lerobot_rgbd_samples.html"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Converted LeRobot RGB-D task repository or parent containing task repositories.",
    )
    parser.add_argument("--num-examples", "--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--sample-points",
        type=int,
        default=4096,
        help="Initial size of the in-browser random point sample.",
    )
    parser.add_argument(
        "--workspace",
        type=float,
        nargs=6,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="Keep only points strictly inside this box in the plotted frame.",
    )
    parser.add_argument("--voxel-size", type=float, help="Voxel size in metres; default: no voxelization.")
    parser.add_argument("--outlier-radius", type=float, help="Radius outlier removal radius in metres; default: off.")
    parser.add_argument("--outlier-min-neighbors", type=int, default=2)
    parser.add_argument("--outlier-min-remaining", type=int, default=128)
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=50,
        help="Absolute-action goals plotted from each sampled frame (datasets with absolute goals).",
    )
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()
    if args.num_examples <= 0:
        parser.error("--num-examples must be positive")
    if args.sample_points <= 0:
        parser.error("--sample-points must be positive")
    if args.action_horizon <= 0:
        parser.error("--action-horizon must be positive")
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.workspace is not None:
        # shape=[3, 2]: (lower, upper) per x/y/z axis.
        args.workspace = np.asarray(args.workspace, dtype=np.float32).reshape(3, 2)
        if np.any(args.workspace[:, 0] >= args.workspace[:, 1]):
            parser.error("--workspace needs min < max on every axis")
    if args.voxel_size is not None and args.voxel_size <= 0:
        parser.error("--voxel-size must be positive")
    if args.outlier_radius is not None and args.outlier_radius <= 0:
        parser.error("--outlier-radius must be positive")
    args.filters = PointFilters(
        workspace=args.workspace,
        voxel_size=args.voxel_size,
        outlier_radius=args.outlier_radius,
        outlier_min_neighbors=args.outlier_min_neighbors,
        outlier_min_remaining=args.outlier_min_remaining,
    )
    return args


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def discover_episodes(dataset_root: Path) -> list[EpisodeRef]:
    """Find task repositories and return their episode frame ranges."""

    episodes: list[EpisodeRef] = []
    for info_path in sorted(dataset_root.rglob("meta/info.json")):
        root = info_path.parent.parent
        relative_root = root.relative_to(dataset_root)
        if any(part.startswith(".") for part in relative_root.parts):
            continue
        episodes_path = root / "meta" / "episodes.jsonl"
        if not episodes_path.is_file():
            continue
        repo_name = str(relative_root)
        for record in _read_jsonl(episodes_path):
            episodes.append(
                EpisodeRef(
                    root=root,
                    repo_name=repo_name,
                    episode=int(record["episode_index"]),
                    length=int(record["length"]),
                    tasks=tuple(str(task) for task in record.get("tasks", [])),
                )
            )
    if not episodes:
        raise FileNotFoundError(
            f"No LeRobot task repositories with meta/episodes.jsonl found under {dataset_root}."
        )
    return episodes


def select_frames(episodes: list[EpisodeRef], count: int, seed: int) -> tuple[list[FrameRef], int]:
    """Select dataset rows uniformly without materializing every frame reference."""

    cumulative_ends = []
    total_frames = 0
    for episode in episodes:
        total_frames += episode.length
        cumulative_ends.append(total_frames)
    selected_global = random.Random(seed).sample(range(total_frames), min(count, total_frames))
    selected = []
    for order, global_index in enumerate(selected_global):
        episode_position = bisect_right(cumulative_ends, global_index)
        episode_start = cumulative_ends[episode_position - 1] if episode_position else 0
        selected.append(
            FrameRef(
                order=order,
                episode_ref=episodes[episode_position],
                frame=global_index - episode_start,
            )
        )
    return selected, total_frames


def _format_episode_path(root: Path, template: str, episode: int, *, video_key: str | None = None) -> Path:
    info = json.loads((root / "meta" / "info.json").read_text())
    chunk = episode // int(info.get("chunks_size", 1000))
    values: dict[str, Any] = {"episode_chunk": chunk, "episode_index": episode}
    if video_key is not None:
        values["video_key"] = video_key
    return root / template.format(**values)


def _decode_rgb_frames(path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    """Decode selected RGB frames while scanning an episode video once."""

    requested = set(frame_indices)
    decoded = {}
    with av.open(str(path), mode="r") as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in requested:
                decoded[index] = frame.to_ndarray(format="rgb24")
            if index >= frame_indices[-1]:
                break
    missing = sorted(requested - set(decoded))
    if missing:
        raise IndexError(f"RGB frame indices not found in {path}: {missing}")
    return decoded


def _depth_encoding(feature: dict[str, Any]) -> DepthEncoding:
    """Build the decoder settings stored in one depth-video feature."""

    info = feature.get("info") or {}
    extra_options = info.get("video.extra_options") or {}
    return DepthEncoding(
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
        quantization_bits=int(info.get("quantization_bits", 12)),
    )


def _instance_table(root: Path, episode: int) -> dict[int, dict[str, Any]]:
    """Mask-id records from ``instances.json``, else from ``entities.json`` (DROID), else none.

    Entity records are mapped onto the instance fields shown in the report.
    """

    extras = root / "meta" / "extras" / f"episode_{episode:06d}"
    path = extras / "instances.json"
    if path.exists():
        raw = json.loads(path.read_text())
        return {int(record["id"]): record for record in raw["instances"]}
    if not (extras / "entities.json").exists():
        return {}
    entities = {int(e["id"]): e for e in json.loads((extras / "entities.json").read_text())["entities"]}
    table = {}
    for entity_id, entity in entities.items():
        record = {
            "instance_name": entity["name"],
            "semantic_label": entity["type"] or entity["kind"],
            "entity_type": entity["kind"],
            "robosuite_class": entity["class_name"],
        }
        if entity["kind"] == "part":
            parent = entities.get(entity["parent"], {})
            record.update(
                part_label=entity["type"],
                parent_instance_id=entity["parent"],
                parent_instance_label=parent.get("type") or parent.get("kind", "unknown"),
                parent_instance_name=parent.get("name", "unknown"),
            )
        table[entity_id] = record
    return table


def _task_table(root: Path) -> dict[int, str]:
    path = root / "meta" / "tasks.jsonl"
    return {
        int(record["task_index"]): str(record["task"])
        for record in _read_jsonl(path)
    }


def _table_value(table: pq.Table, column: str, row: int) -> Any:
    return table[column][row].as_py()


def _motor_names(feature: dict[str, Any]) -> list[str]:
    """Per-dimension names of a vector feature.

    Names are stored as ``{"motors": [...]}`` (LeRobot, DROID) or under the column
    role, ``{"action": [...]}`` / ``{"state": [...]}`` (RoboCasa24).
    """

    names = feature.get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()), None)
    return list(names) if names else [f"dim_{i}" for i in range(feature["shape"][0])]


def _pose_offsets(names: list[str]) -> list[int]:
    """Start index of every ``[x, y, z, qx, qy, qz, qw]`` pose block, one per arm.

    DexJoCo bimanual vectors give ``[0, 7]`` (right, left). Names without these
    suffixes (e.g. RLBench ``quat_x``) fall back to a single pose at ``[0:7]``.
    """

    suffixes = ("x", "y", "z", "qx", "qy", "qz", "qw")
    offsets = [
        start for start in range(len(names) - 6)
        if all(names[start + k].endswith(suffix) for k, suffix in enumerate(suffixes))
    ]
    return offsets or [0]


def _gripper_index(names: list[str], offset: int) -> int | None:
    """Index of one arm's gripper command in an absolute-goal vector, or None (DexJoCo hands).

    RoboCasa and DROID store one ``gripper_close`` (> 0 closes); RoboTwin 2.0 (``<arm>_gripper``)
    and datasets with a ``gripper`` column store it right after the arm's pose, the open fraction
    (< 0.5 is closed).
    """

    if "gripper_close" in names:
        return names.index("gripper_close")
    index = offset + 7
    gripper = index < len(names) and (names[index] == "gripper" or names[index].endswith("_gripper"))
    return index if gripper else None


def _absolute_action_goals(
    absolute: np.ndarray,
    states: np.ndarray,
    world_from_base: np.ndarray,
    frame: int,
    horizon: int,
    goal_offset: int,
    state_offset: int,
    gripper_index: int | None,
    gripper_name: str | None,
) -> dict[str, Any]:
    """Return one arm's absolute goals and the EEF poses reached after them, in the sampled frame's base.

    ``absolute[k]`` is the EEF goal (xyz, xyzw) commanded at step k, expressed in
    step k's robot base; executing it yields ``observation.state[k + 1]`` in step k + 1's base.
    The arm's pose occupies ``[offset:offset + 7]`` of each vector. Poses from step j are mapped
    by base_from_world[frame] @ world_from_base[j]. Goals cover steps [frame, frame + horizon);
    ``reached`` drops the last goal when the episode ends first. ``gripper`` is NaN when the
    dataset has no gripper command (DexJoCo hands); ``closed`` follows the convention of
    ``_gripper_index``.
    """

    base_from_world = np.linalg.inv(world_from_base[frame])

    def to_sampled_base(poses: np.ndarray, steps: np.ndarray, offset: int) -> tuple[np.ndarray, np.ndarray]:
        transform = base_from_world @ world_from_base[steps]  # (K, 4, 4)
        pose = poses[:, offset:offset + 7]
        rotation = transform[:, :3, :3] @ Rotation.from_quat(pose[:, 3:7]).as_matrix()
        position = np.einsum("kij,kj->ki", transform[:, :3, :3], pose[:, :3]) + transform[:, :3, 3]
        return position, rotation

    steps = np.arange(frame, min(frame + horizon, len(absolute)))
    goal_position, goal_rotation = to_sampled_base(absolute[steps], steps, goal_offset)
    reached_steps = steps[steps + 1 < len(states)] + 1
    reached_position, reached_rotation = to_sampled_base(states[reached_steps], reached_steps, state_offset)
    count = len(reached_steps)
    relative = np.swapaxes(goal_rotation[:count], 1, 2) @ reached_rotation
    gripper = absolute[steps, gripper_index] if gripper_index is not None else np.full(len(steps), np.nan)
    return {
        "steps": steps,
        "position": goal_position,
        "rotation": goal_rotation,
        "gripper": gripper,
        "gripper_name": gripper_name,
        "closed": gripper > 0 if gripper_name == "gripper_close" else gripper < 0.5,
        "reached_position": reached_position,
        "position_error_mm": 1000 * np.linalg.norm(reached_position - goal_position[:count], axis=1),
        "rotation_error_deg": np.degrees(Rotation.from_matrix(relative).magnitude()),
    }


def _load_episode_frames(
    refs: list[FrameRef], action_horizon: int, filters: PointFilters
) -> dict[tuple[Path, int, int], dict[str, Any]]:
    """Load and reconstruct all selected frames from one episode."""

    episode_ref = refs[0].episode_ref
    root = episode_ref.root
    episode = episode_ref.episode
    frame_indices = sorted({ref.frame for ref in refs})
    info = json.loads((root / "meta" / "info.json").read_text())
    cameras = list((info.get("pointact_camera") or {}).get("camera_names") or [])
    if not cameras:
        cameras = contract_camera_names(info["features"])
    if not cameras:
        raise ValueError(f"No RGB-D contract cameras declared in {root / 'meta/info.json'}.")

    columns = ["timestamp", "task_index", "observation.state"]
    for camera in cameras:
        keys = camera_keys(camera)
        columns.extend([keys.intrinsics, keys.camera_from_world, keys.depth_range])
    # Absolute EEF goals: action.absolute, else action itself when its poses are goals (RoboTwin 2.0).
    goal_key = "action.absolute" if "action.absolute" in info["features"] else None
    if goal_key is None and "action" in info["features"] and any(
        "goal_" in name for name in _motor_names(info["features"]["action"])
    ):
        goal_key = "action"
    absolute_feature = info["features"].get(goal_key)
    # Frame chain for future poses: RoboCasa stores each row's base in the sim world;
    # DROID stores world -> base (identity: the world is the base).
    frame_key = next(
        (key for key in ("observation.sim_world_from_base", "observation.base_from_world")
         if key in info["features"]),
        None,
    )
    if absolute_feature is not None:
        columns.append(goal_key)
        if frame_key is not None:
            columns.append(frame_key)
    table_path = _format_episode_path(root, info["data_path"], episode)
    table = pq.read_table(table_path, columns=columns)
    absolute = world_from_base = None
    if absolute_feature is not None:
        absolute = np.asarray(table[goal_key].to_pylist(), dtype=np.float64)
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        if frame_key is None:
            world_from_base = np.broadcast_to(np.eye(4), (len(absolute), 4, 4))
        else:
            world_from_base = np.asarray(table[frame_key].to_pylist(), dtype=np.float64)
            if frame_key == "observation.base_from_world":
                world_from_base = np.linalg.inv(world_from_base)
    state_names = _motor_names(info["features"]["observation.state"])
    state_offsets = _pose_offsets(state_names)
    # One label per arm, e.g. "right_tcp"/"left_tcp" for DexJoCo bimanual; empty for single-arm.
    arm_labels = (
        [state_names[offset].removesuffix("x").rstrip("_") for offset in state_offsets]
        if len(state_offsets) > 1 else [""]
    )
    if absolute_feature is not None:
        absolute_names = _motor_names(absolute_feature)
        goal_offsets = _pose_offsets(absolute_names)
        if len(goal_offsets) != len(state_offsets):
            raise ValueError(f"{root}: {goal_key} and observation.state have different arm counts.")
        gripper_indices = [_gripper_index(absolute_names, offset) for offset in goal_offsets]
    task_by_index = _task_table(root)
    instances = _instance_table(root, episode)

    rgb_by_camera: dict[str, dict[int, np.ndarray]] = {}
    depth_by_camera: dict[str, dict[int, np.ndarray]] = {}
    for camera in cameras:
        keys = camera_keys(camera)
        rgb_path = _format_episode_path(root, info["video_path"], episode, video_key=keys.rgb)
        depth_path = _format_episode_path(root, info["video_path"], episode, video_key=keys.depth)
        rgb_by_camera[camera] = _decode_rgb_frames(rgb_path, frame_indices)
        depth_stack = decode_depth_frames(
            depth_path,
            frame_indices=frame_indices,
            encoding=_depth_encoding(info["features"][keys.depth]),
            output_unit="m",
        )
        depth_by_camera[camera] = dict(zip(frame_indices, depth_stack, strict=True))

    loaded = {}
    # Datasets without segmasks/ get all-background masks.
    mask_env = open_lmdb(root / "segmasks", readonly=True) if (root / "segmasks").is_dir() else None
    try:
        for frame_index in frame_indices:
            masks = (
                read_segmasks(mask_env, episode, frame_index) if mask_env is not None
                else {camera: np.zeros(depth_by_camera[camera][frame_index].shape, np.uint16) for camera in cameras}
            )
            camera_data = {}
            rgb_tensors = []
            depth_tensors = []
            valid_tensors = []
            intrinsic_tensors = []
            extrinsic_tensors = []
            point_instance_ids = []
            for camera in cameras:
                keys = camera_keys(camera)
                rgb = rgb_by_camera[camera][frame_index]
                depth = depth_by_camera[camera][frame_index]
                intrinsics = np.asarray(_table_value(table, keys.intrinsics, frame_index), dtype=np.float32)
                camera_from_world = np.asarray(
                    _table_value(table, keys.camera_from_world, frame_index), dtype=np.float32
                )
                near, far = _table_value(table, keys.depth_range, frame_index)
                valid = np.isfinite(depth) & (depth >= float(near)) & (depth <= float(far))
                if camera not in masks or masks[camera].shape != depth.shape:
                    raise ValueError(
                        f"{root}: {camera} mask/depth shape mismatch at episode {episode}, frame {frame_index}."
                    )
                camera_data[camera] = {
                    "rgb": rgb,
                    "depth": depth,
                    "valid": valid,
                    "mask": masks[camera],
                    "intrinsics": intrinsics,
                    "camera_from_world": camera_from_world,
                    "depth_range": (float(near), float(far)),
                }
                rgb_tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).to(torch.float32) / 255.0)
                depth_tensors.append(torch.from_numpy(depth).to(torch.float32))
                valid_tensors.append(torch.from_numpy(valid))
                intrinsic_tensors.append(torch.from_numpy(intrinsics))
                extrinsic_tensors.append(torch.from_numpy(camera_from_world))
                point_instance_ids.append(masks[camera][valid])

            with torch.no_grad():
                points = reconstruct_point_cloud(
                    torch.stack(rgb_tensors),
                    torch.stack(depth_tensors),
                    torch.stack(valid_tensors),
                    torch.stack(intrinsic_tensors),
                    torch.stack(extrinsic_tensors),
                ).numpy()
            instance_ids = np.concatenate(point_instance_ids).astype(np.uint16, copy=False)
            if len(points) != len(instance_ids):
                raise ValueError(
                    f"Point/mask alignment mismatch at episode {episode}, frame {frame_index}: "
                    f"{len(points)} points versus {len(instance_ids)} labels."
                )
            try:
                points, instance_ids, point_stages = filters.apply(points, instance_ids)
            except ValueError as error:
                raise ValueError(f"{root}: episode {episode}, frame {frame_index}: {error}") from error
            task_index = int(_table_value(table, "task_index", frame_index))
            instruction = task_by_index.get(task_index)
            if instruction is None:
                instruction = episode_ref.tasks[0] if episode_ref.tasks else ""
            loaded[(root, episode, frame_index)] = {
                "repo_name": episode_ref.repo_name,
                "episode": episode,
                "frame": frame_index,
                "timestamp": float(_table_value(table, "timestamp", frame_index)),
                "instruction": instruction,
                "state": np.asarray(_table_value(table, "observation.state", frame_index), dtype=np.float32),
                "state_names": state_names,
                "state_offsets": state_offsets,
                "arm_labels": arm_labels,
                "world_frame": (info.get("pointact_camera") or {}).get("world_frame", "world"),
                "cameras": cameras,
                "camera_data": camera_data,
                "instances": instances,
                "points": points,
                "point_stages": point_stages,
                "point_instance_ids": instance_ids,
                "absolute_goals": None if absolute is None else [
                    _absolute_action_goals(
                        absolute, states, world_from_base, frame_index, action_horizon, goal_offset,
                        state_offset, gripper_index, None if gripper_index is None else absolute_names[gripper_index],
                    )
                    for goal_offset, state_offset, gripper_index in zip(goal_offsets, state_offsets, gripper_indices)
                ],
            }
    finally:
        if mask_env is not None:
            mask_env.close()
    return loaded


def load_selected_frames(
    refs: list[FrameRef], action_horizon: int, filters: PointFilters
) -> dict[tuple[Path, int, int], dict[str, Any]]:
    """Group sparse reads by episode so every selected RGB video is scanned once."""

    grouped: dict[tuple[Path, int], list[FrameRef]] = defaultdict(list)
    for ref in refs:
        grouped[(ref.episode_ref.root, ref.episode_ref.episode)].append(ref)
    loaded = {}
    for group_refs in grouped.values():
        loaded.update(_load_episode_frames(group_refs, action_horizon, filters))
    return loaded


def _hex_rgb(color: str) -> np.ndarray:
    return np.asarray([int(color[index : index + 2], 16) for index in (1, 3, 5)], dtype=np.uint8)


def instance_color(instance_id: int) -> str:
    """Return a stable categorical color for one persisted instance id."""

    if instance_id == 0:
        return BACKGROUND_COLOR
    return INSTANCE_COLORS[(instance_id - 1) % len(INSTANCE_COLORS)]


def instance_label(instance_id: int, instances: dict[int, dict[str, Any]]) -> str:
    """Combine the human-readable persisted instance and semantic names."""

    if instance_id == 0:
        return "background"
    record = instances.get(instance_id)
    if record is None:
        return f"unknown instance {instance_id}"
    name = str(record.get("instance_name") or f"instance {instance_id}")
    semantic = str(record.get("semantic_label") or "unknown semantic label")
    if record.get("entity_type") == "part":
        return (f"{name} · {record['part_label']} · parent "
                f"{record['parent_instance_id']}: {record['parent_instance_label']}")
    return f"{name} · {semantic}"


def _mask_rgb(mask: np.ndarray) -> np.ndarray:
    rendered = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rendered[:] = _hex_rgb(BACKGROUND_COLOR)
    for instance_id in np.unique(mask):
        rendered[mask == instance_id] = _hex_rgb(instance_color(int(instance_id)))
    return rendered


def _figure_data_uri(figure: plt.Figure) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=125, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def camera_panel(camera: str, data: dict[str, Any]) -> str:
    """Render one camera's RGB, depth, segmentation, and overlay as a PNG URI."""

    rgb = data["rgb"]
    valid = data["valid"]
    mask_rgb = _mask_rgb(data["mask"])
    overlay = rgb.astype(np.float32).copy()
    foreground = data["mask"] != 0
    overlay[foreground] = 0.48 * overlay[foreground] + 0.52 * mask_rgb[foreground]
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    valid_depth = data["depth"][valid]
    vmin, vmax = (
        np.percentile(valid_depth, [2, 98]) if valid_depth.size else data["depth_range"]
    )
    figure, axes = plt.subplots(1, 4, figsize=(14.5, 3.3), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title(f"RGB · {camera}")
    depth_image = axes[1].imshow(
        np.ma.masked_where(~valid, data["depth"]), cmap="turbo", vmin=float(vmin), vmax=float(vmax)
    )
    depth_image.cmap.set_bad("#30363d")
    axes[1].set_title(f"depth (m) · valid {valid.mean():.1%}")
    figure.colorbar(depth_image, ax=axes[1], fraction=0.046, pad=0.03)
    axes[2].imshow(mask_rgb)
    axes[2].set_title("instance segmentation")
    axes[3].imshow(overlay)
    axes[3].set_title("RGB + instance overlay")
    for axis in axes:
        axis.set_axis_off()
    return _figure_data_uri(figure)


def _workspace_box_trace(workspace: np.ndarray) -> go.Scatter3d:
    """Draw the 12 edges of an axis-aligned workspace box, separated by NaN breaks."""

    corners = np.array(np.meshgrid(*workspace, indexing="ij")).reshape(3, -1).T  # (8, 3)
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    segments = np.full((3 * len(edges), 3), np.nan)
    for row, (a, b) in enumerate(edges):
        segments[3 * row], segments[3 * row + 1] = corners[a], corners[b]
    return go.Scatter3d(
        x=segments[:, 0], y=segments[:, 1], z=segments[:, 2],
        mode="lines",
        name="workspace crop",
        line={"color": "#ffd166", "width": 2},
        hoverinfo="skip",
    )


def _stage_text(stages: list[tuple[str, int]]) -> str:
    return " → ".join(f"{count:,} {stage}" for stage, count in stages)


def point_cloud_html(sample: dict[str, Any], div_id: str, workspace: np.ndarray | None) -> str:
    """Build an instance-aware point cloud with an EEF pose overlay.

    Every point is embedded. Cloud traces carry ``meta.cloud`` and their instance
    color so the page script can subsample and recolor them in the browser.
    Coordinates are rounded to 0.1 mm and colors stored as hex to keep the page small.
    """

    points = sample["points"]
    instance_ids = sample["point_instance_ids"]
    figure = go.Figure()
    for instance_id in sorted(int(value) for value in np.unique(instance_ids)):
        instance_points = points[instance_ids == instance_id]
        xyz = np.round(instance_points[:, :3].astype(np.float64), 4)
        rgb = np.clip(np.rint(instance_points[:, 3:6] * 255.0), 0, 255).astype(np.uint8)
        rgb_colors = [f"#{red:02x}{green:02x}{blue:02x}" for red, green, blue in rgb.tolist()]
        label = instance_label(instance_id, sample["instances"])
        figure.add_trace(
            go.Scatter3d(
                x=xyz[:, 0].tolist(),
                y=xyz[:, 1].tolist(),
                z=xyz[:, 2].tolist(),
                mode="markers",
                name=f"{instance_id} · {label}",
                meta={"cloud": True, "instance_color": instance_color(instance_id)},
                marker={"size": 2.5, "color": rgb_colors, "opacity": 0.86},
                hovertemplate=(
                    f"id={instance_id} · {html.escape(label)}"
                    "<br>x=%{x:.4f} m<br>y=%{y:.4f} m<br>z=%{z:.4f} m<extra></extra>"
                ),
            )
        )
    if workspace is not None:
        figure.add_trace(_workspace_box_trace(workspace))
    # All supported converters store xyz and quaternion xyzw in the same robot-base
    # frame as the reconstructed point cloud, one pose block per arm, followed by
    # gripper entries (two finger qpos for RoboCasa, one signed open/closed
    # value for DROID). DexJoCo hand joint targets are not shown.
    state = sample["state"]
    state_names = sample["state_names"]
    pose_dims = {offset + k for offset in sample["state_offsets"] for k in range(7)}
    gripper_text = "".join(
        f"<br>{html.escape(name)}={value:.4f}"
        for index, (name, value) in enumerate(zip(state_names, state))
        if index not in pose_dims and "hand_" not in name
    )
    for arm, offset in zip(sample["arm_labels"], sample["state_offsets"]):
        prefix = f"{arm} " if arm else ""
        position = state[offset:offset + 3]
        rotation = Rotation.from_quat(state[offset + 3:offset + 7]).as_matrix()
        figure.add_trace(
            go.Scatter3d(
                x=[position[0]], y=[position[1]], z=[position[2]],
                mode="markers",
                name=f"{prefix}EEF position",
                marker={"size": 7, "color": "#ffffff", "symbol": "diamond"},
                hovertemplate=(
                    f"{html.escape(prefix)}EEF<br>x=%{{x:.4f}} m<br>y=%{{y:.4f}} m<br>z=%{{z:.4f}} m"
                    f"<br>quaternion xyzw={html.escape(np.array2string(state[offset + 3:offset + 7], precision=4))}"
                    f"{gripper_text}"
                    "<extra></extra>"
                ),
            )
        )
        for axis, label, color in zip(range(3), "XYZ", ("#ff4444", "#44dd66", "#4488ff")):
            # Rotation columns express the EEF local axes in the cloud frame.
            segment = np.stack([position, position + 0.05 * rotation[:, axis]])
            figure.add_trace(
                go.Scatter3d(
                    x=segment[:, 0], y=segment[:, 1], z=segment[:, 2],
                    mode="lines",
                    name=f"{prefix}EEF {label} (5 cm)",
                    line={"color": color, "width": 7},
                    hovertemplate=f"{html.escape(prefix)}EEF local {label} axis · 5 cm<extra></extra>",
                )
            )
    for arm, goals in zip(sample["arm_labels"], sample["absolute_goals"] or []):
        prefix = f"{arm} " if arm else ""
        # Goal positions in the sampled frame's base; orange = close command, cyan = open,
        # light gray when the dataset has no gripper command.
        goal_position = goals["position"]
        gripper = goals["gripper"]
        has_gripper = not np.isnan(gripper).all()
        goal_colors = np.where(goals["closed"], "#ff9f1c", "#2ec4b6") if has_gripper else np.full(len(gripper), "#e6edf3")
        figure.add_trace(
            go.Scatter3d(
                x=goal_position[:, 0], y=goal_position[:, 1], z=goal_position[:, 2],
                mode="lines+markers",
                name=f"{prefix}absolute goals · next {len(goal_position)} steps",
                line={"color": "#e6edf3", "width": 3},
                marker={"size": 4, "color": goal_colors.tolist()},
                customdata=np.stack([goals["steps"], gripper], axis=1),
                hovertemplate=(
                    f"{html.escape(prefix)}goal for step %{{customdata[0]:.0f}}"
                    "<br>x=%{x:.4f} m<br>y=%{y:.4f} m<br>z=%{z:.4f} m"
                    + (f"<br>{html.escape(goals['gripper_name'])}=%{{customdata[1]:.2f}}" if has_gripper else "")
                    + "<extra></extra>"
                ),
            )
        )
        # EEF poses actually reached after executing each goal (state k + 1 for goal k).
        reached = goals["reached_position"]
        count = len(reached)
        errors = np.stack([goals["steps"][:count], goals["position_error_mm"], goals["rotation_error_deg"]], axis=1)
        figure.add_trace(
            go.Scatter3d(
                x=reached[:, 0], y=reached[:, 1], z=reached[:, 2],
                mode="lines+markers",
                name=f"{prefix}reached EEF · next {count} states",
                line={"color": "#f15bb5", "width": 3},
                marker={"size": 3, "color": "#f15bb5"},
                customdata=errors,
                hovertemplate=(
                    f"{html.escape(prefix)}EEF after step %{{customdata[0]:.0f}}"
                    "<br>x=%{x:.4f} m<br>y=%{y:.4f} m<br>z=%{z:.4f} m"
                    "<br>|goal − reached|=%{customdata[1]:.1f} mm, %{customdata[2]:.1f}°<extra></extra>"
                ),
            )
        )
        # Thin segments pair each goal with the pose reached after it.
        pairs = np.full((3 * count, 3), np.nan)
        pairs[0::3], pairs[1::3] = goal_position[:count], reached
        figure.add_trace(
            go.Scatter3d(
                x=pairs[:, 0], y=pairs[:, 1], z=pairs[:, 2],
                mode="lines",
                name=f"{prefix}goal ↔ reached",
                line={"color": "#8b949e", "width": 1},
                hoverinfo="skip",
            )
        )
        current_goal = goal_position[0]
        for axis, label, color in zip(range(3), "XYZ", ("#ff4444", "#44dd66", "#4488ff")):
            segment = np.stack([current_goal, current_goal + 0.05 * goals["rotation"][0][:, axis]])
            figure.add_trace(
                go.Scatter3d(
                    x=segment[:, 0], y=segment[:, 1], z=segment[:, 2],
                    mode="lines",
                    name=f"{prefix}goal step {sample['frame']} {label} (5 cm)",
                    line={"color": color, "width": 5, "dash": "dash"},
                    hovertemplate=(
                        f"{html.escape(prefix)}goal of the current action, local {label} axis · 5 cm<extra></extra>"
                    ),
                )
            )
    figure.update_layout(
        title={
            "text": f"Point cloud · {sample['world_frame']} · {_stage_text(sample['point_stages'])}",
            "x": 0.02,
        },
        template="plotly_dark",
        paper_bgcolor="#161b22",
        plot_bgcolor="#10151c",
        height=720,
        margin={"l": 0, "r": 0, "t": 62, "b": 0},
        scene={
            "aspectmode": "data",
            "bgcolor": "#10151c",
            "xaxis_title": "x (m)",
            "yaxis_title": "y (m)",
            "zaxis_title": "z (m)",
        },
        legend={"itemsizing": "constant", "font": {"size": 11}},
    )
    return figure.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id=div_id,
        config={"displaylogo": False, "responsive": True, "scrollZoom": True},
    )


def _matrix(value: np.ndarray) -> str:
    return html.escape(np.array2string(value, precision=5, suppress_small=True))


def instance_table_html(sample: dict[str, Any]) -> str:
    """Render labels and per-camera pixel/point counts for present ids."""

    present = set(int(value) for value in np.unique(sample["point_instance_ids"]))
    for camera in sample["cameras"]:
        present.update(int(value) for value in np.unique(sample["camera_data"][camera]["mask"]))
    rows = []
    for instance_id in sorted(present):
        record = sample["instances"].get(instance_id, {})
        instance_name = "background" if instance_id == 0 else str(record.get("instance_name", "unknown"))
        semantic = "background" if instance_id == 0 else str(record.get("semantic_label", "unknown"))
        robot_class = "—" if instance_id == 0 else str(record.get("robosuite_class") or "—")
        task_roles = ", ".join(record.get("task_roles", [])) or "—"
        entity_type = str(record.get("entity_type") or "—")
        part_label = str(record.get("part_label") or "—")
        parent = (f"{record['parent_instance_id']}: {record['parent_instance_label']} "
                  f"({record['parent_instance_name']})" if "parent_instance_id" in record else "—")
        camera_counts = " · ".join(
            f"{camera}: {int(np.count_nonzero(sample['camera_data'][camera]['mask'] == instance_id)):,} px"
            for camera in sample["cameras"]
        )
        point_count = int(np.count_nonzero(sample["point_instance_ids"] == instance_id))
        rows.append(
            "<tr>"
            f'<td><span class="swatch" style="background:{instance_color(instance_id)}"></span>{instance_id}</td>'
            f"<td>{html.escape(instance_name)}</td><td>{html.escape(semantic)}</td>"
            f"<td>{html.escape(entity_type)}</td><td>{html.escape(part_label)}</td><td>{html.escape(parent)}</td>"
            f"<td>{html.escape(robot_class)}</td><td>{html.escape(task_roles)}</td>"
            f"<td>{html.escape(camera_counts)}</td><td>{point_count:,}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>ID</th><th>instance_name</th><th>semantic_label</th>"
        "<th>part/object</th><th>part label</th><th>parent instance</th>"
        "<th>robosuite_class</th><th>task roles</th><th>mask pixels</th><th>3D points (after filters)</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def render_sample(
    sample: dict[str, Any], order: int, sample_points: int, workspace: np.ndarray | None
) -> str:
    """Render one selected frame as an HTML details card."""

    camera_cards = []
    for camera in sample["cameras"]:
        data = sample["camera_data"][camera]
        camera_cards.append(
            f'''<article class="camera-card">
  <img class="wide-image" src="{camera_panel(camera, data)}" alt="{html.escape(camera)} RGB-D and instance masks">
  <details><summary>Camera calibration</summary>
    <div class="matrix-grid"><div><h5>intrinsics K</h5><pre>{_matrix(data["intrinsics"])}</pre></div>
    <div><h5>camera_from_world</h5><pre>{_matrix(data["camera_from_world"])}</pre></div></div>
    <p class="muted">Valid metric depth range: {data["depth_range"][0]:.3f}–{data["depth_range"][1]:.3f} m.</p>
  </details>
</article>'''
        )
    div_id = f"cloud-{order}"
    point_plot = point_cloud_html(sample, div_id, workspace)
    point_count = len(sample["points"])
    controls = f'''<div class="cloud-controls" data-plot="{div_id}">
    <span class="muted">Points</span><button data-action="all" class="active">All</button>
    <button data-action="sample" title="Draw a new uniform random sample">Random sample</button>
    <input type="number" min="1" value="{sample_points}" aria-label="sample size">
    <span class="muted">Colors</span><button data-action="rgb" class="active">RGB</button><button data-action="instance">Instance</button>
    <span class="cloud-status muted">showing all {point_count:,} points</span>
  </div>'''
    instance_table = instance_table_html(sample)
    xyz = sample["points"][:, :3]
    bounds = np.stack([xyz.min(axis=0), xyz.max(axis=0)])
    return f'''<details class="sample-card" {'open' if order == 0 else ''}>
  <summary><strong>example {order + 1}</strong> · {html.escape(sample["repo_name"])} · episode {sample["episode"]} · frame {sample["frame"]}</summary>
  <p>Instruction: <code>{html.escape(sample["instruction"])}</code></p>
  <p class="muted">timestamp {sample["timestamp"]:.3f} s · points {html.escape(_stage_text(sample["point_stages"]))} · coordinates in {html.escape(sample["world_frame"])}</p>
  <section class="camera-grid">{''.join(camera_cards)}</section>
  <details class="instance-labels"><summary>Instance labels · {instance_table.count("<tr>") - 1} ids (click to expand)</summary>
    <section class="panel table-scroll">{instance_table}</section></details>
  <h3>Interactive point cloud</h3><section class="panel point-cloud">{controls}{point_plot}</section>
  <p class="muted">Point labels are gathered from each camera mask with the same valid-pixel mask and camera-major raster order used for RGB-D reconstruction. "Random sample" draws a new uniform sample of the given size over all instances on every click; legend items can be hidden independently.</p>
  <details><summary>Point-cloud bounds</summary><pre>{_matrix(bounds)}</pre></details>
</details>'''


def build_html(
    dataset_root: Path,
    refs: list[FrameRef],
    loaded: dict[tuple[Path, int, int], dict[str, Any]],
    *,
    total_frames: int,
    total_episodes: int,
    seed: int,
    sample_points: int,
    filters: PointFilters,
) -> str:
    """Create one offline report with Plotly and all raster images embedded."""

    sections = []
    selection_rows = []
    for ref in sorted(refs, key=lambda item: item.order):
        episode_ref = ref.episode_ref
        sample = loaded[(episode_ref.root, episode_ref.episode, ref.frame)]
        sections.append(render_sample(sample, ref.order, sample_points, filters.workspace))
        selection_rows.append(
            f"<tr><td>{ref.order + 1}</td><td>{html.escape(episode_ref.repo_name)}</td>"
            f"<td>{episode_ref.episode}</td><td>{ref.frame}</td><td>{sample['timestamp']:.3f}</td></tr>"
        )
    plotly_js = get_plotlyjs()
    filter_text = f" · point filters: {html.escape(filters.describe())}" if filters.describe() else ""
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LeRobot RGB-D visualization</title><script>{plotly_js}</script>
<style>
:root {{ color-scheme:dark; --bg:#0d1117; --panel:#161b22; --line:#30363d; --muted:#9da7b3; --accent:#58a6ff; }}
* {{ box-sizing:border-box; }} body {{ margin:0; padding:28px; background:var(--bg); color:#e6edf3; font-family:Inter,ui-sans-serif,system-ui,sans-serif; line-height:1.45; }}
main {{ max-width:1700px; margin:0 auto; }} h1 {{ margin:0 0 6px; }} h2,h3 {{ color:var(--accent); }} h3 {{ margin:20px 0 8px; font-size:17px; }} h5 {{ margin:6px 0 4px; color:var(--muted); }}
.muted {{ color:var(--muted); }} code {{ color:#d2a8ff; }} .panel,.sample-card,.camera-card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:14px; box-shadow:0 8px 24px #0003; }}
.sample-card {{ margin-top:18px; }} .camera-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(680px,1fr)); gap:14px; }} .camera-card {{ padding:10px; }}
.wide-image {{ display:block; width:100%; height:auto; border-radius:8px; background:#10151c; cursor:zoom-in; }} .point-cloud {{ min-height:720px; padding:0; overflow:hidden; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }} th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; }} th {{ color:var(--muted); }} .table-scroll {{ overflow-x:auto; }}
.swatch {{ display:inline-block; width:12px; height:12px; margin-right:8px; border:1px solid #ffffff55; border-radius:2px; vertical-align:-1px; }} pre {{ overflow:auto; background:#0d1117; border:1px solid var(--line); border-radius:6px; padding:10px; color:#c9d1d9; }}
.cloud-controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; padding:10px 12px; border-bottom:1px solid var(--line); font-size:13px; }}
.cloud-controls button {{ background:#21262d; color:#e6edf3; border:1px solid var(--line); border-radius:6px; padding:4px 10px; cursor:pointer; }} .cloud-controls button.active {{ border-color:var(--accent); color:var(--accent); }}
.cloud-controls input {{ width:90px; background:#0d1117; color:#e6edf3; border:1px solid var(--line); border-radius:6px; padding:4px 6px; }} .cloud-controls .muted:not(:first-child) {{ margin-left:10px; }}
.matrix-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:10px; }} details {{ margin-top:10px; }} summary {{ cursor:pointer; color:var(--accent); }}
.instance-labels > summary {{ margin:20px 0 8px; font-size:17px; font-weight:600; }}
#lightbox {{ display:none; position:fixed; inset:0; z-index:10; padding:3vh 3vw; background:#000d; align-items:center; justify-content:center; cursor:zoom-out; }} #lightbox img {{ max-width:94vw; max-height:94vh; border-radius:8px; }}
</style></head><body><main>
<h1>LeRobot RGB-D visualization</h1>
<p class="muted">Dataset root: <code>{html.escape(str(dataset_root))}</code> · seed {seed} · {len(refs)} sampled frame(s) from {total_frames:,} frames in {total_episodes:,} episodes{filter_text}. RGB-D and masks are raw persisted observations; point clouds are reconstructed in the declared world frame.</p>
<h2>Random selection</h2><section class="panel table-scroll"><table><thead><tr><th>#</th><th>suite/task</th><th>episode</th><th>frame</th><th>timestamp (s)</th></tr></thead><tbody>{''.join(selection_rows)}</tbody></table></section>
{''.join(sections)}
</main><div id="lightbox"><img alt="Expanded camera visualization"></div>
<script>const lightbox=document.getElementById('lightbox');const lightboxImage=lightbox.querySelector('img');document.querySelectorAll('img').forEach(img=>img.addEventListener('click',()=>{{lightboxImage.src=img.src;lightbox.style.display='flex';}}));lightbox.addEventListener('click',()=>{{lightbox.style.display='none';lightboxImage.src='';}});</script>
<script>{CLOUD_CONTROLS_JS}</script><script>document.querySelectorAll('details').forEach(details=>details.addEventListener('toggle',()=>details.querySelectorAll('.plotly-graph-div').forEach(plot=>Plotly.Plots.resize(plot))));</script>
</body></html>'''


def main() -> None:
    """Sample frames, reconstruct their point clouds, and write the report."""

    args = parse_args()
    episodes = discover_episodes(args.dataset_root)
    selected, total_frames = select_frames(episodes, args.num_examples, args.seed)
    loaded = load_selected_frames(selected, args.action_horizon, args.filters)
    report = build_html(
        args.dataset_root,
        selected,
        loaded,
        total_frames=total_frames,
        total_episodes=len(episodes),
        seed=args.seed,
        sample_points=args.sample_points,
        filters=args.filters,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "examples": len(selected),
                "available_frames": total_frames,
                "episodes": len(episodes),
                "size_mb": round(args.output.stat().st_size / 1024**2, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
