"""Read raw DexJoCo demos and render aligned RGB-D samples by replaying their actions.

A demo folder holds ``replay.zarr`` with ``data/{action, state, timestamp}``. Only ``state[0]``
is needed to restore the scene (object poses and table height); the other recorded states
serve as a drift reference and are not copied to the output.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr
from scipy.spatial.transform import Rotation

from hi3r_vla.data.data_generation_schema.contract import DEPTH_ENCODE_MAX_M
from hi3r_vla.robot_envs.dexjoco_utils.actions import (absolute_to_delta, hold_poses, pose_slices,
                                                       raw_action_to_absolute, raw_state_to_dataset)


def list_demos(task_root, names=None, max_demos=None):
    """Demo folders of one task, sorted by name (demo indices repeat across recording sessions)."""
    demos = sorted(path for path in Path(task_root).iterdir() if (path / "replay.zarr").is_dir())
    if names is not None:
        by_name = {path.name: path for path in demos}
        missing = sorted(set(names) - set(by_name))
        if missing:
            raise ValueError(f"Demos absent from {task_root}: {missing}")
        demos = [by_name[name] for name in names]
    if max_demos is not None:
        if max_demos < 1:
            raise ValueError("--max-demos must be positive")
        demos = demos[:max_demos]
    if not demos:
        raise ValueError(f"No demos selected under {task_root}")
    return demos


@dataclass
class SourceDemo:
    name: str
    path: Path
    actions: np.ndarray  # (T, 23 | 46) raw layout: [xyz, wxyz, hand16] per arm, right then left.
    states: np.ndarray  # (T, D) full raw state before each action, privileged tail included.
    timestamps: np.ndarray


def read_demo(path):
    path = Path(path)
    store = zarr.open(str(path / "replay.zarr"), mode="r")
    actions = np.asarray(store["data/action"], dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] not in (23, 46) or len(actions) == 0:
        raise ValueError(f"{path.name}: expected nonempty (T, 23|46) actions, got {actions.shape}")
    states = np.asarray(store["data/state"], dtype=np.float64).reshape(len(actions), -1)
    return SourceDemo(path.name, path, actions, states, np.asarray(store["data/timestamp"], dtype=np.float64))


def num_static_frames(actions):
    """Leading rows identical to row 0 (upstream ``skip_static_frames``): the arm holds its home
    pose and the hand command is all zeros before teleoperation starts. If the first differing
    row is all zeros it is skipped as well."""
    changed = np.flatnonzero(np.any(actions != actions[0], axis=1))
    if len(changed) == 0:
        return 0
    start = int(changed[0])
    return start + 1 if np.all(actions[start] == 0) else start


@dataclass
class ReplayEpisode:
    source: SourceDemo
    frames: list
    depth: dict
    masks: list
    scene: dict
    instances: dict
    outcome: dict
    drift: dict | None


def pose_errors(state, reference, bimanual):
    """Max over arms of TCP position (m) and rotation (rad) error, and max abs hand joint error (rad)."""
    position = rotation = 0.0
    for start, end in pose_slices(bimanual):
        position = max(position, float(np.linalg.norm(state[start:start + 3] - reference[start:start + 3])))
        rotation = max(rotation, float((Rotation.from_quat(state[start + 3:end])
                                        * Rotation.from_quat(reference[start + 3:end]).inv()).magnitude()))
    hands = 14 if bimanual else 7
    return {"tcp_pos_m": position, "tcp_rot_rad": rotation,
            "hand_rad": float(np.max(np.abs(state[hands:] - reference[hands:])))}


def replay_demo(env, source, *, extend_steps=0, skip_static_frames=True):
    """Restore ``state[0]``, execute every raw action and pair each kept step with its pre-action
    observation. Leading static frames are executed but not recorded when ``skip_static_frames``;
    ``extend_steps`` repeats the last action up to that many extra steps (upstream
    ``--extend_steps``). The replay stops after the first step whose ``info["succeed"]`` is true,
    so a successful episode ends on that step; a failed one runs all rows and extra steps.
    """
    bimanual = env.bimanual
    env.reset_simulator(episode={"state": source.states[0]})
    scene, (_, instances) = env.export_scene(), env.get_instance_tables()
    start = num_static_frames(source.actions) if skip_static_frames else 0
    rows = list(source.actions) + [source.actions[-1]] * extend_steps
    frames, masks, pre, post, errors = [], [], [], [], []
    depth = {camera: [] for camera in env.camera_names}
    status = env.status()["success"]
    target = None  # Last absolute dataset action; all-zero raw poses hold the previous target.
    first_success = None
    for index, row in enumerate(rows):
        absolute = raw_action_to_absolute(row, bimanual)
        holds = hold_poses(row, bimanual)
        if any(holds):
            if target is None:
                target = env.state()  # After reset the mocap target is the home TCP pose.
            for hold, (begin, end) in zip(holds, pose_slices(bimanual)):
                if hold:
                    absolute[begin:end] = target[begin:end]
        target = absolute
        frame = None
        if index >= start:
            obs = env.observe(segmentation=True)
            frame = {key: value for key, value in obs.items() if key.startswith("observation.") and not
                     key.startswith(("observation.images.", "observation.instance_ids."))}
            current_masks = {}
            for camera in env.camera_names:
                frame[f"observation.images.{camera}"] = obs[f"observation.images.{camera}"]
                image = obs[f"observation.images.{camera}_depth"]
                near, far = obs[f"observation.camera_depth_range.{camera}"]
                valid = (image >= near) & (image <= far)
                depth[camera].append(np.where(valid, image, DEPTH_ENCODE_MAX_M).astype(np.float32))
                current_masks[camera] = obs[f"observation.instance_ids.{camera}"].astype(np.uint16)
            frame["action"] = absolute_to_delta(frame["observation.state"], absolute)
            frame["action.absolute"] = absolute.astype(np.float32)
            if index < len(source.states):
                errors.append({"source_state_index": index, **pose_errors(
                    frame["observation.state"].astype(np.float64),
                    raw_state_to_dataset(source.states[index], bimanual), bimanual)})
            pre.append(status)
        reward, done, info = env.step_raw_demo_action(row)
        status = info["success"]
        if status and first_success is None:
            first_success = index
        if frame is not None:
            frame["next.reward"] = np.array([reward], dtype=np.float32)
            frame["next.sim_done"] = np.array([done], dtype=bool)
            frames.append(frame)
            masks.append(current_masks)
            post.append(status)
        if status:
            break  # The last kept frame is the first successful step; extend_steps is an upper bound.
    if not frames:
        raise ValueError(f"{source.name}: every frame was filtered as static")
    successful = first_success is not None
    for position, (frame, before, after) in enumerate(zip(frames, pre, post)):
        frame["observation.success"] = np.array([before], dtype=bool)
        frame["next.success"] = np.array([after], dtype=bool)
        frame["episode.success"] = np.array([successful], dtype=bool)
        frame["next.done"] = np.array([position == len(frames) - 1], dtype=bool)
    outcome = {"source_demo": source.name, "num_source_steps": len(source.actions), "num_frames": len(frames),
               "num_static_frames_skipped": start, "extend_steps": extend_steps,
               "num_executed_steps": index + 1, "success": successful,
               "success_final": bool(post[-1]), "first_success_step": first_success}
    drift = None
    if errors:
        drift = {key: np.array([error[key] for error in errors]) for key in errors[0]}
        outcome["replay_drift"] = {key: {"max": float(value.max()), "final": float(value[-1])}
                                   for key, value in drift.items() if key != "source_state_index"}
    return ReplayEpisode(source, frames, {k: np.stack(v) for k, v in depth.items()}, masks, scene, instances,
                         outcome, drift)
