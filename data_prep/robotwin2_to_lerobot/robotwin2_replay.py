"""Read official RoboTwin 2.0 demonstrations and render aligned RGB-D samples by replaying their actions.

An extracted ``demo_clean`` archive holds, under ``<task>/<task>/aloha_agilex/``, the scene seed of every
episode (``seed.txt``, in episode order), its XPolicyLab v1.0 HDF5 (``data/episode_%07d.hdf5``), its
instructions (``instruction/episode_%07d.json``) and its placeholders (``scene_info.json``). The HDF5 stores
the upstream recorder's snapshots, one every ``save_freq`` simulation steps of the planned expert run:
``state/*`` holds snapshots ``0..T-1`` and ``action/*`` snapshots ``1..T``, so ``action[t] == state[t + 1]``.
Joints are drive targets, grippers are normalized to ``[0, 1]`` and EEF poses are ``[xyz, wxyz]``.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from hi3r_vla.data.data_generation_schema.contract import DEPTH_ENCODE_MAX_M
from hi3r_vla.robot_envs.robotwin2_utils.actions import arm_slices, raw_to_dataset


def episode_root(raw_root, task):
    return Path(raw_root) / task / task / "aloha_agilex"


def list_episodes(root, episodes=None, max_episodes=None):
    """``[(episode_index, seed)]`` of one extracted task archive, in episode order."""
    selected = list(enumerate(int(seed) for seed in (Path(root) / "seed.txt").read_text().split()))
    if episodes is not None:
        missing = sorted(index for index in set(episodes) if not 0 <= index < len(selected))
        if missing:
            raise ValueError(f"Episodes absent from {root}/seed.txt: {missing}")
        selected = [selected[index] for index in episodes]
    if max_episodes is not None:
        if max_episodes < 1:
            raise ValueError("--max-episodes must be positive")
        selected = selected[:max_episodes]
    if not selected:
        raise ValueError(f"No episodes selected from {root}")
    return selected


@dataclass
class SourceEpisode:
    index: int
    seed: int
    path: Path
    states: np.ndarray  # (T, 28) dataset layout of the official snapshots 0..T-1.
    actions: np.ndarray  # (T, 28) dataset layout of the official snapshots 1..T.
    instructions: dict  # {"seen": [...], "unseen": [...]}
    placeholders: dict  # e.g. {"{A}": "020_hammer/base0", "{a}": "left"}


def read_vectors(group):
    """One ``state`` or ``action`` group of an official HDF5 -> (T, 28) dataset vectors."""
    arms = [(group[f"{arm}_ee_poses"][:], group[f"{arm}_ee_joint_states"][:, 0], group[f"{arm}_arm_joint_states"][:])
            for arm in ("left", "right")]
    return raw_to_dataset(*arms[0], *arms[1])


def read_episode(root, index, seed, scene_info):
    path = Path(root) / "data" / f"episode_{index:07d}.hdf5"
    with h5py.File(path, "r") as source:
        states, actions = read_vectors(source["state"]), read_vectors(source["action"])
    record = json.loads((Path(root) / "instruction" / f"episode_{index:07d}.json").read_text(encoding="utf-8"))
    return SourceEpisode(index, seed, path, states, actions, {"seen": record["seen"], "unseen": record["unseen"]},
                         dict(scene_info[f"episode_{index}"].get("info", {})))


@dataclass
class ReplayEpisode:
    source: SourceEpisode
    frames: list
    depth: dict
    masks: list
    scene: dict
    instances: dict
    outcome: dict
    drift: dict


def state_errors(state, reference):
    """Max over arms of EEF position (m) and rotation (rad) error, gripper error and joint-target error (rad)."""
    errors = dict.fromkeys(("eef_pos_m", "eef_rot_rad", "gripper", "joint_rad"), 0.0)
    for start, end in arm_slices():
        arm, ref = state[start:end], reference[start:end]
        # Rotation angle 4 * atan2(|a - b|, |a + b|) with b sign-aligned to a; stable for float32 inputs.
        a, b = arm[3:7], ref[3:7] * (1.0 if np.dot(arm[3:7], ref[3:7]) >= 0 else -1.0)
        angle = 4.0 * np.arctan2(np.linalg.norm(a - b), np.linalg.norm(a + b))
        for key, value in (("eef_pos_m", np.linalg.norm(arm[:3] - ref[:3])), ("eef_rot_rad", angle),
                           ("gripper", abs(arm[7] - ref[7])), ("joint_rad", np.max(np.abs(arm[8:] - ref[8:])))):
            errors[key] = max(errors[key], float(value))
    return errors


def replay_episode(env, source):
    """Rebuild the scene of ``source.seed`` and execute every official action row with
    ``take_action(action_type="qpos")``, pairing each row with the observation before it. The replay stops
    after the first step whose success check holds, so a successful episode ends on that step; a failed one
    runs every row. Raises upstream's ``UnStableError`` when the sampled scene does not settle."""
    env.reset_simulator(source.seed, need_plan=False)
    scene, (_, instances) = env.export_scene(), env.get_instance_tables()
    frames, masks, pre, post, errors = [], [], [], [], []
    depth = {camera: [] for camera in env.camera_names}
    status = env.status()["success"]
    first_success = None
    for index, action in enumerate(source.actions):
        obs = env.observe(segmentation=True)
        frame = {key: value for key, value in obs.items() if key.startswith("observation.")
                 and not key.startswith(("observation.images.", "observation.instance_ids."))}
        current_masks = {}
        for camera in env.camera_names:
            frame[f"observation.images.{camera}"] = obs[f"observation.images.{camera}"]
            image = obs[f"observation.images.{camera}_depth"]
            near, far = obs[f"observation.camera_depth_range.{camera}"]
            valid = (image >= near) & (image <= far)
            depth[camera].append(np.where(valid, image, DEPTH_ENCODE_MAX_M).astype(np.float32))
            current_masks[camera] = obs[f"observation.instance_ids.{camera}"].astype(np.uint16)
        frame["action"] = action.astype(np.float32)
        errors.append(state_errors(frame["observation.state"].astype(np.float64), source.states[index]))
        pre.append(status)
        status = env.step_dataset_action(action, render=False)[3]["success"]
        frames.append(frame)
        masks.append(current_masks)
        post.append(status)
        if status:
            first_success = index
            break
    successful = first_success is not None
    for position, (frame, before, after) in enumerate(zip(frames, pre, post)):
        frame["observation.success"] = np.array([before], dtype=bool)
        frame["next.success"] = np.array([after], dtype=bool)
        frame["episode.success"] = np.array([successful], dtype=bool)
        frame["next.done"] = np.array([position == len(frames) - 1], dtype=bool)
    drift = {key: np.array([error[key] for error in errors]) for key in errors[0]}
    outcome = {"episode_index": source.index, "seed": source.seed, "num_source_frames": len(source.actions),
               "num_frames": len(frames), "success": successful, "first_success_step": first_success,
               "replay_drift": {key: {"initial": float(value[0]), "max": float(value.max()), "final": float(value[-1])}
                                for key, value in drift.items()}}
    return ReplayEpisode(source, frames, {k: np.stack(v) for k, v in depth.items()}, masks, scene, instances,
                         outcome, drift)
