"""Replay a released DexSuite episode and render aligned RGB-D samples.

The scene is restored from the episode's first recorded frame (the DexSuite reset is re-run with the
recorded placement, see ``DexSuiteEnv._restore``), then the recorded raw actions are executed as they are. Each
kept frame pairs the pre-action observation with that action, converted to the dataset contract.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from hi3r_vla.data.data_generation_schema.contract import DEPTH_ENCODE_MAX_M
from hi3r_vla.robot_envs.dexsuite_utils.actions import absolute_to_delta, raw_to_absolute
from hi3r_vla.robot_envs.dexsuite_utils.environments import DexSuiteEnv


@dataclass
class ReplayEpisode:
    source_index: int
    initial_state: dict
    frames: list
    depth: dict
    masks: list
    scene: dict
    instances: dict
    outcome: dict
    drift: dict


def replay_errors(env, source, index):
    """Replayed vs recorded pre-action state at ``index``: TCP position (m) and rotation (rad), max abs
    gripper/hand joint error (DexSuite units), and max position error over the task's ``*_pos`` entries."""
    tcp, recorded = env.state()[:7], np.r_[source.robot["tcp_pos"][index], source.robot["tcp_quat"][index]]
    rotation = Rotation.from_quat(tcp[3:7]) * Rotation.from_quat(recorded[3:7]).inv()
    joints = np.asarray(env.robot.hand_ent.get_dofs_position().detach().cpu(), dtype=np.float64).reshape(-1)
    task = env.task_state()
    objects = [float(np.linalg.norm(task[key] - source.other[key][index])) for key in source.other
               if key.endswith("_pos") and key in task]
    return {"tcp_pos_m": float(np.linalg.norm(tcp[:3] - recorded[:3])), "tcp_rot_rad": float(rotation.magnitude()),
            "gripper_qpos": float(np.max(np.abs(joints - source.robot["gripper_qpos"][index]))),
            "object_pos_m": max(objects, default=0.0)}


# Std (m, per axis and step) of the noise added to the arm translation of retried replays.
ACTION_NOISE_M = 5e-4


def replay_rows(source, extend_steps, attempt):
    """Raw actions of replay ``attempt``: the recorded ones plus ``extend_steps`` repeats of the last.
    Attempts after the first add independent Gaussian noise to the arm translation ``dp`` of every row."""
    rows = np.asarray(list(source.actions) + [source.actions[-1]] * extend_steps, dtype=np.float64)
    if attempt:
        rows[:, :3] += np.random.default_rng([source.index, attempt]).normal(0.0, ACTION_NOISE_M, (len(rows), 3))
    return rows


def replay_episode(env, source, *, extend_steps=0, attempts=1):
    """Restore frame 0, execute every recorded action (plus up to ``extend_steps`` repeats of the last
    one) and stop after the first step that succeeds or ends the DexSuite episode (task failure,
    horizon). A successful episode therefore ends on its first successful step.

    Hand-object contact amplifies tiny numerical differences (the Genesis GPU solver accumulates with
    atomics, so even two runs of the same replay can differ), and an exact replay of a demo can fail.
    Then up to ``attempts - 1`` variants with small arm-translation noise (``replay_rows``) are
    replayed, each rendered, and the first one that succeeds is kept; the frames store the executed
    (noisy) actions and ``outcome["replay_attempt"]`` says which attempt it was. If all fail, the exact
    replay is kept."""
    initial_state = DexSuiteEnv.initial_state_from_frame(
        {key: value[0] for key, value in source.other.items()}, source.robot["manipulator_qpos"][0],
        source.robot["gripper_qpos"][0])
    exact = _render_replay(env, source, initial_state, replay_rows(source, extend_steps, 0), extend_steps, 0)
    for attempt in range(1, attempts if not exact.outcome["success"] else 0):
        replay = _render_replay(env, source, initial_state, replay_rows(source, extend_steps, attempt),
                                extend_steps, attempt)
        if replay.outcome["success"]:
            return replay
    return exact


def _render_replay(env, source, initial_state, rows, extend_steps, attempt):
    env.reset_simulator(initial_state=initial_state)
    scene, (_, instances) = env.export_scene(), env.get_instance_tables()
    frames, masks, pre, post, errors = [], [], [], [], []
    depth = {camera: [] for camera in env.camera_names}
    status, first_success, ended = False, None, None
    for index, row in enumerate(rows):
        obs = env.observe(segmentation=True)
        frame = {key: value for key, value in obs.items() if key.startswith("observation.") and not
                 key.startswith(("observation.images.", "observation.instance_ids."))}
        current_masks = {}
        for camera in env.camera_names:
            frame[f"observation.images.{camera}"] = obs[f"observation.images.{camera}"]
            image = obs[f"observation.images.{camera}_depth"]
            near, far = obs[f"observation.camera_depth_range.{camera}"]
            depth[camera].append(np.where((image >= near) & (image <= far), image, DEPTH_ENCODE_MAX_M
                                          ).astype(np.float32))
            current_masks[camera] = obs[f"observation.instance_ids.{camera}"].astype(np.uint16)
        absolute = raw_to_absolute(row, env.origin, env.flange_from_tcp)
        frame["action.absolute"] = absolute.astype(np.float32)
        frame["action"] = absolute_to_delta(frame["observation.state"], absolute)
        if index < len(source.actions):
            errors.append({"source_frame_index": index, **replay_errors(env, source, index)})
        pre.append(status)
        reward, done, info = env.step_env(row)
        status = info["success"]
        if status and first_success is None:
            first_success = index
        frame["next.reward"] = np.array([reward], dtype=np.float32)
        frame["next.sim_done"] = np.array([done], dtype=bool)
        frames.append(frame)
        masks.append(current_masks)
        post.append(status)
        if done or status:
            ended = "success" if status else "failure" if info["failure"] else "horizon"
            break
    successful = first_success is not None
    for position, (frame, before, after) in enumerate(zip(frames, pre, post)):
        frame["observation.success"] = np.array([before], dtype=bool)
        frame["next.success"] = np.array([after], dtype=bool)
        frame["episode.success"] = np.array([successful], dtype=bool)
        frame["next.done"] = np.array([position == len(frames) - 1], dtype=bool)
    recorded = np.flatnonzero(source.success)
    drift = {key: np.array([error[key] for error in errors]) for key in errors[0]}
    outcome = {
        "source_episode": source.index, "num_source_steps": len(source.actions), "num_frames": len(frames),
        "extend_steps": extend_steps, "success": successful, "success_final": bool(post[-1]),
        "first_success_step": first_success,
        "source_first_success_step": int(recorded[0]) if len(recorded) else None,
        "end_reason": ended or "actions_exhausted", "restore_error": env.restore_error,
        "replay_attempt": attempt, "action_noise_m": ACTION_NOISE_M if attempt else 0.0,
        "replay_drift": {key: {"max": float(value.max()), "final": float(value[-1])}
                         for key, value in drift.items() if key != "source_frame_index"},
    }
    return ReplayEpisode(source.index, initial_state, frames, {k: np.stack(v) for k, v in depth.items()}, masks,
                         scene, instances, outcome, drift)
