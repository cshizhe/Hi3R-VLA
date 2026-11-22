"""Read original Human-50 HDF5 episodes and render aligned RGB-D samples.

Source actions and full states are transient inputs only. The output retains
the initial state, converted actions, XML, episode/environment metadata, and
per-frame drift of action replay from the recorded states.
"""
from dataclasses import dataclass
import json

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from hi3r_vla.data.data_generation_schema.contract import DEPTH_ENCODE_MAX_M
from hi3r_vla.robot_envs.robocasa24_utils.actions import delta_to_absolute, encode_action
from hi3r_vla.robot_envs.robocasa24_utils.environments import pose_matrix


def text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def episode_names(handle, filter_key="50_demos", episodes=None, max_episodes=None):
    """Select the explicit upstream mask and sort by original numeric demo ID."""
    names = list(handle["data"]) if filter_key == "all" else [text(v) for v in handle[f"mask/{filter_key}"][:]]
    names.sort(key=lambda name: int(name.removeprefix("demo_")))
    if episodes is not None:
        selected = {f"demo_{index}" for index in episodes}
        if selected - set(names):
            raise ValueError(f"Episodes absent from selected mask: {sorted(selected - set(names))}")
        names = [name for name in names if name in selected]
    if max_episodes is not None:
        if max_episodes < 1:
            raise ValueError("--max-episodes must be positive")
        names = names[:max_episodes]
    if not names:
        raise ValueError("No source episodes selected")
    return names


def read_metadata(path):
    with h5py.File(path, "r") as handle:
        return json.loads(text(handle["data"].attrs["env_args"]))


@dataclass
class SourceEpisode:
    name: str
    metadata: dict
    model_xml: str
    actions: np.ndarray
    states: np.ndarray

    @property
    def index(self):
        return int(self.name.removeprefix("demo_"))


def read_episode(handle, name):
    demo = handle["data"][name]
    actions, states = np.asarray(demo["actions"]), np.asarray(demo["states"])
    if actions.ndim != 2 or actions.shape[1] != 12 or len(actions) == 0:
        raise ValueError(f"{name}: expected nonempty (T,12) native actions, got {actions.shape}")
    if states.ndim != 2 or len(states) not in (len(actions), len(actions) + 1):
        raise ValueError(f"{name}: expected T or T+1 simulator states")
    return SourceEpisode(name, json.loads(text(demo.attrs["ep_meta"])), text(demo.attrs["model_file"]),
                         actions, states)


class StateDrift:
    """Errors of the live simulator against one recorded flat state ``[time, qpos, qvel]``.

    The recorded qpos is evaluated in a private MjData, so the replay is never written.
    EEF poses use each state's own center-site frame, base poses use sim_world, and
    object/fixture errors are maxima over free joints and over non-robot hinge/slide
    joints. Robot joints are those under the robot's root body.
    """

    def __init__(self, env):
        sim = env.env.sim
        self.model = getattr(sim.model, "_model", sim.model)
        self.live = getattr(sim.data, "_data", sim.data)
        self.reference = mujoco.MjData(self.model)
        self.eef = env.robot.eef_site_id["right"]
        self.base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, env.base_site)
        self.fingers = np.asarray(env.robot._ref_gripper_joint_pos_indexes["right"])
        model = self.model
        external = model.body_rootid[model.jnt_bodyid] != model.body_rootid[model.site_bodyid[self.base]]
        address = model.jnt_qposadr
        self.objects = address[external & (model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)]
        self.hinges = address[external & (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)]
        self.slides = address[external & (model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE)]

    def _poses(self, data):
        site = lambda i: pose_matrix(data.site_xpos[i], data.site_xmat[i].reshape(3, 3))
        world_from_base = site(self.base)
        return world_from_base, np.linalg.inv(world_from_base) @ site(self.eef)

    def __call__(self, state):
        self.reference.qpos[:] = np.asarray(state)[1:1 + self.model.nq]
        mujoco.mj_kinematics(self.model, self.reference)
        (live_base, live_eef), (ref_base, ref_eef) = self._poses(self.live), self._poses(self.reference)
        live, ref = self.live.qpos, self.reference.qpos
        angle = lambda a, b: Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude()
        position = self.objects[:, None] + np.arange(3)
        quaternion = self.objects[:, None] + np.arange(3, 7)
        dot = np.abs(np.sum(live[quaternion] * ref[quaternion], axis=-1)) / (
            np.linalg.norm(live[quaternion], axis=-1) * np.linalg.norm(ref[quaternion], axis=-1))
        return {
            "eef_pos_m": np.linalg.norm(live_eef[:3, 3] - ref_eef[:3, 3]),
            "eef_rot_rad": angle(live_eef, ref_eef),
            "base_pos_m": np.linalg.norm(live_base[:3, 3] - ref_base[:3, 3]),
            "base_rot_rad": angle(live_base, ref_base),
            "gripper_qpos_m": np.max(np.abs(live[self.fingers] - ref[self.fingers]), initial=0),
            "object_pos_m": np.max(np.linalg.norm(live[position] - ref[position], axis=-1), initial=0),
            "object_rot_rad": np.max(2 * np.arccos(np.clip(dot, 0, 1)), initial=0),
            "fixture_hinge_rad": np.max(np.abs(live[self.hinges] - ref[self.hinges]), initial=0),
            "fixture_slide_m": np.max(np.abs(live[self.slides] - ref[self.slides]), initial=0),
        }


@dataclass
class ReplayEpisode:
    source: SourceEpisode
    frames: list
    depth: dict
    masks: list
    scene: dict
    instances: dict
    outcome: dict
    drift: dict | None  # Per-frame action-replay errors; None in state replay.


def is_noop(native, previous_gripper, threshold=1e-4):
    """Zero arm/base/torso motion with the gripper command of the last executed action.

    ``native`` is the 12D source action: arm xyz, arm rotvec, gripper, base y/x/yaw,
    torso, mode. Mode only selects the moving part and is ignored. The first action
    (``previous_gripper=None``) is never a no-op.
    """
    native = np.asarray(native)
    return bool(previous_gripper is not None
                and np.abs(native[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10]]).max() < threshold
                and np.isclose(native[6], previous_gripper))


def replay_episode(env, source, mode="actions", noop_filter=True):
    """Pair every kept action with its pre-action observation; never stop early.

    With ``noop_filter``, no-op source actions are neither executed nor recorded.
    State rendering evaluates success at every recorded state, so a kept frame's
    ``next.success`` is the status of the following recorded state even when that
    state belongs to a skipped no-op. With only T states, the last post-action
    success is unknown, not inferred by stepping a different path. Action replay
    evaluates actual post-step outcomes instead, and records the drift of each kept
    pre-action simulator state from its recorded state (and of the post-step
    terminal state when the source has T+1 states).
    """
    if mode not in ("states", "actions"):
        raise ValueError(f"Unknown replay mode: {mode}")
    env.reset_simulator(episode={"metadata": source.metadata, "model_xml": source.model_xml,
                                 "state": source.states[0]})
    scene = env.export_scene()
    _, instances = env.get_instance_tables()
    frames, masks, kept, skipped, pre, post = [], [], [], [], [], []
    state_statuses = []  # States mode: success at every recorded state.
    measure = StateDrift(env) if mode == "actions" else None
    errors, drift_ids = [], []
    depth = {name: [] for name in env.camera_names}
    status = env.status()["success"] if mode == "actions" else None
    previous_gripper = None
    for index, native in enumerate(source.actions):
        if mode == "states":
            env.set_state(source.states[index])
            state_statuses.append(env.status()["success"])
        if noop_filter and is_noop(native, previous_gripper):
            skipped.append(index)
            continue
        previous_gripper = float(native[6])
        kept.append(index)
        if mode == "actions":
            errors.append(measure(source.states[index]))
            drift_ids.append(index)
            pre.append(status)
        obs = env.observe(segmentation=True)
        action = env.native_to_base_action(native)
        frame = {k: v for k, v in obs.items() if k.startswith("observation.") and not any(
            k.startswith(prefix) for prefix in ("observation.images.", "observation.instance_ids.", "observation.points."))}
        current_masks = {}
        for camera in env.camera_names:
            frame[f"observation.images.{camera}"] = obs[f"observation.images.{camera}"]
            image = obs[f"observation.images.{camera}_depth"]
            near, far = obs[f"observation.camera_depth_range.{camera}"]
            valid = np.isfinite(image) & (image >= near) & (image <= far)
            depth[camera].append(np.where(valid, image, DEPTH_ENCODE_MAX_M).astype(np.float32))
            ids = obs[f"observation.instance_ids.{camera}"]
            if ids.max() > np.iinfo(np.uint16).max:
                raise ValueError("Instance IDs exceed uint16 mask format")
            current_masks[camera] = ids.astype(np.uint16)
        reward, done = 0., False
        if mode == "actions":
            _, reward, done, info = env.step(action, render=False)
            status = info["success"]
            post.append(status)
        encoded = encode_action(action)
        frame.update({
            "action": encoded,
            # Goal at the pre-action EEF pose, in the same center-site frame as the state.
            "action.absolute": delta_to_absolute(frame["observation.state"], encoded, env.arm_config),
            "next.reward": np.array([reward], dtype=np.float32),
            "next.reward_valid": np.array([mode == "actions"], dtype=bool),
            "next.sim_done": np.array([done], dtype=bool),
            "next.sim_done_valid": np.array([mode == "actions"], dtype=bool),
        })
        frames.append(frame)
        masks.append(current_masks)
    if not frames:
        raise ValueError(f"{source.name}: all actions were filtered as no-op")
    has_terminal = len(source.states) == len(source.actions) + 1
    if mode == "states":
        terminal = None
        if has_terminal:
            env.set_state(source.states[-1])
            terminal = env.status()["success"]
        state_statuses.append(terminal)
        pre = [state_statuses[i] for i in kept]
        post = [state_statuses[i + 1] for i in kept]
        values = state_statuses
    else:
        if has_terminal:
            errors.append(measure(source.states[-1]))
            drift_ids.append(len(source.actions))
        values = pre + post
    final = values[-1]
    successful = any(value is not None and bool(value) for value in values)
    known = successful or all(value is not None for value in values)
    for position, (frame, before, after) in enumerate(zip(frames, pre, post)):
        frame["next.done"] = np.array([position == len(frames) - 1], dtype=bool)
        for key, value in (("observation.success", before), ("next.success", after),
                           ("episode.success", successful if known else None)):
            frame[key] = np.array([value is not None and bool(value)], dtype=bool)
            frame[key + "_valid"] = np.array([value is not None], dtype=bool)
    outcome = {"source_episode_id": source.index, "source_episode_name": source.name,
               "num_frames": len(frames), "replay_mode": mode,
               "success": successful if known else None, "success_final": final,
               "num_noops_filtered": len(skipped), "filtered_noop_source_frame_ids": skipped}
    drift = None
    if errors:
        drift = {"source_state_index": np.array(drift_ids),
                 **{key: np.array([e[key] for e in errors], dtype=np.float32) for key in errors[0]}}
        outcome["replay_drift"] = {key: {"max": float(value.max()), "final": float(value[-1])}
                                   for key, value in drift.items() if key != "source_state_index"}
    return ReplayEpisode(source, frames, {k: np.stack(v) for k, v in depth.items()}, masks,
                         scene, instances, outcome, drift)
