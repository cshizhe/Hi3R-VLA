"""Conversions between raw DexJoCo arrays and the dataset vector contract.

Dataset vectors live in the ``base`` frame (sim_world translated by ``-BASE_POSITION_SIM_WORLD``)
with xyzw quaternions whose largest-magnitude component is positive (``qw >= 0`` is unstable
here: the home orientation has ``qw ~ 0``). Layout: single-arm ``[tcp7, hand16]``,
bimanual ``[right_tcp7, left_tcp7, right_hand16, left_hand16]``. Raw DexJoCo arrays use
sim_world and wxyz quaternions; raw bimanual demo actions are ``[right23, left23]`` and the
raw bimanual env consumes ``{"right": 23, "left": 23}``. Every function accepts a trailing
batch dimension unless stated otherwise.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .tasks import BASE_POSITION_SIM_WORLD

BASE_XYZ = np.asarray(BASE_POSITION_SIM_WORLD, dtype=np.float64)


def sim_world_from_base():
    transform = np.eye(4)
    transform[:3, 3] = BASE_XYZ
    return transform


def base_from_sim_world():
    transform = np.eye(4)
    transform[:3, 3] = -BASE_XYZ
    return transform


def pose_slices(bimanual):
    """``(start, end)`` of every arm pose block of the dataset layout."""
    return [(0, 7), (7, 14)] if bimanual else [(0, 7)]


def canonical_quat_xyzw(quat):
    """Flip ``q -> -q`` so that the largest-magnitude component is positive (continuous near ``qw = 0``)."""
    quat = np.asarray(quat, dtype=np.float64)
    dominant = np.take_along_axis(quat, np.argmax(np.abs(quat), axis=-1, keepdims=True), axis=-1)
    return np.where(dominant < 0, -quat, quat)


def pose_sim_world_to_base(pose):
    """Raw ``[xyz, wxyz]`` pose in sim_world -> dataset ``[xyz, xyzw]`` pose in the base frame."""
    pose = np.asarray(pose, dtype=np.float64)
    return np.concatenate([pose[..., :3] - BASE_XYZ, canonical_quat_xyzw(pose[..., [4, 5, 6, 3]])], axis=-1)


def pose_base_to_sim_world(pose):
    pose = np.asarray(pose, dtype=np.float64)
    return np.concatenate([pose[..., :3] + BASE_XYZ, pose[..., [6, 3, 4, 5]]], axis=-1)


def raw_state_to_dataset(state, bimanual):
    """Proprioceptive slice of a raw state row; the privileged tail (object poses) is dropped."""
    state = np.asarray(state, dtype=np.float64)
    if bimanual:
        return np.concatenate([pose_sim_world_to_base(state[..., :7]), pose_sim_world_to_base(state[..., 7:14]),
                               state[..., 14:46]], axis=-1)
    return np.concatenate([pose_sim_world_to_base(state[..., :7]), state[..., 7:23]], axis=-1)


def raw_action_to_absolute(action, bimanual):
    """Raw demo action (``[xyz, wxyz, hand16]`` or ``[right23, left23]``) -> absolute dataset action."""
    action = np.asarray(action, dtype=np.float64)
    if bimanual:
        right, left = action[..., :23], action[..., 23:46]
        return np.concatenate([pose_sim_world_to_base(right[..., :7]), pose_sim_world_to_base(left[..., :7]),
                               right[..., 7:23], left[..., 7:23]], axis=-1)
    return np.concatenate([pose_sim_world_to_base(action[..., :7]), action[..., 7:23]], axis=-1)


def hold_poses(raw_action, bimanual):
    """Per arm, whether the raw pose block is all zeros (the env then keeps its current target)."""
    action = np.asarray(raw_action, dtype=np.float64)
    blocks = [action[:7], action[23:30]] if bimanual else [action[:7]]
    return [bool(np.allclose(block, 0.0)) for block in blocks]


def absolute_to_env_action(absolute, bimanual):
    """Absolute dataset action -> the raw env's input (23-vector, or ``{"right", "left"}``)."""
    absolute = np.asarray(absolute, dtype=np.float64)
    if bimanual:
        return {"right": np.r_[pose_base_to_sim_world(absolute[:7]), absolute[14:30]],
                "left": np.r_[pose_base_to_sim_world(absolute[7:14]), absolute[30:46]]}
    return np.r_[pose_base_to_sim_world(absolute[:7]), absolute[7:23]]


def absolute_to_delta(state, absolute):
    """Goal xyz minus the pre-action TCP xyz, and ``R_goal * R_current^-1`` (base frame, xyzw);
    hand targets are copied unchanged. ``state`` and ``absolute`` share the dataset layout."""
    state, absolute = np.asarray(state, dtype=np.float64), np.asarray(absolute, dtype=np.float64)
    delta = absolute.copy()
    for start, end in pose_slices(absolute.shape[-1] == 46):
        delta[..., start:start + 3] = absolute[..., start:start + 3] - state[..., start:start + 3]
        rotation = Rotation.from_quat(absolute[..., start + 3:end]) * Rotation.from_quat(state[..., start + 3:end]).inv()
        delta[..., start + 3:end] = canonical_quat_xyzw(rotation.as_quat())
    return delta.astype(np.float32)


def delta_to_absolute(state, delta):
    """Inverse of ``absolute_to_delta``: goal xyz and ``R_delta * R_current`` per arm."""
    state, delta = np.asarray(state, dtype=np.float64), np.asarray(delta, dtype=np.float64)
    absolute = delta.copy()
    for start, end in pose_slices(delta.shape[-1] == 46):
        absolute[..., start:start + 3] = state[..., start:start + 3] + delta[..., start:start + 3]
        rotation = Rotation.from_quat(delta[..., start + 3:end]) * Rotation.from_quat(state[..., start + 3:end])
        absolute[..., start + 3:end] = canonical_quat_xyzw(rotation.as_quat())
    return absolute.astype(np.float32)
