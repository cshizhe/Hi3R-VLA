"""Conversions between raw DexSuite vectors and the dataset vector contract.

DexSuite's ``osc_pose_abs_quat`` arm action is ``[dp (3), dq (4, wxyz)]``: an offset from the flange
(``attachment`` link) pose that the controller latches at the first step of an episode, giving the
flange target ``(origin_pos + dp, dq * origin_rot)`` in the world frame. Dataset vectors instead hold
the TCP pose ``[xyz, xyzw]`` in the world frame, with quaternions whose largest-magnitude component is
positive, followed by the gripper/hand block unchanged. The TCP is rigidly attached to the flange:
``tcp = flange * flange_from_tcp`` (4x4). Every function accepts leading batch dimensions.
"""
import numpy as np
from scipy.spatial.transform import Rotation

POSE = slice(0, 7)


def canonical_quat_xyzw(quat):
    """Flip ``q -> -q`` so that the largest-magnitude component is positive (continuous near ``qw = 0``)."""
    quat = np.asarray(quat, dtype=np.float64)
    dominant = np.take_along_axis(quat, np.argmax(np.abs(quat), axis=-1, keepdims=True), axis=-1)
    return np.where(dominant < 0, -quat, quat)


def wxyz_to_xyzw(quat):
    return np.asarray(quat, dtype=np.float64)[..., [1, 2, 3, 0]]


def xyzw_to_wxyz(quat):
    return np.asarray(quat, dtype=np.float64)[..., [3, 0, 1, 2]]


def pose_matrix(position, quat_xyzw):
    """``(..., 4, 4)`` transforms from positions ``(..., 3)`` and xyzw quaternions ``(..., 4)``."""
    position, quat = np.asarray(position, dtype=np.float64), np.asarray(quat_xyzw, dtype=np.float64)
    result = np.zeros(position.shape[:-1] + (4, 4))
    result[..., :3, :3] = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(quat.shape[:-1] + (3, 3))
    result[..., :3, 3] = position
    result[..., 3, 3] = 1.0
    return result


def _rotation(quat_xyzw):
    quat = np.asarray(quat_xyzw, dtype=np.float64)
    return Rotation.from_quat(quat.reshape(-1, 4)), quat.shape[:-1]


def _pose_from_matrix(transform):
    transform = np.asarray(transform, dtype=np.float64)
    quat = Rotation.from_matrix(transform[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(transform.shape[:-2] + (4,))
    return np.concatenate([transform[..., :3, 3], canonical_quat_xyzw(quat)], axis=-1)


def raw_to_absolute(raw, origin, flange_from_tcp):
    """Raw env action ``[dp, dq_wxyz, gripper]`` -> absolute dataset action ``[tcp xyz, xyzw, gripper]``.

    ``origin`` is the latched flange pose ``[xyz, xyzw]``. ``dq`` is normalized like the controller does.
    """
    raw, origin = np.asarray(raw, dtype=np.float64), np.asarray(origin, dtype=np.float64)
    delta_rot, batch = _rotation(wxyz_to_xyzw(raw[..., 3:7]))
    flange_rot = delta_rot * Rotation.from_quat(origin[3:7])
    flange = np.zeros(batch + (4, 4))
    flange[..., :3, :3] = flange_rot.as_matrix().reshape(batch + (3, 3))
    flange[..., :3, 3] = origin[:3] + raw[..., :3]
    flange[..., 3, 3] = 1.0
    return np.concatenate([_pose_from_matrix(flange @ flange_from_tcp), raw[..., 7:]], axis=-1)


def absolute_to_raw(absolute, origin, flange_from_tcp):
    """Inverse of ``raw_to_absolute``: the env action reaching the absolute TCP target."""
    absolute, origin = np.asarray(absolute, dtype=np.float64), np.asarray(origin, dtype=np.float64)
    flange = pose_matrix(absolute[..., :3], absolute[..., 3:7]) @ np.linalg.inv(flange_from_tcp)
    batch = flange.shape[:-2]
    flange_rot = Rotation.from_matrix(flange[..., :3, :3].reshape(-1, 3, 3))
    delta = (flange_rot * Rotation.from_quat(origin[3:7]).inv()).as_quat().reshape(batch + (4,))
    return np.concatenate([flange[..., :3, 3] - origin[:3], xyzw_to_wxyz(canonical_quat_xyzw(delta)),
                           absolute[..., 7:]], axis=-1)


def absolute_to_delta(state, absolute):
    """Goal xyz minus the pre-action TCP xyz, and ``R_goal * R_current^-1`` (world frame, xyzw);
    gripper values are copied unchanged. ``state`` and ``absolute`` share the dataset layout."""
    state, absolute = np.asarray(state, dtype=np.float64), np.asarray(absolute, dtype=np.float64)
    delta = absolute.copy()
    delta[..., :3] = absolute[..., :3] - state[..., :3]
    goal_rot, batch = _rotation(absolute[..., 3:7])
    current_rot, _ = _rotation(state[..., 3:7])
    delta[..., 3:7] = canonical_quat_xyzw((goal_rot * current_rot.inv()).as_quat().reshape(batch + (4,)))
    return delta.astype(np.float32)


def delta_to_absolute(state, delta):
    """Inverse of ``absolute_to_delta``: goal xyz and ``R_delta * R_current``."""
    state, delta = np.asarray(state, dtype=np.float64), np.asarray(delta, dtype=np.float64)
    absolute = delta.copy()
    absolute[..., :3] = state[..., :3] + delta[..., :3]
    delta_rot, batch = _rotation(delta[..., 3:7])
    current_rot, _ = _rotation(state[..., 3:7])
    absolute[..., 3:7] = canonical_quat_xyzw((delta_rot * current_rot).as_quat().reshape(batch + (4,)))
    return absolute.astype(np.float32)
