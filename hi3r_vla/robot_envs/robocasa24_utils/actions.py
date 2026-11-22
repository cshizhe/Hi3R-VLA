"""Reversible delta-command and absolute-goal conversion.

Stored delta rotations encode controller input, not a physical target orientation.
Absolute actions store the physical OSC goal pose of the gripper ``grip_site``.
Spatial vectors use the mobile base's center site; scalar gripper/torso/mode
commands do not have a spatial coordinate frame.
"""
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation


def controller_config(env_metadata):
    """Make legacy OSC semantics explicit before robosuite 1.5 refactors them."""
    config = deepcopy(env_metadata["env_kwargs"]["controller_configs"])
    if config.get("type") == "OSC_POSE":
        arm = config
    else:
        parts = config["body_parts"]
        arm = parts.get("arms", parts)["right"]
    arm.setdefault("input_type", "delta" if arm.get("control_delta", True) else "absolute")
    # Original PandaMobile demonstrations use base-relative arm commands.
    arm.setdefault("input_ref_frame", "base")
    if arm.get("type") != "OSC_POSE" or arm["input_type"] != "delta" or arm.get("impedance_mode", "fixed") != "fixed":
        raise ValueError("RoboCasa24 requires fixed-impedance delta OSC_POSE actions")
    if arm["input_ref_frame"] not in ("world", "base"):
        raise ValueError(f"Unsupported controller frame: {arm['input_ref_frame']}")
    # Absolute-goal conversion assumes one scale per spatial group and no offset,
    # so scaling commutes with frame rotation.
    scale, offset = _scaling(arm)
    if np.any(offset) or np.ptp(scale[:3]) or np.ptp(scale[3:]):
        raise ValueError("RoboCasa24 requires symmetric, isotropic OSC input/output limits")
    return config, arm


def _scaling(config):
    """Per-axis affine map from 6D controller input to physical OSC output."""
    low = np.broadcast_to(config.get("input_min", -1), (6,)).astype(float)
    high = np.broadcast_to(config.get("input_max", 1), (6,)).astype(float)
    out_low = np.broadcast_to(config.get("output_min", [-.05] * 3 + [-.5] * 3), (6,)).astype(float)
    out_high = np.broadcast_to(config.get("output_max", [.05] * 3 + [.5] * 3), (6,)).astype(float)
    scale = (out_high - out_low) / (high - low)
    offset = (out_high + out_low) / 2 - scale * (high + low) / 2
    return scale, offset


def rotate_command(command, rotation, config):
    """Rotate a normalized 6D OSC delta after scaling, then undo the scaling.

    Do not clip in the destination frame: a rotated cube can exceed [-1, 1].
    Clipping occurs only at the native controller boundary when executing actions.
    """
    scale, offset = _scaling(config)
    physical = np.asarray(command, dtype=float) * scale + offset
    rotated = np.r_[rotation @ physical[:3], rotation @ physical[3:6]]
    return (rotated - offset) / scale


def encode_action(command):
    """12D base command -> 13D xyz/xyzw/gripper/base-xy/yaw/torso/mode."""
    command = np.asarray(command)
    if command.shape != (12,):
        raise ValueError(f"Expected 12D command, got {command.shape}")
    return np.r_[command[:3], Rotation.from_rotvec(command[3:6]).as_quat(), command[6:]].astype(np.float32)


def decode_action(action):
    """Decode stored controller-input quaternion back to a base-frame command."""
    action = np.asarray(action)
    if action.shape != (13,):
        raise ValueError(f"Expected 13D stored action, got {action.shape}")
    return np.r_[action[:3], Rotation.from_quat(action[3:7]).as_rotvec(), action[7:]].astype(np.float32)


def delta_to_absolute(state, action, config):
    """Stored 13D delta action(s) -> 13D absolute grip_site goal(s).

    ``state`` is the pre-action 9D EEF state and ``action`` the stored delta, each
    shaped (D,) or (T, D) and expressed in the same per-frame center-site frame.
    Output layout: goal xyz (m), goal xyzw quaternion, then the unchanged gripper,
    base, torso, and mode channels. This mirrors robosuite's delta OSC goal in
    "achieved" mode (goal = current pose + scaled input), assuming the native input
    lies within the controller bounds so no clipping occurs.
    """
    scale, _ = _scaling(config)
    state, action = np.asarray(state, dtype=float), np.asarray(action, dtype=float)
    rotvec = Rotation.from_quat(action[..., 3:7]).as_rotvec()
    # Clipped inputs would make the goal differ from what the controller tracked.
    if np.any(np.abs(np.concatenate([action[..., :3], rotvec], axis=-1)) > np.asarray(config.get("input_max", 1)) + 1e-6):
        raise ValueError("Delta action exceeds controller input bounds")
    position = state[..., :3] + scale[0] * action[..., :3]
    delta = Rotation.from_rotvec(scale[3] * rotvec)
    orientation = delta * Rotation.from_quat(state[..., 3:7])
    return np.concatenate([position, orientation.as_quat(), action[..., 7:]], axis=-1).astype(np.float32)


def absolute_to_command(state, absolute, config):
    """13D absolute goal -> 12D base-frame delta command relative to ``state``.

    Returns controller-input units with a rotation vector, as accepted by
    ``RoboCasa24Env.step``. Goals beyond one step's reach are clipped by the
    native controller, exactly as out-of-range delta commands are.
    """
    scale, _ = _scaling(config)
    state, absolute = np.asarray(state, dtype=float), np.asarray(absolute, dtype=float)
    position = (absolute[..., :3] - state[..., :3]) / scale[0]
    rotation = Rotation.from_quat(absolute[..., 3:7]) * Rotation.from_quat(state[..., 3:7]).inv()
    return np.concatenate([position, rotation.as_rotvec() / scale[3], absolute[..., 7:]], axis=-1).astype(np.float32)
