"""Conversions between raw RoboTwin arrays and the dataset vector contract.

Dataset vectors are ``[left14, right14]`` in the SAPIEN world frame, per arm
``[xyz, xyzw quat, gripper, joint0..joint5]`` with the quaternion's largest-magnitude component
positive. Raw RoboTwin poses are ``[xyz, wxyz]``, grippers are in ``[0, 1]`` (0 closed, 1 open)
and ``joint_action/vector`` is ``[left_arm6, left_gripper, right_arm6, right_gripper]``.
Every function accepts a trailing batch dimension.
"""
import numpy as np

from .tasks import ARM_DIM, ARMS


def arm_slices():
    """``(start, end)`` of every arm block of the dataset layout, left then right."""
    return [(i * ARM_DIM, (i + 1) * ARM_DIM) for i in range(len(ARMS))]


def canonical_quat_xyzw(quat):
    """Flip ``q -> -q`` so that the largest-magnitude component is positive."""
    quat = np.asarray(quat, dtype=np.float64)
    dominant = np.take_along_axis(quat, np.argmax(np.abs(quat), axis=-1, keepdims=True), axis=-1)
    return np.where(dominant < 0, -quat, quat)


def pose_wxyz_to_dataset(pose):
    """Raw ``[xyz, wxyz]`` -> dataset ``[xyz, xyzw]``."""
    pose = np.asarray(pose, dtype=np.float64)
    return np.concatenate([pose[..., :3], canonical_quat_xyzw(pose[..., [4, 5, 6, 3]])], axis=-1)


def pose_dataset_to_wxyz(pose):
    pose = np.asarray(pose, dtype=np.float64)
    return np.concatenate([pose[..., :3], pose[..., [6, 3, 4, 5]]], axis=-1)


def raw_to_dataset(left_pose, left_gripper, left_joints, right_pose, right_gripper, right_joints):
    """Raw per-arm pose ``[xyz, wxyz]``, gripper and 6 joint targets -> 28-D dataset vector."""
    parts = []
    for pose, gripper, joints in ((left_pose, left_gripper, left_joints), (right_pose, right_gripper, right_joints)):
        gripper = np.asarray(gripper, dtype=np.float64)[..., None]
        parts += [pose_wxyz_to_dataset(pose), gripper, np.asarray(joints, dtype=np.float64)]
    return np.concatenate(parts, axis=-1)


def qpos_to_dataset(qpos, left_pose, right_pose):
    """Upstream 14-D joint vector plus the raw ``[xyz, wxyz]`` EEF poses -> dataset vector."""
    qpos = np.asarray(qpos, dtype=np.float64)
    return raw_to_dataset(left_pose, qpos[..., 6], qpos[..., 0:6], right_pose, qpos[..., 13], qpos[..., 7:13])


def dataset_to_qpos(vector):
    """Dataset vector -> upstream ``[left_arm6, left_gripper, right_arm6, right_gripper]``."""
    vector = np.asarray(vector, dtype=np.float64)
    blocks = []
    for start, end in arm_slices():
        arm = vector[..., start:end]
        blocks += [arm[..., 8:14], arm[..., 7:8]]
    return np.concatenate(blocks, axis=-1)


def dataset_to_ee(vector):
    """Dataset vector -> upstream ``take_action(action_type="ee")`` input
    ``[left_xyz, left_wxyz, left_gripper, right_xyz, right_wxyz, right_gripper]`` (16-D)."""
    vector = np.asarray(vector, dtype=np.float64)
    blocks = []
    for start, end in arm_slices():
        arm = vector[..., start:end]
        blocks += [pose_dataset_to_wxyz(arm[..., :7]), arm[..., 7:8]]
    return np.concatenate(blocks, axis=-1)
