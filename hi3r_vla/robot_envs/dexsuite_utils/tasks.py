"""DexSuite task registry: the released task-embodiment pairs, controllers, cameras and vector layouts.

No imports, so launchers can read it with ``runpy``. Task names are the Hugging Face dataset names
(``dexsuite/<task>``); each maps to a DexSuite environment (``ds.make`` name) and an end-effector on a
Franka Panda. The world frame is DexSuite's: the Franka base at the origin, z up, metres. Dataset
poses are the end-effector TCP ``[x, y, z, qx, qy, qz, qw]``; the gripper/hand block uses the units of
its controller (Allegro joint angles in rad, UMI/Robotiq commands normalized to [-1, 1]).
"""

TASK_SPECS = {
    "reach_franka_robotiq": {"env_task": "reach", "gripper": "robotiq"},
    "reach_franka_allegro": {"env_task": "reach", "gripper": "allegro"},
    "lift_franka_franka_umi_tacticle": {"env_task": "lift", "gripper": "franka_umi_tacticle"},
    "lift_franka_allegro": {"env_task": "lift", "gripper": "allegro"},
    "push_franka_franka_umi_tacticle": {"env_task": "push", "gripper": "franka_umi_tacticle"},
    "push_franka_allegro": {"env_task": "push", "gripper": "allegro"},
    "pick_place_franka_franka_umi_tacticle": {"env_task": "pick_place", "gripper": "franka_umi_tacticle"},
    "pick_place_franka_allegro": {"env_task": "pick_place", "gripper": "allegro"},
    "stack_franka_franka_umi_tacticle": {"env_task": "stack", "gripper": "franka_umi_tacticle"},
    "stack_franka_allegro": {"env_task": "stack", "gripper": "allegro"},
    "pick_place_mug_franka_allegro": {"env_task": "pick_place_mug", "gripper": "allegro"},
    "pick_place_pan_franka_allegro": {"env_task": "pick_place_pan", "gripper": "allegro"},
    "drill_to_point_franka_allegro": {"env_task": "drill_to_point", "gripper": "allegro"},
    "pick_place_fruit_franka_allegro": {"env_task": "pick_place_fruit", "gripper": "allegro"},
}
TASKS = tuple(TASK_SPECS)
# Goal minus cube y (m) in every released push dataset, UMI and Allegro alike.
PUSH_GOAL_Y_OFFSET = 0.20
# DexSuite ``HORIZON`` of each environment (``truncated`` fires there), in control steps.
ENV_HORIZONS = {
    "reach": 100, "lift": 600, "push": 200, "pick_place": 200, "stack": 600,
    "pick_place_mug": 400, "pick_place_pan": 500, "drill_to_point": 300, "pick_place_fruit": 400,
}
INSTRUCTIONS = {
    "reach": "Move the hand to the target sphere.",
    "lift": "Lift the cube up to the target.",
    "push": "Push the cube to the goal.",
    "pick_place": "Pick up the cube and place it on the goal.",
    "stack": "Stack the three cubes on top of each other.",
    "pick_place_mug": "Pick up the mug and put it on the rack.",
    "pick_place_pan": "Pick up the pan by its handle and move it onto the mat.",
    "drill_to_point": "Pick up the drill and point its tip at the target on the wall.",
    "pick_place_fruit": "Put the apple and the lemon into the bowl.",
}
FPS = 20
CAMERAS = ("front", "wrist")
WORLD_FRAME = "dexsuite_robot_base"
MANIPULATOR = "franka"
WORKSPACE = {"min": (0.15, -0.5, -0.1), "max": (0.65, 0.5, 0.6)}
# Arm controller of every released dataset (meta/env_config.json), with the backend defaults spelled
# out. Its action is a pose offset from the flange pose latched at the first step of an episode.
ARM_CONTROLLER = {
    "name": "osc_pose_abs_quat",
    "config": {
        "normalized": False, "clip": False, "lin_range": [1.5, 1.0, 1.0], "position_cost": 2.0,
        "orientation_cost": 2.0, "posture_cost": 0.1, "damping_cost": 0.01, "max_joint_step": 0.35,
        "pos_tol": 0.001, "mink_dt": 0.05, "backend": "mink", "mink_substeps": 8, "solver": "quadprog",
        "frame_type": "body", "lm_damping": 1.0, "qp_damping": 1e-06, "rot_tol": 0.0001,
        "configuration_limit_gain": 0.95,
    },
}
GRIPPER_CONTROLLERS = {
    "allegro": {"name": "joint_position", "config": {"normalized": False, "clip": False}},
    "franka_umi_tacticle": {"name": "joint_position", "config": {"normalized": True, "clip": False}},
    "robotiq": {"name": "joint_position", "config": {"normalized": True, "clip": False}},
}
# Controlled gripper/hand dimensions and their dataset names.
GRIPPER_NAMES = {
    "allegro": [f"hand_{i}" for i in range(16)],
    "franka_umi_tacticle": ["gripper_finger_1", "gripper_finger_2"],
    "robotiq": ["gripper"],
}
FRONT_CAMERA = {"pos": (1.3, 0.0, 0.5), "lookat": (0.0, 0.0, 0.0), "fov": 75.0}
WRIST_CAMERA_PRESET = "wrist_cam"  # dexsuite/config/cameras.yaml
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]


def env_task(task):
    return TASK_SPECS[task]["env_task"]


def gripper(task):
    return TASK_SPECS[task]["gripper"]


def horizon(task):
    return ENV_HORIZONS[env_task(task)]


def instruction(task):
    return INSTRUCTIONS[env_task(task)]


def proprio_dim(task):
    return len(POSE_NAMES) + len(GRIPPER_NAMES[gripper(task)])


def state_names(task):
    return [f"tcp_{n}" for n in POSE_NAMES] + list(GRIPPER_NAMES[gripper(task)])


def delta_action_names(task):
    return [f"tcp_d{n}" for n in POSE_NAMES] + list(GRIPPER_NAMES[gripper(task)])


def absolute_action_names(task):
    return [f"tcp_goal_{n}" for n in POSE_NAMES] + list(GRIPPER_NAMES[gripper(task)])
