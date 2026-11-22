"""RoboTwin 2.0 task registry: step limits, task configs, cameras and vector layouts.

No imports, so launchers can read it with ``runpy``. The step limits copy upstream's
``env_cfg/task_config/_eval_step_limit.yml`` (one ``take_action`` call per step).
"""

TASK_STEP_LIMITS = {
    "adjust_bottle": 400, "beat_block_hammer": 400, "blocks_ranking_rgb": 1200, "blocks_ranking_size": 1200,
    "click_alarmclock": 400, "click_bell": 400, "dump_bin_bigbin": 600, "grab_roller": 400,
    "handover_block": 800, "handover_mic": 600, "hanging_mug": 900, "lift_pot": 400, "move_can_pot": 400,
    "move_pillbottle_pad": 400, "move_playingcard_away": 400, "move_stapler_pad": 400, "open_laptop": 700,
    "open_microwave": 1500, "pick_diverse_bottles": 400, "pick_dual_bottles": 400, "place_a2b_left": 400,
    "place_a2b_right": 400, "place_bread_basket": 700, "place_bread_skillet": 500, "place_burger_fries": 500,
    "place_can_basket": 700, "place_cans_plasticbox": 800, "place_container_plate": 400,
    "place_dual_shoes": 600, "place_empty_cup": 500, "place_fan": 400, "place_mouse_pad": 400,
    "place_object_basket": 700, "place_object_scale": 400, "place_object_stand": 400,
    "place_phone_stand": 400, "place_shoe": 500, "press_stapler": 400, "put_bottles_dustbin": 1700,
    "put_object_cabinet": 700, "rotate_qrcode": 400, "scan_object": 500, "shake_bottle": 700,
    "shake_bottle_horizontally": 700, "stack_blocks_three": 1200, "stack_blocks_two": 800,
    "stack_bowls_three": 1200, "stack_bowls_two": 900, "stamp_seal": 400, "turn_switch": 400,
}
TASKS = tuple(sorted(TASK_STEP_LIMITS))
EMBODIMENT = "aloha-agilex"
TASK_CONFIGS = ("demo_clean", "demo_randomized")  # upstream env_cfg/task_config/<name>.yml
INSTRUCTION_TYPES = ("seen", "unseen")
# Simulation runs at 1/250 s; upstream records one frame every SAVE_FREQ steps (60 ms), which it calls
# 15 Hz (env_cfg/aloha_agilex.yml collect_freq). FPS is that nominal rate.
SIM_DT = 1.0 / 250.0
SAVE_FREQ = 15
FPS = 15
# Hi3R-VLA camera key -> RoboTwin camera name; all are the D435 config (320x240, fovy 37 deg).
CAMERAS = {"head": "head_camera", "wrist_left": "left_camera", "wrist_right": "right_camera"}
IMAGE_HEIGHT, IMAGE_WIDTH = 240, 320
# Arm-major dataset layout: [left14, right14], per arm [xyz, xyzw quat, gripper, joint0..joint5].
ARMS = ("left", "right")
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
JOINT_NAMES = [f"joint{i}" for i in range(6)]
ARM_DIM = len(POSE_NAMES) + 1 + len(JOINT_NAMES)  # 14
ROBOT_DIM = ARM_DIM * len(ARMS)  # 28
# Upstream's ``joint_action/vector``: [left_arm6, left_gripper, right_arm6, right_gripper].
QPOS_DIM = 14
# The dataset world frame is the SAPIEN world: z up, table top at 0.74 m, robot base at (0, -0.65, 0)
# rotated 90 degrees about z (embodiment robot_pose, wxyz [1, 0, 0, 1] / sqrt 2).
WORLD_FRAME = "robotwin_world"
TABLE_TOP_Z = 0.74
ROBOT_BASE_POSITION_SIM_WORLD = (0.0, -0.65, 0.0)
ROBOT_BASE_QUAT_XYZW_SIM_WORLD = (0.0, 0.0, 0.7071067811865476, 0.7071067811865476)


def _arm_names(arm, pose_names):
    return ([f"{arm}_eef_{n}" for n in pose_names] + [f"{arm}_gripper"] + [f"{arm}_{j}" for j in JOINT_NAMES])


def state_names():
    return [name for arm in ARMS for name in _arm_names(arm, POSE_NAMES)]


def action_names():
    return [name for arm in ARMS for name in _arm_names(arm, [f"goal_{n}" for n in POSE_NAMES])]
