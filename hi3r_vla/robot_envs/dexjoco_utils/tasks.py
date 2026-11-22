"""DexJoCo task registry: horizons, instructions, camera roles and vector layouts.

No simulator imports, so launchers can read it with ``runpy``. Hand joints follow the
Allegro actuator order: right hand ``ff, mf, rf, th``; the mirrored left hand ``rf, mf, ff, th``.
"""

TASK_HORIZONS = {
    "bimanual_assembly": 1500, "bimanual_hanoi": 1500, "bimanual_microwave_cook": 1100,
    "bimanual_photograph": 1000, "bimanual_unlock_ipad": 1200,
    "click_mouse": 1200, "fold_glasses": 1200, "hammer_nail": 1000, "pick_bucket": 1200,
    "pinch_tongs": 1000, "water_plant": 1000,
}
TASKS = tuple(TASK_HORIZONS)
BIMANUAL_TASKS = tuple(task for task in TASKS if task.startswith("bimanual_"))
# PointWAM protocol: bimanual_unlock_ipad is excluded (42/100 demos fail replay).
POINTWAM_TASKS = tuple(task for task in TASKS if task != "bimanual_unlock_ipad")
# Upstream strings (dexjoco-data-converter/configs/*/language_instructions.yaml), one per task.
INSTRUCTIONS = {
    "bimanual_assembly": "Grasp the tray with the left hand and the peg with the right hand, then insert the peg into the hole.",
    "bimanual_hanoi": ("Execute the final two moves of the three-level Tower of Hanoi: move the medium disk from "
                       "the middle peg to the right peg with the right hand, then move the small disk from the "
                       "left peg to the right peg with the left hand."),
    "bimanual_microwave_cook": "Open the microwave door, place the food inside the microwave, close the door, and press the start button.",
    "bimanual_photograph": "Grasp the camera with the left hand, align it with the logo, and press the shutter button with the right hand.",
    "bimanual_unlock_ipad": "Grasp the iPad and enter the password 123 to unlock the device.",
    "click_mouse": "Move the mouse to the purple mouse pad and click the left mouse button.",
    "fold_glasses": "Fold the glasses and place them into the case.",
    "hammer_nail": "Use the hammer to drive the nail into the wooden board.",
    "pick_bucket": "Place the boxed food into the bucket and then lift the bucket.",
    "pinch_tongs": "Grasp the tongs and perform three consecutive open-close motions.",
    "water_plant": "Grasp the watering can and apply water to the plant.",
}
FPS = 30  # Demo timestamps; one env step is 20 ms of simulation.
# Camera role -> MuJoCo camera. Scene cameras have fovy 45, hand cameras fovy 60.
CAMERAS = {
    "single_arm": {"front": "front", "ego_right": "right", "wrist": "handcam_rgb"},
    "bimanual": {"ego": "back", "wrist_left": "handcam_rgb_left", "wrist_right": "handcam_rgb_right"},
}
# Origin of the dataset ``base`` frame in sim_world: the single-arm robot base, which is also the
# midpoint of the bimanual bases at y = -0.4 (right) and y = +0.4 (left). Axes equal sim_world.
BASE_POSITION_SIM_WORLD = (-0.8, 0.0, 0.924)
ROBOT_ROOT_BODIES = {"base": "right", "base_right": "right", "base_left": "left"}
TABLE_BODY = "table"
RIGHT_HAND_JOINTS = [f"{finger}{joint}" for finger in ("ff", "mf", "rf", "th") for joint in range(4)]
LEFT_HAND_JOINTS = [f"{finger}{joint}" for finger in ("rf", "mf", "ff", "th") for joint in range(4)]
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]


def is_bimanual(task):
    return task in BIMANUAL_TASKS


def task_cameras(task):
    return dict(CAMERAS["bimanual" if is_bimanual(task) else "single_arm"])


def proprio_dim(bimanual):
    return 46 if bimanual else 23


def _layout_names(pose_names, bimanual):
    """Dataset layout: arm pose block(s), then hand block(s), right before left."""
    if not bimanual:
        return [f"tcp_{n}" for n in pose_names] + [f"hand_{j}" for j in RIGHT_HAND_JOINTS]
    return ([f"right_tcp_{n}" for n in pose_names] + [f"left_tcp_{n}" for n in pose_names]
            + [f"right_hand_{j}" for j in RIGHT_HAND_JOINTS] + [f"left_hand_{j}" for j in LEFT_HAND_JOINTS])


def state_names(bimanual):
    return _layout_names(POSE_NAMES, bimanual)


def delta_action_names(bimanual):
    return _layout_names([f"d{n}" for n in POSE_NAMES], bimanual)


def absolute_action_names(bimanual):
    return _layout_names([f"goal_{n}" for n in POSE_NAMES], bimanual)
