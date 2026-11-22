"""Batch keys of the Hi3R-VLA RGB-D sample contract.

``ACTION`` and ``OBS_STATE`` come from LeRobot and are intentionally not
duplicated here.
"""

RGB_IMAGES = "rgb_images"
DEPTH_IMAGES = "depth_images"
DEPTH_IS_VALID = "depth_is_valid"
INTRINSICS = "intrinsics"
CAMERA_FROM_POINT = "camera_from_point"
# Dataset-side camera visibility of every point, ``[N, C]`` bool per sample;
# the collator flattens it to the point-major, camera-fastest pair order.
POINT_VISIBILITY = "point_visibility"
POINT_FROM_WORLD = "point_from_world"
# Optional absolute EEF goal stored next to the delta ``action`` (RoboCasa24), same layout.
ACTION_ABSOLUTE = "action.absolute"
