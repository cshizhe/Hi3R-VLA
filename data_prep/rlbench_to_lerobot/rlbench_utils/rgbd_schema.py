"""Feature and metadata definitions for the RLBench RGB-D converter."""

from __future__ import annotations

from collections.abc import Sequence


STATE_NAMES = [
    "x",
    "y",
    "z",
    "quat_x",
    "quat_y",
    "quat_z",
    "quat_w",
    "gripper_open",
]


def build_lerobot_features(
    camera_names: Sequence[str],
    *,
    image_height: int,
    image_width: int,
) -> dict[str, dict[str, object]]:
    """Build LeRobot 0.3.3-compatible RGB, camera, state, and action fields."""

    features: dict[str, dict[str, object]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": {"state": STATE_NAMES},
        },
        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": {"action": STATE_NAMES},
        },
    }
    for camera_name in camera_names:
        features[f"observation.images.{camera_name}"] = {
            "dtype": "video",
            "shape": (image_height, image_width, 3),
            "names": ["height", "width", "rgb"],
        }
        features[f"observation.camera_intrinsics.{camera_name}"] = {
            "dtype": "float32",
            "shape": (3, 3),
            "names": ["row", "column"],
        }
        features[f"observation.camera_from_world.{camera_name}"] = {
            "dtype": "float32",
            "shape": (4, 4),
            "names": ["row", "column"],
        }
        features[f"observation.camera_depth_range.{camera_name}"] = {
            "dtype": "float32",
            "shape": (2,),
            "names": ["near_m", "far_m"],
        }
    return features
