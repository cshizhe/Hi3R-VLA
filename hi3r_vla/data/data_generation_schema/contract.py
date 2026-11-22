"""Hi3R-VLA RGB-D contract: the per-camera columns / videos every Hi3R-VLA dataset carries.

Per camera ``<cam>`` (``CameraKeys``): an RGB video, a 12-bit log-quantised HEVC depth video
(``hi3r_vla.data.codecs.depth_video``, LeRobot v3 layout) and per-frame parquet columns K (3,3),
camera_from_world (4,4, world -> OpenCV camera) and camera_depth_range (2,) near / far in metres.
The meaning of ``world`` is declared by each dataset in its metadata; this contract does not impose a robot-base transform. numpy only.
"""
from __future__ import annotations

from dataclasses import dataclass

# ----------------------------------------------------------------------------- column key templates
RGB_KEY = "observation.images.{cam}"
DEPTH_KEY = "observation.images.{cam}_depth"
INTRINSICS_KEY = "observation.camera_intrinsics.{cam}"
CAMERA_FROM_WORLD_KEY = "observation.camera_from_world.{cam}"
DEPTH_RANGE_KEY = "observation.camera_depth_range.{cam}"
IMAGES_PREFIX = "observation.images."
DEPTH_KEY_SUFFIX = "_depth"

# Depth quantisation range of the depth videos (DepthEncoding(depth_min, depth_max), log, shift 3.5 -> ~1 mm at
# 1 m, ~3 mm at 8 m). Pixels with NO depth (far plane / 0 in the cache) are encoded at DEPTH_ENCODE_MAX_M,
# ABOVE the stored far bound DEPTH_FAR_M, so the reader's validity test (near <= d <= far) drops them.
DEPTH_ENCODE_MIN_M = 0.01
DEPTH_ENCODE_MAX_M = 8.0
DEPTH_NEAR_M = 0.01
DEPTH_FAR_M = 7.9


@dataclass(frozen=True)
class CameraKeys:
    """Parquet / video keys of one contract camera."""

    name: str
    rgb: str
    depth: str
    intrinsics: str
    camera_from_world: str
    depth_range: str


def camera_keys(cam: str) -> CameraKeys:
    return CameraKeys(
        name=cam,
        rgb=RGB_KEY.format(cam=cam),
        depth=DEPTH_KEY.format(cam=cam),
        intrinsics=INTRINSICS_KEY.format(cam=cam),
        camera_from_world=CAMERA_FROM_WORLD_KEY.format(cam=cam),
        depth_range=DEPTH_RANGE_KEY.format(cam=cam),
    )


def contract_camera_names(keys) -> list[str]:
    """Camera names of a batch / feature dict from its ``observation.images.<cam>_depth`` keys."""
    return [k[len(IMAGES_PREFIX):-len(DEPTH_KEY_SUFFIX)] for k in keys
            if k.startswith(IMAGES_PREFIX) and k.endswith(DEPTH_KEY_SUFFIX)]


def pointact_camera_block(cameras, world_frame: str) -> dict:
    """The ``pointact_camera`` block of ``meta/info.json``: how a reader finds the contract columns."""
    return {
        "camera_names": list(cameras),
        "rgb_key_template": RGB_KEY.replace("{cam}", "{camera}"),
        "depth_key_template": DEPTH_KEY.replace("{cam}", "{camera}"),
        "intrinsics_key_template": INTRINSICS_KEY.replace("{cam}", "{camera}"),
        "extrinsics_key_template": CAMERA_FROM_WORLD_KEY.replace("{cam}", "{camera}"),
        "depth_range_key_template": DEPTH_RANGE_KEY.replace("{cam}", "{camera}"),
        "extrinsics_direction": "world_to_camera",
        "camera_axes": "OpenCV: x right, y down, z forward",
        "world_frame": world_frame,
        "depth_invalid": f"depth outside [{DEPTH_NEAR_M}, {DEPTH_FAR_M}] m is invalid (no-hit pixels encoded at {DEPTH_ENCODE_MAX_M} m)",
    }
