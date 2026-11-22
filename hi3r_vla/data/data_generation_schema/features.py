"""Shared parquet feature definitions: ``DatasetSpec`` (what varies per simulator) ->
``lerobot_features(spec)`` (the base LeRobot ``features`` dict).

Every column name is a constant here; readers import them instead of re-typing strings. The depth videos
are not part of ``lerobot_features``: LeRobot 0.3.3 counts the mp4 files of its own video features in
``save_episode``, so each converter adds ``depth_video_features(spec)`` to ``meta/info.json`` after
episodes are saved.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hi3r_vla.data.data_generation_schema.contract import (
    DEPTH_ENCODE_MAX_M,
    DEPTH_ENCODE_MIN_M,
    camera_keys,
)

# ----------------------------------------------------------------------------- column names
COL_STATE = "observation.state"
COL_ACTION = "action"
COL_REWARD = "next.reward"
COL_DONE = "next.done"


def depth_encoding():
    """12-bit log depth videos (hi3r_vla.data.codecs.depth_video, LeRobot v3 layout) over [0.01, 8] m.
    Lazy: the codec imports ``av``, which the CPU-only readers of this module do not need."""
    from hi3r_vla.data.codecs.depth_video import DepthEncoding

    return DepthEncoding(depth_min=DEPTH_ENCODE_MIN_M, depth_max=DEPTH_ENCODE_MAX_M)


# Meaning of every non-camera column, the doc source of README-schema.md.
COLUMN_DESCRIPTIONS: dict[str, str] = {
    COL_STATE: "proprioception, names in spec.state_names",
    COL_ACTION: "action, names in spec.action_names",
    COL_REWARD: "task reward of the frame",
    COL_DONE: "True on the last frame of the episode",
}


@dataclass(frozen=True)
class DatasetSpec:
    """What a simulator decides; everything else of the dataset follows from the schema."""

    cameras: tuple[str, ...]
    image_hw: tuple[int, int]
    fps: int
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    robot_type: str
    world_frame: str  # pointact_camera["world_frame"], free text

    @property
    def image_resolution(self) -> int:
        if self.image_hw[0] != self.image_hw[1]:
            raise ValueError(f"non-square images {self.image_hw}: use image_hw")
        return int(self.image_hw[0])


_MATRIX = {"dtype": "float32", "names": ["row", "column"]}


def lerobot_features(spec: DatasetSpec) -> dict[str, dict[str, Any]]:
    """LeRobot 0.3.3 ``features`` (order matters: it is the parquet column order)."""
    h, w = spec.image_hw
    features: dict[str, dict[str, Any]] = {}
    for cam in spec.cameras:
        k = camera_keys(cam)
        features[k.rgb] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "rgb"]}
        features[k.intrinsics] = {**_MATRIX, "shape": (3, 3)}
        features[k.camera_from_world] = {**_MATRIX, "shape": (4, 4)}
        features[k.depth_range] = {"dtype": "float32", "shape": (2,), "names": ["near_m", "far_m"]}
    features.update({
        COL_STATE: {"dtype": "float32", "shape": (len(spec.state_names),), "names": {"motors": list(spec.state_names)}},
        COL_ACTION: {"dtype": "float32", "shape": (len(spec.action_names),), "names": {"motors": list(spec.action_names)}},
        COL_REWARD: {"dtype": "float32", "shape": (1,)},
        COL_DONE: {"dtype": "bool", "shape": (1,)},
    })
    return features


def depth_video_features(spec: DatasetSpec) -> dict[str, dict[str, Any]]:
    """The depth video features the writer appends to ``meta/info.json["features"]``."""
    h, w = spec.image_hw
    info = depth_encoding().feature_info(depth_unit="m")
    info.update({"video.height": h, "video.width": w, "video.fps": spec.fps, "video.channels": 1})
    return {
        camera_keys(cam).depth: {"dtype": "video", "shape": [h, w, 1], "names": ["height", "width", "channels"], "info": dict(info)}
        for cam in spec.cameras
    }


def spec_from_info(info: dict[str, Any]) -> DatasetSpec:
    """Recover the ``DatasetSpec`` of a written dataset from ``meta/info.json`` (validator, readers)."""
    cam_block = info["pointact_camera"]
    cameras = tuple(cam_block["camera_names"])
    feats = info["features"]
    rgb = feats[camera_keys(cameras[0]).rgb]["shape"]
    return DatasetSpec(
        cameras=cameras,
        image_hw=(int(rgb[0]), int(rgb[1])),
        fps=int(info["fps"]),
        state_names=tuple(feats[COL_STATE]["names"]["motors"]),
        action_names=tuple(feats[COL_ACTION]["names"]["motors"]),
        robot_type=str(info.get("robot_type", "")),
        world_frame=str(cam_block.get("world_frame", "")),
    )
