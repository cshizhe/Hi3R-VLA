"""Read the released DexSuite demonstrations (LeRobot v3.0) without LeRobot.

Only the vectors needed to restore and replay an episode, and to measure replay drift, are read:
``action``, ``success``, the robot joints and flange/TCP poses, and ``obs.state.other.*``. The depth
columns and the videos are never loaded. Each frame is the pre-action observation ``o_t`` and the
action ``a_t`` executed from it; the last frame of a successful demo is the step whose action
reached success.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from hi3r_vla.robot_envs.dexsuite_utils.actions import canonical_quat_xyzw, wxyz_to_xyzw
from hi3r_vla.robot_envs.dexsuite_utils.tasks import (ARM_CONTROLLER, FPS, FRONT_CAMERA, GRIPPER_CONTROLLERS,
                                                      MANIPULATOR, WORKSPACE, WRIST_CAMERA_PRESET, env_task,
                                                      gripper)

ROBOT_COLUMNS = {
    "manipulator_qpos": "obs.state.manipulator.qpos",
    "flange_pos": "obs.state.manipulator.eef_pos",
    "flange_quat": "obs.state.manipulator.eef_quat",
    "gripper_qpos": "obs.state.gripper.qpos",
    "tcp_pos": "obs.state.gripper.tcp_pos",
    "tcp_quat": "obs.state.gripper.tcp_quat",
}
OTHER_PREFIX = "obs.state.other."
ACTION_ECHO = ("action", "last_action")


@dataclass
class SourceEpisode:
    index: int
    actions: np.ndarray  # (T, D) raw env actions [dp, dq_wxyz, gripper].
    success: np.ndarray  # (T,) recorded post-step success.
    robot: dict  # ROBOT_COLUMNS keys -> (T, n); quaternions are xyzw (canonical).
    other: dict  # obs.state.other key (without prefix) -> (T, n), action echo excluded.


def _stack(column):
    return np.stack([np.asarray(value, dtype=np.float64).reshape(-1) for value in column.to_pylist()])


def check_env_config(task, config):
    """Fail unless the recorded env options are the ones ``DexSuiteEnv`` builds for ``task``."""
    options = config["options"]
    arm = options["robot"]["single"]
    expected = {
        "task": (config["task"], env_task(task)),
        "control_hz": (options["sim"]["control_hz"], FPS),
        "manipulator": (arm["manipulator"], MANIPULATOR),
        "gripper": (arm["gripper"], gripper(task)),
        "arm_controller": (arm["manipulator_controller"]["name"], ARM_CONTROLLER["name"]),
        "gripper_controller": (arm["gripper_controller"], GRIPPER_CONTROLLERS[gripper(task)]),
        "workspace": ({k: list(v) for k, v in arm["workspace"].items()},
                      {k: list(v) for k, v in WORKSPACE.items()}),
        "base_pose": (options["robot"]["layout"]["single"], {"pos": [0.0, 0.0, 0.0], "yaw_rad": 0.0, "quat": None}),
        "front_camera": ({k: options["cameras"]["static"]["front"][k] for k in ("pos", "lookat", "fov")},
                         {k: list(v) if isinstance(v, tuple) else v for k, v in FRONT_CAMERA.items()}),
        "wrist_camera": (options["cameras"]["dynamic"]["wrist"], WRIST_CAMERA_PRESET),
    }
    for key, value in arm["manipulator_controller"]["config"].items():
        expected[f"arm_controller.{key}"] = (value, ARM_CONTROLLER["config"][key])
    mismatched = {key: pair for key, pair in expected.items() if pair[0] != pair[1]}
    if mismatched:
        raise ValueError(f"{task}: recorded env options differ from DexSuiteEnv (recorded, expected): {mismatched}")


class DexSuiteSource:
    """Episodes of one released dataset folder ``<root>/<task>`` (LeRobot v3.0)."""

    def __init__(self, root, task):
        self.root, self.task = Path(root), task
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        if self.info.get("codebase_version") != "v3.0":
            raise ValueError(f"{self.root}: expected a LeRobot v3.0 dataset, got {self.info.get('codebase_version')}")
        self.env_config = json.loads((self.root / "meta" / "env_config.json").read_text())
        check_env_config(task, self.env_config)
        tables = [pq.read_table(path, columns=["episode_index", "length", "data/chunk_index", "data/file_index"])
                  for path in sorted((self.root / "meta" / "episodes").rglob("*.parquet"))]
        rows = [row for table in tables for row in table.to_pylist()]
        self.episode_files = {int(row["episode_index"]): self.root / self.info["data_path"].format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]) for row in rows}
        self.lengths = {int(row["episode_index"]): int(row["length"]) for row in rows}
        features = self.info["features"]
        self.other_keys = sorted(key[len(OTHER_PREFIX):] for key in features
                                 if key.startswith(OTHER_PREFIX) and key[len(OTHER_PREFIX):] not in ACTION_ECHO)
        self.columns = (["episode_index", "frame_index", "action", "success", *ROBOT_COLUMNS.values()]
                        + [OTHER_PREFIX + key for key in self.other_keys])

    @property
    def episode_indices(self):
        return sorted(self.episode_files)

    def read(self, index):
        table = pq.read_table(self.episode_files[index], columns=self.columns, filters=[("episode_index", "=", index)])
        table = table.sort_by("frame_index")
        if table.num_rows != self.lengths[index]:
            raise ValueError(f"{self.root.name} episode {index}: {table.num_rows} rows, expected {self.lengths[index]}")
        robot = {name: _stack(table.column(column)) for name, column in ROBOT_COLUMNS.items()}
        for name in ("flange_quat", "tcp_quat"):
            robot[name] = canonical_quat_xyzw(wxyz_to_xyzw(robot[name]))
        return SourceEpisode(
            index=index, actions=_stack(table.column("action")),
            success=np.asarray(table.column("success").to_pylist(), dtype=bool).reshape(-1),
            robot=robot, other={key: _stack(table.column(OTHER_PREFIX + key)) for key in self.other_keys})
