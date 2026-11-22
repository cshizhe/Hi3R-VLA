"""DexSuite (Genesis, Franka Panda + gripper/hand) boundary with world-frame observations.

Frames: DexSuite's world frame is the robot-base frame (Franka base at the origin, z up, metres).
Transforms are destination_from_source. Genesis cameras use OpenGL axes (-z forward, y up); the
wrapper exports OpenCV axes (z forward, y down). ``camera.transform`` is read every frame: Genesis'
``camera.extrinsics`` is a cached property that keeps the first pose it returned.

Rendering: DexSuite renders its cameras inside every ``env.step``; the wrapper disables that and
renders the same cameras itself at ``image_resolution`` on ``observe``, after forcing a visualizer
update so that poses set without a physics step (scene restore) are drawn.

``env.step`` resets the DexSuite env inside the call once an episode terminates (success or task
failure) or truncates (horizon); the wrapper then refuses further steps until the next reset.
"""
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
import dexsuite as ds
from dexsuite.environments.single.baselines import push as dexsuite_push
from dexsuite.options import (AABBOptions, ArmOptions, CamerasOptions, ControllerOptions, DynamicCamOptions,
                              LayoutOptions, PoseOptions, RobotOptions, SimOptions, StaticCamOptions)
from dexsuite.utils.options_utils import load_config

from hi3r_vla.data.data_generation_schema.contract import DEPTH_FAR_M, DEPTH_NEAR_M
from hi3r_vla.utils.timing import record_time
from .actions import (absolute_to_raw, canonical_quat_xyzw, delta_to_absolute, pose_matrix, wxyz_to_xyzw,
                      xyzw_to_wxyz)
from .tasks import (ARM_CONTROLLER, CAMERAS, FPS, FRONT_CAMERA, GRIPPER_CONTROLLERS, MANIPULATOR, PUSH_GOAL_Y_OFFSET,
                    WORKSPACE, WORLD_FRAME, WRIST_CAMERA_PRESET, absolute_action_names, delta_action_names, env_task,
                    gripper, horizon, instruction, state_names)

SEGMENTATION_CONTRACT = {
    "schema_version": 1,
    "mask_level": "entity",
    "mask_dtype": "uint16",
    "background_id": 0,
    "metadata_file": "instances.json",
    "labels": ["robot", "table", "object"],
}
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
# Entities that ``_on_episode_start`` places, as (environment attribute, ``obs.state.other`` key prefix):
# ``<prefix>_pos`` and, when recorded, ``<prefix>_quat`` give their frame-0 pose.
RESTORED_ENTITIES = {
    "reach": (("target_sphere", "target"),),
    "lift": (("cube", "cube"), ("goal", "target")),
    "push": (("cube", "cube"), ("goal", "goal")),
    "pick_place": (("cube", "cube"), ("goal", "goal")),
    "stack": (("cube_a", "cube_a"), ("cube_b", "cube_b"), ("cube_c", "cube_c")),
    "pick_place_mug": (("rack", "rack"), ("mug", "mug")),
    "pick_place_pan": (("pan", "pan"),),
    "drill_to_point": (("drill", "drill"),),
    "pick_place_fruit": (("bowl", "bowl"), ("apple", "apple"), ("lemon", "lemon")),
}
# Placed entities without a recorded pose, as (attribute, attribute of a recorded entity attached to it):
# the entity is translated so that the attached one lands on its recorded position.
ATTACHED_ENTITIES = {"drill_to_point": (("wooden_wall", "target"),)}
RESTORE_ITERATIONS = 10
RESTORE_TOLERANCE = 1e-5  # m and rad


def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _flat(value):
    return _numpy(value).astype(np.float64).reshape(-1)


def _rotation(quat_wxyz):
    return Rotation.from_quat(wxyz_to_xyzw(np.asarray(quat_wxyz, dtype=np.float64)))


def wrist_camera_options(gripper_name, resolution):
    """DexSuite's ``wrist_cam`` preset for a modular gripper on the Franka, at ``resolution``."""
    preset = load_config("cameras")["dynamic"][WRIST_CAMERA_PRESET]
    block = {**preset.get("default", {}), **(preset.get("overrides") or {}).get(gripper_name, {})}
    pick = lambda key, default: block.get(key, preset.get(key, default))
    return DynamicCamOptions(link=block.get("link"), pos_offset=tuple(pick("pos_offset", (0.0, 0.0, 0.0))),
                             quat_offset=tuple(pick("quat_offset", (1.0, 0.0, 0.0, 0.0))),
                             fov=float(pick("fov", 60.0)), res=(resolution, resolution),
                             near=float(pick("near", 0.1)), far=float(pick("far", 20.0)))


def robot_options(gripper_name):
    """The robot of the released datasets: Franka at the origin, flange pose-offset arm controller."""
    return RobotOptions(
        type_of_robot="single",
        single=ArmOptions(
            manipulator=MANIPULATOR, gripper=gripper_name,
            manipulator_controller=ControllerOptions(name=ARM_CONTROLLER["name"],
                                                     config=dict(ARM_CONTROLLER["config"])),
            gripper_controller=ControllerOptions(name=GRIPPER_CONTROLLERS[gripper_name]["name"],
                                                 config=dict(GRIPPER_CONTROLLERS[gripper_name]["config"])),
            workspace=AABBOptions(min=tuple(WORKSPACE["min"]), max=tuple(WORKSPACE["max"])),
        ),
        layout=LayoutOptions(single=PoseOptions(pos=(0.0, 0.0, 0.0))),
    )


class DexSuiteEnv:
    """One released DexSuite task-embodiment pair with world-frame TCP observations and dataset actions."""

    def __init__(self, task, *, image_resolution=256, cameras=CAMERAS, use_depth=True, action_type="absolute",
                 timings=None):
        """``action_type`` selects how ``step_dataset_action`` reads actions: ``"absolute"``
        (``action.absolute``) or ``"delta"`` (``action``)."""
        if action_type not in ("delta", "absolute"):
            raise ValueError(f"Unknown action type: {action_type}")
        unknown = sorted(set(cameras) - set(CAMERAS))
        if unknown:
            raise ValueError(f"Unknown DexSuite cameras: {unknown}")
        self.task, self.env_task, self.gripper = task, env_task(task), gripper(task)
        self.action_type, self.timings, self.use_depth = action_type, timings, use_depth
        self.max_episode_steps = horizon(task)
        self.control_freq = FPS
        self.image_resolution = int(image_resolution)
        self.cameras = tuple(cameras)
        resolution = (self.image_resolution, self.image_resolution)
        modalities = ("rgb", "depth", "segmentation") if use_depth else ("rgb", "segmentation")
        camera_options = CamerasOptions(
            static={"front": StaticCamOptions(pos=FRONT_CAMERA["pos"], lookat=FRONT_CAMERA["lookat"],
                                              fov=FRONT_CAMERA["fov"], res=resolution)} if "front" in cameras else {},
            dynamic={"wrist": wrist_camera_options(self.gripper, self.image_resolution)} if "wrist" in cameras else {},
            modalities=modalities)
        if self.env_task == "push":
            # Match the released data (goal at cube +y). DexSuite 0.1.1 samples cube + GOAL_Y_OFFSET and
            # negates it for Allegro only. The constant is module-global, read at each reset, and set for
            # every push env, so one live env per process (as in eval and conversion) gets its own sign.
            dexsuite_push.GOAL_Y_OFFSET = -PUSH_GOAL_Y_OFFSET if self.gripper == "allegro" else PUSH_GOAL_Y_OFFSET
        with record_time(timings, "environment_create"):
            self.env = ds.make(self.env_task, robot=robot_options(self.gripper), cameras=camera_options,
                               sim=SimOptions(control_hz=FPS))
        # Observations come from ``observe``; skip DexSuite's per-step camera renders.
        self.env.camera_sys.render_all = lambda: {}
        self.robot = self.env.robot
        self.camera_objects = {name: self.env.camera_sys._cams[name][0] for name in self.cameras}
        hand = self.robot.hand_ctrl
        self._gripper_dofs = list(hand.dofs_idx)
        self._gripper_limits = ((_numpy(hand._lo_1d), _numpy(hand._hi_1d)) if hand.normalized else None)
        flange, tcp = self._flange_pose(), self._tcp_pose()
        self.flange_from_tcp = np.linalg.inv(pose_matrix(flange[:3], flange[3:])) @ pose_matrix(tcp[:3], tcp[3:])
        self.origin = flange
        self._instance_tables = None
        self._status = {"success": False, "failure": False, "terminated": False, "truncated": False}
        self._done = False

    @property
    def camera_names(self):
        return self.cameras

    # ----------------------------------------------------------------------------- state
    def _flange_pose(self):
        obs = self.robot.get_obs()["manipulator"]
        return np.r_[_flat(obs["eef_pos"]), canonical_quat_xyzw(wxyz_to_xyzw(_flat(obs["eef_quat"])))]

    def _tcp_pose(self):
        obs = self.robot.get_obs()["gripper"]
        return np.r_[_flat(obs["tcp_pos"]), canonical_quat_xyzw(wxyz_to_xyzw(_flat(obs["tcp_quat"])))]

    def gripper_state(self):
        """Controlled gripper/hand joints in action units (rad, or [-1, 1] for normalized controllers)."""
        q = _flat(self.robot.hand_ent.get_dofs_position())[self._gripper_dofs]
        if self._gripper_limits is None:
            return q
        lo, hi = self._gripper_limits
        return 2.0 * (q - lo) / (hi - lo) - 1.0

    def state(self):
        """``[tcp xyz, tcp xyzw, gripper]`` in the world frame."""
        return np.r_[self._tcp_pose(), self.gripper_state()]

    def task_state(self):
        """DexSuite's privileged task observation (``obs.state.other`` without the action echo)."""
        return {key: _flat(value) for key, value in (self.env._get_extra_obs() or {}).items()}

    # ----------------------------------------------------------------------------- reset
    def reset_simulator(self, *, seed=None, initial_state=None):
        """Reset, then optionally restore a recorded first frame (see ``initial_state_from_frame``).

        DexSuite samples the scene from the torch RNG (``seed`` seeds it). A restore re-runs the reset
        with the episode's recorded placement (``_restore``).
        """
        with record_time(self.timings, "environment_reset"):
            self.env.reset(seed=seed)
        self.restore_error = None
        if initial_state is not None:
            with record_time(self.timings, "state_restore"):
                self._restore(initial_state)
        self.origin = self._flange_pose()  # The arm controller latches this pose at the first step.
        self._status = {"success": False, "failure": False, "terminated": False, "truncated": False}
        self._done = False

    def _restore(self, initial_state):
        """Re-run the DexSuite reset so that it ends in the recorded first frame.

        In every task, frame 0 is one physics step after ``_on_episode_start`` placed the entities (at
        rest) and the robot reset to its home pose. Objects still fall or settle in that step, and the
        data records at most their linear velocity, so the reset is re-run rather than the frame-0
        poses set: the task's ``_on_episode_start`` runs (keeping its own bookkeeping), then each placed
        entity is moved to a spawn pose, corrected by its remaining frame-0 error after every re-run
        (fixed-point iteration, best spawn kept). The robot is not set: its frame 0 is the same in all
        released episodes. ``restore_error`` is the largest remaining position (m) / rotation (rad) error.
        """
        env, device = self.env, self.env.device
        tensor = lambda value: torch.as_tensor(np.asarray(value, dtype=np.float32), device=device)
        other = initial_state["other"]
        targets = [(getattr(env, attribute), np.asarray(other[f"{prefix}_pos"]),
                    np.asarray(other[f"{prefix}_quat"]) if f"{prefix}_quat" in other else None)
                   for attribute, prefix in RESTORED_ENTITIES[self.env_task]]
        for attribute, attached in ATTACHED_ENTITIES.get(self.env_task, ()):
            entity = getattr(env, attribute)
            offset = _flat(getattr(env, attached).get_pos()) - _flat(entity.get_pos())
            targets.append((entity, np.asarray(other[f"{attached}_pos"]) - offset, None))
        spawn = [(position, quat) for _, position, quat in targets]
        used = list(spawn)
        sample = env._on_episode_start

        def place(envs_idx=None):
            sample(envs_idx=envs_idx)
            for (entity, _, _), (position, quat) in zip(targets, used):
                entity.set_pos(tensor(position), zero_velocity=True)
                if quat is not None:
                    entity.set_quat(tensor(quat), zero_velocity=True)

        best_error, best_spawn = np.inf, spawn
        env._on_episode_start = place  # Shadows the class method for these resets only.
        try:
            for _ in range(RESTORE_ITERATIONS):
                used[:] = spawn
                env.reset()
                error, spawn = 0.0, []
                for (entity, position, quat), (spawn_position, spawn_quat) in zip(targets, used):
                    delta = position - _flat(entity.get_pos())
                    error = max(error, float(np.linalg.norm(delta)))
                    if quat is not None:
                        turn = _rotation(quat) * _rotation(_flat(entity.get_quat())).inv()
                        error = max(error, float(turn.magnitude()))
                        spawn_quat = xyzw_to_wxyz((turn * _rotation(spawn_quat)).as_quat())
                    spawn.append((spawn_position + delta, spawn_quat))
                if error < best_error:
                    best_error, best_spawn = error, list(used)
                if error < RESTORE_TOLERANCE:
                    break
            if error != best_error:
                used[:] = best_spawn
                env.reset()
        finally:
            del env._on_episode_start
        self.restore_error = best_error

    def reset(self, *, seed=None, initial_state=None):
        self.reset_simulator(seed=seed, initial_state=initial_state)
        return self.observe(), self.status()

    @staticmethod
    def initial_state_from_frame(other, manipulator_qpos, gripper_qpos):
        """Restore dict of a recorded first frame: ``obs.state.other.*`` (without the action echo) and joints."""
        return {"other": {key: np.asarray(value, dtype=np.float64).reshape(-1).tolist()
                          for key, value in other.items() if key not in ("action", "last_action")},
                "manipulator_qpos": np.asarray(manipulator_qpos, dtype=np.float64).reshape(-1).tolist(),
                "gripper_qpos": np.asarray(gripper_qpos, dtype=np.float64).reshape(-1).tolist()}

    @staticmethod
    def load_episode(episode_directory):
        return json.loads((Path(episode_directory) / "initial_state.json").read_text())

    @classmethod
    def from_episode(cls, episode_directory, **kwargs):
        """Build the episode's task and restore its initial scene; render settings come from kwargs."""
        directory = Path(episode_directory)
        env = cls(json.loads((directory / "sim_scene.json").read_text())["task"], **kwargs)
        try:
            env.reset_simulator(initial_state=cls.load_episode(directory))
        except Exception:
            env.close()
            raise
        return env

    # ----------------------------------------------------------------------------- observation
    def _refresh_visuals(self):
        """Move attached cameras and visual geoms to the current physics state, even without a step."""
        self.env.scene.visualizer.update_visual_states(force_render=True)

    def _render(self, camera, segmentation):
        rgb, depth, seg, _ = camera.render(rgb=True, depth=self.use_depth, segmentation=segmentation,
                                           force_render=True)
        return (np.ascontiguousarray(_numpy(rgb)[..., :3], dtype=np.uint8),
                None if depth is None else _numpy(depth).astype(np.float32),
                None if seg is None else _numpy(seg).astype(np.int64))

    def render_rgb(self):
        """Video-only camera images without depth or calibration work."""
        self._refresh_visuals()
        images = {}
        for name, camera in self.camera_objects.items():
            with record_time(self.timings, "video_camera_render"):
                images[f"observation.images.{name}"] = np.ascontiguousarray(
                    _numpy(camera.render(rgb=True, force_render=True)[0])[..., :3], dtype=np.uint8)
        return images

    def observe(self, *, render=True, segmentation=False):
        """World-frame state and calibrated RGB-D (metric planar depth, 0 = invalid), with instance ids on request."""
        obs = {"observation.state": self.state().astype(np.float32), "task": instruction(self.task)}
        if not render:
            return obs
        self._refresh_visuals()
        for name, camera in self.camera_objects.items():
            camera_to_world = np.asarray(camera.transform, dtype=np.float64) @ GL_TO_CV
            near, far = float(camera.near), float(camera.far)
            obs[f"observation.camera_intrinsics.{name}"] = np.asarray(camera.intrinsics, dtype=np.float32)
            obs[f"observation.camera_from_world.{name}"] = np.linalg.inv(camera_to_world).astype(np.float32)
            obs[f"observation.camera_to_world.{name}"] = camera_to_world.astype(np.float32)
            obs[f"observation.camera_depth_range.{name}"] = np.array(
                [max(near, DEPTH_NEAR_M), min(far, DEPTH_FAR_M)], dtype=np.float32)
            with record_time(self.timings, "camera_render"):
                rgb, depth, seg = self._render(camera, segmentation)
            obs[f"observation.images.{name}"] = rgb
            if self.use_depth:
                # Pixels that hit nothing read the far clip plane.
                obs[f"observation.images.{name}_depth"] = np.where((depth > near) & (depth < far), depth, 0.0
                                                                   ).astype(np.float32)
            if segmentation:
                lookup, _ = self.get_instance_tables()
                obs[f"observation.instance_ids.{name}"] = lookup[np.clip(seg, 0, len(lookup) - 1)]
        return obs

    get_observation = observe

    def get_instance_tables(self):
        """Instance id per Genesis segmentation index: one instance per entity.

        Objects are the entities stored on the task environment (named by their attribute), the table is
        the arena table, and every other entity except the floor plane and walls (background, 0) belongs to
        the robot (arm, mount, hand). IDs depend only on the scene, so they are stable across episodes.
        """
        if self._instance_tables is not None:
            return self._instance_tables
        env, arena = self.env, self.env.arena
        background = {entity.idx for entity in [arena.plane_ent, *getattr(arena, "wall_ents", [])] if entity is not None}
        table = None if arena.table_ent is None else arena.table_ent.idx
        robot = {self.robot.arm_ent.idx, self.robot.hand_ent.idx}
        robot_names = {self.robot.arm_ent.idx: "arm", self.robot.hand_ent.idx: "hand"}
        named = {}
        for attribute, value in vars(env).items():
            if hasattr(value, "links") and hasattr(value, "idx") and value.idx not in robot | background | {table}:
                named.setdefault(value.idx, attribute)
        instances, by_entity = [], {}
        for entity in env.scene.entities:
            if entity.idx in background:
                continue
            label = ("table" if entity.idx == table else "object" if entity.idx in named else "robot")
            name = {"table": "table", "object": named.get(entity.idx)}.get(label) or robot_names.get(
                entity.idx, f"robot_mount_{entity.idx}")
            by_entity[entity.idx] = len(instances) + 1
            instances.append({"id": len(instances) + 1, "instance_name": name, "label": label,
                              "entity_idx": int(entity.idx)})
        mapping = env.scene.segmentation_idx_dict
        lookup = np.zeros(max(mapping) + 1, dtype=np.int32)
        for index, key in mapping.items():
            entity_idx = key[0] if isinstance(key, tuple) else key
            if index > 0 and entity_idx in by_entity:
                lookup[index] = by_entity[entity_idx]
        self._instance_tables = (lookup, {**SEGMENTATION_CONTRACT, "instances": instances,
                                          "segmentation_to_instance": lookup.tolist()})
        return self._instance_tables

    # ----------------------------------------------------------------------------- step
    def step_env(self, raw_action):
        """Step DexSuite with its native action ``[dp, dq_wxyz, gripper]`` (see ``actions``)."""
        if self._done:
            raise RuntimeError("The DexSuite episode has ended (its env auto-reset); call reset_simulator first.")
        action = torch.as_tensor(np.asarray(raw_action, dtype=np.float32), device=self.env.device)
        with record_time(self.timings, "simulation_step"):
            _, reward, terminated, truncated, info = self.env.step(action)
        self._status = {"success": bool(_flat(info["success"])[0]), "failure": bool(_flat(info["failure"])[0]),
                        "terminated": bool(_flat(terminated)[0]), "truncated": bool(_flat(truncated)[0])}
        self._done = self._status["terminated"] or self._status["truncated"]
        return float(_flat(reward)[0]), self._done, self.status()

    def step_dataset_action(self, action, *, render=True):
        """Execute a dataset action of the configured ``action_type``; no observation when render=False
        or when the episode ended (the DexSuite env has already reset)."""
        absolute = delta_to_absolute(self.state(), action) if self.action_type == "delta" else action
        reward, done, info = self.step_env(absolute_to_raw(absolute, self.origin, self.flange_from_tcp))
        return self.observe() if render and not done else None, reward, done, info

    def status(self):
        """``success`` / ``failure`` of the last step; ``terminated`` covers both, ``truncated`` the horizon."""
        return dict(self._status)

    def export_scene(self):
        return {
            "task": self.task, "env_task": self.env_task, "gripper": self.gripper, "manipulator": MANIPULATOR,
            "world_frame": WORLD_FRAME, "quaternion": "xyzw, largest-magnitude component positive",
            "sim_quaternion": "wxyz (DexSuite/Genesis)", "tcp": f"DexSuite tool center point of {self.gripper}",
            "flange": "Franka attachment link (arm controller end link)",
            "flange_from_tcp": self.flange_from_tcp.tolist(), "camera_axes": "OpenCV",
            "cameras": list(self.cameras), "image_resolution": self.image_resolution, "fps": self.control_freq,
            "state_names": state_names(self.task), "action_names": delta_action_names(self.task),
            "absolute_action_names": absolute_action_names(self.task),
            "arm_controller": ARM_CONTROLLER, "gripper_controller": GRIPPER_CONTROLLERS[self.gripper],
            "segmentation": dict(SEGMENTATION_CONTRACT),
            "versions": {p: version(p) for p in ("dexsuite", "genesis-world", "torch")},
        }

    def close(self):
        self.env.close()
