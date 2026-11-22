"""DexJoCo (MuJoCo, Franka Panda + Allegro hand) boundary with base-frame observations.

Transforms are destination_from_source. ``sim_world`` is the fixed MuJoCo frame; ``base`` is
``sim_world`` translated so that the robot base (single-arm) or the midpoint of both bases
(bimanual) is the origin, with the same axes. RGB, metric depth and segmentation are rendered
by the wrapper's own ``mujoco.Renderer`` at ``image_resolution``; the upstream env's 640x640
observation renders are disabled.

Observations are the upstream post-step snapshot: after ``mj_step`` the kinematics, camera
poses and position sensors come from the forward pass of the last 2 ms substep, exactly what
the teleop recorder saw. Never run ``mj_forward`` / ``mj_fwdPosition`` on the live ``MjData``
between steps: the upstream ``opspace`` controller consumes those buffers without recomputing
them, so a refresh changes the torques, breaks bit-exact demo replay and alters the dynamics.
"""
import json
import random
from importlib.metadata import version
from pathlib import Path

import mujoco
import numpy as np
from dexjoco.tasks.mappings import CONFIG_MAPPING
from dexjoco.tasks.state_restorers import restore_initial_state

from hi3r_vla.data.data_generation_schema.contract import DEPTH_FAR_M, DEPTH_NEAR_M
from hi3r_vla.utils.timing import record_time
from .actions import (BASE_XYZ, absolute_to_env_action, base_from_sim_world, delta_to_absolute,
                      raw_state_to_dataset, sim_world_from_base)
from .tasks import (FPS, INSTRUCTIONS, ROBOT_ROOT_BODIES, TABLE_BODY, TASK_HORIZONS, absolute_action_names,
                    delta_action_names, is_bimanual, state_names, task_cameras)

SEGMENTATION_CONTRACT = {
    "schema_version": 1,
    "mask_level": "root_body",
    "mask_dtype": "uint16",
    "background_id": 0,
    "metadata_file": "instances.json",
    "labels": ["robot", "table", "object"],
}


def pose_matrix(position, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


class DexJoCoEnv:
    """One DexJoCo task with base-frame observations and delta/absolute dataset actions."""

    def __init__(self, task, *, seed=0, image_resolution=256, cameras=None, randomize=False,
                 randomize_dynamics=False, use_depth=True, action_type="delta", timings=None, **env_kwargs):
        """``randomize`` selects the ``rand_full`` setting (third-person camera pose, lighting and
        table texture); object placement and table height are randomized by every reset.
        ``action_type`` selects how ``step_dataset_action`` reads actions: ``"delta"`` (dataset
        ``action``) or ``"absolute"`` (``action.absolute``)."""
        if action_type not in ("delta", "absolute"):
            raise ValueError(f"Unknown action type: {action_type}")
        self.task = task
        self.bimanual = is_bimanual(task)
        self.action_type = action_type
        self.timings = timings
        self.max_episode_steps = TASK_HORIZONS[task]
        self.control_freq = FPS
        self.cameras = dict(cameras or task_cameras(task))
        self.image_resolution = int(image_resolution)
        self.use_depth = use_depth
        self.randomize, self.randomize_dynamics, self.seed = randomize, randomize_dynamics, seed
        self.config = CONFIG_MAPPING[task]()
        with record_time(timings, "environment_create"):
            self.env = self.config.get_environment(policy_mode=True, render_mode="rgb_array", randomize=randomize,
                                                   randomize_dynamics=randomize_dynamics, seed=seed, **env_kwargs)
        raw = self.env.unwrapped
        raw.hz = float("inf")  # ``step`` otherwise sleeps to real time.
        # ``_compute_observation`` renders every upstream camera at 640x640 (also inside
        # ``restore_initial_state``); the wrapper renders its own calibrated views instead.
        num_images = len(getattr(raw, "camera_id", (0, 0)))
        raw.render = lambda: [None] * num_images
        self.model, self.data = raw.model, raw.data
        self.renderer = mujoco.Renderer(self.model, self.image_resolution, self.image_resolution)
        # Depth and segmentation need a non-multisampled context: the MSAA resolve blends the id
        # colours and depths of neighbouring geoms at edges and, once a scene has more than 255
        # geoms (bimanual_photograph), yields ids outside the scene. ``mjr_makeContext`` copies
        # ``offsamples`` at creation, so the RGB renderer above keeps the model's anti-aliasing.
        offsamples = int(self.model.vis.quality.offsamples)
        self.model.vis.quality.offsamples = 0
        self.flat_renderer = mujoco.Renderer(self.model, self.image_resolution, self.image_resolution)
        self.model.vis.quality.offsamples = offsamples
        self.camera_ids = {alias: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
                           for alias, name in self.cameras.items()}
        missing = [self.cameras[alias] for alias, index in self.camera_ids.items() if index < 0]
        if missing:
            raise ValueError(f"{task}: cameras absent from the model: {missing}")
        extent = float(self.model.stat.extent)
        self.sim_depth_range = (extent * float(self.model.vis.map.znear), extent * float(self.model.vis.map.zfar))
        self._instance_tables = None
        self._info = {}
        self._terminated = False
        self._episode_state = None

    @property
    def camera_names(self):
        return tuple(self.cameras)

    def reset_simulator(self, *, seed=None, episode=None):
        """Reset, then optionally restore a recorded raw ``state[0]`` (object poses, table height).

        The envs sample placement from the global ``random`` / ``np.random`` generators and
        ignore ``reset(seed=...)``, so ``seed`` is applied to those generators here. Arm and
        hand joints always start at the home pose; the restorers do not touch them.
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        with record_time(self.timings, "environment_reset"):
            _, info = self.env.reset()
        self._info, self._terminated = dict(info), False
        self._episode_state = None if episode is None else np.asarray(episode["state"], dtype=np.float64).ravel()
        if self._episode_state is not None:
            with record_time(self.timings, "state_restore"):
                restore_initial_state(self.env, self.task, self.config, self._episode_state)
                self._sync_restored_caches()

    def _sync_restored_caches(self):
        """Update reset-time caches that the upstream restorers leave at the sampled scene.

        ``restore_initial_state`` moves the table and objects to the recorded pose (and runs
        ``mj_forward``) but keeps two values that ``reset`` derived from the sampled scene:
        pinch_tongs' lift threshold ``_lift_z`` (table-top z + lift height), read by its success
        check, and hammer_nail's previous hammer-face z, which seeds the impact velocity.
        """
        raw = self.env.unwrapped
        if self.task == "pinch_tongs" and raw._table_site_id is not None:
            table_z = float(self.data.site_xpos[raw._table_site_id][2])
            raw._lift_z += table_z - raw._table_z
            raw._table_z = table_z
        elif self.task == "hammer_nail" and raw._face_gid >= 0:
            raw._prev_face_z = float(self.data.geom_xpos[raw._face_gid][2])

    def reset(self, *, seed=None, episode=None):
        self.reset_simulator(seed=seed, episode=episode)
        return self.observe(), self.status()

    @staticmethod
    def load_episode(episode_directory):
        """Read a converted episode's raw initial state for ``reset_simulator(episode=...)``."""
        return {"state": np.load(Path(episode_directory) / "initial_state.npy", allow_pickle=False)}

    @classmethod
    def from_episode(cls, episode_directory, **kwargs):
        """Build the episode's task and restore its initial scene; render settings come from kwargs."""
        directory = Path(episode_directory)
        env = cls(json.loads((directory / "sim_scene.json").read_text())["task"], **kwargs)
        try:
            env.reset_simulator(episode=cls.load_episode(directory))
        except Exception:
            env.close()
            raise
        return env

    def raw_state(self):
        """The upstream flat state: proprioception followed by the privileged object poses."""
        raw = self.env.unwrapped
        return np.asarray(self.env.observation(raw._compute_observation())["state"], dtype=np.float64)

    def state(self):
        """Base-frame proprioception (23 or 46), see ``actions.raw_state_to_dataset``."""
        return raw_state_to_dataset(self.raw_state(), self.bimanual)

    def _camera_calibration(self, camera):
        """OpenCV intrinsics at the render resolution and ``sim_world_from_camera`` (OpenCV axes)."""
        resolution = self.image_resolution
        focal = 0.5 * resolution / np.tan(0.5 * np.radians(float(self.model.cam_fovy[camera])))
        intrinsics = np.array([[focal, 0.0, resolution / 2], [0.0, focal, resolution / 2], [0.0, 0.0, 1.0]])
        # MuJoCo cameras look along -z with y up; OpenCV looks along +z with y down.
        rotation = self.data.cam_xmat[camera].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        return intrinsics, pose_matrix(self.data.cam_xpos[camera], rotation)

    def _render(self, camera, mode="rgb"):
        """Render one camera: uint8 RGB, float32 metric z-depth, or int32 ``[objid, objtype]``."""
        renderer = self.renderer if mode == "rgb" else self.flat_renderer
        renderer.update_scene(self.data, camera=camera)
        if mode == "depth":
            renderer.enable_depth_rendering()
        elif mode == "segmentation":
            renderer.enable_segmentation_rendering()
        try:
            return renderer.render()
        finally:
            renderer.disable_depth_rendering()
            renderer.disable_segmentation_rendering()

    def _instance_ids(self, segmentation):
        geom = np.where(segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, segmentation[..., 0], -1)
        lookup, _ = self.get_instance_tables()
        instances = np.zeros(geom.shape, dtype=np.int32)
        valid = geom >= 0
        instances[valid] = lookup[geom[valid]]
        return instances

    def render_rgb(self):
        """Video-only camera images without depth or calibration work."""
        images = {}
        for alias, camera in self.camera_ids.items():
            with record_time(self.timings, "video_camera_render"):
                images[f"observation.images.{alias}"] = self._render(camera)
        return images

    def observe(self, *, render=True, segmentation=False):
        """Base-frame state and calibrated RGB-D of the post-step snapshot, with instance ids on request."""
        obs = {
            "observation.state": self.state().astype(np.float32),
            "observation.robot.base_pose_in_sim_world": np.r_[BASE_XYZ, 0.0, 0.0, 0.0, 1.0].astype(np.float32),
            "observation.sim_world_from_base": sim_world_from_base().astype(np.float32),
            "observation.base_from_sim_world": base_from_sim_world().astype(np.float32),
            "task": INSTRUCTIONS[self.task],
        }
        if not render:
            return obs
        near, far = self.sim_depth_range
        for alias, camera in self.camera_ids.items():
            intrinsics, sim_world_from_camera = self._camera_calibration(camera)
            base_from_camera = base_from_sim_world() @ sim_world_from_camera
            camera_from_base = np.linalg.inv(base_from_camera)
            transforms = {
                "sim_world_from_camera": sim_world_from_camera,
                "camera_from_sim_world": np.linalg.inv(sim_world_from_camera),
                "base_from_camera": base_from_camera,
                "camera_from_base": camera_from_base,
                "camera_from_world": camera_from_base,
                "camera_to_world": base_from_camera,
            }
            obs[f"observation.camera_intrinsics.{alias}"] = intrinsics.astype(np.float32)
            for key, transform in transforms.items():
                obs[f"observation.{key}.{alias}"] = transform.astype(np.float32)
            # MuJoCo clip planes, and the metric validity range shared by datasets and policies.
            obs[f"observation.camera_sim_depth_range.{alias}"] = np.array([near, far], dtype=np.float32)
            obs[f"observation.camera_depth_range.{alias}"] = np.array(
                [max(near, DEPTH_NEAR_M), min(far, DEPTH_FAR_M)], dtype=np.float32)
            with record_time(self.timings, "camera_render"):
                obs[f"observation.images.{alias}"] = self._render(camera)
                if self.use_depth:
                    depth = self._render(camera, "depth")
                    # Pixels that hit nothing read the far clip plane, not inf.
                    valid = np.isfinite(depth) & (depth > near) & (depth < far)
                    obs[f"observation.images.{alias}_depth"] = np.where(valid, depth, 0.0).astype(np.float32)
                if segmentation:
                    obs[f"observation.instance_ids.{alias}"] = self._instance_ids(self._render(camera, "segmentation"))
        return obs

    get_observation = observe

    def get_instance_tables(self):
        """Instance id per geom: one instance per root body below the world body.

        Robot roots (``base`` / ``base_right`` / ``base_left``), ``table`` and every object
        root get an id; world geoms (floor, walls) and mocap targets (never drawn) stay 0.
        IDs depend only on the model, so they are stable across episodes of a task.
        """
        if self._instance_tables is not None:
            return self._instance_tables
        model = self.model
        roots = model.body_rootid[model.geom_bodyid]
        lookup = np.zeros(model.ngeom, dtype=np.int32)
        instances = []
        for root in sorted(set(roots.tolist()) - {0}):
            if model.body_mocapid[root] >= 0:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root) or f"body_{root}"
            geoms = np.flatnonzero(roots == root)
            label = "robot" if name in ROBOT_ROOT_BODIES else "table" if name == TABLE_BODY else "object"
            record = {"id": len(instances) + 1, "instance_name": name, "label": label, "root_body_id": int(root),
                      "body_ids": sorted(set(model.geom_bodyid[geoms].tolist())), "geom_ids": geoms.tolist()}
            if label == "robot":
                record["robot_side"] = ROBOT_ROOT_BODIES[name]
            lookup[geoms] = record["id"]
            instances.append(record)
        self._instance_tables = (lookup, {**SEGMENTATION_CONTRACT, "instances": instances,
                                          "geom_to_instance": lookup.tolist()})
        return self._instance_tables

    def step_env(self, env_action):
        """Step the raw env with its native input: a sim-world ``[xyz, wxyz, hand16]`` vector, or
        ``{"right", "left"}`` of such vectors for bimanual tasks. An all-zero pose holds the
        current target; hand values are literal joint targets (clamped by the actuators)."""
        with record_time(self.timings, "simulation_step"):
            _, reward, terminated, _, info = self.env.unwrapped.step(env_action)
        self._info, self._terminated = dict(info), bool(terminated)
        return float(reward), bool(terminated), {**self._info, **self.status()}

    def step_raw_demo_action(self, row):
        """Execute one raw demo row: 23 values, or ``[right23, left23]`` for bimanual tasks."""
        row = np.asarray(row, dtype=np.float64)
        action = {"right": row[:23], "left": row[23:46]} if self.bimanual else row[:23]
        return self.step_env(action)

    def step_dataset_action(self, action, *, render=True):
        """Execute a dataset action of the configured ``action_type``; no observation when render=False."""
        absolute = delta_to_absolute(self.state(), action) if self.action_type == "delta" else action
        reward, done, info = self.step_env(absolute_to_env_action(absolute, self.bimanual))
        return self.observe() if render else None, reward, done, info

    def status(self):
        """``success`` is the upstream ``info["succeed"]`` of the last reset/step; ``terminated``
        also covers the time limit and task-specific failures."""
        return {"success": bool(self._info.get("succeed", False)), "terminated": self._terminated,
                "success_error": None}

    def export_scene(self):
        return {
            "task": self.task, "bimanual": self.bimanual, "world_frame": "dexjoco_base",
            "base_position_sim_world": BASE_XYZ.tolist(), "quaternion": "xyzw",
            "sim_quaternion": "wxyz (MuJoCo arrays)", "tcp": "Panda flange attachment_site",
            "camera_axes": "OpenCV", "cameras": self.cameras, "image_resolution": self.image_resolution,
            "fps": self.control_freq, "state_names": state_names(self.bimanual),
            "action_names": delta_action_names(self.bimanual),
            "absolute_action_names": absolute_action_names(self.bimanual),
            "randomize": self.randomize, "randomize_dynamics": self.randomize_dynamics,
            "segmentation": dict(SEGMENTATION_CONTRACT),
            "versions": {p: version(p) for p in ("dexjoco", "mujoco", "gymnasium")},
        }

    def close(self):
        """Free the upstream viewers' GL objects inside their own contexts first.

        gymnasium's ``OffScreenViewer`` never frees its ``MjrContext``; the binding frees it
        at garbage collection in whichever GL context is current, deleting the framebuffers
        of a renderer created later in the same process (e.g. the next task's wrapper).
        """
        for renderer in list(vars(self.env.unwrapped).values()):
            for viewer in getattr(renderer, "_viewers", {}).values():
                viewer.make_context_current()
                viewer.con.free()
                viewer.free()
        self.renderer.close()
        self.flat_renderer.close()
        self.env.close()
