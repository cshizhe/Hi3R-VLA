"""RoboCasa v0.2 boundary for base-frame observations and delta commands.

Transforms are destination_from_source. ``sim_world`` is the fixed MuJoCo
frame; ``base`` is the mobile robot's center site, including torso height.
"""
from copy import deepcopy
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import robocasa  # Registers the original kitchen tasks with robosuite.
import robosuite
from robosuite.controllers import load_part_controller_config
from robosuite.utils import camera_utils
from robosuite.utils.binding_utils import MjRenderContextOffscreen

from hi3r_vla.data.data_generation_schema.contract import DEPTH_FAR_M, DEPTH_NEAR_M
from hi3r_vla.utils.timing import record_time
from .actions import absolute_to_command, controller_config, decode_action, rotate_command
from .semantics import enrich_instances
from .segmentation import build_fine_instance_table, SEGMENTATION_CONTRACT
from .tasks import CAMERAS, EVAL_LAYOUT_STYLE_IDS, TASK_HORIZONS


def pose_matrix(position, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


class RoboCasa24Env:
    """One original kitchen task with base-frame observations and commands."""

    def __init__(self, env_name, *, env_metadata=None, seed=7, image_resolution=256,
                 use_depth=True, opaque_transparent_geoms=True,
                 action_type="delta", timings: dict | None = None,
                 **env_kwargs):
        """``action_type`` selects how ``step_dataset_action`` reads 13D actions:
        ``"delta"`` (dataset ``action``) or ``"absolute"`` (``action.absolute``)."""
        if action_type not in ("delta", "absolute"):
            raise ValueError(f"Unknown action type: {action_type}")
        self.action_type = action_type
        self.timings = timings
        self.env_name = env_name
        self.max_episode_steps = TASK_HORIZONS[env_name]
        self.cameras = dict(CAMERAS)
        self.image_resolution = int(image_resolution)
        self.use_depth = use_depth
        self.opaque_transparent_geoms = opaque_transparent_geoms
        if env_metadata is None:
            env_metadata = {
                "env_name": env_name, "env_version": "1.5.1",
                "env_kwargs": {
                    "robots": "PandaOmron", "control_freq": 20,
                    # The factory requires a complete part config, including interpolation.
                    "controller_configs": load_part_controller_config(default_controller="OSC_POSE"),
                    "obj_instance_split": "B", "generative_textures": None,
                    "randomize_cameras": False, "layout_and_style_ids": EVAL_LAYOUT_STYLE_IDS,
                    "translucent_robot": False,
                },
            }
        self.source_env_metadata = deepcopy(env_metadata)
        kwargs = deepcopy(env_metadata["env_kwargs"])
        kwargs.update(env_kwargs)
        config, self.arm_config = controller_config({"env_kwargs": kwargs})
        kwargs.update(env_name=env_name, controller_configs=config, seed=seed,
                      # Intermediate constructor/reset models never need images.
                      # Create the offscreen context only for the final model.
                      has_renderer=False, has_offscreen_renderer=False,
                      use_camera_obs=False, camera_names=list(self.cameras.values()),
                      camera_widths=self.image_resolution, camera_heights=self.image_resolution,
                      ignore_done=True)
        self.control_freq = int(kwargs.get("control_freq", 20))
        self.env_kwargs = deepcopy(kwargs)
        self._episode_meta = None
        self._source_xml = None
        self._instance_tables = None
        with record_time(self.timings, "environment_create"):
            self.env = robosuite.make(**kwargs)

    @property
    def camera_names(self):
        return tuple(self.cameras)

    @property
    def robot(self):
        return self.env.robots[0]

    @property
    def base_site(self):
        return self.robot.robot_model.base.correct_naming("center")

    def _edit_model_xml(self, xml):
        """Relocate assets and old robot names, retaining recorded camera poses.

        RoboCasa's migration rewrites camera attributes. Restore existing recorded
        cameras after that migration so RGB-D calibration matches each source episode.
        """
        original_cameras = {c.get("name"): dict(c.attrib) for c in ET.fromstring(xml).iter("camera")}
        root = ET.fromstring(self.env.edit_model_xml(xml))
        for camera in root.iter("camera"):
            name = camera.get("name")
            if name in original_cameras:
                camera.attrib.clear()
                camera.attrib.update(original_cameras[name])
        return ET.tostring(root, encoding="unicode")

    def _reset_arm_goals(self):
        """Hold each arm's OSC goal at its current EEF pose, in the controller frame.

        robosuite's ``reset_goal`` stores the world-frame EEF pose even when
        ``input_ref_frame="base"``, where goals live in the arm's base frame. Arm-mode
        actions ("achieved" updates) ignore that goal, but base-mode actions
        ("desired" updates) add to it, so an episode starting in base mode would
        drive the arm toward a world vector read as a base-frame offset.
        """
        controller = self.robot.composite_controller
        controller.update_state()
        for arm in self.robot.arms:
            # Refresh the reference pose from the restored state before reset_goal reads it.
            controller.part_controllers[arm].update(force=True)
        controller.reset()
        if self.arm_config["input_ref_frame"] == "base":
            for arm in self.robot.arms:
                part = controller.part_controllers[arm]
                part.goal_pos = part.world_to_origin_frame(part.ref_pos)
                part.goal_ori = part.goal_origin_to_eef_pose()[:3, :3]

    def reset_simulator(self, *, seed=None, episode=None):
        """Reset, then restore an optional episode after upstream initialization.

        RoboCasa performs settling inside reset. The recorded state is restored
        afterward, with no further physics steps before the first observation.
        """
        if seed is not None:
            self.env.rng = np.random.default_rng(seed)
        self._episode_meta = None if episode is None else deepcopy(episode["metadata"])
        self._source_xml = None if episode is None else episode["model_xml"]
        self._instance_tables = None
        if episode is not None:
            self.env.set_ep_meta(self._episode_meta)
        else:
            self.env.unset_ep_meta()
        with record_time(self.timings, "environment_reset"):
            self.env.reset()
        if episode is not None:
            with record_time(self.timings, "saved_xml_reload"):
                self.env.reset_from_xml_string(self._edit_model_xml(self._source_xml))
            with record_time(self.timings, "state_restore"):
                self.env.sim.reset()
                self.env.set_ep_meta(self._episode_meta)
                self.set_state(episode["state"])
        self._reset_arm_goals()
        with record_time(self.timings, "render_context_configure"):
            self._configure_rendering()

    def reset(self, *, seed=None, episode=None):
        self.reset_simulator(seed=seed, episode=episode)
        return self.observe(), self.status()

    @staticmethod
    def load_episode(episode_directory):
        """Read a converted episode's initial-state bundle for ``reset_simulator(episode=...)``.

        Episodes of one converted task share ``env_metadata.json``, so one wrapper
        can restore all of them without being rebuilt.
        """
        directory = Path(episode_directory)
        with gzip.open(directory / "model.xml.gz", "rt") as stream:
            model_xml = stream.read()
        return {
            "model_xml": model_xml,
            "metadata": json.loads((directory / "ep_meta.json").read_text()),
            "state": np.load(directory / "initial_state.npy", allow_pickle=False),
        }

    @classmethod
    def from_episode(cls, episode_directory, **kwargs):
        """Restore the initial state without source HDF5 or fixed render settings.

        Constructor kwargs can select a new resolution or transparency policy;
        omitted settings use current wrapper defaults, not saved render settings.
        """
        directory = Path(episode_directory)
        metadata = json.loads((directory / "env_metadata.json").read_text())
        env = cls(metadata["env_name"], env_metadata=metadata, **kwargs)
        try:
            env.reset_simulator(episode=cls.load_episode(directory))
        except Exception:
            env.close()
            raise
        return env

    def set_state(self, state):
        """Read one recorded state without advancing time or retaining its sequence."""
        self.env.sim.set_state_from_flattened(np.asarray(state))
        self.env.sim.forward()
        for name in ("update_sites", "update_state"):
            method = getattr(self.env, name, None)
            if method is not None:
                method()

    def get_base_transform(self):
        sim = self.env.sim
        return pose_matrix(sim.data.get_site_xpos(self.base_site), sim.data.get_site_xmat(self.base_site))

    def _arm_frame_rotation(self):
        """Return base_from_native_arm axes at the current simulator state."""
        world_from_base = self.get_base_transform()[:3, :3]
        if self.arm_config["input_ref_frame"] == "world":
            return world_from_base.T
        _, world_from_origin = self.robot.composite_controller.get_controller_base_pose("right")
        return world_from_base.T @ world_from_origin

    def native_to_base_action(self, native):
        """Canonical 12D delta command, including nonzero mobile components.

        The legacy layout is arm(6), gripper, base(y,x,yaw), torso, mode. Mobile XY
        is reordered into the center site's x/y axes; it must not be world-rotated.
        """
        native = np.asarray(native, dtype=float)
        if native.shape != (12,):
            raise ValueError(f"Expected 12D original PandaMobile action, got {native.shape}")
        result = native.copy()
        result[:6] = rotate_command(native[:6], self._arm_frame_rotation(), self.arm_config)
        result[7:9] = native[[8, 7]]
        return result.astype(np.float32)

    def _prepare_action(self, command):
        """Convert a 12D base command into the installed composite-controller order."""
        command = np.asarray(command, dtype=float)
        if command.shape != (12,):
            raise ValueError(f"Expected 12D base command, got {command.shape}")
        arm = rotate_command(command[:6], self._arm_frame_rotation().T, self.arm_config)
        parts = {"right": arm, "right_gripper": command[6:7],
                 "base": command[[8, 7, 9]], "torso": command[10:11]}
        controller = self.robot.composite_controller
        native = np.zeros_like(controller.action_limits[0])
        for name, (start, end) in controller._action_split_indexes.items():
            native[start:end] = parts[name]
        native[-1] = command[11]
        return native

    def step_raw(self, action):
        with record_time(self.timings, "simulation_step"):
            raw, reward, done, info = self.env.step(np.asarray(action).copy())
            # robosuite ends on mj_step, whose derived kinematics (site/geom/camera
            # poses, contacts) lag qpos by one substep; refresh them for observations
            # and success. Unlike mj_forward, this skips the constraint solver, so
            # its warm start and hence the physics trajectory are unchanged.
            sim = self.env.sim
            mujoco.mj_fwdPosition(getattr(sim.model, "_model", sim.model), getattr(sim.data, "_data", sim.data))
        return raw, reward, bool(done), {**info, **self.status()}

    def step(self, action, *, render=True):
        """Execute a 12D base command; return no observation when render=False.

        Rotation vectors use controller-input units. For a state-only observation,
        call observe(render=False) explicitly after stepping.
        """
        _, reward, done, info = self.step_raw(self._prepare_action(action))
        return self.observe() if render else None, reward, done, info

    def step_dataset_action(self, action, *, render=True):
        """Execute a 13D dataset action of the configured ``action_type``.

        Absolute goals are converted to a delta command from the current EEF pose,
        so they run through the same delta controller and per-step limits as demos.
        """
        if self.action_type == "absolute":
            command = absolute_to_command(self._eef_state(self.get_base_transform()), action, self.arm_config)
        else:
            command = decode_action(action)
        return self.step(command, render=render)

    def status(self):
        try:
            return {"success": bool(self.env._check_success()), "success_error": None}
        except Exception as exc:
            return {"success": None, "success_error": f"{type(exc).__name__}: {exc}"}

    def _configure_rendering(self):
        """Configure the final model before allocating its offscreen context."""
        sim = self.env.sim
        model = getattr(sim.model, "_model", sim.model)
        samples_changed = model.vis.quality.offsamples != 0
        model.vis.quality.offsamples = 0
        context = sim._render_context_offscreen
        if context is None:
            context = MjRenderContextOffscreen(sim, device_id=self.env.render_gpu_device_id)
        elif samples_changed:
            # A caller may have created a context before using the wrapper.
            context.gl_ctx.make_current()
            context.con.free()
            del context.con
            context._set_mujoco_context_and_buffers()
        context.vopt.sitegroup[:] = 0
        context.vopt.geomgroup[:] = 0
        context.vopt.geomgroup[1] = 1
        if self.opaque_transparent_geoms:
            for rgba in (model.geom_rgba, model.mat_rgba):
                alpha = rgba[:, 3]
                alpha[(alpha > 0) & (alpha < 1)] = 1

    def render_rgb(self):
        """Render video-only camera images without depth or state/calibration work."""
        sim = self.env.sim
        if sim._render_context_offscreen is None:
            with record_time(self.timings, "render_context_configure"):
                self._configure_rendering()
        images = {}
        for alias, camera in self.cameras.items():
            with record_time(self.timings, "video_camera_render"):
                rgb = sim.render(camera_name=camera, width=self.image_resolution,
                                 height=self.image_resolution, depth=False)
            images[f"observation.images.{alias}"] = np.ascontiguousarray(rgb[::-1], dtype=np.uint8)
        return images

    def _eef_state(self, world_from_base):
        """9D grip_site xyz + xyzw quaternion in the center-site frame, then finger joints."""
        sim = self.env.sim
        site_id = self.robot.eef_site_id["right"]
        world_from_eef = pose_matrix(sim.data.site_xpos[site_id], sim.data.site_xmat[site_id].reshape(3, 3))
        base_from_eef = np.linalg.inv(world_from_base) @ world_from_eef
        fingers = sim.data.qpos[self.robot._ref_gripper_joint_pos_indexes["right"]]
        return np.r_[base_from_eef[:3, 3], Rotation.from_matrix(base_from_eef[:3, :3]).as_quat(), fingers]

    def observe(self, *, render=True, segmentation=False):
        """Fresh calibrated RGB-D, 9D EEF state, and reversible base/world poses."""

        sim = self.env.sim
        world_from_base = self.get_base_transform()
        base_from_world = np.linalg.inv(world_from_base)
        state = self._eef_state(world_from_base)
        pose = np.r_[world_from_base[:3, 3], Rotation.from_matrix(world_from_base[:3, :3]).as_quat()]
        obs = {
            "observation.state": state.astype(np.float32),
            "observation.robot.base_pose_in_sim_world": pose.astype(np.float32),
            "observation.sim_world_from_base": world_from_base.astype(np.float32),
            "observation.base_from_sim_world": base_from_world.astype(np.float32),
            "task": (self._episode_meta or self.env.get_ep_meta())["lang"],
        }
        if not render:
            return obs
        if sim._render_context_offscreen is None:
            # Also support observation immediately after construction.
            with record_time(self.timings, "render_context_configure"):
                self._configure_rendering()
        for alias, camera in self.cameras.items():
            with record_time(self.timings, "camera_render"):
                rendered = sim.render(camera_name=camera, width=self.image_resolution,
                                      height=self.image_resolution, depth=self.use_depth)
            rgb = rendered[0] if self.use_depth else rendered
            obs[f"observation.images.{alias}"] = np.ascontiguousarray(rgb[::-1], dtype=np.uint8)
            K = camera_utils.get_camera_intrinsic_matrix(sim, camera, self.image_resolution, self.image_resolution)
            world_from_camera = camera_utils.get_camera_extrinsic_matrix(sim, camera)
            base_from_camera = base_from_world @ world_from_camera
            camera_from_base = np.linalg.inv(base_from_camera)
            transforms = {
                "sim_world_from_camera": world_from_camera,
                "camera_from_sim_world": np.linalg.inv(world_from_camera),
                "base_from_camera": base_from_camera,
                "camera_from_base": camera_from_base,
                "camera_from_world": camera_from_base,
                "camera_to_world": base_from_camera,
            }
            obs[f"observation.camera_intrinsics.{alias}"] = np.asarray(K, dtype=np.float32)
            for key, transform in transforms.items():
                obs[f"observation.{key}.{alias}"] = transform.astype(np.float32)
            extent = sim.model.stat.extent
            near, far = extent * sim.model.vis.map.znear, extent * sim.model.vis.map.zfar
            # MuJoCo clip planes, and the metric validity range shared by datasets and policies.
            obs[f"observation.camera_sim_depth_range.{alias}"] = np.array([near, far], dtype=np.float32)
            obs[f"observation.camera_depth_range.{alias}"] = np.array(
                [max(near, DEPTH_NEAR_M), min(far, DEPTH_FAR_M)], dtype=np.float32)
            if self.use_depth:
                zbuffer = rendered[1][::-1]
                depth = camera_utils.get_real_depth_map(sim, zbuffer)
                valid = np.isfinite(depth) & (zbuffer >= 0) & (zbuffer < 1)
                depth = np.where(valid, depth, 0).astype(np.float32)
                obs[f"observation.images.{alias}_depth"] = depth
            if segmentation:
                raw = sim.render(camera_name=camera, width=self.image_resolution,
                                 height=self.image_resolution, segmentation=True)[::-1]
                geom = np.where(raw[..., 0] == 5, raw[..., 1], -1).astype(np.int32)
                lookup, _ = self.get_instance_tables()
                instances = np.zeros_like(geom)
                valid = (geom >= 0) & (geom < len(lookup))
                instances[valid] = lookup[geom[valid]]
                obs[f"observation.instance_ids.{alias}"] = instances
        return obs

    get_observation = observe

    def get_instance_tables(self):
        """Fine-region IDs and parent metadata, covering every model geometry."""
        if self._instance_tables is not None:
            return self._instance_tables
        model = self.env.sim.model
        names = dict(getattr(self.env.model, "geom_ids_to_instances", {}))
        owners = {}
        for collection in (self.env.fixtures, self.env.objects):
            for owner in collection.values():
                owners[model.body_name2id(owner.root_body)] = owner.name
        members = {}
        for geom in range(model.ngeom):
            body = int(model.geom_bodyid[geom])
            name = names.get(geom)
            current = body
            while not name and current:
                name = owners.get(current)
                current = int(model.body_parentid[current])
            name = name or f"__body_{body}_{model.body_id2name(body) or 'world'}"
            members.setdefault(name, []).append(geom)
        lookup = np.zeros(model.ngeom, dtype=np.int32)
        instances = []
        for index, (name, geoms) in enumerate(sorted(members.items()), start=1):
            lookup[geoms] = index
            instances.append({"id": index, "instance_name": name, "label": name,
                              "geom_ids": geoms, "body_ids": np.unique(model.geom_bodyid[geoms]).tolist()})
        if len(instances) > np.iinfo(np.uint16).max:
            raise ValueError("Too many instances for uint16 masks")
        table = {"background_id": 0, "geom_to_instance": lookup.tolist(), "instances": instances}
        self._instance_tables = build_fine_instance_table(
            model, enrich_instances(table, self._episode_meta or self.env.get_ep_meta()))
        return self._instance_tables

    def export_scene(self):
        return {
            "task": self.env_name, "base_site": self.base_site,
            "world_frame": "robot_base_per_frame", "base_pose_frame": "sim_world",
            "eef_orientation": "grip_site", "quaternion": "xyzw",
            "camera_axes": "OpenCV", "cameras": self.cameras,
            "image_resolution": self.image_resolution, "fps": self.control_freq,
            "opaque_transparent_geoms": self.opaque_transparent_geoms,
            "native_arm_frame": self.arm_config["input_ref_frame"],
            "segmentation": dict(SEGMENTATION_CONTRACT),
            "versions": {p: version(p) for p in ("robocasa", "robosuite", "mujoco")},
        }

    def close(self):
        self.env.close()
