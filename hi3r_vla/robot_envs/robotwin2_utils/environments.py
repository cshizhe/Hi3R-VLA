"""RoboTwin 2.0 (SAPIEN 3, Aloha-AgileX) boundary with world-frame observations.

The dataset ``world`` is the SAPIEN world frame (z up, table top at 0.74 m, robot base at
(0, -0.65, 0) rotated 90 degrees about z); nothing is re-expressed in a robot frame. Transforms are
destination_from_source. RGB, metric depth and instance ids come from the upstream SAPIEN cameras'
``Color``, ``Position`` and ``Segmentation`` textures; calibration from ``get_intrinsic_matrix`` (OpenCV)
and ``get_extrinsic_matrix`` (world to OpenCV camera, 3x4).

RoboTwin resolves ``./assets``, ``./env_cfg`` and ``./data`` against its own root, so the checkout
named by ``ROBOTWIN2_SRC`` (default: ``RoboTwin`` next to this repository) is put on ``sys.path`` and made the working directory the first time a task
is built. Callers resolve their own paths to absolute first.

Upstream API used (RoboTwin ``main``, 2026-09): ``Base_Task._init_task_env_(**kwargs)`` through each
task's ``setup_demo``; ``play_once`` / ``check_success`` / ``plan_success`` / ``planned_joints_legal``;
``take_action(action, action_type)`` with ``eval_success``, ``take_action_cnt`` and ``step_lim``
(``eval_mode`` only); ``set_instruction`` / ``get_instruction``; ``close_env``; ``_update_render``;
``Camera.left_camera`` / ``right_camera`` / ``static_camera_list`` / ``static_camera_name``;
``Robot.get_*_arm_jointState`` (drive targets + gripper) and ``get_*_ee_pose`` (``[xyz, wxyz]``).
"""
import atexit
import functools
import importlib
import os
import random
import shutil
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from hi3r_vla.data.data_generation_schema.contract import DEPTH_FAR_M, DEPTH_NEAR_M
from hi3r_vla.utils.timing import record_time
from .actions import dataset_to_ee, dataset_to_qpos, qpos_to_dataset
from .tasks import (CAMERAS, EMBODIMENT, FPS, INSTRUCTION_TYPES, ROBOT_BASE_POSITION_SIM_WORLD,
                    ROBOT_BASE_QUAT_XYZW_SIM_WORLD, SAVE_FREQ, TASK_CONFIGS, TASK_STEP_LIMITS, WORLD_FRAME,
                    action_names, state_names)

SEGMENTATION_CONTRACT = {
    "schema_version": 1,
    "mask_level": "entity_group",
    "mask_dtype": "uint16",
    "background_id": 0,
    "metadata_file": "instances.json",
    "labels": ["robot", "table", "wall", "object"],
}
ROBOTWIN_ROOT_VARIABLE = "ROBOTWIN2_SRC"
# RoboTwin checked out next to this repository; same default as the shell and Slurm scripts.
ROBOTWIN_ROOT_DEFAULT = Path(__file__).resolve().parents[3].parent / "RoboTwin"
_UPSTREAM = {}
# Some scenes with a pure-black target box lose the Vulkan device on A100 (ErrorDeviceLost).
NEAR_BLACK = (0.01, 0.01, 0.01)
# Pure-black texels in a texture do the same, or freeze the renderer (Xid 109); they are loaded as this uint8 value.
NEAR_BLACK_TEXEL = 1


def robotwin_root():
    root = Path(os.environ.get(ROBOTWIN_ROOT_VARIABLE) or ROBOTWIN_ROOT_DEFAULT).expanduser().resolve()
    if not (root / "envs" / "_base_task.py").is_file():
        raise FileNotFoundError(f"{root} is not a RoboTwin checkout (envs/_base_task.py missing)")
    return root


def upstream():
    """Import RoboTwin once: put its root on ``sys.path``, chdir there, return its modules."""
    if not _UPSTREAM:
        root = robotwin_root()
        for path in (root, root / "description" / "utils"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        os.chdir(root)
        import sapien
        envs = importlib.import_module("envs")
        instructions = importlib.import_module("generate_episode_instructions")
        _UPSTREAM.update(root=root, sapien=sapien, envs=envs,
                         generate_episode_descriptions=instructions.generate_episode_descriptions,
                         UnStableError=importlib.import_module("envs.utils.create_actor").UnStableError)
    return _UPSTREAM


def load_task_args(task, task_config, *, eval_mode):
    """The ``setup_demo`` kwargs upstream's ``collect_data.py`` / ``eval_policy_xpolicylab.py`` build
    from ``env_cfg/task_config/<task_config>.yml``, minus the per-reset ``seed`` / ``now_ep_num`` /
    ``need_plan``. Depth and segmentation stay off: the wrapper reads the textures itself."""
    if task not in TASK_STEP_LIMITS:
        raise ValueError(f"Unknown RoboTwin task: {task}")
    if task_config not in TASK_CONFIGS:
        raise ValueError(f"Unknown RoboTwin task config: {task_config}")
    configs = upstream()["root"] / "env_cfg" / "task_config"
    args = yaml.safe_load((configs / f"{task_config}.yml").read_text(encoding="utf-8"))
    embodiments = yaml.safe_load((configs / "_embodiment_config.yml").read_text(encoding="utf-8"))
    cameras = yaml.safe_load((configs / "_camera_config.yml").read_text(encoding="utf-8"))
    embodiment = args["embodiment"]
    if embodiment != [EMBODIMENT]:
        raise ValueError(f"{task_config}.yml selects embodiment {embodiment}; the wrapper supports [{EMBODIMENT}]")
    robot_file = embodiments[EMBODIMENT]["file_path"]
    robot_config = yaml.safe_load((Path(robot_file) / "config.yml").read_text(encoding="utf-8"))
    head = cameras[args["camera"]["head_camera_type"]]
    args.update(task_name=task, task_config=task_config, left_robot_file=robot_file, right_robot_file=robot_file,
                dual_arm_embodied=True, left_embodiment_config=robot_config, right_embodiment_config=robot_config,
                head_camera_h=head["h"], head_camera_w=head["w"], embodiment_name=EMBODIMENT,
                render_freq=0, eval_mode=eval_mode, save_data=False, eval_video_save_dir=None)
    args["data_type"] = {**args["data_type"], "rgb": True, "qpos": True, "endpose": True, "depth": False,
                         "pointcloud": False, "mesh_segmentation": False, "actor_segmentation": False,
                         "third_view": False}
    return args


def _avoid_pure_black(module):
    """Render pure-black boxes built by the RoboTwin task ``module`` as ``NEAR_BLACK``.

    The task's colour table is local to ``load_actors``, so the creators it imported are wrapped instead.
    """
    def wrap(create):
        @functools.wraps(create)
        def wrapped(*args, **kwargs):
            color = kwargs.get("color")
            if color is not None and not any(color[:3]):
                kwargs["color"] = NEAR_BLACK
            return create(*args, **kwargs)
        return wrapped

    for name in ("create_box", "create_visual_box"):
        create = getattr(module, name)
        if not hasattr(create, "__wrapped__"):  # a wrapper is rebuilt after an episode error
            setattr(module, name, wrap(create))


def _lift_black_texels():
    """Make ``sapien.render.RenderTexture2D(filename)`` load a copy of an RGB(A) image whose pure-black
    texels (all colour channels 0) are raised to ``NEAR_BLACK_TEXEL``; other images load unchanged.

    RoboTwin builds the randomized wall and table materials this way (``envs/utils/create_actor.py``). On
    A100, scenes whose background texture has pure-black texels occasionally freeze the ray tracer in the
    OIDN denoiser or lose the Vulkan device; textures whose darkest texels are 1..3 do not. The copies live
    in a per-process temporary directory.
    """
    render = upstream()["sapien"].render
    if getattr(render.RenderTexture2D, "lifts_black_texels", False):
        return
    lifted = {}  # source path -> path to load
    directory = None

    def lift(path):
        nonlocal directory
        path = os.fspath(path)
        if path not in lifted:
            lifted[path] = path
            image = Image.open(path)
            if image.mode in ("RGB", "RGBA"):
                pixels = np.array(image)
                black = (pixels[..., :3] == 0).all(-1)
                if black.any():
                    if directory is None:
                        directory = tempfile.mkdtemp(prefix="robotwin2-textures-")
                        atexit.register(shutil.rmtree, directory, ignore_errors=True)
                    pixels[black, :3] = NEAR_BLACK_TEXEL
                    lifted[path] = os.path.join(directory, f"{len(lifted)}_{Path(path).name}")
                    Image.fromarray(pixels).save(lifted[path])
        return lifted[path]

    class RenderTexture2D(render.RenderTexture2D):
        lifts_black_texels = True

        def __init__(self, source, *args, **kwargs):
            if isinstance(source, (str, os.PathLike)):
                source = lift(source)
            super().__init__(source, *args, **kwargs)

    render.RenderTexture2D = RenderTexture2D


def _print_without_step_counter(*args, **kwargs):
    """``print`` for ``envs._base_task`` that drops the per-step counter of ``take_action``.

    The counter has ANSI colours and no newline, so job logs cut its escape sequences and corrupt terminals.
    """
    if not (args and str(args[0]).startswith("step: ")):
        print(*args, **kwargs)


def pose_matrix(position, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


class RoboTwin2Env:
    """One RoboTwin task with world-frame observations and arm-major dataset actions."""

    def __init__(self, task, *, task_config="demo_clean", eval_mode, use_depth=True, action_type="qpos", timings=None):
        """``eval_mode`` follows upstream: True loads ``step_lim`` (evaluation, unseen background textures
        under randomization); False is the data-collection setting, where ``take_action`` has no step limit.
        ``action_type`` selects how ``step_dataset_action`` executes a 28-D dataset action: ``"qpos"`` sends
        the joint and gripper part to ``take_action(action_type="qpos")``, ``"ee"`` the EEF pose and gripper
        part to ``take_action(action_type="ee")`` (planned by the embodiment planner)."""
        if action_type not in ("qpos", "ee"):
            raise ValueError(f"Unknown action type: {action_type}")
        self.task_name, self.task_config, self.eval_mode = task, task_config, bool(eval_mode)
        self.action_type, self.use_depth, self.timings = action_type, use_depth, timings
        self.args = load_task_args(task, task_config, eval_mode=self.eval_mode)
        self.max_episode_steps = TASK_STEP_LIMITS[task]
        self.control_freq = FPS
        self.cameras = dict(CAMERAS)
        upstream()  # puts the checkout on sys.path and makes it the working directory
        _lift_black_texels()
        module = importlib.import_module(f"envs.{task}")
        _avoid_pure_black(module)
        importlib.import_module("envs._base_task").print = _print_without_step_counter
        self.task = getattr(module, task)()
        self._cameras = {}
        self._instance_tables = None
        self._instruction = None
        self.episode_seed = None
        self._open = False

    @property
    def camera_names(self):
        return tuple(self.cameras)

    # ------------------------------------------------------------------ episodes
    def reset_simulator(self, seed, *, need_plan=True):
        """Build the scene of ``seed`` (``setup_demo``); raises upstream's ``UnStableError`` when the
        sampled objects do not settle. ``need_plan`` only affects the scripted expert (``play_once``):
        False makes it replay joint paths set beforehand through ``task.set_path_lst``; actions sent through
        ``take_action`` never use it."""
        self.close_scene()
        with record_time(self.timings, "environment_reset"):
            self.task.setup_demo(now_ep_num=0, seed=int(seed), is_test=True, need_plan=need_plan, **self.args)
        self._open = True
        self.episode_seed = int(seed)
        self._instance_tables = None
        self._instruction = None
        cameras = self.task.cameras
        static = dict(zip(cameras.static_camera_name, cameras.static_camera_list))
        self._cameras = {"head": static["head_camera"], "wrist_left": cameras.left_camera,
                         "wrist_right": cameras.right_camera}
        self._cameras = {alias: self._cameras[alias] for alias in self.cameras}

    def play_expert(self):
        """Run the scripted expert on the current scene (``play_once``). ``success`` is the data-collection
        criterion (plan found, task solved, planned joints within limits); evaluation's expert check uses
        ``plan_success and check_success`` only, as upstream."""
        task = self.task
        with record_time(self.timings, "expert_play"):
            info = task.play_once()
        joints_ok, excess = task.planned_joints_legal()
        plan_success, solved = bool(task.plan_success), bool(task.check_success())
        return {"info": info if isinstance(info, dict) else {}, "plan_success": plan_success,
                "check_success": solved, "joints_legal": bool(joints_ok), "joint_excess": float(excess),
                "expert_ok": plan_success and solved, "success": plan_success and solved and bool(joints_ok)}

    def instructions(self, info, seed, count=100):
        """Upstream's seen/unseen instruction lists for an episode: the task templates filled with the
        expert run's ``info["info"]`` placeholders, ``count`` per type, deterministic in ``seed``."""
        generated = upstream()["generate_episode_descriptions"](
            self.task_name, [dict(info.get("info", {}))], int(count), seed=int(seed))
        result = dict(generated[0]) if generated else {}
        fallback = [self.task_name.replace("_", " ")]
        return {kind: list(result.get(kind) or fallback) for kind in INSTRUCTION_TYPES}

    def pick_instruction(self, info, seed, instruction_type, count=100):
        """The instruction upstream's evaluation gives a trial: ``random.Random(f"{seed}:select")`` over the
        ``count`` generated candidates of ``instruction_type``."""
        candidates = self.instructions(info, seed, count)[instruction_type]
        return random.Random(f"{int(seed)}:select").choice(candidates)

    def set_instruction(self, text):
        self._instruction = str(text)
        self.task.set_instruction(instruction=self._instruction)

    # ------------------------------------------------------------------ state
    def state(self):
        """28-D dataset vector: per arm ``[EEF xyz, xyzw, gripper, joint0..5]`` (drive targets), left then right."""
        robot = self.task.robot
        qpos = robot.get_left_arm_jointState() + robot.get_right_arm_jointState()
        return qpos_to_dataset(qpos, robot.get_left_ee_pose(), robot.get_right_ee_pose())

    def _calibration(self, camera):
        """OpenCV intrinsics and ``camera_from_world`` (4x4) of a SAPIEN camera, plus its clip planes."""
        camera_from_world = np.eye(4)
        camera_from_world[:3, :4] = np.asarray(camera.get_extrinsic_matrix(), dtype=np.float64)
        near = float(getattr(camera, "near", 0.1))
        far = float(getattr(camera, "far", 100.0))
        return np.asarray(camera.get_intrinsic_matrix(), dtype=np.float64), camera_from_world, (near, far)

    def _pictures(self, camera, depth, segmentation):
        """Fetch the ``Color`` (uint8 RGB), ``Position`` z-depth (metres, 0 = no hit) and entity-id pictures."""
        camera.take_picture()
        color = np.asarray(camera.get_picture("Color"))
        rgb = (color[..., :3] * 255.0).clip(0, 255).astype(np.uint8)
        depth_image = instance_ids = None
        if depth:
            position = np.asarray(camera.get_picture("Position"))
            # The fourth channel is >= 1 where the ray hit nothing (upstream's point-cloud validity test).
            z = -position[..., 2].astype(np.float32)
            valid = (position[..., 3] < 1) & np.isfinite(z) & (z > 0)
            depth_image = np.where(valid, z, 0.0).astype(np.float32)
        if segmentation:
            labels = np.asarray(camera.get_picture("Segmentation"))
            instance_ids = self._instance_ids(labels[..., 1].astype(np.int64))
        return rgb, depth_image, instance_ids

    def render_rgb(self):
        """Video-only camera images without depth or calibration work."""
        self.task._update_render()
        images = {}
        for alias, camera in self._cameras.items():
            with record_time(self.timings, "video_camera_render"):
                images[f"observation.images.{alias}"] = self._pictures(camera, False, False)[0]
        return images

    def observe(self, *, render=True, segmentation=False):
        """World-frame state and calibrated RGB-D of the current simulation state, instance ids on request."""
        base_pose = np.r_[ROBOT_BASE_POSITION_SIM_WORLD, ROBOT_BASE_QUAT_XYZW_SIM_WORLD].astype(np.float32)
        obs = {"observation.state": self.state().astype(np.float32),
               "observation.robot.base_pose_in_sim_world": base_pose,
               "task": self._instruction or self.task_name.replace("_", " ")}
        if not render:
            return obs
        # Re-pose the wrist cameras and sync the renderer, as upstream's get_obs does.
        self.task._update_render()
        for alias, camera in self._cameras.items():
            intrinsics, camera_from_world, (near, far) = self._calibration(camera)
            obs[f"observation.camera_intrinsics.{alias}"] = intrinsics.astype(np.float32)
            obs[f"observation.camera_from_world.{alias}"] = camera_from_world.astype(np.float32)
            obs[f"observation.camera_to_world.{alias}"] = np.linalg.inv(camera_from_world).astype(np.float32)
            obs[f"observation.camera_sim_depth_range.{alias}"] = np.array([near, far], dtype=np.float32)
            obs[f"observation.camera_depth_range.{alias}"] = np.array(
                [max(near, DEPTH_NEAR_M), min(far, DEPTH_FAR_M)], dtype=np.float32)
            with record_time(self.timings, "camera_render"):
                rgb, depth, instance_ids = self._pictures(camera, self.use_depth, segmentation)
            obs[f"observation.images.{alias}"] = rgb
            if depth is not None:
                obs[f"observation.images.{alias}_depth"] = depth
            if instance_ids is not None:
                obs[f"observation.instance_ids.{alias}"] = instance_ids
        return obs

    get_observation = observe

    # ------------------------------------------------------------------ segmentation
    def get_instance_tables(self):
        """Entity id -> merged instance id. Every link of the robot articulation is one ``robot`` instance,
        the table and the wall one instance each, every other articulation or rendered entity one ``object``
        instance (the SAPIEN entity's ``per_scene_id`` is the ``Segmentation`` picture's second channel).
        Ground, cameras and lights have no render body and stay 0."""
        if self._instance_tables is not None:
            return self._instance_tables
        sapien = upstream()["sapien"]
        scene, robot = self.task.scene, self.task.robot
        robot_ids = {link.entity.per_scene_id for arm in (robot.left_entity, robot.right_entity)
                     for link in arm.get_links()}
        instances, lookup = [], {}

        def add(name, label, entity_ids, **extra):
            record = {"id": len(instances) + 1, "instance_name": name, "label": label,
                      "entity_ids": sorted(int(i) for i in entity_ids), **extra}
            for entity_id in entity_ids:
                lookup[int(entity_id)] = record["id"]
            instances.append(record)

        add("robot", "robot", robot_ids, robot_sides=["left", "right"])
        for articulation in scene.get_all_articulations():
            ids = {link.entity.per_scene_id for link in articulation.get_links()}
            if ids & robot_ids:
                continue
            add(articulation.get_name() or f"articulation_{min(ids)}", "object", ids)
        for entity in scene.entities:
            entity_id = entity.per_scene_id
            if entity_id in lookup or entity.find_component_by_type(sapien.render.RenderBodyComponent) is None:
                continue
            name = entity.get_name()
            if name in ("", "ground"):
                continue
            label = name if name in ("table", "wall") else "object"
            add(name, label, {entity_id})
        self._instance_tables = (lookup, {**SEGMENTATION_CONTRACT, "instances": instances})
        return self._instance_tables

    def _instance_ids(self, entity_ids):
        lookup, _ = self.get_instance_tables()
        table = np.zeros(max(list(lookup) + [0]) + 1, dtype=np.int32)
        for entity_id, instance_id in lookup.items():
            table[entity_id] = instance_id
        clipped = np.clip(entity_ids, 0, len(table) - 1)
        return np.where(entity_ids < len(table), table[clipped], 0).astype(np.int32)

    # ------------------------------------------------------------------ control
    def step_dataset_action(self, action, *, render=True):
        """Execute one 28-D dataset action through ``take_action``: a TOPP-planned joint
        motion (``qpos``) or a planner motion to the EEF pose (``ee``); ``check_success`` runs after every
        simulation step inside. Returns ``(obs | None, reward, done, info)``."""
        action = np.asarray(action, dtype=np.float64)
        with record_time(self.timings, "simulation_step"):
            if self.action_type == "qpos":
                self.task.take_action(dataset_to_qpos(action), action_type="qpos")
            else:
                self.task.take_action(dataset_to_ee(action), action_type="ee")
        status = self.status()
        return (self.observe() if render else None), 0.0, status["terminated"], status

    def status(self):
        """``success`` from ``check_success`` (or the sticky ``eval_success`` set by ``take_action``);
        ``terminated`` also covers the ``take_action`` step limit."""
        task = self.task
        success = bool(getattr(task, "eval_success", False) or task.check_success())
        steps = int(getattr(task, "take_action_cnt", 0))
        limit = task.step_lim if task.step_lim is not None else self.max_episode_steps
        return {"success": success, "terminated": success or steps >= int(limit), "steps": steps}

    # ------------------------------------------------------------------ metadata
    def export_scene(self):
        return {
            "task": self.task_name, "task_config": self.task_config, "embodiment": EMBODIMENT,
            "seed": self.episode_seed, "eval_mode": self.eval_mode, "world_frame": WORLD_FRAME,
            "robot_base_pose_sim_world": {"position": list(ROBOT_BASE_POSITION_SIM_WORLD),
                                          "quaternion_xyzw": list(ROBOT_BASE_QUAT_XYZW_SIM_WORLD)},
            "quaternion": "xyzw", "sim_quaternion": "wxyz (RoboTwin arrays)",
            "eef": "robot.get_*_ee_pose: EE link rotated by global_trans_matrix @ delta_matrix, offset gripper_bias - 0.12 m",
            "camera_axes": "OpenCV", "cameras": self.cameras, "fps": self.control_freq, "sim_dt": 1.0 / 250.0,
            "save_freq": SAVE_FREQ, "state_names": state_names(), "action_names": action_names(),
            "step_limit": self.max_episode_steps, "segmentation": dict(SEGMENTATION_CONTRACT),
            "versions": {p: version(p) for p in ("sapien", "mplib")},
        }

    def close_scene(self, clear_cache=False):
        if self._open:
            self.task.close_env(clear_cache=clear_cache)
            self._open = False
            self._cameras = {}

    def close(self):
        self.close_scene(clear_cache=True)
