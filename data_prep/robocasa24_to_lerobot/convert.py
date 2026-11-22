"""Convert original RoboCasa-24 HDF5 demonstrations to one LeRobot RGB-D task dataset."""
import argparse
import gzip
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tqdm import tqdm

from robocasa24_replay import episode_names, read_metadata, read_episode, replay_episode
from hi3r_vla.data.codecs.depth_video import DepthEncoding, encode_depth_video
from hi3r_vla.data.data_generation_schema.contract import DEPTH_ENCODE_MIN_M, DEPTH_ENCODE_MAX_M, pointact_camera_block
from hi3r_vla.data.data_generation_schema.segmasks import lmdb_key, open_lmdb, pack_segmasks
from hi3r_vla.robot_envs.robocasa24_utils.tasks import CAMERAS, TASKS
from hi3r_vla.robot_envs.robocasa24_utils.segmentation import SEGMENTATION_CONTRACT
from hi3r_vla.robot_envs.robocasa24_utils.environments import RoboCasa24Env

STATE_NAMES = ["eef_x", "eef_y", "eef_z", "eef_qx", "eef_qy", "eef_qz", "eef_qw",
               "gripper_qpos_0", "gripper_qpos_1"]
ACTION_NAMES = ["dx", "dy", "dz", "dqx", "dqy", "dqz", "dqw", "gripper_close",
                "base_x", "base_y", "base_yaw", "torso", "control_mode"]
ABSOLUTE_ACTION_NAMES = ["goal_x", "goal_y", "goal_z", "goal_qx", "goal_qy", "goal_qz", "goal_qw",
                         *ACTION_NAMES[7:]]
ABSOLUTE_ACTION = {
    "key": "action.absolute", "names": ABSOLUTE_ACTION_NAMES,
    "definition": ("delta OSC goal in 'achieved' mode: grip_site pose before the action plus the "
                   "scaled delta; metres and xyzw quaternion in the same per-frame center-site frame "
                   "as observation.state; gripper/base/torso/mode copied from action"),
}
NOOP_FILTER = ("skip before step and recording when max |native arm xyz/rotvec, base, torso| < 1e-4 "
               "and the gripper command equals the last executed one; the first action is kept")
CONTRACT = {
    "version": 2, "state_dim": 9, "action_dim": 13,
    "reference_frame": "robot_base_per_frame", "state_names": STATE_NAMES,
    "action_names": ACTION_NAMES, "action_rotation": "quaternion_encoded_controller_input_xyzw",
    "action_scaling": "source OSC input units; spatial conversion performed after controller scaling",
    "gripper": "signed_close: -1=open, +1=close", "control_mode": "positive=base, otherwise=arm",
    "mobile_xy": "center-site axes; original PandaMobile y/x channels reordered to x/y",
    "observation_alignment": "pre_action", "noop_filter": NOOP_FILTER, "settling_steps": 0,
    "absolute_action": ABSOLUTE_ACTION,
    "replay_drift": {
        "file": "replay_drift.json", "replay_mode": "actions",
        "alignment": "pre-action state t vs recorded state t; terminal post-step state vs state T if recorded",
        "metrics": {"eef_pos_m": "grip_site position, own center-site frame",
                    "eef_rot_rad": "grip_site orientation, own center-site frame",
                    "base_pos_m": "center site position, sim_world", "base_rot_rad": "center site orientation, sim_world",
                    "gripper_qpos_m": "max abs finger joint", "object_pos_m": "max over free-joint objects",
                    "object_rot_rad": "max over free-joint objects",
                    "fixture_hinge_rad": "max abs over non-robot hinge joints",
                    "fixture_slide_m": "max abs over non-robot slide joints"},
    },
    "source_states_saved": "initial_only", "native_actions_saved": False,
    "segmentation": SEGMENTATION_CONTRACT,
}


def features(resolution):
    result = {
        "observation.state": {"dtype": "float32", "shape": (9,), "names": {"state": STATE_NAMES}},
        "action": {"dtype": "float32", "shape": (13,), "names": {"action": ACTION_NAMES}},
        "action.absolute": {"dtype": "float32", "shape": (13,), "names": {"action": ABSOLUTE_ACTION_NAMES}},
        "observation.robot.base_pose_in_sim_world": {"dtype": "float32", "shape": (7,)},
        "next.reward": {"dtype": "float32", "shape": (1,)},
    }
    for key in ("observation.success", "observation.success_valid", "next.success", "next.success_valid",
                "episode.success", "episode.success_valid", "next.done", "next.sim_done",
                "next.sim_done_valid", "next.reward_valid"):
        result[key] = {"dtype": "bool", "shape": (1,)}
    matrix = {"dtype": "float32", "shape": (4, 4), "names": ["row", "column"]}
    for name in ("sim_world_from_base", "base_from_sim_world"):
        result[f"observation.{name}"] = dict(matrix)
    for camera in CAMERAS:
        result[f"observation.images.{camera}"] = {
            "dtype": "video", "shape": (resolution, resolution, 3), "names": ["height", "width", "rgb"]}
        result[f"observation.camera_intrinsics.{camera}"] = {**matrix, "shape": (3, 3)}
        for name in ("camera_from_world", "camera_to_world", "camera_from_base", "base_from_camera",
                     "camera_from_sim_world", "sim_world_from_camera"):
            result[f"observation.{name}.{camera}"] = dict(matrix)
        for name in ("camera_depth_range", "camera_sim_depth_range"):
            result[f"observation.{name}.{camera}"] = {"dtype": "float32", "shape": (2,), "names": ["near_m", "far_m"]}
    return result


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=json_default) + "\n")


def write_episode_extras(root, output_id, replay, metadata, source_path):
    directory = root / "meta" / "extras" / f"episode_{output_id:06d}"
    directory.mkdir(parents=True)
    # Do not serialize ReplayEpisode.source wholesale: full actions/states are
    # transient conversion inputs and must not be duplicated in the output.
    np.save(directory / "initial_state.npy", replay.source.states[0], allow_pickle=False)
    with gzip.open(directory / "model.xml.gz", "wt") as stream:
        stream.write(replay.source.model_xml)
    write_json(directory / "env_metadata.json", metadata)
    write_json(directory / "ep_meta.json", replay.source.metadata)
    write_json(directory / "instances.json", replay.instances)
    if replay.drift is not None:
        write_json(directory / "replay_drift.json", replay.drift)
    write_json(directory / "sim_scene.json", {
        **replay.scene, "initial_state_file": "initial_state.npy", "model_xml_file": "model.xml.gz",
        "environment_metadata_file": "env_metadata.json", "episode_metadata_file": "ep_meta.json",
        "instances_file": "instances.json", "source_file": str(source_path),
        "replay_drift_file": None if replay.drift is None else "replay_drift.json",
        "source_episode_name": replay.source.name,
    })


def write_depth_metadata(root, resolution, fps, encoding, mode, contract):
    path = root / "meta" / "info.json"
    info = json.loads(path.read_text())
    for camera in CAMERAS:
        video_info = encoding.feature_info(depth_unit="m")
        video_info.update({"video.height": resolution, "video.width": resolution,
                           "video.fps": fps, "video.channels": 1})
        info["features"][f"observation.images.{camera}_depth"] = {
            "dtype": "video", "shape": [resolution, resolution, 1],
            "names": ["height", "width", "channels"], "info": video_info}
    info["total_videos"] = len(list((root / "videos").rglob("*.mp4")))
    info["pointact_camera"] = pointact_camera_block(CAMERAS, world_frame="robot_base_per_frame")
    info["robocasa24_replay"] = {**contract, "replay_mode": mode, "depth_encoding": encoding.to_dict()}
    write_json(path, info)


def convert(args):
    source_path = args.hdf5.expanduser().resolve()
    final = args.output_root.expanduser().resolve()
    partial = final.with_name(f".{final.name}.partial")
    staging = final.with_name(f".{final.name}.depth-staging")
    for path in (final, partial, staging):
        if path == source_path or path in source_path.parents:
            raise ValueError("Output must not contain or replace the source HDF5")
        if path.exists():
            raise FileExistsError(f"Output/work directory exists: {path}; choose a new output path")
    metadata = read_metadata(source_path)
    task = metadata["env_name"]
    if task not in TASKS:
        raise ValueError(f"Task is outside RoboCasa-24: {task}")
    with h5py.File(source_path, "r") as handle:
        names = episode_names(handle, args.filter_key, args.episodes, args.max_episodes)
    fps = int(metadata["env_kwargs"].get("control_freq", 20))
    if args.resolution < 1:
        raise ValueError("--resolution must be positive")
    final.parent.mkdir(parents=True, exist_ok=True)
    contract = {**CONTRACT, "noop_filter": NOOP_FILTER if args.noop_filter else False}
    encoding = DepthEncoding(depth_min=DEPTH_ENCODE_MIN_M, depth_max=DEPTH_ENCODE_MAX_M)
    env = dataset = mask_env = None
    outcomes = []
    try:
        env = RoboCasa24Env(task, env_metadata=metadata, seed=args.seed, image_resolution=args.resolution,
                           use_depth=True, opaque_transparent_geoms=args.opaque_transparent_geoms)
        dataset = LeRobotDataset.create(repo_id=args.repo_id or task, root=partial, fps=fps,
                                        robot_type="PandaOmron", features=features(args.resolution),
                                        image_writer_threads=args.image_writer_threads)
        (partial / "segmasks").mkdir()
        mask_env = open_lmdb(partial / "segmasks", readonly=False)
        with h5py.File(source_path, "r") as handle:
            for name in tqdm(names, desc=task, unit="episode"):
                source = read_episode(handle, name)
                replay = replay_episode(env, source, mode=args.replay_mode, noop_filter=args.noop_filter)
                output_id = int(dataset.meta.total_episodes)
                for frame in replay.frames:
                    dataset.add_frame(frame, task=source.metadata["lang"])
                dataset.save_episode()
                # Stage depth outside the dataset while LeRobot counts RGB videos.
                for camera in CAMERAS:
                    relative = dataset.meta.get_video_file_path(output_id, f"observation.images.{camera}_depth")
                    encode_depth_video(replay.depth[camera], staging / relative, fps=fps,
                                       encoding=encoding, input_unit="m")
                with mask_env.begin(write=True) as txn:
                    for frame_id, masks in enumerate(replay.masks):
                        txn.put(lmdb_key(output_id, frame_id), pack_segmasks(masks))
                write_episode_extras(partial, output_id, replay, metadata, source_path)
                outcomes.append({**replay.outcome, "output_episode_id": output_id, "task": task})
                del source, replay
        dataset.stop_image_writer()
        dataset = None
        mask_env.sync()
        mask_env.close()
        mask_env = None
        env.close()
        env = None
        for path in staging.rglob("*.mp4"):
            destination = partial / path.relative_to(staging)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(destination))
        shutil.rmtree(staging)
        extras = partial / "meta" / "extras"
        with (extras / "episode_outcomes.jsonl").open("w") as stream:
            for outcome in outcomes:
                stream.write(json.dumps(outcome, default=json_default) + "\n")
        write_json(extras / "successful_episode_ids.json", [v["output_episode_id"] for v in outcomes if v["success"]])
        write_json(extras / "provenance.json", {
            "source_file": str(source_path), "source_episode_names": names, "filter_key": args.filter_key,
            "task": task, "fps": fps, "seed": args.seed, "resolution": args.resolution,
            "replay_mode": args.replay_mode, "noop_filter": args.noop_filter, "contract": contract,
        })
        write_depth_metadata(partial, args.resolution, fps, encoding, args.replay_mode, contract)
        shutil.copyfile(Path(__file__).with_name("README.md"), partial / "README-layout.md")
        partial.rename(final)
        return final
    finally:
        if dataset is not None:
            dataset.stop_image_writer()
        if mask_env is not None:
            mask_env.close()
        if env is not None:
            env.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--hdf5", type=Path, required=True)
    result.add_argument("--output-root", type=Path, required=True)
    result.add_argument("--filter-key", default="50_demos", help="HDF5 mask name, or all")
    result.add_argument("--episodes", type=int, nargs="+", help="original demo suffix IDs, not output row indices")
    result.add_argument("--max-episodes", type=int)
    result.add_argument(
        "--replay-mode", choices=("states", "actions"), default="actions",
        help=("How observations are generated. 'states': restore each recorded HDF5 "
              "simulator state and render its pre-action observation without stepping physics; "
              "rewards and simulator-done labels are unavailable, and final post-action success "
              "is unknown unless a terminal state is recorded. 'actions' (default): restore only the "
              "initial state, then execute converted actions through the wrapper, rendering "
              "before each action and recording actual post-step outcomes; the trajectory can "
              "diverge from the recording. Neither mode saves the full simulator-state sequence."),
    )
    result.add_argument(
        "--noop-filter", action=argparse.BooleanOptionalAction, default=True,
        help=("Skip no-op source actions before stepping or recording: zero arm/base/torso motion "
              "(max abs < 1e-4) with the gripper command of the last executed action. Enabled by "
              "default; skipped source IDs are listed in episode_outcomes.jsonl."),
    )
    result.add_argument("--repo-id")
    result.add_argument("--resolution", type=int, default=256)
    result.add_argument("--seed", type=int, default=7)
    result.add_argument("--image-writer-threads", type=int, default=4)
    result.add_argument(
        "--opaque-transparent-geoms", action=argparse.BooleanOptionalAction, default=True,
        help=("Make partially transparent geometry and materials fully opaque for rendering "
              "(set alpha values strictly between 0 and 1 to 1). For example, glass may hide "
              "objects behind it instead of remaining see-through. This changes the appearance "
              "and can affect RGB/depth/mask visibility; the choice is recorded in episode "
              "metadata. Fully invisible geometry (alpha=0) stays invisible, and collision-only "
              "geometry is not enabled. Enabled by default; use --no-opaque-transparent-geoms "
              "to preserve the original transparency."),
    )
    return result


if __name__ == "__main__":
    convert(parser().parse_args())
