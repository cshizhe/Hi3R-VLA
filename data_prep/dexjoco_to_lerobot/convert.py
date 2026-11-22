"""Convert the raw DexJoCo demonstrations of one task to one LeRobot RGB-D dataset."""
import argparse
import json
from pathlib import Path
import shutil
import traceback

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tqdm import tqdm

from dexjoco_replay import list_demos, read_demo, replay_demo
from hi3r_vla.data.codecs.depth_video import DepthEncoding, encode_depth_video
from hi3r_vla.data.data_generation_schema.contract import DEPTH_ENCODE_MIN_M, DEPTH_ENCODE_MAX_M, pointact_camera_block
from hi3r_vla.data.data_generation_schema.segmasks import lmdb_key, open_lmdb, pack_segmasks
from hi3r_vla.robot_envs.dexjoco_utils.environments import DexJoCoEnv, SEGMENTATION_CONTRACT
from hi3r_vla.robot_envs.dexjoco_utils.tasks import (BASE_POSITION_SIM_WORLD, FPS, INSTRUCTIONS, LEFT_HAND_JOINTS,
                                                     RIGHT_HAND_JOINTS, TASKS, absolute_action_names,
                                                     delta_action_names, is_bimanual, proprio_dim, state_names,
                                                     task_cameras)

WORLD_FRAME = "dexjoco_base"


def contract(bimanual, skip_static_frames, extend_steps):
    return {
        "version": 1, "state_dim": proprio_dim(bimanual), "action_dim": proprio_dim(bimanual),
        "reference_frame": WORLD_FRAME,
        "reference_frame_definition": ("MuJoCo sim_world translated so that the robot base (single-arm) or the "
                                       "midpoint of both bases (bimanual) is the origin; same axes"),
        "base_position_sim_world": list(BASE_POSITION_SIM_WORLD),
        "state_names": state_names(bimanual), "action_names": delta_action_names(bimanual),
        "tcp": "Panda flange attachment_site, not the palm", "quaternion": "xyzw with qw >= 0",
        "action_rotation": "quaternion xyzw",
        "action_definition": ("delta: goal xyz minus the pre-action TCP xyz and R_goal * R_current^-1 in the "
                              "reference frame; hand values are absolute Allegro joint targets in radians"),
        "absolute_action": {
            "key": "action.absolute", "names": absolute_action_names(bimanual),
            "definition": ("the native DexJoCo target: TCP pose in the reference frame plus 16 hand joint "
                           "targets per arm; bimanual order [right7, left7, right16, left16] "
                           "(raw demo rows are [right23, left23])"),
        },
        "hand_joint_order": {"right": RIGHT_HAND_JOINTS, "left": LEFT_HAND_JOINTS},
        "observation_alignment": "pre_action",
        "static_frame_filter": ("leading rows identical to row 0 are executed but not recorded"
                                if skip_static_frames else False),
        "extend_steps": extend_steps,
        "episode_end": ("first successful step, within the rows plus at most extend_steps repeats of the last "
                        "row; a failed demo runs all of them"),
        "replay_drift": {
            "file": "replay_drift.json",
            "alignment": "pre-action replayed state t vs recorded state t",
            "metrics": {"tcp_pos_m": "max over arms", "tcp_rot_rad": "max over arms",
                        "hand_rad": "max abs over hand joints"},
        },
        "source_states_saved": "initial_only", "segmentation": SEGMENTATION_CONTRACT,
    }


def features(resolution, bimanual, cameras):
    motors = lambda names: {"dtype": "float32", "shape": (len(names),), "names": {"motors": names}}
    result = {
        "observation.state": motors(state_names(bimanual)),
        "action": motors(delta_action_names(bimanual)),
        "action.absolute": motors(absolute_action_names(bimanual)),
        "observation.robot.base_pose_in_sim_world": {"dtype": "float32", "shape": (7,)},
        "next.reward": {"dtype": "float32", "shape": (1,)},
    }
    for key in ("observation.success", "next.success", "episode.success", "next.done", "next.sim_done"):
        result[key] = {"dtype": "bool", "shape": (1,)}
    matrix = {"dtype": "float32", "shape": (4, 4), "names": ["row", "column"]}
    for name in ("sim_world_from_base", "base_from_sim_world"):
        result[f"observation.{name}"] = dict(matrix)
    for camera in cameras:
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


def write_episode_extras(root, output_id, replay):
    directory = root / "meta" / "extras" / f"episode_{output_id:06d}"
    directory.mkdir(parents=True)
    # Only the initial raw state is kept: it restores the scene through DexJoCoEnv.from_episode.
    np.save(directory / "initial_state.npy", replay.source.states[0].astype(np.float32), allow_pickle=False)
    write_json(directory / "instances.json", replay.instances)
    if replay.drift is not None:
        write_json(directory / "replay_drift.json", replay.drift)
    write_json(directory / "sim_scene.json", {
        **replay.scene, "initial_state_file": "initial_state.npy", "instances_file": "instances.json",
        "replay_drift_file": None if replay.drift is None else "replay_drift.json",
        "source_demo": str(replay.source.path), "source_demo_name": replay.source.name,
    })


def write_depth_metadata(root, resolution, fps, encoding, cameras, replay_contract):
    path = root / "meta" / "info.json"
    info = json.loads(path.read_text())
    for camera in cameras:
        video_info = encoding.feature_info(depth_unit="m")
        video_info.update({"video.height": resolution, "video.width": resolution,
                           "video.fps": fps, "video.channels": 1})
        info["features"][f"observation.images.{camera}_depth"] = {
            "dtype": "video", "shape": [resolution, resolution, 1],
            "names": ["height", "width", "channels"], "info": video_info}
    info["total_videos"] = len(list((root / "videos").rglob("*.mp4")))
    info["pointact_camera"] = pointact_camera_block(cameras, world_frame=WORLD_FRAME)
    info["dexjoco_replay"] = {**replay_contract, "depth_encoding": encoding.to_dict()}
    write_json(path, info)


def show_success(progress, outcomes, failed):
    """Show the success count and rate of converted demos in the progress bar."""
    successes = sum(bool(v["success"]) for v in outcomes)
    rate = f" ({successes / len(outcomes):.1%})" if outcomes else ""
    progress.set_postfix_str(f"success={successes}/{len(outcomes)}{rate}, errors={len(failed)}")


def convert(args):
    task = args.task
    if task not in TASKS:
        raise ValueError(f"Unknown DexJoCo task: {task}")
    bimanual = is_bimanual(task)
    cameras = list(task_cameras(task))
    task_root = (args.input_root / task).expanduser().resolve()
    final = args.output_root.expanduser().resolve()
    partial = final.with_name(f".{final.name}.partial")
    staging = final.with_name(f".{final.name}.depth-staging")
    for path in (final, partial, staging):
        if path == task_root or path in task_root.parents:
            raise ValueError("Output must not contain or replace the raw demos")
        if path.exists():
            raise FileExistsError(f"Output/work directory exists: {path}; choose a new output path")
    if args.resolution < 1:
        raise ValueError("--resolution must be positive")
    demos = list_demos(task_root, args.demos, args.max_demos)
    final.parent.mkdir(parents=True, exist_ok=True)
    replay_contract = contract(bimanual, args.skip_static_frames, args.extend_steps)
    encoding = DepthEncoding(depth_min=DEPTH_ENCODE_MIN_M, depth_max=DEPTH_ENCODE_MAX_M)
    env = dataset = mask_env = None
    outcomes, written, failed = [], [], []
    env_kwargs = dict(seed=args.seed, image_resolution=args.resolution, use_depth=True)
    try:
        env = DexJoCoEnv(task, **env_kwargs)
        dataset = LeRobotDataset.create(repo_id=args.repo_id or task, root=partial, fps=FPS,
                                        robot_type="bimanual_panda_allegro" if bimanual else "panda_allegro",
                                        features=features(args.resolution, bimanual, cameras),
                                        image_writer_threads=args.image_writer_threads)
        (partial / "segmasks").mkdir()
        mask_env = open_lmdb(partial / "segmasks", readonly=False)
        progress = tqdm(demos, desc=task, unit="demo")
        for demo in progress:
            # Only reading and replay are isolated; a writer error leaves the dataset half-written.
            try:
                source = read_demo(demo)
                replay = replay_demo(env, source, extend_steps=args.extend_steps,
                                     skip_static_frames=args.skip_static_frames)
            except Exception as exc:
                trace = traceback.format_exc()
                print(f"{task}: demo {demo.name} failed:\n{trace}", flush=True)
                failed.append({"source_demo": demo.name, "error": f"{type(exc).__name__}: {exc}", "traceback": trace})
                # Never restore later demos into a wrapper left in an unknown state.
                env.close()
                env = None
                env = DexJoCoEnv(task, **env_kwargs)
                show_success(progress, outcomes, failed)
                continue
            written.append(demo.name)
            output_id = int(dataset.meta.total_episodes)
            for frame in replay.frames:
                dataset.add_frame(frame, task=INSTRUCTIONS[task])
            dataset.save_episode()
            # Stage depth outside the dataset while LeRobot counts RGB videos.
            for camera in cameras:
                relative = dataset.meta.get_video_file_path(output_id, f"observation.images.{camera}_depth")
                encode_depth_video(replay.depth[camera], staging / relative, fps=FPS, encoding=encoding,
                                   input_unit="m")
            with mask_env.begin(write=True) as txn:
                for frame_id, masks in enumerate(replay.masks):
                    txn.put(lmdb_key(output_id, frame_id), pack_segmasks(masks))
            write_episode_extras(partial, output_id, replay)
            outcomes.append({**replay.outcome, "output_episode_id": output_id, "task": task})
            show_success(progress, outcomes, failed)
            del source, replay
        if not written:
            raise RuntimeError(f"{task}: no demo was converted")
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
        with (extras / "failed_episodes.jsonl").open("w") as stream:
            for record in failed:
                stream.write(json.dumps(record) + "\n")
        if failed:
            print(f"{task}: {len(failed)} of {len(demos)} demos failed", flush=True)
        write_json(extras / "provenance.json", {
            # Indexed by output episode ID.
            "source_root": str(task_root), "source_demo_names": written,
            "failed_source_demo_names": [record["source_demo"] for record in failed], "task": task,
            "instruction": INSTRUCTIONS[task], "fps": FPS, "seed": args.seed, "resolution": args.resolution,
            "extend_steps": args.extend_steps, "skip_static_frames": args.skip_static_frames,
            "contract": replay_contract,
        })
        write_depth_metadata(partial, args.resolution, FPS, encoding, cameras, replay_contract)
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
    result.add_argument("--task", required=True, choices=TASKS)
    result.add_argument("--input-root", type=Path, default=Path("robot_data/dexjoco/raw/dexjoco_raw_datasets"),
                        help="Folder holding one sub-folder of raw demos per task")
    result.add_argument("--output-root", type=Path, required=True)
    result.add_argument("--demos", nargs="+", help="raw demo folder names; default: every demo of the task")
    result.add_argument("--max-demos", type=int)
    result.add_argument("--repo-id")
    result.add_argument("--resolution", type=int, default=256)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--extend-steps", type=int, default=60,
                        help=("repeat the last action up to this many extra steps (upstream replay "
                              "--extend_steps); the replay stops at the first successful step"))
    result.add_argument("--skip-static-frames", action=argparse.BooleanOptionalAction, default=True,
                        help=("Execute but do not record the leading rows that equal the first action "
                              "(home pose) before teleoperation starts; later static rows are kept."))
    result.add_argument("--image-writer-threads", type=int, default=8)
    return result


if __name__ == "__main__":
    convert(parser().parse_args())
