"""Convert one released DexSuite dataset (LeRobot v3.0) to one Hi3R-VLA LeRobot RGB-D dataset by replay."""
import argparse
import json
from pathlib import Path
import shutil
import traceback

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tqdm import tqdm

from dexsuite_replay import ACTION_NOISE_M, replay_episode
from dexsuite_source import DexSuiteSource
from hi3r_vla.data.codecs.depth_video import DepthEncoding, encode_depth_video
from hi3r_vla.data.data_generation_schema.contract import DEPTH_ENCODE_MIN_M, DEPTH_ENCODE_MAX_M, pointact_camera_block
from hi3r_vla.data.data_generation_schema.segmasks import lmdb_key, open_lmdb, pack_segmasks
from hi3r_vla.robot_envs.dexsuite_utils.environments import DexSuiteEnv, SEGMENTATION_CONTRACT
from hi3r_vla.robot_envs.dexsuite_utils.tasks import (CAMERAS, FPS, TASKS, WORLD_FRAME, absolute_action_names,
                                                      delta_action_names, gripper, instruction, proprio_dim,
                                                      state_names)


def contract(task, extend_steps, replay_attempts):
    dim = proprio_dim(task)
    return {
        "version": 1, "state_dim": dim, "action_dim": dim, "reference_frame": WORLD_FRAME,
        "reference_frame_definition": "DexSuite world frame: Franka base at the origin, z up, metres",
        "state_names": state_names(task), "action_names": delta_action_names(task),
        "tcp": f"DexSuite tool center point of the {gripper(task)} (rigid offset from the Franka flange)",
        "quaternion": "xyzw, largest-magnitude component positive", "action_rotation": "quaternion xyzw",
        "gripper_units": ("Allegro: 16 joint angles in rad" if gripper(task) == "allegro" else
                          "controlled finger joints normalized to [-1, 1] by the joint limits (DexSuite command)"),
        "action_definition": ("delta: goal TCP xyz minus the pre-action TCP xyz and R_goal * R_current^-1 in the "
                              "reference frame; gripper values are absolute commands"),
        "absolute_action": {
            "key": "action.absolute", "names": absolute_action_names(task),
            "definition": ("TCP target pose in the reference frame plus the gripper command; the raw DexSuite "
                           "action [dp, dq_wxyz] offsets the flange pose latched at the first step and is "
                           "recovered with dexsuite_utils.actions.absolute_to_raw"),
        },
        "observation_alignment": "pre_action", "extend_steps": extend_steps,
        "episode_end": ("first step that succeeds or ends the DexSuite episode (task failure, horizon), within the "
                        "recorded actions plus at most extend_steps repeats of the last one"),
        "replay_attempts": replay_attempts, "retry_action_noise_m": ACTION_NOISE_M,
        "replay_retry": ("if the exact replay fails, up to replay_attempts - 1 rendered variants add Gaussian "
                         "noise (retry_action_noise_m per axis and step) to the arm translation; the first success "
                         "is kept with its executed actions (episode_outcomes.jsonl replay_attempt > 0)"),
        "replay_drift": {
            "file": "replay_drift.json", "alignment": "pre-action replayed state t vs recorded state t",
            "metrics": {"tcp_pos_m": "TCP position error", "tcp_rot_rad": "TCP rotation error",
                        "gripper_qpos": "max abs error over the end-effector joints (DexSuite units)",
                        "object_pos_m": "max position error over the task's obs.state.other *_pos entries"},
        },
        "segmentation": SEGMENTATION_CONTRACT,
        "arm_layout": {"arm_ids": [0], "slices": [[[0, dim]]], "raw_dim": dim},
    }


def features(task, resolution, cameras):
    motors = lambda names: {"dtype": "float32", "shape": (len(names),), "names": {"motors": names}}
    result = {
        "observation.state": motors(state_names(task)),
        "action": motors(delta_action_names(task)),
        "action.absolute": motors(absolute_action_names(task)),
        "next.reward": {"dtype": "float32", "shape": (1,)},
    }
    for key in ("observation.success", "next.success", "episode.success", "next.done", "next.sim_done"):
        result[key] = {"dtype": "bool", "shape": (1,)}
    matrix = {"dtype": "float32", "shape": (4, 4), "names": ["row", "column"]}
    for camera in cameras:
        result[f"observation.images.{camera}"] = {
            "dtype": "video", "shape": (resolution, resolution, 3), "names": ["height", "width", "rgb"]}
        result[f"observation.camera_intrinsics.{camera}"] = {**matrix, "shape": (3, 3)}
        for name in ("camera_from_world", "camera_to_world"):
            result[f"observation.{name}.{camera}"] = dict(matrix)
        result[f"observation.camera_depth_range.{camera}"] = {"dtype": "float32", "shape": (2,),
                                                              "names": ["near_m", "far_m"]}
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


def write_episode_extras(root, output_id, replay, source_root):
    directory = root / "meta" / "extras" / f"episode_{output_id:06d}"
    directory.mkdir(parents=True)
    # The recorded first frame restores the scene through DexSuiteEnv.from_episode.
    write_json(directory / "initial_state.json", replay.initial_state)
    write_json(directory / "instances.json", replay.instances)
    write_json(directory / "replay_drift.json", replay.drift)
    write_json(directory / "sim_scene.json", {
        **replay.scene, "initial_state_file": "initial_state.json", "instances_file": "instances.json",
        "replay_drift_file": "replay_drift.json", "source_root": str(source_root),
        "source_episode_index": replay.source_index,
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
    info["dexsuite_replay"] = {**replay_contract, "depth_encoding": encoding.to_dict()}
    write_json(path, info)


def show_success(progress, outcomes, failed):
    """Show the success count and rate of converted episodes in the progress bar."""
    successes = sum(bool(v["success"]) for v in outcomes)
    rate = f" ({successes / len(outcomes):.1%})" if outcomes else ""
    progress.set_postfix_str(f"success={successes}/{len(outcomes)}{rate}, errors={len(failed)}")


def select_episodes(source, episodes, max_episodes):
    selected = source.episode_indices if episodes is None else list(episodes)
    missing = sorted(set(selected) - set(source.episode_indices))
    if missing:
        raise ValueError(f"Episodes absent from {source.root}: {missing}")
    if max_episodes is not None:
        if max_episodes < 1:
            raise ValueError("--max-episodes must be positive")
        selected = selected[:max_episodes]
    if not selected:
        raise ValueError(f"No episodes selected under {source.root}")
    return selected


def convert(args):
    task = args.task
    cameras = list(CAMERAS)
    task_root = (args.input_root / task).expanduser().resolve()
    final = args.output_root.expanduser().resolve()
    partial = final.with_name(f".{final.name}.partial")
    staging = final.with_name(f".{final.name}.depth-staging")
    for path in (final, partial, staging):
        if path == task_root or path in task_root.parents:
            raise ValueError("Output must not contain or replace the source dataset")
        if path.exists():
            raise FileExistsError(f"Output/work directory exists: {path}; choose a new output path")
    if args.resolution < 1:
        raise ValueError("--resolution must be positive")
    source_dataset = DexSuiteSource(task_root, task)
    episodes = select_episodes(source_dataset, args.episodes, args.max_episodes)
    final.parent.mkdir(parents=True, exist_ok=True)
    replay_contract = contract(task, args.extend_steps, args.replay_attempts)
    encoding = DepthEncoding(depth_min=DEPTH_ENCODE_MIN_M, depth_max=DEPTH_ENCODE_MAX_M)
    env = dataset = mask_env = None
    outcomes, written, failed = [], [], []
    env_kwargs = dict(image_resolution=args.resolution, cameras=cameras, use_depth=True)
    try:
        env = DexSuiteEnv(task, **env_kwargs)
        dataset = LeRobotDataset.create(repo_id=args.repo_id or task, root=partial, fps=FPS,
                                        robot_type=f"franka_{gripper(task)}",
                                        features=features(task, args.resolution, cameras),
                                        image_writer_threads=args.image_writer_threads)
        (partial / "segmasks").mkdir()
        mask_env = open_lmdb(partial / "segmasks", readonly=False)
        progress = tqdm(episodes, desc=task, unit="episode")
        for episode in progress:
            # Only reading and replay are isolated; a writer error leaves the dataset half-written.
            try:
                source = source_dataset.read(episode)
                replay = replay_episode(env, source, extend_steps=args.extend_steps, attempts=args.replay_attempts)
            except Exception as exc:
                trace = traceback.format_exc()
                print(f"{task}: episode {episode} failed:\n{trace}", flush=True)
                failed.append({"source_episode": episode, "error": f"{type(exc).__name__}: {exc}", "traceback": trace})
                show_success(progress, outcomes, failed)
                continue
            written.append(episode)
            output_id = int(dataset.meta.total_episodes)
            for frame in replay.frames:
                dataset.add_frame(frame, task=instruction(task))
            dataset.save_episode()
            # Stage depth outside the dataset while LeRobot counts RGB videos.
            for camera in cameras:
                relative = dataset.meta.get_video_file_path(output_id, f"observation.images.{camera}_depth")
                encode_depth_video(replay.depth[camera], staging / relative, fps=FPS, encoding=encoding,
                                   input_unit="m")
            with mask_env.begin(write=True) as txn:
                for frame_id, masks in enumerate(replay.masks):
                    txn.put(lmdb_key(output_id, frame_id), pack_segmasks(masks))
            write_episode_extras(partial, output_id, replay, task_root)
            outcomes.append({**replay.outcome, "output_episode_id": output_id, "task": task})
            show_success(progress, outcomes, failed)
            del source, replay
        if not written:
            raise RuntimeError(f"{task}: no episode was converted")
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
            print(f"{task}: {len(failed)} of {len(episodes)} episodes failed", flush=True)
        write_json(extras / "source_env_config.json", source_dataset.env_config)
        write_json(extras / "provenance.json", {
            # Indexed by output episode ID.
            "source_root": str(task_root), "source_repo": f"dexsuite/{task}",
            "source_episode_indices": written,
            "failed_source_episode_indices": [record["source_episode"] for record in failed], "task": task,
            "instruction": instruction(task), "fps": FPS, "resolution": args.resolution,
            "extend_steps": args.extend_steps, "contract": replay_contract,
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
    result.add_argument("--input-root", type=Path, default=Path("robot_data/dexsuite/lerobot"),
                        help="Folder holding one released dataset folder per task (dexsuite/<task>)")
    result.add_argument("--output-root", type=Path, required=True)
    result.add_argument("--episodes", type=int, nargs="+", help="source episode indices; default: all")
    result.add_argument("--max-episodes", type=int)
    result.add_argument("--repo-id")
    result.add_argument("--resolution", type=int, default=256)
    result.add_argument("--extend-steps", type=int, default=20,
                        help=("repeat the last action up to this many extra steps (1 s at 20 Hz by default); the "
                              "replay stops at the first success. The released demos end when an older DexSuite "
                              "success test fired, so e.g. a released mug may need to settle before the current "
                              "test passes"))
    result.add_argument("--replay-attempts", type=int, default=5,
                        help=("replays per episode: the exact one, then noisy variants while it fails "
                              "(dexsuite_replay.replay_episode); 1 disables retries"))
    result.add_argument("--image-writer-threads", type=int, default=8)
    return result


if __name__ == "__main__":
    convert(parser().parse_args())
