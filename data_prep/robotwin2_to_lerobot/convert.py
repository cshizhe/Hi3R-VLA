"""Convert the official RoboTwin 2.0 demo_clean episodes of one task to one LeRobot RGB-D dataset by replay."""
import argparse
import json
import shutil
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent  # resolved before the simulator changes the working directory
REPOSITORY = HERE.parents[1]

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from tqdm import tqdm  # noqa: E402

from robotwin2_replay import episode_root, list_episodes, read_episode, replay_episode  # noqa: E402
from hi3r_vla.data.codecs.depth_video import DepthEncoding, encode_depth_video  # noqa: E402
from hi3r_vla.data.data_generation_schema.contract import (DEPTH_ENCODE_MIN_M, DEPTH_ENCODE_MAX_M,  # noqa: E402
                                                           pointact_camera_block)
from hi3r_vla.data.data_generation_schema.segmasks import lmdb_key, open_lmdb, pack_segmasks  # noqa: E402
from hi3r_vla.data.transforms.arm_layout import ROBOTWIN2_BIMANUAL  # noqa: E402
from hi3r_vla.robot_envs.robotwin2_utils.environments import SEGMENTATION_CONTRACT, RoboTwin2Env, upstream  # noqa: E402
from hi3r_vla.robot_envs.robotwin2_utils.tasks import (CAMERAS, EMBODIMENT, FPS, IMAGE_HEIGHT, IMAGE_WIDTH,  # noqa: E402
                                                       ROBOT_DIM, SAVE_FREQ, TASKS, WORLD_FRAME, action_names,
                                                       state_names)

TASK_CONFIG = "demo_clean"  # the official demonstrations are recorded in this scene config


def contract():
    return {
        "version": 2, "state_dim": ROBOT_DIM, "action_dim": ROBOT_DIM, "reference_frame": WORLD_FRAME,
        "reference_frame_definition": ("SAPIEN world: z up, table top at 0.74 m (minus the random table height), "
                                       "robot base at (0, -0.65, 0) rotated 90 degrees about z"),
        "state_names": state_names(), "action_names": action_names(),
        "layout": "[left14, right14], per arm [eef xyz, eef quat xyzw, gripper, joint0..joint5]",
        "arm_layout": ROBOTWIN2_BIMANUAL.to_dict(),
        "eef": "robot.get_*_ee_pose(): EE link pose rotated by global_trans_matrix @ delta_matrix, offset gripper_bias - 0.12 m",
        "joints": "drive targets of the six arm joints (robot.get_*_arm_jointState), radians",
        "gripper": "normalized [0, 1], 0 closed, 1 open",
        "quaternion": "xyzw with the largest-magnitude component positive",
        "source": "official demo_clean episodes (XPolicyLab v1.0 HDF5), scene rebuilt from the episode seed",
        "action_definition": ("absolute: the official action row, i.e. the official state of the next recorded "
                              "snapshot (upstream convention), in the dataset layout"),
        "replay": "every official action row executed with take_action(joints + grippers, action_type='qpos')",
        "execution": {"qpos": "take_action([left_joint6, left_gripper, right_joint6, right_gripper], 'qpos')",
                      "ee": "take_action([left_xyz, left_wxyz, left_gripper, right_xyz, right_wxyz, right_gripper], 'ee')"},
        "observation_alignment": "pre_action", "task_config": TASK_CONFIG, "embodiment": EMBODIMENT,
        "frame_period": f"save_freq {SAVE_FREQ} simulation steps of 1/250 s (60 ms); fps {FPS} is nominal",
        "episode_end": "first successful step; a failed replay runs every official row",
        "replay_drift": {
            "file": "replay_drift.json",
            "alignment": "pre-action replayed state t vs official state t",
            "metrics": {"eef_pos_m": "max over arms", "eef_rot_rad": "max over arms", "gripper": "max over arms",
                        "joint_rad": "max abs over arm joint targets"},
        },
        "instructions": {"source": "official instruction/episode_%07d.json",
                         "task_text": "the seen instructions joined with <br>; unseen ones in sim_scene.json"},
        "segmentation": SEGMENTATION_CONTRACT,
    }


def features(cameras):
    motors = lambda names: {"dtype": "float32", "shape": (len(names),), "names": {"motors": names}}
    matrix = {"dtype": "float32", "shape": (4, 4), "names": ["row", "column"]}
    result = {
        "observation.state": motors(state_names()),
        "action": motors(action_names()),
        "observation.robot.base_pose_in_sim_world": {"dtype": "float32", "shape": (7,)},
    }
    for key in ("observation.success", "next.success", "episode.success", "next.done"):
        result[key] = {"dtype": "bool", "shape": (1,)}
    for camera in cameras:
        result[f"observation.images.{camera}"] = {
            "dtype": "video", "shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3), "names": ["height", "width", "rgb"]}
        result[f"observation.camera_intrinsics.{camera}"] = {**matrix, "shape": (3, 3)}
        for name in ("camera_from_world", "camera_to_world"):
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


def write_episode_extras(root, output_id, replay, source):
    directory = root / "meta" / "extras" / f"episode_{output_id:06d}"
    directory.mkdir(parents=True)
    write_json(directory / "instances.json", replay.instances)
    write_json(directory / "replay_drift.json", replay.drift)
    write_json(directory / "sim_scene.json", {
        **replay.scene, "instances_file": "instances.json", "source_episode": source,
        "instructions": replay.source.instructions, "placeholders": replay.source.placeholders,
        "num_frames": replay.outcome["num_frames"],
    })


def write_depth_metadata(root, fps, encoding, cameras, replay_contract):
    path = root / "meta" / "info.json"
    info = json.loads(path.read_text())
    for camera in cameras:
        video_info = encoding.feature_info(depth_unit="m")
        video_info.update({"video.height": IMAGE_HEIGHT, "video.width": IMAGE_WIDTH, "video.fps": fps,
                           "video.channels": 1})
        info["features"][f"observation.images.{camera}_depth"] = {
            "dtype": "video", "shape": [IMAGE_HEIGHT, IMAGE_WIDTH, 1],
            "names": ["height", "width", "channels"], "info": video_info}
    info["total_videos"] = len(list((root / "videos").rglob("*.mp4")))
    info["pointact_camera"] = pointact_camera_block(cameras, world_frame=WORLD_FRAME)
    info["robotwin2_replay"] = {**replay_contract, "depth_encoding": encoding.to_dict()}
    write_json(path, info)


def show_success(progress, outcomes, failed):
    """Show the success count and rate of replayed episodes in the progress bar."""
    successes = sum(bool(v["success"]) for v in outcomes)
    rate = f" ({successes / len(outcomes):.1%})" if outcomes else ""
    progress.set_postfix_str(f"success={successes}/{len(outcomes)}{rate}, errors={len(failed)}")


def convert(args):
    task = args.task
    cameras = list(CAMERAS)
    source_root = episode_root(args.raw_root.expanduser().resolve(), task)
    final = args.output_root.expanduser().resolve()
    partial = final.with_name(f".{final.name}.partial")
    staging = final.with_name(f".{final.name}.depth-staging")
    for path in (final, partial, staging):
        if path.exists():
            raise FileExistsError(f"Output/work directory exists: {path}; choose a new output path")
    sources = list_episodes(source_root, args.episodes, args.max_episodes)
    scene_info = json.loads((source_root / "scene_info.json").read_text(encoding="utf-8"))
    final.parent.mkdir(parents=True, exist_ok=True)
    replay_contract = contract()
    encoding = DepthEncoding(depth_min=DEPTH_ENCODE_MIN_M, depth_max=DEPTH_ENCODE_MAX_M)
    env = dataset = mask_env = None
    outcomes, written, failed = [], [], []
    try:
        # Importing the simulator changes the working directory to the RoboTwin root (paths above are absolute).
        env = RoboTwin2Env(task, task_config=TASK_CONFIG, eval_mode=False, use_depth=True, action_type="qpos")
        unstable_error = upstream()["UnStableError"]
        dataset = LeRobotDataset.create(repo_id=args.repo_id or task, root=partial, fps=FPS, robot_type="aloha_agilex",
                                        features=features(cameras), image_writer_threads=args.image_writer_threads)
        (partial / "segmasks").mkdir()
        mask_env = open_lmdb(partial / "segmasks", readonly=False)
        progress = tqdm(sources, desc=task, unit="episode")
        for count, (index, seed) in enumerate(progress, 1):
            source = {"episode_index": index, "seed": seed}
            # Only reading and replay are isolated; a writer error leaves the dataset half-written.
            try:
                replay = replay_episode(env, read_episode(source_root, index, seed, scene_info))
            except Exception as exc:
                reason = "unstable" if isinstance(exc, unstable_error) else type(exc).__name__
                trace = traceback.format_exc()
                print(f"{task}: episode {index} (seed {seed}) failed:\n{trace}", flush=True)
                failed.append({"source_episode": source, "reason": reason, "error": f"{type(exc).__name__}: {exc}",
                               "traceback": trace})
                env.close_scene(clear_cache=True)
                show_success(progress, outcomes, failed)
                continue
            written.append(source)
            output_id = int(dataset.meta.total_episodes)
            task_text = "<br>".join(replay.source.instructions["seen"])
            for frame in replay.frames:
                dataset.add_frame(frame, task=task_text)
            dataset.save_episode()
            # Stage depth outside the dataset while LeRobot counts RGB videos.
            for camera in cameras:
                relative = dataset.meta.get_video_file_path(output_id, f"observation.images.{camera}_depth")
                encode_depth_video(replay.depth[camera], staging / relative, fps=FPS, encoding=encoding, input_unit="m")
            with mask_env.begin(write=True) as txn:
                for frame_id, masks in enumerate(replay.masks):
                    txn.put(lmdb_key(output_id, frame_id), pack_segmasks(masks))
            write_episode_extras(partial, output_id, replay, source)
            outcomes.append({**replay.outcome, "output_episode_id": output_id, "task": task})
            env.close_scene(clear_cache=count % args.clear_cache_freq == 0)
            show_success(progress, outcomes, failed)
            del replay
        if not written:
            raise RuntimeError(f"{task}: no episode was converted; last failure:\n{failed[-1]['traceback']}")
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
                stream.write(json.dumps(record, default=json_default) + "\n")
        if failed:
            print(f"{task}: {len(failed)} of {len(sources)} episodes failed", flush=True)
        write_json(extras / "provenance.json", {
            # Indexed by output episode ID.
            "source_root": str(source_root), "source_episodes": written, "seeds": [entry["seed"] for entry in written],
            "failed_source_episodes": [record["source_episode"] for record in failed],
            "task": task, "task_config": TASK_CONFIG, "embodiment": EMBODIMENT, "fps": FPS,
            "image_size": [IMAGE_HEIGHT, IMAGE_WIDTH], "robotwin_revision": upstream_revision(),
            "contract": replay_contract,
        })
        write_depth_metadata(partial, FPS, encoding, cameras, replay_contract)
        shutil.copyfile(HERE / "README.md", partial / "README-layout.md")
        partial.rename(final)
        return final
    finally:
        if dataset is not None:
            dataset.stop_image_writer()
        if mask_env is not None:
            mask_env.close()
        if env is not None:
            env.close()


def upstream_revision():
    head = upstream()["root"] / ".git" / "HEAD"
    if not head.is_file():
        return None
    ref = head.read_text().strip()
    if ref.startswith("ref: "):
        ref_file = upstream()["root"] / ".git" / ref[5:]
        return ref_file.read_text().strip() if ref_file.is_file() else ref
    return ref


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--task", required=True, choices=TASKS)
    result.add_argument("--raw-root", type=Path, default=REPOSITORY / "robot_data/robotwin2/raw/demo_clean",
                        help="extracted official demo_clean archives, one folder per task")
    result.add_argument("--output-root", type=Path, required=True)
    result.add_argument("--episodes", type=int, nargs="+", help="official episode indices; default: all")
    result.add_argument("--max-episodes", type=int)
    result.add_argument("--repo-id")
    result.add_argument("--clear-cache-freq", type=int, default=5, help="SAPIEN render cache clear every N episodes")
    result.add_argument("--image-writer-threads", type=int, default=8)
    return result


if __name__ == "__main__":
    convert(parser().parse_args())
