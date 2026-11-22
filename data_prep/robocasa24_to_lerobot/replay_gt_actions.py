"""Execute ground-truth dataset actions in the RoboCasa-24 evaluation environment.

Mirrors the ``train_state`` evaluation: each episode restores its saved initial state
into one per-task ``RoboCasa24Env`` (``from_episode``, then ``reset_simulator`` with
``load_episode``) and steps 13D actions through
``step_dataset_action``. Actions come from the converted parquet (``action`` for
delta, ``action.absolute`` for absolute) instead of a policy, and every action is
executed; success is checked at the initial state and after each step.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from filelock import FileLock
from tqdm import tqdm

from convert import json_default, write_json
from hi3r_vla.robot_envs.robocasa24_utils.environments import RoboCasa24Env
from hi3r_vla.robot_envs.robocasa24_utils.tasks import CAMERAS, TASK_HORIZONS

ACTION_KEYS = {"delta": "action", "absolute": "action.absolute"}


def append_record(path, record):
    with FileLock(str(path) + ".lock"), path.open("a+b") as stream:
        # A killed writer may leave a partial line; keep the next record readable.
        if stream.tell():
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                stream.write(b"\n")
        stream.write((json.dumps(record, default=json_default) + "\n").encode())


def load_records(path, action_type):
    """Latest record per (dataset_root, dataset_episode_id) for this action type."""
    records = {}
    if path.exists():
        with FileLock(str(path) + ".lock"):
            for line in path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A killed writer may leave a partial line.
                if record.get("action_type") == action_type:
                    records[(record["dataset_root"], record["dataset_episode_id"])] = record
    return records


def restore_episode(env, root, episode_id, args):
    """Restore an episode's initial state, creating the wrapper only when ``env`` is None.

    Episodes of one converted task share env metadata, so one wrapper restores them all.
    """
    random.seed(args.seed + episode_id)
    np.random.seed(args.seed + episode_id)
    directory = root / "meta" / "extras" / f"episode_{episode_id:06d}"
    if env is None:
        return RoboCasa24Env.from_episode(directory, seed=args.seed + episode_id, image_resolution=args.image_size,
                                          use_depth=False, action_type=args.action_type)
    env.reset_simulator(seed=args.seed + episode_id, episode=env.load_episode(directory))
    return env


def run_episode(env, root, info, task, episode_id, args, video_path):
    key = ACTION_KEYS[args.action_type]
    chunk = episode_id // info["chunks_size"]
    table = pq.read_table(root / info["data_path"].format(episode_chunk=chunk, episode_index=episode_id),
                          columns=[key])
    actions = np.stack(table.column(key).to_numpy(zero_copy_only=False)).astype(np.float32)
    writer = None
    try:
        if video_path is not None:
            import imageio.v2 as imageio
            video_path.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(video_path), fps=env.control_freq)
        successes = []
        info_status = env.status()
        for step in range(len(actions) + 1):
            if info_status.get("success_error") or info_status.get("success") is None:
                raise RuntimeError(info_status.get("success_error") or "Success predicate unavailable")
            successes.append(bool(info_status["success"]))
            if writer is not None:
                images = env.render_rgb()
                writer.append_data(np.concatenate([images[f"observation.images.{c}"] for c in CAMERAS], axis=1))
            if step < len(actions):
                _, _, _, info_status = env.step_dataset_action(actions[step], render=False)
    finally:
        if writer is not None:
            writer.close()
    # successes[t] is the status after t actions.
    first = successes.index(True) if any(successes) else None
    horizon = TASK_HORIZONS[task]
    return dict(num_actions=len(actions), horizon=horizon, first_success_step=first,
                success=first is not None, success_final=successes[-1],
                success_within_horizon=first is not None and first <= horizon)


def replay_task(root, args, result_file, records):
    root = root.expanduser().resolve()
    info = json.loads((root / "meta" / "info.json").read_text())
    extras = root / "meta" / "extras"
    provenance = json.loads((extras / "provenance.json").read_text())
    task = provenance["task"]
    converted = {}
    for line in (extras / "episode_outcomes.jsonl").read_text().splitlines():
        if line:
            outcome = json.loads(line)
            converted[outcome["output_episode_id"]] = outcome["success"]
    episodes = args.episodes if args.episodes is not None else range(info["total_episodes"])
    progress = tqdm(episodes, desc=task, unit="episode")
    env = None
    try:
        for episode_id in progress:
            previous = records.get((str(root), episode_id))
            if previous is None or previous["status"] != "ok":
                start = time.perf_counter()
                video = (args.output_dir / "videos" / args.action_type / task / f"episode_{episode_id:06d}.mp4"
                         if args.save_video else None)
                record = dict(task=task, dataset_root=str(root), dataset_episode_id=episode_id,
                              source_episode_name=provenance["source_episode_names"][episode_id],
                              action_type=args.action_type, converted_success=converted.get(episode_id))
                try:
                    env = restore_episode(env, root, episode_id, args)
                    record.update(status="ok", **run_episode(env, root, info, task, episode_id, args, video))
                except Exception as exc:
                    record.update(status="error", success=False, error=f"{type(exc).__name__}: {exc}")
                    # Do not restore later episodes into a wrapper left in an unknown state.
                    if env is not None:
                        env.close()
                        env = None
                record["seconds"] = time.perf_counter() - start
                if video is not None and video.is_file():
                    video.rename(video.with_name(f"{video.stem}-{'success' if record['success'] else 'failure'}.mp4"))
                append_record(result_file, record)
                records[(str(root), episode_id)] = record
            done = [records[(str(root), i)] for i in episodes if records.get((str(root), i), {}).get("status") == "ok"]
            progress.set_postfix(success_rate=f"{100 * np.mean([r['success'] for r in done]):.1f}%" if done else "N/A")
    finally:
        if env is not None:
            env.close()
    done = [records.get((str(root), i)) for i in episodes]
    done = [r for r in done if r is not None and r["status"] == "ok"]
    summary = dict(task=task, expected=len(episodes), completed=len(done),
                   errors=len(episodes) - len(done), successes=sum(r["success"] for r in done))
    if done:
        summary.update(
            success_rate=summary["successes"] / len(done),
            within_horizon_rate=float(np.mean([r["success_within_horizon"] for r in done])),
            final_success_rate=float(np.mean([r["success_final"] for r in done])),
            converted_agreement=float(np.mean([r["success"] == r["converted_success"] for r in done])))
    print(f"{task}: success rate {100 * summary.get('success_rate', float('nan')):.2f}% "
          f"({summary['successes']}/{len(done)}), action_type={args.action_type}", flush=True)
    return summary


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("roots", type=Path, nargs="+", help="converted task dataset roots")
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--action-type", choices=tuple(ACTION_KEYS), default="delta")
    result.add_argument("--episodes", type=int, nargs="+", help="dataset episode IDs (default: all)")
    result.add_argument("--seed", type=int, default=7)
    result.add_argument("--save-video", action="store_true")
    result.add_argument("--image-size", type=int, default=256, help="video resolution")
    return result


def main(args):
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_file = args.output_dir / "episodes.jsonl"
    records = load_records(result_file, args.action_type)
    summaries = [replay_task(root, args, result_file, records) for root in args.roots]
    rates = [s["success_rate"] for s in summaries if "success_rate" in s]
    write_json(args.output_dir / f"summary_{args.action_type}.json", {
        "action_type": args.action_type, "tasks": {s["task"]: s for s in summaries},
        "task_mean_success_rate": float(np.mean(rates)) if rates else None})


if __name__ == "__main__":
    main(parser().parse_args())
