"""Evaluate original RoboCasa-24 policies through a policy server.

Actions encode rotation as xyzw and retain signed gripper and control mode.
The launcher is responsible for matching the checkpoint and server settings.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import random
import time
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
import tyro
from filelock import FileLock
from termcolor import colored
from tqdm import tqdm

from hi3r_vla.constants import ACTION_ABSOLUTE
from hi3r_vla.robot_envs.robocasa24_utils.environments import RoboCasa24Env
from hi3r_vla.robot_envs.robocasa24_utils.tasks import CAMERAS, EVAL_LAYOUT_STYLE_IDS, TASKS, TASK_HORIZONS
from hi3r_vla.utils.server_client import PolicyClient
from hi3r_vla.utils.timing import record_time
from train_states import resolve_train_states

LOGGER = logging.getLogger("robocasa24_eval")


@dataclasses.dataclass
class ClientArgs:
    pretrained_path: str  # Checkpoint identity for results/resume; loaded by the server only.
    output_dir: str
    tasks: list[str] = dataclasses.field(default_factory=lambda: ["OpenDrawer"])
    shard_index: int | None = None  # Task shard: every num_shards-th selected task.
    num_shards: int | None = None
    # Episode shard within one job: this client runs the episode indices i of every task with
    # i % num_clients == client_index. Concurrent clients share episodes.jsonl and the run_id
    # (NUM_CLIENTS of eval_<benchmark>.sh).
    client_index: int = 0
    num_clients: int = 1
    num_denoise_steps: int = 10  # Must match the policy server; included in run identity.
    seed: int = 1000
    server_seed: int = 7  # Identity only; must match the policy server's startup seed.
    action_noise_mode: Literal["stream", "fixed"] = "stream"
    num_trials_per_task: int = 50
    max_steps: int | None = None
    replan_steps: int = 16
    image_size: int = 256
    repo_id: str | None = None  # Defaults to the task name.
    # Dataset action key the policy predicts; "auto" reads the checkpoint's processor config.
    action_type: Literal["auto", "delta", "absolute"] = "auto"
    host: str = "127.0.0.1"
    port: int = 5555
    ping_timeout_ms: int = 5000
    # Server startup occasionally exceeds 10 min on Jean Zay (slow Lustre); a crashed server stops the
    # client through the launcher's `wait -n` regardless.
    server_wait_timeout: float = 1800.0
    server_retry_interval: float = 5.0
    result_file: str = ""
    save_video: bool = False
    save_time: bool = False  # Collect and save per-phase wall-clock timings.
    init_mode: Literal["random", "train_state"] = "random"
    train_dataset_root: str | None = None  # Converted dataset for a single task.
    train_episodes: list[int] | None = None  # Converted IDs; omitted means all episodes in ID order.
    train_manifest: str | None = None  # JSON task -> {dataset_root, optional episodes}.


def select_tasks(args: ClientArgs) -> list[str]:
    selected = list(dict.fromkeys(args.tasks))
    unknown = set(selected) - set(TASKS)
    if unknown or not selected:
        raise ValueError(f"Invalid task selection: {sorted(unknown) if unknown else 'empty'}")
    if args.shard_index is not None or args.num_shards is not None:
        if (args.shard_index is None or args.num_shards is None
                or not 0 <= args.shard_index < args.num_shards):
            raise ValueError("Specify both shard_index and num_shards with 0 <= index < count")
        selected = selected[args.shard_index::args.num_shards]
    return selected


def build_policy_batch(obs: dict, args: ClientArgs, task: str) -> dict:
    # Dataset 'world' denotes the current robot base, not the fixed simulator world.
    keys = ["observation.state", "task"]
    for camera in CAMERAS:
        keys.append(f"observation.images.{camera}")
        keys.extend((f"observation.images.{camera}_depth",
                     f"observation.camera_intrinsics.{camera}",
                     f"observation.camera_from_world.{camera}",
                     f"observation.camera_depth_range.{camera}"))
    # camera_depth_range is the converter's metric validity interval, not MuJoCo's clip planes.
    return {**{key: [obs[key]] for key in keys}, "repo_id": [args.repo_id or task]}


def wait_for_server(client: PolicyClient, args: ClientArgs) -> None:
    deadline = time.monotonic() + args.server_wait_timeout
    while not client.ping():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Policy server readiness deadline expired")
        time.sleep(min(args.server_retry_interval, remaining))


def evaluation_scene(episode_idx: int) -> tuple[int, int]:
    """Match Cosmos: ten consecutive trials per pair, repeating every fifty trials."""
    return EVAL_LAYOUT_STYLE_IDS[(episode_idx // 10) % len(EVAL_LAYOUT_STYLE_IDS)]


def run_episode(client, env, task: str, episode_idx: int, args: ClientArgs,
                video_path: Path | None = None, train_state: dict | None = None) -> dict:
    episode_seed = args.seed + episode_idx
    horizon = args.max_steps if args.max_steps is not None else env.max_episode_steps
    record = dict(success=False, steps=0, horizon=horizon, episode_seed=episode_seed,
                  status="ok", termination_reason="timeout")
    writer = None
    timings = env.timings
    try:
        random.seed(episode_seed)
        np.random.seed(episode_seed)
        # from_episode() has already restored the initial state; do not reset it again.
        if train_state is None:
            env.env.layout_and_style_ids = (evaluation_scene(episode_idx),)
            env.reset_simulator(seed=episode_seed)
        with record_time(timings, "initial_observation"):
            obs, info = env.observe(), env.status()
        record["initial_robot_base_xyz_world"] = obs["observation.robot.base_pose_in_sim_world"][:3].tolist()
        metadata = env._episode_meta if train_state is not None else env.env.get_ep_meta()
        record.update(layout_id=int(metadata["layout_id"]), style_id=int(metadata["style_id"]))
        with record_time(timings, "policy_reset"):
            client.reset(options={"task": task, "episode_idx": episode_idx, "seed": episode_seed})
        record["task_description"] = obs["task"]
        if video_path is not None:
            import imageio.v2 as imageio
            try:
                video_path.parent.mkdir(parents=True, exist_ok=True)
                with record_time(timings, "video_open"):
                    writer = imageio.get_writer(str(video_path), fps=env.control_freq)
            except Exception:
                LOGGER.exception("Could not open video %s", video_path)
        chunk = []
        action_index = 0
        options = {"action_noise_mode": args.action_noise_mode}
        done = False
        video_obs = obs
        while True:
            if writer is not None:
                try:
                    with record_time(timings, "video_write"):
                        writer.append_data(np.concatenate(
                            [video_obs[f"observation.images.{camera}"] for camera in CAMERAS], axis=1))
                except Exception:
                    LOGGER.exception("Could not write video %s", video_path)
                    try:
                        with record_time(timings, "video_close"):
                            writer.close()
                    except Exception:
                        LOGGER.exception("Could not finish video %s", video_path)
                    finally:
                        writer = None
            if info.get("success_error") or info.get("success") is None:
                raise RuntimeError(info.get("success_error") or "Success predicate unavailable")
            if info["success"]:
                record.update(success=True, termination_reason="success")
                break
            if done:
                record["termination_reason"] = "done"
                break
            if record["steps"] >= horizon:
                break
            if action_index == len(chunk):
                with record_time(timings, "policy_request"):
                    output = client.get_action(build_policy_batch(obs, args, task), options=options)
                chunk = np.asarray(output.action[0], dtype=np.float32)
                if chunk.ndim != 2 or chunk.shape[1] != 13 or len(chunk) < args.replan_steps or not np.isfinite(chunk).all():
                    raise ValueError(f"Expected (chunk >= replan_steps, 13) actions, got {chunk.shape}")
                chunk = chunk[:args.replan_steps]
                action_index = 0
            # Policy observations are needed only at chunk boundaries.
            chunk_finished = action_index + 1 == len(chunk)
            _, _, done, info = env.step_dataset_action(chunk[action_index], render=False)
            if chunk_finished:
                with record_time(timings, "step_observation"):
                    obs = env.observe()
                video_obs = obs
            elif writer is not None:
                with record_time(timings, "video_observation"):
                    video_obs = env.render_rgb()
            action_index += 1
            record["steps"] += 1
    except Exception as exc:
        LOGGER.exception("%s episode %d failed", task, episode_idx)
        record.update(status="error", termination_reason="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        if writer is not None:
            try:
                with record_time(timings, "video_close"):
                    writer.close()
            except Exception:
                LOGGER.exception("Could not finish video %s", video_path)
    if video_path is not None and video_path.is_file():
        outcome = "error" if record["status"] == "error" else "success" if record["success"] else "failure"
        final_path = video_path.with_name(f"{video_path.stem}-{outcome}{video_path.suffix}")
        try:
            video_path.rename(final_path)
        except OSError:
            LOGGER.exception("Could not rename video %s", video_path)
    return record


def round_record_floats(value):
    """Round JSON floating-point values without changing IDs, counts, or booleans."""
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, dict):
        return {key: round_record_floats(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_record_floats(item) for item in value]
    return value


def append_record(path: Path, record: dict) -> None:
    with FileLock(str(path) + ".lock"):
        with path.open("a+b") as stream:
            # A killed writer may leave a partial line; keep the next record readable.
            if stream.tell():
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    stream.write(b"\n")
            stream.write((json.dumps(round_record_floats(record)) + "\n").encode())


def completed_records(path: Path, run_id: str, *, include_errors: bool = False) -> dict:
    records = {}
    with FileLock(str(path) + ".lock"):
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    LOGGER.warning("Ignoring incomplete JSONL record in %s", path)
                    continue
                if record.get("run_id") == run_id and (include_errors or record.get("status") == "ok"):
                    records[(record["task_name"], record["episode_idx"])] = record
    return records


def build_run_manifest(args: ClientArgs, tasks: list[str], train_states: dict | None = None) -> dict:
    """Separate episode identity from scheduling and output options."""
    versions = {name: version(name) for name in ("robocasa", "robosuite", "mujoco")}
    # Scheduling and reporting options do not change an episode's identity.
    excluded = {"host", "port", "ping_timeout_ms", "server_wait_timeout", "server_retry_interval",
                "output_dir", "result_file", "save_video", "save_time", "tasks", "shard_index", "client_index", "num_clients",
                "num_shards", "num_trials_per_task"}
    protocol = {key: value for key, value in dataclasses.asdict(args).items() if key not in excluded}
    # Train-state identity uses resolved data rather than manifest spelling.
    for key in ("init_mode", "train_dataset_root", "train_episodes", "train_manifest"):
        protocol.pop(key)
    if args.init_mode == "train_state":
        protocol.update(init_mode=args.init_mode, train_states=train_states)
    if args.init_mode == "random":
        protocol.update(scene_selection="cosmos_10_per_pair", layout_style_ids=EVAL_LAYOUT_STYLE_IDS)
    protocol.update(client_protocol=2, versions=versions)
    protocol["pretrained_path"] = str(Path(args.pretrained_path).expanduser().resolve())
    run_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    return dict(run_id=run_id, protocol=protocol, args=dataclasses.asdict(args), tasks=tasks,
                horizons={task: args.max_steps or TASK_HORIZONS[task] for task in tasks})


def checkpoint_action_type(pretrained_path: str) -> str:
    """``absolute`` when the checkpoint was trained on ``action.absolute``, else ``delta``."""
    path = Path(pretrained_path).expanduser() / "processor_config.json"
    if not path.is_file():
        return "delta"
    repos = json.loads(path.read_text()).get("repos", {})
    return "absolute" if any(ACTION_ABSOLUTE in repo["select_action_keys"] for repo in repos.values()) else "delta"


def client_episodes(num_trials: int, args: ClientArgs) -> range:
    """Episode indices of a task that this client runs."""
    return range(args.client_index, num_trials, args.num_clients)


def close_env(env) -> None:
    if env is not None:
        try:
            env.close()
        except Exception:
            LOGGER.exception("Could not close environment")


def run_task(client, task: str, args: ClientArgs, run_id: str,
             result_file: Path, output_dir: Path, selection: dict | None = None) -> None:
    completed = completed_records(result_file, run_id)
    num_trials = len(selection["episodes"]) if selection is not None else args.num_trials_per_task
    episodes = client_episodes(num_trials, args)
    pending = [i for i in episodes if (task, i) not in completed]
    task_records = [completed[(task, i)] for i in episodes if (task, i) in completed]
    evaluated_episodes = len(task_records)
    successes = sum(record["success"] for record in task_records)
    shard = f" [client {args.client_index}/{args.num_clients}]" if args.num_clients > 1 else ""
    progress = tqdm(total=len(episodes), initial=evaluated_episodes, desc=task + shard, unit="episode")
    env = None
    try:
        for episode_idx in pending:
            timings = {} if args.save_time else None
            episode_start = time.perf_counter()
            train_state = None if selection is None else dict(
                dataset_root=selection["dataset_root"],
                dataset_fingerprint=selection["dataset_fingerprint"],
                dataset_episode_id=selection["episodes"][episode_idx],
                source_episode_id=selection["source_episode_ids"][episode_idx], initial_frame=0,
            )
            try:
                if train_state is not None:
                    directory = (Path(train_state["dataset_root"]) / "meta/extras"
                                 / f"episode_{train_state['dataset_episode_id']:06d}")
                    random.seed(args.seed + episode_idx)
                    np.random.seed(args.seed + episode_idx)
                    # Episodes of one task share env metadata, so restore into one wrapper.
                    with record_time(timings, "train_state_initialization"):
                        if env is None:
                            env = RoboCasa24Env.from_episode(
                                directory, seed=args.seed + episode_idx,
                                image_resolution=args.image_size, timings=timings,
                                use_depth=True, action_type=args.action_type)
                        else:
                            env.timings = timings
                            env.reset_simulator(seed=args.seed + episode_idx,
                                                episode=env.load_episode(directory))
                elif env is None:
                    random.seed(args.seed)
                    np.random.seed(args.seed)
                    env = RoboCasa24Env(task, seed=args.seed, image_resolution=args.image_size,
                                       use_depth=True, timings=timings,
                                       action_type=args.action_type,
                                       layout_and_style_ids=(evaluation_scene(episode_idx),))
                env.timings = timings
                video = output_dir / "videos" / run_id / task / f"episode-{episode_idx}.mp4" if args.save_video else None
                outcome = run_episode(client, env, task, episode_idx, args, video, train_state)
            except Exception as exc:
                LOGGER.exception("%s episode %d could not start", task, episode_idx)
                outcome = dict(episode_seed=args.seed + episode_idx,
                               horizon=args.max_steps or TASK_HORIZONS[task], status="error",
                               success=False, steps=0, termination_reason="error",
                               error=f"{type(exc).__name__}: {exc}")
            record = dict(layout_id=None, style_id=None, initial_robot_base_xyz_world=None)
            if timings is not None:
                timings["episode_total"] = dict(seconds=time.perf_counter() - episode_start, count=1)
                record["timings"] = timings
            record.update(run_id=run_id, task_name=task, seed=args.seed, server_seed=args.server_seed,
                          episode_idx=episode_idx, init_mode=args.init_mode,
                          action_noise_mode=args.action_noise_mode, **outcome)
            if train_state is not None:
                record.update(train_state)
            append_record(result_file, record)
            LOGGER.info("%s episode %d: %s success=%s steps=%d", task, episode_idx,
                        record["status"], record["success"], record["steps"])
            if record["status"] == "ok":
                evaluated_episodes += 1
                successes += int(record["success"])
            progress.update(1)
            progress.set_postfix(
                estimate_sr=(f"{100 * successes / evaluated_episodes:.2f}%"
                             if evaluated_episodes else "N/A"),
                accumulated_sr=f"{100 * successes / len(episodes):.2f}%",
            )
            if record["status"] == "error":
                close_env(env)
                env = None
    finally:
        close_env(env)
        progress.close()
    success_rate = successes / evaluated_episodes if evaluated_episodes else None
    rate_text = f"{100 * success_rate:.2f}%" if success_rate is not None else "N/A"
    print(colored(
        f"{task}{shard}: Success Rate {rate_text} ({successes}/{evaluated_episodes})",
        "black", "on_yellow",
    ), flush=True)


def summarize_results(result_file: Path, run_id: str, tasks: list[str],
                      trial_counts: dict[str, int]) -> dict:
    completed = completed_records(result_file, run_id)
    summary = {}
    latest = completed_records(result_file, run_id, include_errors=True)
    for task in tasks:
        num_trials = trial_counts[task]
        records = [completed[(task, i)] for i in range(num_trials) if (task, i) in completed]
        successes = sum(record["success"] for record in records)
        errors = sum((task, i) not in completed and latest.get((task, i), {}).get("status") == "error"
                     for i in range(num_trials))
        summary[task] = dict(completed=len(records), expected=num_trials, successes=successes,
                             errors=errors,
                             success_rate=successes / len(records) if records else None)
        timing_totals = {}
        for i in range(num_trials):
            for name, counter in latest.get((task, i), {}).get("timings", {}).items():
                total = timing_totals.setdefault(name, dict(seconds=0.0, count=0))
                total["seconds"] += counter["seconds"]
                total["count"] += counter["count"]
        summary[task]["timings"] = {
            name: dict(**counter, mean_seconds=counter["seconds"] / counter["count"])
            for name, counter in timing_totals.items() if counter["count"]
        }
        LOGGER.info("%s: %d/%d completed, %d successes, success rate=%s", task, len(records),
                    num_trials, successes,
                    f"{100 * successes / len(records):.2f}%" if records else "N/A")
    return summary


def main(args: ClientArgs) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not 0 <= args.client_index < args.num_clients:
        raise ValueError("Require 0 <= client_index < num_clients")
    if not 0 <= args.seed <= 4294966:
        raise ValueError("Require seed in 0..4294966")
    if args.init_mode == "random" and not 0 < args.num_trials_per_task < 1000:
        raise ValueError("Require 1..999 random trials per task")
    if min(args.num_denoise_steps, args.replan_steps, args.image_size, args.ping_timeout_ms,
           args.server_wait_timeout, args.server_retry_interval) <= 0:
        raise ValueError("Step counts, image size and timeouts must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if args.action_type == "auto":
        # Resolve before building the run identity, which records the executed type.
        args = dataclasses.replace(args, action_type=checkpoint_action_type(args.pretrained_path))
        LOGGER.info("Resolved action_type=%s from %s", args.action_type, args.pretrained_path)
    # Resolve all selected tasks so changing shard topology does not change run_id.
    all_tasks = select_tasks(dataclasses.replace(args, shard_index=None, num_shards=None))
    train_states = resolve_train_states(args, all_tasks)
    tasks = select_tasks(args)
    if not tasks:
        LOGGER.info("No tasks assigned to this shard")
        return

    client = PolicyClient(args.host, args.port, timeout_ms=args.ping_timeout_ms)
    wait_for_server(client, args)
    output_dir = Path(args.output_dir).expanduser().resolve()
    result_file = Path(args.result_file).expanduser().resolve() if args.result_file else output_dir / "episodes.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)
    result_file.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_run_manifest(args, tasks, train_states)
    run_id = manifest["run_id"]
    run_dir = output_dir / "runs"
    run_dir.mkdir(exist_ok=True)
    tag = f"{run_id}-{time.time_ns()}-{os.getpid()}"
    (run_dir / f"{tag}.json").write_text(json.dumps(manifest, indent=2))
    LOGGER.info("Tasks=%s run_id=%s results=%s", tasks, run_id, result_file)
    for task in tasks:
        run_task(client, task, args, run_id, result_file, output_dir, train_states.get(task))
    trial_counts = {task: len(train_states[task]["episodes"]) if train_states else args.num_trials_per_task
                    for task in tasks}
    summary = summarize_results(result_file, run_id, tasks, trial_counts)
    rates = [item["success_rate"] for item in summary.values() if item["success_rate"] is not None]
    report = dict(run_id=run_id, init_mode=args.init_mode, tasks=summary,
                  task_mean_success_rate=sum(rates) / len(rates) if rates else None)
    (run_dir / f"{tag}-summary.json").write_text(json.dumps(report, indent=2))
    # The summary covers every client; only this client's episodes decide its exit status.
    completed = completed_records(result_file, run_id)
    if any((task, i) not in completed for task in tasks for i in client_episodes(trial_counts[task], args)):
        raise RuntimeError("Evaluation incomplete; error episodes are recorded and can be retried")


if __name__ == "__main__":
    tyro.cli(main)
