"""Evaluate Hi3R-VLA policies on RoboTwin 2.0 through a policy server.

Observations and actions use the dataset contract of ``hi3r_vla.robot_envs.robotwin2_utils``: the SAPIEN
world frame, xyzw quaternions and 28-D ``[left14, right14]`` vectors (per arm EEF pose, gripper, six joint
targets). The server splits and merges arms from the checkpoint's per-repo config, so ``repo_id`` must
name the task. The protocol follows upstream ``scripts/eval_policy_xpolicylab.py``: trial seeds scan
upward from ``100000 * (1 + seed)``, a seed is used only if the scripted expert succeeds on it, the
instruction is drawn from the generated seen/unseen descriptions (by default the type the task config's
``eval_instruction`` names: seen for demo_clean, unseen for demo_randomized), and a trial ends on success
or after ``step_lim`` ``take_action`` calls. The expert check depends only on the task, task config and
seed, so its outcome is cached per task in ``<trial_cache_dir>/<task_config>/seed<seed>/<task>.json``:
trial ``k`` reads entry ``k`` and the file is extended online (file-locked, shared by concurrent runs) when
it holds fewer trials. The launcher is responsible for matching the checkpoint and server settings.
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
import yaml
from filelock import FileLock
from termcolor import colored
from tqdm import tqdm

from hi3r_vla.robot_envs.robotwin2_utils.environments import RoboTwin2Env, robotwin_root, upstream
from hi3r_vla.robot_envs.robotwin2_utils.tasks import INSTRUCTION_TYPES, ROBOT_DIM, TASK_CONFIGS, TASK_STEP_LIMITS, TASKS
from hi3r_vla.utils.server_client import PolicyClient
from hi3r_vla.utils.timing import record_time
from train_states import resolve_train_states

LOGGER = logging.getLogger("robotwin2_eval")
SEED_BASE = 100000  # upstream: trial seeds start at SEED_BASE * (1 + seed)
HEARTBEAT_INTERVAL = 10.0  # seconds between heartbeat touches (few metadata writes on Lustre)
_HEARTBEAT = {"path": None, "last": -HEARTBEAT_INTERVAL}
REPOSITORY = Path(__file__).resolve().parents[3]


@dataclasses.dataclass
class ClientArgs:
    pretrained_path: str  # Checkpoint identity for results/resume; loaded by the server only.
    output_dir: str
    tasks: list[str] = dataclasses.field(default_factory=lambda: list(TASKS))
    # Episode shard: this client runs the episode indices i of every task with i % num_shards == shard_index.
    # Concurrent shards share episodes.jsonl and the run_id (eval_robotwin2.sh starts NUM_CLIENTS of them).
    shard_index: int = 0
    num_shards: int = 1
    num_denoise_steps: int = 10  # Must match the policy server; included in run identity.
    seed: int = 0  # Upstream seed: trials scan from 100000 * (1 + seed).
    server_seed: int = 7  # Identity only; must match the policy server's startup seed.
    action_noise_mode: Literal["stream", "fixed"] = "stream"
    num_trials_per_task: int = 100
    max_seed_attempts: int = 50  # Expert-check candidates per trial before the trial is an error.
    max_steps: int | None = None  # Client-side cap; the env also stops at step_lim.
    replan_steps: int = 16
    repo_id: str | None = None  # Defaults to the task name.
    # How the 28-D dataset actions are executed: joints + gripper (qpos) or EEF pose + gripper (ee).
    action_type: Literal["auto", "qpos", "ee"] = "auto"
    task_config: Literal["demo_clean", "demo_randomized"] = "demo_clean"
    instruction_type: Literal["auto", "seen", "unseen"] = "auto"  # auto: the task config's eval_instruction.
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
    # Expert-checked trial seeds per task (random mode); default robot_data/robotwin2/eval_trials.
    trial_cache_dir: str | None = None
    train_dataset_root: str | None = None  # Converted dataset for a single task.
    train_episodes: list[int] | None = None  # Converted IDs; omitted means all episodes in ID order.
    train_manifest: str | None = None  # JSON task -> {dataset_root, optional episodes}.
    # Touched while the client makes progress; the launcher restarts a client whose heartbeat goes stale.
    heartbeat_file: str | None = None


def select_tasks(args: ClientArgs) -> list[str]:
    selected = list(dict.fromkeys(args.tasks))
    unknown = set(selected) - set(TASKS)
    if unknown or not selected:
        raise ValueError(f"Invalid task selection: {sorted(unknown) if unknown else 'empty'}")
    return selected


def shard_episodes(num_trials: int, args: ClientArgs) -> range:
    """Episode indices of a task that this client's shard runs."""
    return range(args.shard_index, num_trials, args.num_shards)


def build_policy_batch(obs: dict, args: ClientArgs, task: str, cameras: tuple[str, ...]) -> dict:
    # Dataset 'world' is the SAPIEN world frame: camera_from_world comes straight from the camera.
    keys = ["observation.state", "task"]
    for camera in cameras:
        keys.append(f"observation.images.{camera}")
        keys.extend((f"observation.images.{camera}_depth",
                     f"observation.camera_intrinsics.{camera}",
                     f"observation.camera_from_world.{camera}",
                     f"observation.camera_depth_range.{camera}"))
    # repo_id selects the per-task config, including the arm layout of the 28-D state.
    return {**{key: [obs[key]] for key in keys}, "repo_id": [args.repo_id or task]}


def heartbeat() -> None:
    """Touch ``ClientArgs.heartbeat_file`` at most every ``HEARTBEAT_INTERVAL`` seconds.

    Called from the main thread between simulator calls, so a renderer frozen inside a native call (A100
    Xid 109) stops it."""
    path, now = _HEARTBEAT["path"], time.monotonic()
    if path is not None and now - _HEARTBEAT["last"] >= HEARTBEAT_INTERVAL:
        Path(path).touch()
        _HEARTBEAT["last"] = now


def wait_for_server(client: PolicyClient, args: ClientArgs) -> None:
    deadline = time.monotonic() + args.server_wait_timeout
    while not client.ping():
        heartbeat()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Policy server readiness deadline expired")
        time.sleep(min(args.server_retry_interval, remaining))


def find_trial_seed(env: RoboTwin2Env, cursor: int, args: ClientArgs) -> tuple[int, dict, list[dict]]:
    """Upstream's expert check: the first seed from ``cursor`` whose scripted expert succeeds.

    Returns the seed, the expert run's ``info`` (placeholders of the instruction templates) and the
    skipped seeds with their reasons. The scene is closed afterwards.
    """
    unstable_error = upstream()["UnStableError"]
    skipped = []
    for seed in range(cursor, cursor + args.max_seed_attempts):
        heartbeat()
        try:
            env.reset_simulator(seed, need_plan=True)
            result = env.play_expert()
        except unstable_error:
            skipped.append({"seed": seed, "reason": "unstable"})
            env.close_scene()
            continue
        except Exception as exc:  # upstream also skips seeds whose expert run raises
            LOGGER.warning("Expert check error on seed %d: %s: %s", seed, type(exc).__name__, exc)
            skipped.append({"seed": seed, "reason": f"expert_error: {type(exc).__name__}"})
            env.close_scene(clear_cache=True)
            continue
        if not result["expert_ok"]:
            skipped.append({"seed": seed, "reason": "expert_failed"})
            env.close_scene()
            continue
        env.close_scene()
        return seed, result["info"], skipped
    raise RuntimeError(f"No seed with a successful expert run in [{cursor}, {cursor + args.max_seed_attempts})")


def cached_trial(env: RoboTwin2Env, path: Path, index: int, args: ClientArgs) -> tuple[int, str, list[dict]]:
    """Seed, instruction and skipped seeds of random trial ``index`` from the task's trial cache.

    The cache lists the expert-checked trials in seed order (``{"seed", "info", "skipped_seeds"}``); missing
    entries up to ``index`` are found with ``find_trial_seed`` and written under a file lock, so concurrent
    runs of the task share them. The instruction is drawn as upstream does from the ``num_trials_per_task``
    templates of ``instruction_type`` filled with the trial's ``info``.
    """
    with FileLock(str(path) + ".lock"):
        cache = (json.loads(path.read_text()) if path.exists() else
                 dict(task=env.task_name, task_config=args.task_config, seed=args.seed,
                      seed_base=SEED_BASE * (1 + args.seed), trials=[]))
        while len(cache["trials"]) <= index:
            trials = cache["trials"]
            cursor = trials[-1]["seed"] + 1 if trials else cache["seed_base"]
            seed, info, skipped = find_trial_seed(env, cursor, args)
            trials.append(dict(seed=seed, info=info, skipped_seeds=skipped))
            cache["versions"] = {name: version(name) for name in ("sapien", "mplib")}
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(cache, indent=1))
            os.replace(temporary, path)
    trial = cache["trials"][index]
    instruction = env.pick_instruction(trial["info"], trial["seed"], args.instruction_type, args.num_trials_per_task)
    return trial["seed"], instruction, trial["skipped_seeds"]


def train_state_instruction(train_state: dict, instruction_type: str) -> str:
    """The stored instruction list of a converted episode, drawn as upstream draws a trial's."""
    scene = json.loads((Path(train_state["dataset_root"]) / "meta/extras"
                        / f"episode_{train_state['dataset_episode_id']:06d}" / "sim_scene.json").read_text())
    candidates = scene["instructions"][instruction_type]
    return random.Random(f"{int(train_state['seed'])}:select").choice(candidates)


def run_episode(client, env: RoboTwin2Env, task: str, episode_idx: int, episode_seed: int, instruction: str,
                args: ClientArgs, video_path: Path | None = None) -> dict:
    horizon = args.max_steps if args.max_steps is not None else env.max_episode_steps
    record = dict(success=False, steps=0, horizon=horizon, episode_seed=episode_seed, status="ok",
                  termination_reason="timeout", task_description=instruction)
    writer = None
    timings = env.timings
    try:
        env.reset_simulator(episode_seed, need_plan=True)
        env.set_instruction(instruction)
        with record_time(timings, "initial_observation"):
            obs, info = env.observe(), env.status()
        with record_time(timings, "policy_reset"):
            client.reset(options={"task": task, "episode_idx": episode_idx, "seed": episode_seed})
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
        video_obs = obs
        while True:
            if writer is not None:
                try:
                    with record_time(timings, "video_write"):
                        writer.append_data(np.concatenate(
                            [video_obs[f"observation.images.{camera}"] for camera in env.camera_names], axis=1))
                except Exception:
                    LOGGER.exception("Could not write video %s", video_path)
                    try:
                        with record_time(timings, "video_close"):
                            writer.close()
                    except Exception:
                        LOGGER.exception("Could not finish video %s", video_path)
                    finally:
                        writer = None
            if info["success"]:
                record.update(success=True, termination_reason="success")
                break
            if info["terminated"] or record["steps"] >= horizon:
                break  # take_action step limit (upstream step_lim) or the client-side cap
            if action_index == len(chunk):
                with record_time(timings, "policy_request"):
                    output = client.get_action(build_policy_batch(obs, args, task, env.camera_names),
                                               options=options)
                chunk = np.asarray(output.action[0], dtype=np.float32)
                if (chunk.ndim != 2 or chunk.shape[1] != ROBOT_DIM or len(chunk) < args.replan_steps
                        or not np.isfinite(chunk).all()):
                    raise ValueError(f"Expected (chunk >= replan_steps, {ROBOT_DIM}) actions, got {chunk.shape}")
                chunk = chunk[:args.replan_steps]
                action_index = 0
            # Policy observations are needed only at chunk boundaries.
            chunk_finished = action_index + 1 == len(chunk)
            heartbeat()
            _, _, _, info = env.step_dataset_action(chunk[action_index], render=False)
            if chunk_finished:
                with record_time(timings, "step_observation"):
                    obs = env.observe()
                video_obs = obs
            elif writer is not None:
                with record_time(timings, "video_observation"):
                    video_obs = env.render_rgb()
            action_index += 1
            record["steps"] = info["steps"]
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
        env.close_scene()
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
    versions = {name: version(name) for name in ("sapien", "mplib")}
    # Scheduling and reporting options do not change an episode's identity.
    excluded = {"host", "port", "ping_timeout_ms", "server_wait_timeout", "server_retry_interval",
                "output_dir", "result_file", "save_video", "save_time", "tasks", "shard_index",
                "num_shards", "max_seed_attempts", "trial_cache_dir", "heartbeat_file"}
    protocol = {key: value for key, value in dataclasses.asdict(args).items() if key not in excluded}
    # Train-state identity uses resolved data rather than manifest spelling.
    for key in ("init_mode", "train_dataset_root", "train_episodes", "train_manifest"):
        protocol.pop(key)
    if args.init_mode == "train_state":
        protocol.update(init_mode=args.init_mode, train_states=train_states)
    protocol.update(client_protocol=1, seed_base=SEED_BASE * (1 + args.seed), versions=versions)
    protocol["pretrained_path"] = str(Path(args.pretrained_path).expanduser().resolve())
    run_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    return dict(run_id=run_id, protocol=protocol, args=dataclasses.asdict(args), tasks=tasks,
                horizons={task: args.max_steps or TASK_STEP_LIMITS[task] for task in tasks})


def close_env(env) -> None:
    if env is not None:
        try:
            env.close()
        except Exception:
            LOGGER.exception("Could not close environment")


def run_task(client, task: str, args: ClientArgs, run_id: str, result_file: Path, output_dir: Path,
             trial_cache: Path, selection: dict | None = None) -> None:
    completed = completed_records(result_file, run_id)
    num_trials = len(selection["episodes"]) if selection is not None else args.num_trials_per_task
    episodes = shard_episodes(num_trials, args)
    pending = [i for i in episodes if (task, i) not in completed]
    task_records = [completed[(task, i)] for i in episodes if (task, i) in completed]
    evaluated_episodes = len(task_records)
    successes = sum(record["success"] for record in task_records)
    shard = f" [shard {args.shard_index}/{args.num_shards}]" if args.num_shards > 1 else ""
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
                seed=selection["seeds"][episode_idx],
            )
            skipped = []
            try:
                # Every trial of a task rebuilds the scene in one wrapper.
                if env is None:
                    env = RoboTwin2Env(task, task_config=args.task_config, eval_mode=True,
                                       use_depth=True,
                                       action_type=args.action_type, timings=timings)
                env.timings = timings
                if train_state is not None:
                    episode_seed = int(train_state["seed"])
                    instruction = train_state_instruction(train_state, args.instruction_type)
                else:
                    with record_time(timings, "expert_check"):
                        episode_seed, instruction, skipped = cached_trial(env, trial_cache, episode_idx, args)
                video = output_dir / "videos" / run_id / task / f"episode-{episode_idx}.mp4" if args.save_video else None
                outcome = run_episode(client, env, task, episode_idx, episode_seed, instruction, args, video)
            except Exception as exc:
                LOGGER.exception("%s episode %d could not start", task, episode_idx)
                outcome = dict(episode_seed=None, horizon=args.max_steps or TASK_STEP_LIMITS[task], status="error",
                               success=False, steps=0, termination_reason="error",
                               error=f"{type(exc).__name__}: {exc}")
            record = {}
            if timings is not None:
                timings["episode_total"] = dict(seconds=time.perf_counter() - episode_start, count=1)
                record["timings"] = timings
            record.update(run_id=run_id, task_name=task, seed=args.seed, server_seed=args.server_seed,
                          episode_idx=episode_idx, init_mode=args.init_mode, action_noise_mode=args.action_noise_mode,
                          task_config=args.task_config, instruction_type=args.instruction_type,
                          action_type=args.action_type, skipped_seeds=skipped, **outcome)
            if train_state is not None:
                record.update(train_state)
            append_record(result_file, record)
            LOGGER.info("%s episode %d: %s success=%s steps=%d seed=%s", task, episode_idx,
                        record["status"], record["success"], record["steps"], record["episode_seed"])
            if record["status"] == "ok":
                evaluated_episodes += 1
                successes += int(record["success"])
            progress.update(1)
            progress.set_postfix(
                estimate_sr=(f"{100 * successes / evaluated_episodes:.2f}%"
                             if evaluated_episodes else "N/A"),
                accumulated_sr=f"{100 * successes / len(episodes):.2f}%",
            )
            # Do not reuse a wrapper left in an unknown state.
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
                             errors=errors, skipped_seeds=sum(len(r.get("skipped_seeds", [])) for r in records),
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
    if args.seed < 0:
        raise ValueError("Require a non-negative seed")
    if args.init_mode == "random" and not 0 < args.num_trials_per_task < 1000:
        raise ValueError("Require 1..999 random trials per task")
    if min(args.num_denoise_steps, args.replan_steps, args.max_seed_attempts, args.ping_timeout_ms,
           args.server_wait_timeout, args.server_retry_interval) <= 0:
        raise ValueError("Step counts, seed attempts and timeouts must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard_index < num_shards")
    if args.task_config not in TASK_CONFIGS:
        raise ValueError(f"Unknown task_config {args.task_config}")
    if args.instruction_type == "auto":
        # Upstream's default: the task config's eval_instruction (demo_clean seen, demo_randomized unseen).
        config = robotwin_root() / "env_cfg" / "task_config" / f"{args.task_config}.yml"
        args = dataclasses.replace(args, instruction_type=yaml.safe_load(config.read_text())["eval_instruction"])
    if args.instruction_type not in INSTRUCTION_TYPES:
        raise ValueError(f"Unknown instruction_type {args.instruction_type}")
    if args.action_type == "auto":
        # Both execution forms read the same 28-D prediction; joints are upstream's native control.
        args = dataclasses.replace(args, action_type="qpos")
    tasks = select_tasks(args)
    train_states = resolve_train_states(args, tasks)

    _HEARTBEAT["path"] = args.heartbeat_file
    client = PolicyClient(args.host, args.port, timeout_ms=args.ping_timeout_ms)
    wait_for_server(client, args)
    # Paths are resolved before the simulator import changes the working directory.
    output_dir = Path(args.output_dir).expanduser().resolve()
    result_file = Path(args.result_file).expanduser().resolve() if args.result_file else output_dir / "episodes.jsonl"
    trial_cache_dir = (Path(args.trial_cache_dir).expanduser().resolve() if args.trial_cache_dir
                       else REPOSITORY / "robot_data" / "robotwin2" / "eval_trials") / args.task_config / f"seed{args.seed}"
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
        run_task(client, task, args, run_id, result_file, output_dir, trial_cache_dir / f"{task}.json",
                 train_states.get(task))
    trial_counts = {task: len(train_states[task]["episodes"]) if train_states else args.num_trials_per_task
                    for task in tasks}
    summary = summarize_results(result_file, run_id, tasks, trial_counts)
    rates = [item["success_rate"] for item in summary.values() if item["success_rate"] is not None]
    report = dict(run_id=run_id, init_mode=args.init_mode, task_config=args.task_config,
                  instruction_type=args.instruction_type, tasks=summary,
                  task_mean_success_rate=sum(rates) / len(rates) if rates else None)
    (run_dir / f"{tag}-summary.json").write_text(json.dumps(report, indent=2))
    # The summary covers every shard; only this shard's episodes decide its exit status.
    completed = completed_records(result_file, run_id)
    if any((task, i) not in completed for task in tasks for i in shard_episodes(trial_counts[task], args)):
        raise RuntimeError("Evaluation incomplete; error episodes are recorded and can be retried")


if __name__ == "__main__":
    tyro.cli(main)
