import os
from typing import List, Literal
import numpy as np
import dataclasses
import json
import jsonlines
from termcolor import colored, cprint
from tqdm import tqdm

import warnings
warnings.filterwarnings("ignore")

import torch.multiprocessing as mp

import tyro
from pyrep.errors import ConfigurationPathError, IKError
from rlbench.backend.exceptions import InvalidActionError
from rlbench.backend.utils import task_file_to_task_class

from hi3r_vla.robot_envs.rlbench_utils.environments import Mover, RLBenchEnv
from hi3r_vla.robot_envs.rlbench_utils.eval_utils import (
    project_action_chunks_on_image, save_images_to_video,
    set_random_seed, write_to_file, episode_seed, allocate_task_episodes,
    get_rlbench_robot_workspace
)

from hi3r_vla.utils.server_client import PolicyClient


CAMERA_NAMES = ("left_shoulder", "right_shoulder", "wrist", "front")


def add_rgbd_camera_observation(batch, observation):
    """Add all calibrated metric RGB-D views to a policy request."""

    for camera_name in CAMERA_NAMES:
        camera_index = CAMERA_NAMES.index(camera_name)
        rgb = np.asarray(observation["rgb"][camera_index])
        depth = np.asarray(observation["depth"][camera_index], dtype=np.float32)
        intrinsics = np.asarray(
            observation["camera_intrinsics"][camera_name], dtype=np.float32
        )
        camera_to_world = np.asarray(
            observation["camera_extrinsics"][camera_name], dtype=np.float32
        )
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(
                f"RGB for {camera_name!r} must have shape [H,W,3], got {rgb.shape}."
            )
        if depth.shape != rgb.shape[:2]:
            raise ValueError(
                f"Depth for {camera_name!r} must match RGB resolution; "
                f"got {depth.shape} and {rgb.shape[:2]}."
            )
        if intrinsics.shape != (3, 3) or camera_to_world.shape != (4, 4):
            raise ValueError(f"Invalid calibration shape for camera {camera_name!r}.")
        if not (
            np.all(np.isfinite(intrinsics))
            and np.all(np.isfinite(camera_to_world))
        ):
            raise ValueError(f"Non-finite calibration for camera {camera_name!r}.")

        batch[f"observation.images.{camera_name}_image"] = [rgb]
        batch[f"observation.depths.{camera_name}"] = [depth]
        batch[f"observation.camera_intrinsics.{camera_name}"] = [intrinsics]
        batch[f"observation.camera_from_world.{camera_name}"] = [
            np.linalg.inv(camera_to_world).astype(np.float32)
        ]
    return batch


@dataclasses.dataclass
class ClientArgs:
    seed: int = 7  # Random Seed (for reproducibility)

    # rlbench
    # test_level: str = "l1"  # l1, l2, l3, l4
    taskvar: str = ""
    taskvar_file: str = ""
    tasks: List[str] = ()  # only evaluate the taskvars of these tasks (default: all)
    # taskvar: num_episodes per taskvar; task: num_episodes per task, split evenly over its variations
    # (remainder to seeded random variations; with more variations than episodes, a seeded subset).
    episode_allocation: Literal["taskvar", "task"] = "taskvar"
    num_episodes: int = 25  # Number of episodes per taskvar or per task (episode_allocation)
    max_steps: int = 25  # Maximum number of steps per episode
    image_size: int = 256
    microstep_data_dir: str = ""
    select_cameras: List[str] = ("front", "left_shoulder", "right_shoulder", "wrist")

    no_env_reward: bool = False
    stop_with_policy: bool = False

    # model
    repo_id: str = ""  # post-process: norm and unnorm state/action
    pretrained_path: str = ""
    delta_action: bool = False

    replan_steps: int = 8
    # stream: server noise from its global RNG; fixed: the server seed for every request (Hi3R-VLA).
    action_noise_mode: Literal["stream", "fixed"] = "stream"
    clip_within_workspace: bool = False
    action_ensemble: bool = False

    # server-client
    num_workers: int = 1
    host: str = "localhost"
    port: int = 15000
    
    # output
    save_video: bool = False
    save_obs_outs: bool = False
    project_action_on_image: bool = False
    save_dir: str = ""

    verbose: bool = False


def save_obs_state(output_dir, obs_id, obs_state_dict):
    np.savez(os.path.join(output_dir, f"obs_{obs_id:06d}.npz"), **obs_state_dict)

def write_transition(output_dir, transition):
    with jsonlines.open(os.path.join(output_dir, "transitions.jsonl"), "a", flush=True) as outf:
        outf.write(transition)


def is_action_similar(prev_action, action):
    pos_delta = prev_action[:3] - action[:3]
    prev_quat = prev_action[3:7]
    curr_quat = action[3:7]
    quat_norm = float(np.dot(prev_quat, prev_quat) * np.dot(curr_quat, curr_quat))
    quat_dot = float(np.dot(prev_quat, curr_quat))
    if (
        np.dot(pos_delta, pos_delta) < 1e-3
        and quat_norm > 0.0
        and (quat_dot * quat_dot / quat_norm) > 0.999
        and (prev_action[7] > 0.5) == (action[7] > 0.5)
    ):
        return True
    return False


def producer_fn(proc_id, args, task_str, assignments, pred_file):
    """Evaluate one task in one simulator; ``assignments`` lists its ``(variation, episodes)``."""

    policy_client = PolicyClient(args.host, args.port)
    policy_options = {"action_noise_mode": args.action_noise_mode}

    is_server_running = False
    while not is_server_running:
        is_server_running = policy_client.ping()
    print(f"Server is running on host {args.host} port {args.port}")

    env = RLBenchEnv(
        data_path=args.microstep_data_dir,
        apply_rgb=True,
        apply_depth=True,
        apply_pc=True,
        apply_cameras=CAMERA_NAMES,
        headless=True,
        image_size=[args.image_size, args.image_size],
        cam_rand_factor=0,
        cam_params_to_opencv=True,
        use_metric_depth=True,
    )

    env.env.launch()
    task_type = task_file_to_task_class(task_str)
    task = env.env.get_task(task_type)
    move = Mover(task, max_tries=10)

    for variation_id, num_episodes in assignments:
        taskvar = f"{task_str}+{variation_id}"
        task.set_variation(variation_id)

        if args.microstep_data_dir != "":
            episodes_dir = os.path.join(args.microstep_data_dir, task_str, f"variation{variation_id}", "episodes")
            demos = []
            if os.path.exists(str(episodes_dir)):
                episode_ids = os.listdir(episodes_dir)
                episode_ids.sort(key=lambda ep: int(ep[7:]))
                for idx, ep in enumerate(episode_ids):
                    try:
                        demo = env.get_demo(task_str, variation_id, idx, load_images=False)
                        demos.append(demo)
                    except Exception as e:
                        print("\tProblem to load demo_id:", idx, ep)
                        print(e)
            num_episodes = len(demos)
        else:
            demos = None

        success_rate = 0
        for episode_id in tqdm(range(num_episodes)):
            replay_images = []
            # Per-episode seed: the scene does not depend on earlier episodes or on the grouping.
            set_random_seed(episode_seed(args.seed, variation_id, episode_id))

            if demos is None:
                instructions, obs = task.reset()
            else:
                print("Resetting to demo", episode_id)
                instructions, obs = task.reset_to_demo(demos[episode_id])  # type: ignore

            # instruction = random.choice(instructions)
            instruction = instructions[0]
            action_plan = []

            obs_state_dict = env.get_observation(obs)
            move.reset(obs_state_dict["gripper"])

            if args.save_obs_outs:
                output_dir = os.path.join(args.save_dir, "obs_outs", taskvar, f"episode_{episode_id:06d}")
                replans_dir = os.path.join(output_dir, "replans")
                os.makedirs(replans_dir, exist_ok=True)
                open(os.path.join(output_dir, "transitions.jsonl"), "w").close()
                with open(os.path.join(output_dir, "meta.json"), "w") as outf:
                    json.dump(
                        {
                            "taskvar": taskvar,
                            "task": task_str,
                            "variation": variation_id,
                            "episode_id": episode_id,
                            "instruction": instruction,
                            "seed": args.seed,
                            "repo_id": args.repo_id,
                            "replan_steps": args.replan_steps,
                            "select_cameras": list(args.select_cameras),
                        },
                        outf,
                        indent=2,
                    )
                save_obs_state(output_dir, 0, obs_state_dict)

            prev_action = None
            current_replan_file = None
            current_replan_step = None
            has_reward_accumulated = False
            for step_id in range(args.max_steps):
                state = obs_state_dict["gripper"]

                # if not action_plan:
                if step_id % args.replan_steps == 0:
                    batch = {
                        "observation.state": [state],
                        "task": [instruction],
                        "repo_id": [args.repo_id],
                    }
                    
                    if args.save_video:
                        replay_images.append([])
                    add_rgbd_camera_observation(batch, obs_state_dict)
                    if args.save_video:
                        for cam_name in args.select_cameras:
                            rgb_image = obs_state_dict["rgb"][CAMERA_NAMES.index(cam_name)]
                            replay_images[-1].append(np.array(rgb_image))

                    ov_out = policy_client.get_action(batch, options=policy_options)
                    action_chunk = ov_out.action[0].copy()

                    # TODO: rotation delta is not simple addition, here only perform delta on position
                    if args.delta_action:
                        abs_action_chunk = [state[:3]]
                        for action in action_chunk:
                            abs_action_chunk.append(abs_action_chunk[-1] + action[:3])
                        action_chunk = np.concatenate(
                            [np.array(abs_action_chunk[1:]), action_chunk[:, 3:]], 1
                        )

                    assert len(action_chunk) >= args.replan_steps, (
                        f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                    )
                    if args.action_ensemble:
                        for i, action in enumerate(action_plan):
                            # action_plan[i] = (action + action_chunk[i]) / 2
                            # TODO: only ensemble position not rotation
                            action_plan[i][:3] = (action[:3] + action_chunk[i, :3]) / 2
                            action_plan[i][3:] = action_chunk[i, 3:]
                        action_plan.extend(action_chunk[len(action_plan):])
                    else:
                        action_plan.extend(action_chunk[: args.replan_steps])

                    if args.save_video:
                        if args.project_action_on_image:
                            for c, cam_name in enumerate(args.select_cameras):
                                extrinsics = obs_state_dict["camera_extrinsics"][cam_name]
                                intrinsics = obs_state_dict["camera_intrinsics"][cam_name]
                                replay_images[-1][c] = project_action_chunks_on_image(
                                    replay_images[-1][c], action_chunk, extrinsics, intrinsics
                                )
                        replay_images[-1] = np.concatenate(replay_images[-1], 1)

                    if args.save_obs_outs:
                        current_replan_file = os.path.join("replans", f"step_{step_id:06d}.npz")
                        np.savez(os.path.join(output_dir, current_replan_file), action_chunk=action_chunk)
                    current_replan_step = step_id

                # action = action_plan.popleft()
                action = action_plan[0]
                action_plan = action_plan[1:]

                if prev_action is None:
                    prev_action = action.copy()
                elif args.stop_with_policy:
                    if is_action_similar(prev_action, action):
                        if args.save_obs_outs:
                            write_transition(
                                output_dir,
                                {
                                    "step_id": step_id,
                                    "obs_before": f"obs_{step_id:06d}.npz",
                                    "obs_after": None,
                                    "executed_action": None,
                                    "candidate_action": np.asarray(action).tolist(),
                                    "reward": reward,
                                    "terminate": True,
                                    "is_replan": step_id == current_replan_step,
                                    "replan_file": current_replan_file,
                                    "action_chunk_index": None if current_replan_step is None else step_id - current_replan_step,
                                    "stop_reason": "policy",
                                },
                            )
                        break
                    prev_action = action.copy()

                if args.clip_within_workspace:
                    workspace = get_rlbench_robot_workspace()
                    action[0] = np.clip(action[0], a_min=workspace["X_BBOX"][0], a_max=workspace["X_BBOX"][1])
                    action[1] = np.clip(action[1], a_min=workspace["Y_BBOX"][0], a_max=workspace["Y_BBOX"][1])
                    action[2] = np.clip(action[2], a_min=workspace["Z_BBOX"][0], a_max=workspace["Z_BBOX"][1])

                # update the observation based on the predicted action
                try:
                    obs, reward, terminate, _ = move(action, verbose=False)
                    # error_type = None
                    obs_state_dict = env.get_observation(obs)  # type: ignore
                    if args.save_obs_outs:
                        save_obs_state(output_dir, step_id + 1, obs_state_dict)
                        write_transition(
                            output_dir,
                            {
                                "step_id": step_id,
                                "obs_before": f"obs_{step_id:06d}.npz",
                                "obs_after": f"obs_{step_id + 1:06d}.npz",
                                "executed_action": np.asarray(action).tolist(),
                                "reward": float(reward),
                                "terminate": bool(terminate),
                                "is_replan": step_id == current_replan_step,
                                "replan_file": current_replan_file,
                                "action_chunk_index": None if current_replan_step is None else step_id - current_replan_step,
                            },
                        )
                    if reward == 1:
                        if not has_reward_accumulated:
                            success_rate += 1 / num_episodes
                            has_reward_accumulated = True
                        if not args.no_env_reward:
                            break
                    # if terminate:
                    #     print("The episode has terminated!")

                except (IKError, ConfigurationPathError, InvalidActionError) as e:
                    print(taskvar, episode_id, step_id, e)
                    # error_type = str(e)
                    if args.save_obs_outs:
                        write_transition(
                            output_dir,
                            {
                                "step_id": step_id,
                                "obs_before": f"obs_{step_id:06d}.npz",
                                "obs_after": None,
                                "executed_action": np.asarray(action).tolist(),
                                "reward": 0.0,
                                "terminate": True,
                                "is_replan": step_id == current_replan_step,
                                "replan_file": current_replan_file,
                                "action_chunk_index": None if current_replan_step is None else step_id - current_replan_step,
                                "error": f"{type(e).__name__}: {e}",
                            },
                        )
                    reward = 0
                    break

            print(
                taskvar, "Episode", episode_id, "Step", step_id+1,
                "Reward", reward, "Accumulated SR: %.2f" % (success_rate * 100), 
                "Estimated SR: %.2f" % (success_rate * num_episodes / (episode_id+1) * 100)
            )
        
            if args.save_video:
                reward_str = "success" if reward == 1 else "failure"
                video_path = os.path.join(
                    args.save_dir, "videos", f"{taskvar}_episode_{episode_id:06d}_{reward_str}.mp4"
                )
                os.makedirs(os.path.dirname(video_path), exist_ok=True)
                save_images_to_video(replay_images, video_path, fps=5)


        print(f"Success Rate: {success_rate * 100:.2f}%")

        if pred_file is not None:
            write_to_file(
                pred_file,
                {
                    "task": task_str, "variation": variation_id,
                    "num_episodes": num_episodes, "sr": success_rate,
                    "checkpoint": args.pretrained_path,
                    "seed": args.seed,
                    "episode_allocation": args.episode_allocation,
                    **({"task_num_episodes": args.num_episodes} if args.episode_allocation == "task" else {}),
                }
            )

        print(colored(f"Taskvar: {taskvar} SR: {success_rate:.2f}", "black", "on_yellow"))

    env.env.shutdown()


def producer_entrypoint(proc_id, args, task_str, assignments, pred_file, producer_queue):
    """Run an evaluation worker and always notify the parent when it exits."""
    try:
        producer_fn(proc_id, args, task_str, assignments, pred_file)
    finally:
        producer_queue.put(proc_id)


def main(args: ClientArgs) -> None:
    if not args.select_cameras:
        raise ValueError("At least one --args.select_cameras value is required.")
    if len(args.select_cameras) != len(set(args.select_cameras)):
        raise ValueError("--args.select_cameras must not contain duplicates.")
    unknown_cameras = sorted(set(args.select_cameras) - set(CAMERA_NAMES))
    if unknown_cameras:
        raise ValueError(f"Unknown RLBench cameras: {unknown_cameras}.")
    print("select cameras", args.select_cameras)

    if args.taskvar:
        taskvars = [args.taskvar]
    elif args.taskvar_file:
        taskvars = json.load(open(args.taskvar_file))
    else:
        raise NotImplementedError("Must define taskvar or taskvar_file")
    variations_by_task = {}
    for taskvar in taskvars:
        task_str, variation_id = taskvar.rsplit("+", 1)
        if not args.tasks or task_str in args.tasks:
            variations_by_task.setdefault(task_str, []).append(int(variation_id))

    # Work units: (task, [(variation, episodes), ...]); a task-allocated unit shares one simulator.
    if args.episode_allocation == "task":
        units = [
            (task_str, allocate_task_episodes(task_str, sorted(variations), args.num_episodes, args.seed))
            for task_str, variations in variations_by_task.items()
        ]
    else:
        units = [
            (task_str, [(variation_id, args.num_episodes)])
            for task_str, variations in variations_by_task.items()
            for variation_id in variations
        ]

    # Skip taskvars already evaluated with this checkpoint, seed, allocation and episode count
    # (rows of earlier protocols lack the seed field and are re-evaluated).
    done = set()
    pred_file = os.path.join(args.save_dir, "results.jsonl") if args.save_dir else None
    if pred_file is not None and os.path.exists(pred_file):
        with jsonlines.open(pred_file, "r") as f:
            for item in f:
                if (
                    item["checkpoint"] == args.pretrained_path
                    and item.get("seed") == args.seed
                    and item.get("episode_allocation", "taskvar") == args.episode_allocation
                    and item.get("task_num_episodes", args.num_episodes) == args.num_episodes
                ):
                    done.add((f"{item['task']}+{item['variation']}", item["num_episodes"]))
        print(f"Exist #{len(done)} evaluated taskvars in {pred_file}.")
    units = [
        (task_str, [(v, n) for v, n in assignments if (f"{task_str}+{v}", n) not in done])
        for task_str, assignments in units
    ]
    units = [(task_str, assignments) for task_str, assignments in units if assignments]
    print(
        f"Evaluate #taskvars {sum(len(a) for _, a in units)}, #episodes {sum(n for _, a in units for _, n in a)}, "
        f"in {len(units)} simulator processes ({args.episode_allocation} allocation)"
    )
    if len(units) == 0:
        return

    producer_queue = mp.Queue(args.num_workers * 2)

    producers = {}
    next_proc_id = 0
    try:
        while next_proc_id < len(units) or producers:
            while (
                next_proc_id < len(units)
                and len(producers) < args.num_workers
            ):
                task_str, assignments = units[next_proc_id]
                print("start", next_proc_id, task_str, assignments)
                producer = mp.Process(
                    target=producer_entrypoint,
                    args=(
                        next_proc_id,
                        args,
                        task_str,
                        assignments,
                        pred_file,
                        producer_queue,
                    ),
                    name=task_str,
                )
                producer.start()
                producers[next_proc_id] = producer
                next_proc_id += 1

            finished_proc_id = producer_queue.get()
            finished_producer = producers.pop(finished_proc_id)
            finished_producer.join()
            if finished_producer.exitcode != 0:
                raise RuntimeError(
                    f"Evaluation worker {finished_producer.name!r} failed "
                    f"with exit code {finished_producer.exitcode}"
                )
    finally:
        for producer in producers.values():
            if producer.is_alive():
                producer.terminate()
        for producer in producers.values():
            producer.join()


if __name__ == "__main__":
    tyro.cli(main)
