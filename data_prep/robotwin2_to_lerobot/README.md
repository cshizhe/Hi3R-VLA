# RoboTwin 2.0 official demos to LeRobot RGB-D

The converter replays every official `demo_clean` episode of one task through `RoboTwin2Env`
(`hi3r_vla/robot_envs/robotwin2_utils`): the scene is rebuilt from the episode's seed and the official
actions are executed one by one. It writes one LeRobot v2.1 RGB-D dataset per task: RGB and 12-bit depth
videos, per-frame calibration, uint16 instance masks and the seed that rebuilds each scene. Run it in the `robotwin2` environment
([installation](../../experiments/robotwin2/README.md)) from the Hi3R-VLA repository root, on a node
with a Vulkan-capable GPU, with `ROBOTWIN2_SRC` pointing to the RoboTwin checkout.

## Convert

```bash
# All 50 tasks on Jean Zay (array job in the registry order of robotwin2_utils/tasks.py,
# one V100 per task, existing outputs skipped; extra arguments go to convert.py):
mkdir -p slurm_logs
sbatch job_scripts/jz/robotwin2/1_data_generation/convert.slurm

# One task (--max-episodes 1 doubles as a smoke test):
bash data_prep/robotwin2_to_lerobot/convert.sh \
  --task beat_block_hammer \
  --output-root robot_data/robotwin2/lerobot_rgbd/beat_block_hammer \
  [--max-episodes 1] [--episodes 0 4 10]
```

- The source is the extracted official archive `<raw-root>/<task>/<task>/aloha_agilex/` (`--raw-root`
  defaults to `robot_data/robotwin2/raw/demo_clean`): `seed.txt` (one seed per episode, in episode
  order), `data/episode_%07d.hdf5`, `instruction/episode_%07d.json` and `scene_info.json`. `--episodes`
  takes official episode indices.
- The scene config is fixed to `demo_clean`, the config the official demos were recorded in.
- `--clear-cache-freq` (5) clears the SAPIEN render cache every N episodes.
- Defaults live in `convert.py`; the Slurm template only sets the task paths and forwards extra
  arguments, e.g. `sbatch .../convert.slurm --clear-cache-freq 2`.
- An existing output, `.partial` or `.depth-staging` directory is an error. After an interrupted run,
  remove it or choose a new path.
- An episode that fails to read or replay (e.g. an unstable scene) is skipped and listed in
  `meta/extras/failed_episodes.jsonl` with the reason and traceback. A replay that does not reach
  success is written with `episode.success = false`; `provenance.json` `source_episodes` / `seeds` list
  the written episodes, by output episode ID.

## Frames and actions

Everything is in the SAPIEN world frame `robotwin_world`: z up, table top at 0.74 m (minus the random
table height), robot base at (0, -0.65, 0) rotated 90° about z. Units are metres, quaternions are
**xyzw** with the largest-magnitude component positive (RoboTwin's wxyz is converted in `actions.py`),
and cameras use OpenCV axes.

- `observation.state`: 28-D `[left14, right14]`, per arm `[eef xyz, eef xyzw, gripper, joint0..joint5]`.
  The EEF pose is `robot.get_*_ee_pose()` (the EE link rotated by the embodiment's
  `global_trans_matrix @ delta_matrix`, offset `gripper_bias - 0.12` m along its x axis), the gripper is
  normalized to [0, 1] (0 closed, 1 open) and the joints are the drive targets of the six arm joints
  (`get_*_arm_jointState`), as in upstream's `joint_action/vector`.
- `action`: the official action row in the dataset layout, i.e. the official state of the next
  recorded snapshot (upstream's convention, `action[t] == state[t + 1]` in the HDF5). Its joint and
  gripper part is what the replay executes; its EEF pose is the official next pose, so executing the pose
  (`ee`) means "move to the next official pose". `next.done` marks the last written sample.
- Executing an action: `actions.dataset_to_qpos` gives upstream's 14-D
  `[left_joint6, left_gripper, right_joint6, right_gripper]` for `take_action(action_type="qpos")`;
  `actions.dataset_to_ee` gives `[left_xyz, left_wxyz, left_gripper, right_xyz, right_wxyz, right_gripper]`
  for `take_action(action_type="ee")`.
- Cameras: `head` (`head_camera`, static), `wrist_left` (`left_camera`) and `wrist_right`
  (`right_camera`), 320x240, vertical fov 37°. Intrinsics are SAPIEN's `get_intrinsic_matrix()`,
  `observation.camera_from_world.<cam>` is `get_extrinsic_matrix()` (world to OpenCV camera) completed
  to 4x4, `camera_to_world` its inverse; `camera_sim_depth_range` is the camera's near/far (0.1 / 100 m).
- One frame per official sample, rendered before its action is executed. The official samples are the
  upstream recorder's snapshots (before, every `save_freq = 15` simulation steps (60 ms) during, and
  after each expert move primitive); data is stored at a nominal 15 FPS. Consecutive duplicate samples at
  primitive boundaries are kept, as in the official data.

## Reconstruction and labels

- Initial state: RoboTwin cannot restore an arbitrary state, and the HDF5 stores no object poses. Each
  episode's scene is rebuilt with `setup_demo(seed=...)` in data-collection mode (`eval_mode=False`, as
  `collect_data.py`), which places the objects exactly as in the official run (only `np.random` and
  `torch` are seeded upstream, and the scene sampling uses only `np.random`); the robot starts at its home
  pose, which should equal the official `state[0]` (the initial drift checks it). The scripted expert is
  not run, so cuRobo is not used.
- Replay: every official action row is executed with `take_action(action_type="qpos")`: each arm moves
  from its current drive target to the row's joint targets along a TOPP path (50 fixed steps when TOPP
  fails or the path is empty), the grippers interpolate linearly, and `check_success` runs after every
  simulation step. The official run followed one continuous planned trajectory, so the replay's timing
  differs (it stops at every sample) and contacts can diverge.
- The replay stops after the first step whose success check holds, which is the last frame of a
  successful episode; a failed replay runs every row. `observation.success` (pre-action),
  `next.success`, `episode.success` and `next.done` are stored per frame, and
  `meta/extras/successful_episode_ids.json` lists the successful output episodes. The data configs drop
  unsuccessful episodes (`unsuccessful_episodes: drop`).
- `meta/extras/episode_XXXXXX/replay_drift.json` stores the per-frame error of the replayed pre-action
  state against the official state (`eef_pos_m`, `eef_rot_rad`, `gripper`: max over arms; `joint_rad`:
  max over arm joint targets), and `episode_outcomes.jsonl` summarizes its initial/max/final values with
  the success flags. Joint targets match by construction after the first step; the EEF error measures
  tracking, and a nonzero initial error means the home pose differs from the official one.
- Depth is the z of the SAPIEN `Position` texture in metres; pixels whose fourth channel is >= 1 hit
  nothing and encode as 8 m, excluded by `camera_depth_range` (`[0.1, 7.9]` m). The shared 12-bit log
  codec is used.
- Masks (`segmasks/` LMDB) hold one uint16 instance id per pixel (0 = background): every link of the robot
  is one `robot` instance, `table` and `wall` one instance each, and every other rendered entity or
  articulation (objects, clutter, cabinets) one `object` instance; ground, cameras and lights are 0.
  Ids come from the `Segmentation` texture's entity channel (`entity.per_scene_id`) and depend on the
  scene, so `instances.json` is written per episode. Robot points are **not** removed from the data.
- Instructions: `sim_scene.json["instructions"]` holds the official `seen` and `unseen` lists of the
  episode (`instruction/episode_%07d.json`, 100 each, generated upstream from the placeholders `{A}`
  object description and `{a}` arm, stored in `sim_scene.json["placeholders"]`). The dataset `task` text
  joins the `seen` list with `<br>` and the dataset draws one per sample.

## Success statistics

```bash
python data_prep/robotwin2_to_lerobot/success_stats.py [--root robot_data/robotwin2/lerobot_rgbd] [--output path.md]
```

Writes [`SUCCESS_STATS.md`](SUCCESS_STATS.md) in this folder from the converted tasks'
`episode_outcomes.jsonl` and `failed_episodes.jsonl`: official episodes, written episodes, unstable
scenes and other errors, replay successes and rate, frames per episode and the EEF drift, followed by the
tasks still converting (`.partial`) and those not converted. Needs no simulator; run it in the `hi3r_vla` environment.

## Output layout

```text
<output-root>/
  data/chunk-000/episode_XXXXXX.parquet
  videos/chunk-000/observation.images.<cam>{,_depth}/episode_XXXXXX.mp4
  segmasks/{data.mdb,lock.mdb}
  meta/{info.json,tasks.jsonl,episodes.jsonl,episodes_stats.jsonl}
  meta/extras/{provenance.json,episode_outcomes.jsonl,successful_episode_ids.json,failed_episodes.jsonl}
  meta/extras/episode_XXXXXX/{sim_scene.json,instances.json,replay_drift.json}
  README-layout.md
```

`meta/info.json["robotwin2_replay"]` records the full contract (names, frame, action definition, arm
layout, execution forms, replay, segmentation). Rebuilding an episode's scene needs the same RoboTwin
installation and `sim_scene.json["seed"]`:

```python
from hi3r_vla.robot_envs.robotwin2_utils import RoboTwin2Env

env = RoboTwin2Env("beat_block_hammer", task_config="demo_clean", eval_mode=True, action_type="qpos")
env.reset_simulator(seed)              # the scene of sim_scene.json["seed"]
observation = env.observe()
env.step_dataset_action(action)        # `action` rows of the parquet; action_type="ee" for the pose part
env.close()
```

Load the repositories with `class_name: RobotwinRGBDDataset`, which splits the 28-D vectors per arm
(slot 0 = left, slot 1 = right, arm ids `(1, 0)`) so that centering, rotation augmentation and rotation
conversion act on every arm's `[0:7]` pose: `states [2, 16]`, `actions [2, T, 16]` with rot6d. The
generic `LeRobotRGBDDataset` handles only `[0:7]` and would leave the right arm's pose unconverted.

## Visualization

Reads only the converted repository (no simulator). Run it in the `hi3r_vla` environment from the
repository root:

```bash
PYTHONPATH="$PWD" python viz_scripts/visualize_lerobot_rgbd.py \
  --dataset-root robot_data/robotwin2/lerobot_rgbd/beat_block_hammer --num-examples 8 --seed 7 \
  [--workspace -0.7 0.7 -0.9 0.6 0.6 1.6 --voxel-size 0.01 --outlier-radius 0.025] \
  --output viz_outputs/robotwin2/beat_block_hammer_rgbd_samples.html
```

Each arm's next `--action-horizon` `action` goals (orange = gripper closed, < 0.5) and the replayed
EEF poses after them (magenta, goal-to-reached error on hover) are overlaid. Inspect one converted task
this way before converting all of them.

## Ground-truth action replay

Executes the stored actions from each episode's seed, as a `train_state` evaluation does, and checks
success after every step (on a node that can render):

```bash
bash data_prep/robotwin2_to_lerobot/replay_gt_actions.sh \
  robot_data/robotwin2/lerobot_rgbd/* --output-dir /path/to/gt_replay \
  --action-type qpos|ee [--episodes 0 1] [--save-video]
```

`<output-dir>/episodes.jsonl` records `success`, `first_success_step`, `success_final` and the number of
`take_action` steps. Per-task rates go to `summary_<action_type>.json`, and completed episodes are skipped
on rerun. The scenes are rebuilt in evaluation mode, identical to the converted `demo_clean` scenes.
The converter already executes the `qpos` part, so the `qpos` rate should match the conversion's success
(it checks the evaluation path end to end); `ee` exercises the planner path.
