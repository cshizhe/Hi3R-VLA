# RoboCasa-24 Human-50 to LeRobot RGB-D

The converter replays each original Human-50 HDF5 file through `RoboCasa24Env`
and writes one LeRobot v2.1 RGB-D dataset per task. Run it in the `robocasa24`
environment ([installation](../../experiments/robocasa24/README.md)) from the
Hi3R-VLA repository root, on a node that can render.

## Convert

```bash
# All 24 tasks on Jean Zay (array job, one V100 per task, existing outputs skipped):
sbatch job_scripts/jz/robocasa24/1_data_generation/convert.slurm --no-noop-filter

# One task:
bash data_prep/robocasa24_to_lerobot/convert.sh \
  --hdf5 robot_data/robocasa24/v0.1/single_stage/kitchen_drawer/OpenDrawer/2024-05-03/demo.hdf5 \
  --output-root robot_data/robocasa24/lerobot_rgbd/OpenDrawer \
  [--max-episodes 1] [--episodes 1 3] [--no-noop-filter]
```

- Task and control frequency come from the HDF5 metadata; resolution defaults to 256.
- `--filter-key 50_demos` (default) selects the upstream 50-episode mask of the 55
  stored episodes. Episodes are sorted by source ID and renumbered densely;
  `--episodes` takes source IDs (`demo_<id>`).
- An existing output, `.partial` or `.depth-staging` directory is an error: remove it
  or choose a new path after an interrupted run. Source HDF5 files are read-only.

## Frames and actions

Poses, camera extrinsics, point clouds and arm commands are expressed in the mobile
base's **center site** (including torso height). The fixed MuJoCo kitchen frame is
`sim_world`. Units are metres, quaternions are xyzw, cameras use OpenCV axes.

- State (9D): `grip_site` xyz + quaternion + two finger joint positions.
- `action` (13D): arm xyz + rotation (quaternion) + signed gripper + base x/y/yaw +
  torso + signed mode (positive: base mode). Arm values stay in **controller-input
  units** (±1 → ±0.05 m / ±0.5 rad); the quaternion encodes the rotation input, not a
  target orientation. Native y/x base channels are reordered to x/y.
- `action.absolute` (13D): the OSC goal pose of `grip_site` (pre-action pose plus the
  scaled delta) followed by the same gripper/base/torso/mode channels. Conversion
  fails if a delta exceeds the controller bounds. `RoboCasa24Env(action_type="absolute")`
  converts a goal back to a delta.
- Configs without `select_action_keys` load every `action*` key; select `[action]` or
  `[action.absolute]` explicitly.

Each frame stores `observation.robot.base_pose_in_sim_world`, `sim_world_from_base` and
`base_from_sim_world`. `observation.camera_from_world.<camera>` is **camera_from_base**
(`pointact_camera.world_frame`); base and sim-world camera transforms and intrinsics are
saved for every camera and frame. The wrapper calls `mujoco.mj_fwdPosition` after each
`env.step` so observations and success match the current state (physics unchanged).

## Reconstruction and labels

- `--replay-mode actions` (default) restores the initial state and executes every kept
  action; reward, success and done are measured after each step. Drift from the
  recorded states (EEF, base, gripper, objects, fixture joints) is saved per episode in
  `replay_drift.json` and summarized in `episode_outcomes.jsonl`.
- `--replay-mode states` restores recorded state t before rendering frame t; reward and
  done are unavailable (`*_valid` false).
- No-op filter (default on, `--no-noop-filter` disables it): skips actions with all arm,
  base and torso commands below 1e-4 and an unchanged gripper command; the first action
  is always kept. Skipped source IDs are listed in `episode_outcomes.jsonl`. Filtering
  lowers replay success on grasp-heavy tasks (see below).
- `observation.success` labels the pre-action state and `next.success` the post-action
  state; an episode succeeds if any state succeeds. `next.done` marks the last row only.

RGB, metric depth and instance masks are rendered at the same pre-action state. Depth
uses the shared 12-bit log quantizer in HEVC; no-hit pixels encode as 8 m and are
excluded by the saved depth range. Partially transparent geometry is made opaque by
default (`--no-opaque-transparent-geoms` keeps it).

Masks (`segmasks/` LMDB) hold one uint16 fine-region ID map per image, 0 = background.
`instances.json` (schema version 2) has the fine table `instances`, the coarse table
`parent_instances` and the `fine_to_parent` lookup. Fixtures are split into components
by type (drawers, cabinet doors/handles, sink spouts/handles, stove knobs, microwave
doors/buttons/trays, coffee-machine buttons), with joint/body hierarchy as fallback;
objects stay whole. Each record carries `semantic_label`, `part_label`, `task_roles`
and its parent. Controls modelled only as collision proxies have no pixels. Coarse mask:

```python
coarse_mask = np.asarray(metadata["fine_to_parent"], dtype=np.uint16)[fine_mask]
```

## Output layout

```text
<output-root>/
  data/chunk-000/episode_XXXXXX.parquet
  videos/chunk-000/observation.images.{left,right,wrist}{,_depth}/episode_XXXXXX.mp4
  segmasks/{data.mdb,lock.mdb}
  meta/{info.json,tasks.jsonl,episodes.jsonl,episodes_stats.jsonl}
  meta/extras/{provenance.json,episode_outcomes.jsonl,successful_episode_ids.json}
  meta/extras/episode_XXXXXX/
    initial_state.npy  model.xml.gz  env_metadata.json  ep_meta.json
    instances.json  sim_scene.json  replay_drift.json
  README-layout.md
```

The source HDF5 is not needed afterwards. Resetting an episode needs the same
RoboCasa/robosuite installation and assets:

```python
from hi3r_vla.robot_envs.robocasa24_utils import RoboCasa24Env

env = RoboCasa24Env.from_episode("<output-root>/meta/extras/episode_000000")
observation = env.observe()
env.step_dataset_action(action)  # 13D `action`; action_type="absolute" for action.absolute
env.close()
```

## Ground-truth action replay

Executes the stored actions from each saved initial state, as a `train_state`
evaluation does, and checks success after every step (CPU physics, 0.5–2 min/episode):

```bash
bash data_prep/robocasa24_to_lerobot/replay_gt_actions.sh \
  robot_data/robocasa24/lerobot_rgbd/[A-Z]* --output-dir /path/to/gt_replay \
  --action-type absolute [--episodes 0 1] [--save-video]
```

`<output-dir>/episodes.jsonl` records `success`, `first_success_step`, `success_final`,
`success_within_horizon` and the conversion-time `converted_success`; per-task rates go
to `summary_<action_type>.json`. Completed episodes are skipped on rerun.

## Dataset statistics

`robot_data/robocasa24/lerobot_rgbd/`, 50 episodes per task at 20 FPS. The 13 tasks
whose replay success dropped with the no-op filter were converted with
`--no-noop-filter`; the other 11 use the filter. Success is replay success in
`--replay-mode actions` (`successful_episode_ids.json`).

| Task | Frames | No-ops | No-op filter | Success | Success with filter |
|---|---:|---:|:---:|---:|---:|
| CloseDoubleDoor | 19,090 | 45 (0.2%) | yes | 48/50 | |
| CloseDrawer | 9,433 | 36 (0.4%) | yes | 50/50 | |
| CloseSingleDoor | 12,491 | 43 (0.3%) | yes | 50/50 | |
| CoffeePressButton | 5,905 | 65 (1.1%) | yes | 50/50 | |
| CoffeeServeMug | 16,209 | 1,130 (7.0%) | no | 46/50 | 47/50 |
| CoffeeSetupMug | 13,827 | 512 (3.7%) | no | 41/50 | 31/50 |
| OpenDoubleDoor | 36,911 | 569 (1.5%) | no | 46/50 | 45/50 |
| OpenDrawer | 10,385 | 23 (0.2%) | yes | 50/50 | |
| OpenSingleDoor | 13,796 | 457 (3.3%) | no | 50/50 | 49/50 |
| PnPCabToCounter | 15,928 | 265 (1.7%) | no | 49/50 | 48/50 |
| PnPCounterToCab | 12,436 | 220 (1.8%) | no | 48/50 | 47/50 |
| PnPCounterToMicrowave | 20,770 | 468 (2.3%) | no | 50/50 | 48/50 |
| PnPCounterToSink | 21,063 | 1,206 (5.7%) | no | 48/50 | 38/50 |
| PnPCounterToStove | 15,264 | 171 (1.1%) | yes | 46/50 | |
| PnPMicrowaveToCounter | 14,756 | 440 (3.0%) | no | 49/50 | 40/50 |
| PnPSinkToCounter | 13,253 | 817 (6.2%) | no | 48/50 | 42/50 |
| PnPStoveToCounter | 13,032 | 139 (1.1%) | yes | 49/50 | |
| TurnOffMicrowave | 10,872 | 103 (0.9%) | yes | 50/50 | |
| TurnOffSinkFaucet | 9,380 | 104 (1.1%) | yes | 46/50 | |
| TurnOffStove | 8,593 | 477 (5.6%) | no | 36/50 | 33/50 |
| TurnOnMicrowave | 11,191 | 169 (1.5%) | yes | 48/50 | |
| TurnOnSinkFaucet | 11,210 | 311 (2.8%) | no | 37/50 | 36/50 |
| TurnOnStove | 9,316 | 271 (2.9%) | no | 42/50 | 42/50 |
| TurnSinkSpout | 5,853 | 66 (1.1%) | yes | 50/50 | |
| **Total** | **330,964** | **8,107 (2.4%)** | | **1,127/1,200 (93.9%)** | |

Filtering every task would give 1,083/1,200 (90.3%).
