# DexJoCo raw demos to LeRobot RGB-D

The converter replays every raw demo of one task through `DexJoCoEnv`
(`hi3r_vla/robot_envs/dexjoco_utils`). It writes one LeRobot v2.1 RGB-D dataset per task: RGB and
12-bit depth videos, per-frame calibration, uint16 instance masks, and the initial raw state needed
to restore each scene. Run it in the `dexjoco` environment
([installation](../../experiments/dexjoco/README.md)) from the Hi3R-VLA repository root, on a node
that can render.

## Convert

```bash
# All 11 tasks on Jean Zay (array job in the registry order of dexjoco_utils/tasks.py,
# one V100 per task, existing outputs skipped; extra arguments go to convert.py):
mkdir -p slurm_logs
sbatch job_scripts/jz/dexjoco/1_data_generation/convert.slurm

# One task (--max-demos 1 doubles as a smoke test):
bash data_prep/dexjoco_to_lerobot/convert.sh \
  --task water_plant \
  --output-root robot_data/dexjoco/lerobot_rgbd/water_plant \
  [--max-demos 1] [--demos <folder name> ...] [--extend-steps 0]
```

- `--input-root` defaults to `robot_data/dexjoco/raw/dexjoco_raw_datasets` (one folder per task).
  Demos are sorted by folder name. `--demos` takes folder names, because demo indices repeat
  across recording sessions.
- `--resolution` defaults to 256 and `--seed` to 0.
- `--extend-steps N` (default 60) repeats the last action up to N times; the replay stops at the
  first successful step (see below). `--extend-steps 0` disables it.
- Defaults live in `convert.py`; the Slurm template only sets the task paths and forwards extra
  arguments, e.g. `sbatch .../convert.slurm --extend-steps 0`.
- An existing output, `.partial` or `.depth-staging` directory is an error. After an interrupted
  run, remove it or choose a new path.
- A demo that fails to read or replay is skipped and listed in `meta/extras/failed_episodes.jsonl`;
  `provenance.json` `source_demo_names` lists only the written demos, by output episode ID.

## Frames and actions

Everything is in the fixed `dexjoco_base` frame: the MuJoCo world (`sim_world`) translated by
`-(-0.8, 0, 0.924)` (`tasks.BASE_POSITION_SIM_WORLD`), with unchanged axes. This is the single-arm
robot base, and also the midpoint of the bimanual bases at y = ±0.4. Units are metres, quaternions
are **xyzw** with the largest-magnitude component positive (DexJoCo's wxyz is converted in
`actions.py`), and cameras use OpenCV axes.

- `observation.state`: 23-D `[tcp xyz, tcp xyzw, hand16]` for single-arm, or 46-D
  `[right7, left7, right16, left16]` for bimanual. The TCP is the Panda flange `attachment_site`.
  The Allegro order is `ff, mf, rf, th` (left hand: `rf, mf, ff, th`). The privileged tail of the
  raw state (object poses, table height) is not exposed.
- `action`: the delta goal in the state layout. The xyz is goal minus the pre-action TCP xyz, the
  rotation is `R_goal · R_current⁻¹` in the base frame, and hand values are absolute joint targets
  (rad). Rotation augmentation and `delta_to_absolute` follow the RoboCasa-24 convention.
- `action.absolute`: the native DexJoCo target (TCP pose + 16 hand targets per arm), in the same
  frame and layout. The raw bimanual rows are `[right23, left23]`, and the raw env takes
  `{"right": 23, "left": 23}` (`actions.absolute_to_env_action`).
- An all-zero raw pose keeps the current mocap target. Hand values are literal targets clamped by
  the actuators, so an all-zero hand command opens the hand.
- Configs without `select_action_keys` load both action keys. Select `[action]` with
  `is_delta_action: true`, or `[action.absolute]` with `is_delta_action: false`.
- Cameras: single-arm `front`, `ego_right` (MuJoCo `right`), `wrist` (`handcam_rgb`); bimanual
  `ego` (`back`), `wrist_left`, `wrist_right`. Intrinsics are `f = (res/2) / tan(fovy/2)` and
  `c = res/2` (fovy 45° for scene cameras, 60° for hand cameras). Extrinsics come from
  `cam_xpos` / `cam_xmat` every frame, with the OpenGL→OpenCV flip.
- `observation.camera_from_world.<cam>` is **camera_from_base**. `camera_from_sim_world`,
  `sim_world_from_camera`, `observation.sim_world_from_base` / `base_from_sim_world` and
  `observation.robot.base_pose_in_sim_world` are stored alongside.
- One step is 20 ms of simulation (10 × 2 ms substeps), and data is stored at 30 FPS. The
  environment's real-time sleep is disabled. Observations are the upstream post-step snapshot:
  kinematics, camera poses and the TCP sensor come from the forward pass of the last substep,
  exactly what the teleop recorder saw. The wrapper never runs `mj_forward` / `mj_fwdPosition`
  on the live `MjData` between steps: upstream's `opspace` controller consumes those buffers
  without recomputing them, so a refresh changes the torques and breaks bit-exact replay (it
  cost 30-60% of the demos of several tasks). The upstream 640 px renders are disabled, and the
  wrapper renders its own views at the requested resolution.

## Reconstruction and labels

- Each demo is replayed with `--randomize=False` semantics (the `rand_obj` setting): `reset()`,
  then the upstream `restore_initial_state` restores the object poses and table height of the
  recorded `state[0]`, and then every raw action row is executed. Arm/hand joints, the
  click_mouse monitor xy and the iPad orientation are not part of the recorded state, so they are
  not restored. The wrapper also updates two caches that the restorers leave at the sampled
  scene: pinch_tongs' lift threshold (restored table-top z + 0.1 m) and hammer_nail's previous
  hammer-face z.
- Raw demos start with rows equal to the first one (home pose, recorded before teleoperation
  started): per-task medians of 1 (hammer_nail, water_plant) to 47 (click_mouse), up to 712. Only
  this leading block is executed but not recorded (`--no-skip-static-frames` keeps it); static rows
  later in a demo are kept.
- The replay stops after the first step with `info["succeed"]`, which is the last frame of a
  successful episode; a failed demo runs all its rows and extra steps. `episode.success`,
  `observation.success` (pre-action), `next.success`, `next.sim_done` and `next.reward` (the env
  reward) are stored per frame, and `next.done` marks the last row. `terminated` also fires on the
  time limit and on task-specific failures (hanoi illegal state, wrong iPad password).
- Several tasks count success only after the condition has held for 10–50 consecutive steps, and
  teleoperation often stopped as soon as the condition started. `--extend-steps` mirrors upstream's
  `--extend_steps` and its `rand_full` re-rendering, but only runs until success. For example, the
  shortest `water_plant` demo (203 steps) never registers success without it, and succeeds at
  step 203 with 60 extra steps allowed.
- The replay reproduces the recording essentially bit-exactly (TCP error ≈ 0, hand error of a
  few mrad on the demos checked), so success should match upstream's hold-until-success replay
  (dexjoco issue #28: everything but the 2026-03-21 `bimanual_unlock_ipad` session and three
  divergent demos). `meta/extras/episode_XXXXXX/replay_drift.json` stores the per-frame error
  against the recorded pre-action state (`tcp_pos_m`, `tcp_rot_rad`, max over arms; `hand_rad`),
  and `episode_outcomes.jsonl` summarizes its max/final values with the success flags. A max TCP
  error above ~1 mm means the pipeline perturbed the simulation.
- Depth is `mujoco.Renderer` metric planar z, stored with the shared 12-bit log codec. No-hit
  pixels encode as 8 m and are excluded by `camera_depth_range` (`[0.01, 7.9]` m). Depth and
  masks are rendered with a non-multisampled context (`offsamples = 0`): the MSAA resolve blends
  ids and depths of neighbouring geoms at edges and, for scenes with more than 255 geoms
  (`bimanual_photograph`), produces ids outside the scene. RGB keeps the model's 8x MSAA.
- Masks (`segmasks/` LMDB) hold one uint16 root-body instance id per pixel (0 = background):
  the robot (`base`, `base_right`, `base_left`), `table`, and every object. Floor/walls and the
  invisible mocap targets are 0. IDs depend only on the model, and `instances.json` describes them
  (`label` ∈ robot / table / object, `robot_side` for bimanual robots). Robot points are **not**
  removed from the data.

## Success statistics

```bash
python data_prep/dexjoco_to_lerobot/success_stats.py [--root robot_data/dexjoco/lerobot_rgbd] [--output path.md]
```

Writes [`SUCCESS_STATS.md`](SUCCESS_STATS.md) in this folder from the converted tasks'
`episode_outcomes.jsonl` and `provenance.json`: a summary per arm count and a per-task table
with source and written demos, read/replay errors, replay success (any step, final step, and
"held", i.e. reached only while the last action was repeated), the success rate, min/avg/max
steps per episode and the median/max TCP drift, followed by the tasks still converting
(`.partial`) and those not converted. Needs no simulator; run it in the `hi3r_vla` environment.

## Output layout

```text
<output-root>/
  data/chunk-000/episode_XXXXXX.parquet
  videos/chunk-000/observation.images.<cam>{,_depth}/episode_XXXXXX.mp4
  segmasks/{data.mdb,lock.mdb}
  meta/{info.json,tasks.jsonl,episodes.jsonl,episodes_stats.jsonl}
  meta/extras/{provenance.json,episode_outcomes.jsonl,successful_episode_ids.json,failed_episodes.jsonl}
  meta/extras/episode_XXXXXX/{initial_state.npy,instances.json,sim_scene.json,replay_drift.json}
  README-layout.md
```

`meta/info.json["dexjoco_replay"]` records the full contract (names, frame, delta definition, hand
joint order, filters). Data configs take their episode ids from `successful_episode_ids.json`.
Resetting an episode needs the same DexJoCo installation:

```python
from hi3r_vla.robot_envs.dexjoco_utils import DexJoCoEnv

env = DexJoCoEnv.from_episode("<output-root>/meta/extras/episode_000000")
observation = env.observe()
env.step_dataset_action(action)  # `action`; action_type="absolute" for action.absolute
env.close()

env = DexJoCoEnv("water_plant", seed=0, image_resolution=256, action_type="absolute")
obs, status = env.reset(seed=7)  # random rand_obj scene; status["success"] is info["succeed"]
```

Every `reset` samples object placement and table height from the global `np.random`
(`reset_simulator(seed=...)` re-seeds it). `randomize=True` selects the `rand_full` setting.

Load the repositories with `class_name: DexjocoRGBDDataset`, which splits the vectors per arm
(arm 0 = right, the only arm of single-arm tasks; arm 1 = left) so that centering, rotation
augmentation and rotation conversion act on every arm's `[0:7]` pose: `states [A, 25]`,
`actions [A, T, 25]` with rot6d. The generic `LeRobotRGBDDataset` handles only `[0:7]` and leaves
the left arm pose of a bimanual dataset unconverted.

## Visualization

Reads only the converted repository (no simulator). Run it in the `hi3r_vla` environment from the
repository root:

```bash
PYTHONPATH="$PWD" python viz_scripts/visualize_lerobot_rgbd.py \
  --dataset-root robot_data/dexjoco/lerobot_rgbd/water_plant --num-examples 8 --seed 7 \
  [--workspace -0.2 1.0 -1 1 0 1.1 --voxel-size 0.01 --outlier-radius 0.025] \
  --output viz_outputs/dexjoco/water_plant_rgbd_samples.html
```

Inspect one converted task this way before converting all of them.

## Ground-truth action replay

Executes the stored actions from each saved initial state, as a `train_state` evaluation does, and
checks success after every step (on a node that can render):

```bash
bash data_prep/dexjoco_to_lerobot/replay_gt_actions.sh \
  robot_data/dexjoco/lerobot_rgbd/* --output-dir /path/to/gt_replay \
  --action-type absolute [--episodes 0 1] [--save-video]
```

`<output-dir>/episodes.jsonl` records `success`, `first_success_step`, `success_final`,
`success_within_horizon` and the conversion-time `converted_success`. Per-task rates go to
`summary_<action_type>.json`, and completed episodes are skipped on rerun. The leading static rows
are not replayed, so the first action starts from the restored home pose.

## Validation

This was smoke-tested with software EGL at 128 px, on one demo each of `water_plant` and
`bimanual_photograph`:
- `action.absolute` matches the raw actions, and `delta_to_absolute(state, action)` reproduces it.
- Replayed TCP positions stay within 9 mm / 0.4 mm of the recorded states.
- Depth and masks decode.
- Both repositories load through `LeRobotRGBDDataset` (23 → 25-D rot6d actions, 46 → 48-D);
  `DexjocoRGBDDataset` gives `[1, T, 25]` and `[2, T, 25]` (see above).
