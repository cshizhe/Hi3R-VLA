# DROID

Hi3R-VLA pretraining on the OCo3D export of DROID:
`DROID_pretraining_pointact-format`, staged as
`robot_data/droid/lerobot_rgbd/DROID_pretraining_pointact-format`. DROID is real-world teleoperated
manipulation on a Franka Panda with a Robotiq 2F-85 gripper (`franka_robotiq`) in many scenes and
labs. The export keeps the successful episodes that RoboInter annotated and PointWorld calibrated. This
dataset is only for pretraining: there is no simulator and no evaluation protocol.

## Benchmark

### Data

LeRobot v2.1 RGB-D layout: 35238 episodes, 10.1M frames, 25387 distinct instructions, 15 fps,
180x320 images. The dataset's own `README-layout.md` and `README-schema.md` describe every column.

```text
DROID_pretraining_pointact-format/
  data/chunk-<c>/episode_<i>.parquet   # state, action, action.absolute, camera matrices, subtasks
  videos/chunk-<c>/<key>/episode_<i>.mp4
  meta/info.json, episodes.jsonl, tasks.jsonl
  meta/episodes_stats.jsonl            # per-episode min/max/mean/std of every column (284 MB)
  meta/extras/                         # provenance, per-episode subtasks and entities
  annotations/                         # RoboInter 2D boxes and traces
  segmasks/                            # all zeros (no object masks in this export)
```

Each episode has one instruction (`task`). Subtasks (`subtask_language`, `subtask_history`) are present
for 35154 episodes; Hi3R-VLA training reads only `task`.

### Cameras and frames

| Hi3R-VLA key | RGB | depth | calibration |
|---|---|---|---|
| `exterior_1` | AV1 | HEVC gray12le, valid in 0.2..3.0 m | intrinsics + extrinsics per frame |
| `exterior_2` | AV1 | HEVC gray12le, valid in 0.2..3.0 m | intrinsics + extrinsics per frame |
| `wrist` | AV1 | none | none |

- World frame = robot base (`observation.base_from_world` is the identity): x forward from the robot,
  z up. `observation.camera_from_world.<cam>` maps the base frame to OpenCV camera coordinates (x
  right, y down, z forward); the extrinsics are PointWorld's optimized calibration.
- The data config selects all three cameras, wrist last (index 2). The wrist camera adds no points and
  has an all-false `point_visibility` column, so it reaches the model only through
  `controller_image_cameras` (e.g. `[2]`, or `all` with `controller_image_max_cameras: 3`).

### Raw state and action

All three vectors are 8-D, in the robot-base frame, with quaternions **xyzw**:

| key | layout | definition |
|---|---|---|
| `observation.state` | `[x, y, z, qx, qy, qz, qw, gripper]` | measured TCP pose (m), quaternion sign-continuous over the episode; gripper -1 = open, +1 = closed (the previous command, see below) |
| `action` | `[dx, dy, dz, dqx, dqy, dqz, dqw, gripper]` | delta from the state to the commanded goal: `goal_xyz - state_xyz` (m) and `dq = q_goal * q_state^-1` (base frame, `qw >= 0`); gripper command -1 = open, +1 = close |
| `action.absolute` | `[x, y, z, qx, qy, qz, qw, gripper]` | the commanded TCP goal itself, quaternion in the state's hemisphere; same gripper command |

There are two data configs, one per action target. Both use `converted_rot_type: rot6d`, and the
model sees:

| data config | action key | state | action |
|---|---|---|---|
| `droid_pretraining_absolute.yaml` (default) | `action.absolute` (`is_delta_action: false`) | 10 `[xyz, rot6d, gripper]` | 10 `[goal xyz, goal rot6d, gripper]` |
| `droid_pretraining.yaml` | `action` (`is_delta_action: true`, `prepend_next_state_xyz: true`) | 10 `[xyz, rot6d, gripper]` | 13 `[next-state xyz, dxyz, delta rot6d, gripper]` |

The point cloud is centered on its mean after the workspace crop, and the absolute positions (state xyz,
goal xyz and the next-state xyz prefix) are moved into the same frame; the delta xyz is a vector and is
not shifted. The prefix is the next saved state's xyz (the current one repeated at the episode end) and
is normalized with the state xyz statistics.

### `action.absolute` and the gripper

`action.absolute` is not computed by the export: it is the TCP pose commanded at the frame,
copied from RoboInter (`other_information.action_tcp_pose`, see `meta/info.json` `oco3d_action`
and `meta/extras/provenance.json`), in the base frame of `observation.state`, with its quaternion
put in the state's hemisphere and the gripper command binarized. Frames are aligned on the
PointWorld capture clock with observations before the action (`pre_action`). The conversion code
(OCo3D `stage2_assembler`) is not on disk, so these steps come from the metadata only.

On 150 random episodes:

- `action` is exactly `(goal_xyz - state_xyz, q_goal * q_state^-1 with qw >= 0, gripper)`
  (max error ~1e-7, float32 precision), and every goal quaternion is in the state's hemisphere.
- The goal leads the measured pose by about 0.25 s: `action.absolute[t]` is closest to
  `observation.state[t+3..t+4]` (mean 1.4 cm, 1.4 deg) versus 3.1 cm, 3.9 deg to `state[t]`.

The gripper entry of `observation.state` is not a measurement, although `README-schema.md` calls
it "observed": on 300 random episodes, `state[t+1, 7] == action.absolute[t, 7]` holds for all
78385 frame pairs, and `state[0, 7]` equals the first command in every episode. The state
gripper is the previous binary command shifted by one frame, so the model gets no measured
gripper opening.

## Hi3R-VLA

Both data configs cover all 35238 episodes and share every setting except the action target:

| data config | action | stats file (`robot_data/droid/pointact_rgbd/stats/`) |
|---|---|---|
| `data_configs/droid_pretraining_absolute.yaml` (default) | absolute goal `action.absolute` | `droid_pretraining_rot6d_absolute.json` |
| `data_configs/droid_pretraining.yaml` | delta `action` + next-state xyz | `droid_pretraining_rot6d.json` |

The point cache is off: one cache file per frame would be ~10M files.

### 1. State range

The EEF xyz range is a lower bound for the workspace box. `meta/episodes_stats.jsonl` already holds
the per-episode min/max of `observation.state`, so streaming it gives the range without reading the
parquet files (16 s, <50 MB RAM, login node):

```bash
python - "robot_data/droid/lerobot_rgbd/DROID_pretraining_pointact-format/meta/episodes_stats.jsonl" <<'PY'
import json, sys, numpy as np
low, high = [], []
with open(sys.argv[1]) as stream:
    for line in stream:
        stats = json.loads(line)["stats"]["observation.state"]
        low.append(stats["min"][:3]); high.append(stats["max"][:3])
low, high = np.array(low), np.array(high)
fmt = lambda a, b: " x ".join(f"[{x:.2f}, {y:.2f}]" for x, y in zip(a, b))
print(f"{len(low)} episodes")
print("EEF xyz min/max:            ", fmt(low.min(0), high.max(0)), "m")
print("0.1/99.9 % of episode ranges:", fmt(np.percentile(low, 0.1, 0), np.percentile(high, 99.9, 0)), "m")
PY
```

Output:

```text
35238 episodes
EEF xyz min/max:             [-0.17, 0.99] x [-0.93, 0.88] x [-0.38, 1.05] m
0.1/99.9 % of episode ranges: [-0.00, 0.97] x [-0.75, 0.69] x [-0.34, 0.94] m
```

The extremes come from a few episodes; the percentiles of the per-episode min/max describe nearly
all of them. `data_prep/repo_stat_state_xyz.py` (used by the other benchmarks) gives the same
min/max/mean/std from the parquet files, but reads all 35238 of them.

### 2. Workspace

`points_workspace` crops the merged cloud of the two exterior cameras in the robot-base frame,
before voxelization (`voxel_size: 0.01`), radius outlier removal and sampling to `max_npoints`. The
box should hold the EEF range, the table top and the objects below and around the gripper, and drop
the floor, walls and far background, which otherwise take most of the 4096 points. Start from the
percentile range above, pad it by ~0.1 m, extend z down to the table, and check it visually (step 3).

The data configs use `x [-0.2, 1.1] y [-1.0, 1.0] z [-0.4, 1.1]` m, which contains the full EEF range
over all episodes. The tables are at different heights across DROID scenes (the EEF reaches z -0.38),
hence the low z floor. On 16 random frames (2026-11-01), this box keeps on average 3.4% more points
after the filters than the previous `x [-0.1, 1.1] y [-0.9, 0.9] z [-0.4, 1.0]` (median 1.6%, max
12.7%), mostly from the y band 0.9..1.0 and the x band -0.2..-0.1; every frame keeps 8.5k-34k points,
well above the 4096 the model samples. After changing the box, update
the data config, the `--workspace` flags of the visualization and recompute the statistics: the point
cloud is centered on the mean of the cropped points, so the centered state/action xyz depend on the box.

### 3. Visualization

Reads only the repository (no LeRobot metadata, no GPU), so it runs on a login node. It scans the
dataset tree for `meta/info.json` first; a 2-frame report took under 2 min (0.5 GB RAM).

```bash
# Raw clouds:
python viz_scripts/visualize_lerobot_rgbd.py \
  --dataset-root "robot_data/droid/lerobot_rgbd/DROID_pretraining_pointact-format" \
  --num-examples 8 --seed 7 \
  --output viz_outputs/droid/droid_pretraining_raw.html

# Clouds as the data config produces them (same box, voxel size and outlier filter):
python viz_scripts/visualize_lerobot_rgbd.py \
  --dataset-root "robot_data/droid/lerobot_rgbd/DROID_pretraining_pointact-format" \
  --num-examples 8 --seed 7 \
  --workspace -0.2 1.1 -1.0 1.0 -0.4 1.1 --voxel-size 0.01 \
  --outlier-radius 0.025 --outlier-min-neighbors 2 --outlier-min-remaining 128 \
  --output viz_outputs/droid/droid_pretraining_workspace.html
```

The flags mirror the data config: `--workspace` is `points_workspace`, `--voxel-size` is `voxel_size`
and `--outlier-*` is `point_radius_outlier_removal`. The self-contained HTML shows, per sampled frame,
the RGB, depth and (empty) masks of both exterior cameras, their intrinsics/extrinsics, and the merged
point cloud in the robot-base frame with the EEF pose and the next 50 `action.absolute` goals; the
workspace is drawn as a wireframe. Check that:

- the two cameras' clouds overlap (calibration);
- the EEF axes sit on the gripper and the goals follow the motion (state/action frame);
- the box keeps the table, the objects and the arm's reach and drops the floor and background;
- enough points remain after the crop and the filters (well above 128 and close to 4096 after
  sampling).

Change `--seed` for other frames. Copy the file to your machine to open it (e.g.
`scp jean-zay:<repo>/viz_outputs/droid/*.html .`).

### 4. Normalization statistics

`data_prep/prepare_rgbd_state_action_stats.py` loads the data config, runs every sampled frame through
RGB/depth decoding, point reconstruction, workspace crop, voxelization, outlier removal and centering,
and computes the mean/std of the transformed state (10) and action (10; for the delta config before
the next-state xyz prefix). Training computes them over every frame when the file is missing, which
takes far longer than any job, so compute them first.

Run it on the delta config: when a config selects `action` and the repository also stores
`action.absolute`, the same pass writes both stats files, `droid_pretraining_rot6d.json` (delta) and
`droid_pretraining_rot6d_absolute.json` (absolute goals, xyz centered like the state).

The script needs no GPU (video decoding and point processing run on CPU), so it runs as a CPU job
under a CPU account (`<project>@cpu`) with a 20 h limit. A 10% episode sample is ~3520 episodes and ~1M frames; with
`--episode-fraction 0.01` (~100k frames) it is a quicker first check.

```bash
# In the shell set up above (hi3r_vla environment, PYTHONPATH, HF_DATASETS_CACHE); sbatch exports it.
sbatch -A <project>@cpu --job-name=droid-stats \
  --nodes=1 --ntasks=1 --cpus-per-task=40 --hint=nomultithread --time=20:00:00 \
  --output=slurm_logs/%j.out --error=slurm_logs/%j.out \
  --wrap="python data_prep/prepare_rgbd_state_action_stats.py \
    --data-config experiments/droid/data_configs/droid_pretraining.yaml \
    --output-file robot_data/droid/pointact_rgbd/stats/droid_pretraining_rot6d.json \
    --dataset-workers 1 --num-workers 36 \
    --episode-fraction 0.1"
```

The `Computing centered RGB-D stats` progress bar in `slurm_logs/<jobid>.out` shows the frame rate
and the remaining time; if it would exceed 20 h, resubmit with a smaller `--episode-fraction`. The log
ends with `Saved stats from 1 datasets, <E> episodes, and <N> frames ...` and
`Saved action.absolute stats to .../droid_pretraining_rot6d_absolute.json.`

Inspect both files:

```bash
python - robot_data/droid/pointact_rgbd/stats/droid_pretraining_rot6d{,_absolute}.json <<'PY'
import json, sys, numpy as np
for path in sys.argv[1:]:
    print(path)
    for key, value in json.load(open(path)).items():
        if isinstance(value, list):
            array = np.asarray(value, dtype=float)
            print(f"  {key:24s} finite={np.isfinite(array).all()} {np.round(array, 3).tolist()}")
        else:
            print(f"  {key:24s} {value}")
PY
```

Expect finite values, positive std, state xyz means of a few decimetres or less (the frame is
centered on the cloud) and the gripper (last entry) within [-1, 1]. The delta action's dxyz means are
near 0 with std of a few centimetres; the absolute goal's xyz stats are close to the state's.

### 5. Train

`job_scripts/jz/droid/2_training/train_hi3r_vla.slurm` runs the payload
`experiments/droid/1_training/train_hi3r_vla.sh` (defaults: `droid_pretraining_absolute.yaml`,
`base.yaml`, 1 epoch); the other knobs are listed in `experiments/common/train_hi3r_vla.sh`.
One epoch is 10,096,224 samples (every frame; the export has no `episode.success` column, so
`unsuccessful_episodes: drop` keeps all episodes), i.e. 39,439 steps at a global batch of 256
(4 GPUs x 64).

First a 20-step run, to check that the full repository loads (metadata, Hugging Face cache,
dataloader workers), trains and to read the time per step:

```bash
sbatch --export=ALL,MODEL_TAG=check,SAVE_STEPS=100000,LATEST_SAVE_STEPS=100000 \
  job_scripts/jz/droid/2_training/train_hi3r_vla.slurm --max-steps 20 --logging-steps 1
```

`--max-steps` overrides the epoch count (the run name still says `epoch1`). In
`slurm_logs/<jobid>.out` look for `successfully load dataset 1/1` and 20 finite `loss` lines, without
NaN or point-count errors, then delete
`$SCRATCH/datasets/Hi3R-VLA_exprs/droid/droid_pretraining_absolute/model.check_*`.

A full epoch on 4 GPUs needs more than one 20 h `qos_gpu_h100-t3` job unless a step takes under
~1.8 s. Submit the same command again after each time-out: every job resumes from the newest
checkpoint of the same output directory (`latest-checkpoint` every 100 steps). Leave
`RESUME_FROM_CHECKPOINT` unset; `MODEL_NAME_OR_PATH` only initializes the first job and is ignored
once a checkpoint exists.

```bash
sbatch --qos=qos_gpu_h100-t3 --time=20:00:00 --gres=gpu:4 \
  job_scripts/jz/droid/2_training/train_hi3r_vla.slurm
# Delta actions instead: add --export=ALL,DATA_CONFIG=experiments/droid/data_configs/droid_pretraining.yaml
```

Runs go to `$SCRATCH/datasets/Hi3R-VLA_exprs/droid/<data config name>/<run name>`, e.g.
`droid_pretraining_absolute/model.base_lr1e-4_epoch1_bsz256_aug.rot0_npoints.4096`.
