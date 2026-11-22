# DexJoCo

DexJoCo ([code](https://github.com/brave-eai/dexjoco), [paper](https://arxiv.org/abs/2605.16257))
is a MuJoCo benchmark of 11 dexterous manipulation tasks: a Franka Panda arm with a 16-DoF Allegro
hand, single-arm or bimanual, with 100 teleoperated demonstrations per task. We follow the PointWAM
protocol ([paper](https://arxiv.org/abs/2610.02840)): one multi-task policy on 10 tasks in the
object-placement (`rand_obj`) setting, 3 seeds x 50 episodes per task. The simulator and the
data converter run in the `dexjoco` environment; training and the policy server run in `hi3r_vla`.

## Installation and datasets

### 1. Paths

```bash
export DEXJOCO_SRC=/path/to/dexjoco
export DEXJOCO_DATA=$SCRATCH/datasets/robot_data/dexjoco/raw

mkdir -p "$(dirname "$DEXJOCO_SRC")" "$DEXJOCO_DATA"
# Configs use robot_data/... relative to the Hi3R-VLA repository root; run there:
ln -s $SCRATCH/datasets/robot_data robot_data
```

### 2. Simulator environment

DexJoCo `main` (October 2026), Python 3.11, MuJoCo `3.4.0`, gymnasium `1.0.0`, NumPy `1.26.4`,
zarr `<3`, and LeRobot `0.3.3` with CPU torch for the dataset writer.

```bash
git clone https://github.com/brave-eai/dexjoco.git "$DEXJOCO_SRC"
git -C "$DEXJOCO_SRC" rev-parse HEAD > "$DEXJOCO_DATA/dexjoco-revision.txt"

conda create -n dexjoco -c conda-forge python=3.11 pip -y
conda activate dexjoco

python -m pip install "numpy==1.26.4" "mujoco==3.4.0" "gymnasium==1.0.0" \
  "zarr<3" numcodecs scipy av glfw
python -m pip install -e "$DEXJOCO_SRC/dexjoco"

# Converter and client: CPU torch first, so that lerobot does not pull a CUDA build.
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.7.1" "torchvision==0.22.1" "torchcodec==0.5.0"
python -m pip install "lerobot==0.3.3" lmdb msgpack msgpack-numpy easydict pyzmq \
  tyro filelock termcolor tqdm imageio imageio-ffmpeg
# lerobot moves gymnasium to 0.29 and the latest pyarrow/pandas/opencv need numpy 2: re-pin.
python -m pip install "numpy==1.26.4" "gymnasium==1.0.0" "pyarrow==19.0.1" "pandas<3" \
  "opencv-python-headless==4.11.0.86"

python -m pip check   # only "lerobot 0.3.3 requires gymnasium<1.0.0" should remain (harmless)
python -m pip freeze > "$DEXJOCO_DATA/installed-packages.txt"
```

- Do not clone with `--recursive`: the submodules (teleoperation, upstream LeRobot converter)
  are not needed.
- Upstream's `openpi-client` is skipped. Only the upstream OpenPI evaluation client imports it,
  and Hi3R-VLA uses its own server/client.
- `hi3r_vla` is never installed here. It is imported from the checkout through `PYTHONPATH`.

### 3. Headless rendering

GPU nodes render offscreen with the NVIDIA EGL driver:

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
```

On CPU nodes, install Mesa's software EGL device. Recent Mesa releases no longer ship OSMesa, so
keep `MUJOCO_GL=egl`. At about 1.5 s per 3-camera RGB-D observation at 128 px, this is only fast
enough for one-demo smoke tests.

```bash
conda install -n dexjoco -c conda-forge mesalib --freeze-installed -y
export MUJOCO_GL=egl XDG_RUNTIME_DIR=$SCRATCH/tmp/xdg   # Mesa needs a writable runtime dir
mkdir -p "$XDG_RUNTIME_DIR"
```

With software EGL, the first `mujoco.GLContext` must exist before torch is imported. `convert.py`
imports lerobot (and so torch) first, so launch it through a shim:

```bash
python -c "
import mujoco, runpy, sys
mujoco.GLContext(16, 16).make_current()
sys.argv = ['data_prep/dexjoco_to_lerobot/convert.py', '--task', 'water_plant',
            '--output-root', '$SCRATCH/tmp/dexjoco_smoke/water_plant', '--max-demos', '1', '--resolution', '128']
sys.path.insert(0, 'data_prep/dexjoco_to_lerobot')
runpy.run_path(sys.argv[0], run_name='__main__')
"
```

### 4. Demonstrations

On a login node (compute nodes have no Internet access):

```bash
hf download DexJoCo/DexJoCo-Datasets-Raw --repo-type dataset \
  --include "dexjoco_raw_datasets/*" --local-dir "$DEXJOCO_DATA"
# Optional: add --include "dexjoco_raw_datasets_rand_full/*" for the rand_full re-rendering.
```

```text
$DEXJOCO_DATA/dexjoco_raw_datasets/<task>/<task>_demo_<N>_<YYYY-MM-DD>_<HH-MM-SS>_<us>/
  replay.zarr/      # action, action_rotvec, state, timestamp, meta/episode_ends
  videos/<camera>.mp4
```

Each of the 11 task folders holds 100 demos. Demo indices `<N>` repeat across recording sessions,
so a demo is identified by its full folder name.

### 5. Quick check (optional)

From the Hi3R-VLA repository root. This check renders nothing, so it is safe on a login node:

```bash
PYTHONPATH="$PWD" python - <<'PY'
import importlib, os
from importlib.metadata import version
from pathlib import Path
import zarr

for m in ("dexjoco.tasks.mappings", "hi3r_vla.robot_envs.dexjoco_utils.environments",
          "hi3r_vla.data.codecs.depth_video", "hi3r_vla.data.data_generation_schema.segmasks",
          "hi3r_vla.utils.server_client", "lerobot.datasets.lerobot_dataset", "lmdb", "msgpack"):
    importlib.import_module(m)
print({p: version(p) for p in ("dexjoco", "mujoco", "gymnasium", "numpy", "torch", "lerobot")})

root = Path(os.environ["DEXJOCO_DATA"]) / "dexjoco_raw_datasets"
for task_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    print(task_dir.name, len(list(task_dir.glob("*/replay.zarr"))))  # expect 100 each
demo = zarr.open(str(next((root / "water_plant").glob("*/replay.zarr"))), mode="r")
print({k: demo[k].shape for k in ("action", "action_rotvec", "state")})  # (T, 23), (T, 22), (T, 38)
PY
```

Upstream: [DexJoCo](https://github.com/brave-eai/dexjoco),
[raw demos](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-Raw),
[LeRobot datasets](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot).

## Hi3R-VLA

### 1. Convert to LeRobot RGB-D

```bash
mkdir -p slurm_logs
# 11-task array (one V100 each); existing outputs are skipped.
sbatch job_scripts/jz/dexjoco/1_data_generation/convert.slurm
```

Outputs go to `robot_data/dexjoco/lerobot_rgbd/<task>`. Single-task commands, frames, actions and
the output layout: [data_prep/dexjoco_to_lerobot](../../data_prep/dexjoco_to_lerobot/README.md).

Replay success per task (any step, final step, and "held", i.e. reached only while the last
action was repeated), read/replay errors, steps per episode and the TCP drift against the
recorded states:

```bash
# hi3r_vla environment, no simulator needed; writes data_prep/dexjoco_to_lerobot/SUCCESS_STATS.md
python data_prep/dexjoco_to_lerobot/success_stats.py
```

Expect rates close to upstream's hold-until-success replay (dexjoco issue #28): about 100% for
most tasks, lower for `bimanual_unlock_ipad` (the 2026-03-21 session is broken upstream, issue
#27). Contact-rich demos (peg insertion, hanoi, iPad digits) are sensitive to floating-point
rounding, so a few episodes per task can diverge and fail on a different CPU; the drift
columns show which. A larger `--extend-steps` recovers episodes that reach the success
condition late.

### 2. Normalization statistics

In `hi3r_vla`, on a compute node:

```bash
# Optional: TCP xyz range per task, to choose points_workspace in the data configs.
# Covers every arm (bimanual entries also list per_arm, arm 0 = right).
python data_prep/repo_stat_state_xyz.py \
  --repo-paths robot_data/dexjoco/lerobot_rgbd/* \
  --output-file robot_data/dexjoco/lerobot_rgbd/stats/state_xyz_stats.json
# Whole-split range: min/max over the per-task entries.
python -c 'import json, sys, numpy as np
stats = list(json.load(open(sys.argv[1])).values())
low = np.min([s["min"] for s in stats], axis=0)
high = np.max([s["max"] for s in stats], axis=0)
print(" x ".join(f"[{a:.2f}, {b:.2f}]" for a, b in zip(low, high)), "m")' \
  robot_data/dexjoco/lerobot_rgbd/stats/state_xyz_stats.json

# One stats file for every DexJoCo data config (absolute actions), over the 10 tasks of all_tasks.yaml.
python data_prep/prepare_rgbd_state_action_stats.py \
  --data-config experiments/dexjoco/data_configs/all_tasks.yaml \
  --output-file robot_data/dexjoco/lerobot_rgbd/stats/all_tasks_rot6d_absolute.json \
  --episode-fraction 0.2
```

The xyz range is the raw TCP position in the `dexjoco_base` frame, pooled over arms. It is a lower
bound for `points_workspace`, which must also contain the objects and the table top: pad it and
check the box with `viz_scripts/visualize_lerobot_rgbd.py --workspace`. Over all tasks it is
`[-0.05, 0.81] x [-0.86, 0.94] x [0.04, 0.95]` m, and every data config uses the shared box
`[-0.2, 1.0] x [-1.0, 1.0] x [0.0, 1.1]` m.

The data configs use `DexjocoRGBDDataset`, which splits the raw vectors per arm, so the stats are
per-arm width (25 with rot6d) and, for bimanual tasks, pooled over the right and left arm rows.
They are computed after point-cloud centering, so their xyz values are not comparable with the raw
range above.

### 3. Train and evaluate

Training on Jean Zay (`hi3r_vla`, from the repository root, after the statistics, the point cache
and the PTv3 / SigLIP2 weights are staged; compute nodes are offline):

```bash
mkdir -p slurm_logs
# 10-task all_tasks.yaml with experiments/common/model_configs/base.yaml by default;
# DATA_CONFIG / MODEL_CONFIG / MODEL_TAG and the other knobs are listed in experiments/common/train_hi3r_vla.sh.
sbatch --qos=qos_gpu_h100-t3 --time=20:00:00 job_scripts/jz/dexjoco/2_training/train_hi3r_vla.slurm

# On an allocated node (same recipe; overrides are listed in experiments/common/train_hi3r_vla.sh):
bash experiments/dexjoco/1_training/train_hi3r_vla.sh
```

Runs go to `$SCRATCH/datasets/Hi3R-VLA_exprs/dexjoco/<data config>/<run name>`.

- **Data configs**: `data_configs/all_tasks.yaml` holds the 10 PointWAM tasks (every
  task but `bimanual_unlock_ipad`) and trains on absolute EEF goals (`select_action_keys: [action.absolute]`,
  `is_delta_action: false`, no xyz prefix). `all_tasks_delta_prefix.yaml` (delta actions + next-state xyz
  auxiliary anchor) and `all_tasks_delta.yaml` (delta actions without anchor) cover the spatial-anchor
  ablations; all configs drop failed replays (`unsuccessful_episodes: drop`).
- **Model config**: the shared `experiments/common/model_configs/base.yaml` (SigLIP2
  image features injected in the PTv3 encoder; `max_num_arms: 2`), one model over single-arm and
  bimanual tasks. Robot tensors are arm-major (`DexjocoRGBDDataset`): one state token and one
  action sequence per arm, arm 0 = right (and the only arm of single-arm tasks), arm 1 = left, told apart
  by a learned arm embedding. Per-arm widths are raw 23, rot6d 25 and 28 with the next-state xyz prefix,
  so the shared `max_action_dim` / `max_state_dim` suffice. Single-arm and bimanual tasks use different
  cameras (front / ego_right / wrist vs. ego / wrist_left / wrist_right); each sample projects its points
  into its own three cameras.

#### Evaluation

The policy server runs in `hi3r_vla` and the client
(`experiments/dexjoco/2_evaluation/run_dexjoco_client.py`) in `dexjoco`; it mirrors the RoboCasa-24
client. On Jean Zay, from the repository root:

```bash
# One job per PointWAM task with the seeds it still misses (run inside tmux; it waits for dev-QoS slots).
bash job_scripts/jz/dexjoco/3_evaluation/launch_eval_dexjoco.sh "7000 8000 9000" /path/to/checkpoint
# Or one job for some tasks and all three seeds (SEEDS="7000" restricts them):
sbatch job_scripts/jz/dexjoco/3_evaluation/eval_dexjoco.slurm /path/to/checkpoint \
  --args.tasks water_plant bimanual_photograph --args.save_video
# Training initial states (seed 0), one task or a JSON manifest {task: {dataset_root, episodes?}}:
sbatch job_scripts/jz/dexjoco/3_evaluation/eval_dexjoco.slurm /path/to/checkpoint \
  --args.tasks water_plant --args.init_mode train_state \
  --args.train_dataset_root robot_data/dexjoco/lerobot_rgbd/water_plant [--args.train_episodes 0 4]

# Per-task table (hi3r_vla environment, no simulator):
python experiments/dexjoco/2_evaluation/summarize_per_task.py /path/to/run [--seed 7000] [--replan-steps 16] \
  [--scene rand_obj|rand_full|rand_dynamics]
```

- **Scheduling**: a job starts one policy server and runs its seeds one after another; within a
  seed, `NUM_CLIENTS` (default 3; 1 = one sequential client) simulation clients share the server,
  client `k` running the episodes `i % NUM_CLIENTS == k` of every task. Episodes are seeded and reset
  on their own, so the split does not change them (the default `stream` action noise still depends on
  the server's request order, as it does when an evaluation resumes). Three seeds of the long bimanual
  tasks may exceed the 2 h dev limit; rerun the launcher (completed episodes are skipped).
- **Protocol**: `rand_obj` scenes; episode `k` of client seed `s` resets with seed `s + k` (object
  placement and table height), 50 episodes per task, seeds 7000/8000/9000. `--args.randomize`
  selects `rand_full` and `--args.randomize_dynamics` the dynamics randomization (neither is in the
  training data). The upstream scripts reseed once per run instead, so scenes are not identical to
  theirs.
- **Actions**: the server returns `[T, 23]` or `[T, 46]` chunks in the dataset layout. The client
  executes the first `replan_steps` (default 16 of 32) through `step_dataset_action`, with
  `action_type=auto` resolving to `absolute` for checkpoints trained on `action.absolute`. The
  request's `repo_id` is the task name: it selects the per-task config, including the per-arm split
  of the bimanual state. Without it, a bimanual state would be split as single-arm.
- **Termination**: success; the env's own step limit (`timeout`, the per-task horizon); or a
  task failure (`failure`: water_plant trigger outside the zone, hanoi illegal state, wrong iPad
  password). Unlike upstream, click_mouse does not hold the home pose for 30 steps before the
  first observation.
- **Outputs**: `<checkpoint-parent>/results/<checkpoint-name>/seed<seed>/episodes.jsonl` (one
  record per episode, file-locked and resumable per `run_id`), `runs/<run_id>-*.json` (protocol and
  summary), plus `videos/` (`--args.save_video`).

#### Arm-major robot tensors

`DexjocoRGBDDataset` (`hi3r_vla/data/robot/data_rgbd.py`) splits the raw state/action vectors per arm
right after the temporal lookup: `states [A, 25]` and `actions [A, T, 25]` with rot6d (`[A, T, 28]`
with the next-state xyz prefix), `action_is_pad [A, T]` and `arm_ids [A]`. Arm 0 is the right arm
and the only arm of a single-arm task; arm 1 is the left arm. Centering, the z-rotation augmentation
(every arm's pose rotates with the cloud; delta rotations are conjugated, hand joints are invariant),
rotation conversion, normalization and the xyz prefix therefore act on every arm's `[0:7]` pose.

In the model (`max_num_arms > 1`), every arm contributes one state token and `T` action tokens, all
offset by a learned arm embedding, and the arms of a sample attend to each other. A single-arm sample
in a mixed batch attends only to its own tokens, as at inference. Other datasets keep their
single-vector layout and are collated as arm slot 0. The processor merges the per-arm predictions back
into the dataset layout, so the policy server contract is unchanged. `max_num_arms: 1` (the default,
and the value of older checkpoints) builds no arm embedding and keeps the single-sequence controller.
