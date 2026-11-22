# RoboCasa-24

The 24 atomic tasks of RoboCasa v0.2 with the original Human-50 demonstrations
(50 per task, 1,200 episodes). The simulator runs in the `robocasa24`
environment; training and the policy server run in `hi3r_vla`.

## Installation and datasets

### 1. Paths

```bash
export ROBOCASA24_ROOT=/path/to/robocasa24
export ROBOCASA24_SRC=$ROBOCASA24_ROOT/robocasa
export ROBOSUITE24_SRC=$ROBOCASA24_ROOT/robosuite
export ROBOCASA24_DATA=$SCRATCH/datasets/robot_data/robocasa24

mkdir -p "$ROBOCASA24_ROOT" "$ROBOCASA24_DATA"
# Configs use robot_data/... relative to the Hi3R-VLA repository root; run there:
ln -s $SCRATCH/datasets/robot_data robot_data
```

### 2. Simulator environment

RoboCasa `v0.2`, robosuite `v1.5.1`, MuJoCo `3.2.6`, and LeRobot `0.3.3` for
the dataset writer.

```bash
conda create -n robocasa24 -c conda-forge python=3.10 pip evdev -y
conda activate robocasa24

git clone --branch v0.2 --depth 1 \
  https://github.com/robocasa/robocasa.git "$ROBOCASA24_SRC"
git clone --branch v1.5.1 --depth 1 \
  https://github.com/ARISE-Initiative/robosuite.git "$ROBOSUITE24_SRC"

python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.7.1" "torchvision==0.22.1" "torchcodec==0.5.0"
python -m pip install -e "$ROBOSUITE24_SRC" -e "$ROBOCASA24_SRC"

conda install -c conda-forge "ffmpeg>=6,<8" -y
python -m pip install "av==15.1.0" \
  "numpy==1.26.4" "numba==0.60.0" "llvmlite==0.43.0" \
  "opencv-python==4.11.0.86" "opencv-python-headless==4.11.0.86" \
  "lerobot==0.3.3" pyarrow h5py lmdb msgpack msgpack-numpy \
  tyro easydict pyzmq filelock termcolor tqdm imageio imageio-ffmpeg

git -C "$ROBOCASA24_SRC" rev-parse HEAD > "$ROBOCASA24_ROOT/robocasa-revision.txt"
git -C "$ROBOSUITE24_SRC" rev-parse HEAD > "$ROBOCASA24_ROOT/robosuite-revision.txt"
python -m pip freeze > "$ROBOCASA24_ROOT/installed-packages.txt"
```

RoboCasa asserts its NumPy version: add `"1.26.4"` to the list in
`assert numpy.__version__ in [...]` in `$ROBOCASA24_SRC/robocasa/__init__.py`.

### 3. Kitchen assets

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python "$ROBOCASA24_SRC/robocasa/scripts/setup_macros.py"

# Set DATASET_BASE_PATH in the generated macros_private.py.
python - <<'PY'
import os, re
from pathlib import Path

path = Path(os.environ["ROBOCASA24_SRC"]) / "robocasa/macros_private.py"
text = re.sub(r"^DATASET_BASE_PATH\s*=.*$",
              lambda _: "DATASET_BASE_PATH = " + repr(os.environ["ROBOCASA24_DATA"]),
              path.read_text(), flags=re.MULTILINE)
path.write_text(text)
PY

# ~5 GB; on Jean Zay keep the assets on $SCRATCH (many inodes).
python "$ROBOCASA24_SRC/robocasa/scripts/download_kitchen_assets.py"
```

### 4. Demonstrations

`human_raw` contains the raw Human-50 demonstrations needed for simulator replay.

```bash
ROBOCASA24_TASKS=(
  PnPCounterToCab PnPCabToCounter PnPCounterToSink PnPSinkToCounter
  PnPCounterToMicrowave PnPMicrowaveToCounter PnPCounterToStove PnPStoveToCounter
  OpenSingleDoor CloseSingleDoor OpenDoubleDoor CloseDoubleDoor OpenDrawer CloseDrawer
  TurnOnSinkFaucet TurnOffSinkFaucet TurnSinkSpout TurnOnStove TurnOffStove
  CoffeeSetupMug CoffeeServeMug CoffeePressButton TurnOnMicrowave TurnOffMicrowave
)
python "$ROBOCASA24_SRC/robocasa/scripts/download_datasets.py" \
  --tasks "${ROBOCASA24_TASKS[@]}" --ds_types human_raw
```

Files land in `$ROBOCASA24_DATA/v0.1/single_stage/<category>/<Task>/<date>/demo.hdf5`
(`v0.1` is the dataset registry version). Existing files are skipped, including
partial ones: rerun an interrupted task with `--overwrite`.

### 5. Quick check (optional)

From the Hi3R-VLA repository root; no rendering, safe on a login node:

```bash
PYTHONPATH="$PWD" python - <<'PY'
import os
from pathlib import Path
import av, h5py
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from hi3r_vla.data.codecs.depth_video import DepthEncoding

assert "gray12le" in {f.name for f in av.codec.Codec("libx265", "w").video_formats}
files = sorted(Path(os.environ["ROBOCASA24_DATA"]).glob("v0.1/single_stage/*/*/*/demo.hdf5"))
for path in files:
    with h5py.File(path, "r") as f:
        print(path.parent.parent.name, sum(k.startswith("demo_") for k in f["data"]))
print("task files:", len(files))  # expect 24
PY
```

Upstream: [RoboCasa v0.2](https://github.com/robocasa/robocasa/blob/v0.2/README.md),
[dataset registry](https://github.com/robocasa/robocasa/blob/v0.2/robocasa/utils/dataset_registry.py),
[paper](https://robocasa.ai/assets/robocasa_rss24.pdf).

## Hi3R-VLA

### 1. Convert to LeRobot RGB-D

```bash
mkdir -p slurm_logs
# 24-task array (one V100 each); existing outputs are skipped.
sbatch job_scripts/jz/robocasa24/1_data_generation/convert.slurm --no-noop-filter
```

Outputs go to `robot_data/robocasa24/lerobot_rgbd/<Task>`. Single-task commands,
frames, actions and the output layout: [data_prep/robocasa24_to_lerobot](../../data_prep/robocasa24_to_lerobot/README.md).

### 2. Normalization statistics

In `hi3r_vla`, on a compute node:

```bash
# Optional: state xyz range per task, to choose points_workspace in the data configs.
python data_prep/repo_stat_state_xyz.py \
  --repo-paths robot_data/robocasa24/lerobot_rgbd/[A-Z]* \
  --output-file robot_data/robocasa24/lerobot_rgbd/stats/state_xyz_stats.json

# Whole-split range: min/max over the per-task entries.
python -c 'import json, sys, numpy as np
stats = list(json.load(open(sys.argv[1])).values())
low = np.min([s["min"] for s in stats], axis=0)
high = np.max([s["max"] for s in stats], axis=0)
print(" x ".join(f"[{a:.2f}, {b:.2f}]" for a, b in zip(low, high)), "m")' \
  robot_data/robocasa24/lerobot_rgbd/stats/state_xyz_stats.json

python data_prep/prepare_rgbd_state_action_stats.py \
  --data-config experiments/robocasa24/data_configs/all_tasks.yaml \
  --output-file robot_data/robocasa24/lerobot_rgbd/stats/all_tasks_rot6d.json \
  --episode-fraction 0.2 --dataset-workers 8 --num-workers 8 \
  --action-override-slice 10 15
```

State xyz over all tasks spans [-0.44, 0.86] x [-0.76, 0.77] x [0.03, 1.15] m.
The data configs crop points to [-0.5, 1.0] x [-0.8, 0.8] x [-0.1, 1.2] m: the
z floor sits below the lowest end-effector height so that the sink basin and
open drawer interiors stay in the cloud, and x reaches past the faucet.
The stats command also writes `all_tasks_rot6d_absolute.json` for configs that
train on `action.absolute`. All configs share these two files.

### 3. Train

```bash
# DATA_CONFIG defaults to data_configs/all_tasks.yaml; e.g. OpenDrawer only:
sbatch --export=ALL,DATA_CONFIG=experiments/robocasa24/data_configs/single_task/OpenDrawer.yaml \
  job_scripts/jz/robocasa24/2_training/train_hi3r_vla.slurm

# On an allocated node:
DATA_CONFIG=experiments/robocasa24/data_configs/all_tasks.yaml \
  bash experiments/robocasa24/1_training/train_hi3r_vla.sh
```

Utonia weights default to `$PRETRAINED_ROOT/Pointcept-Utonia/utonia.pth` (`PTV3_UTONIA_CKPT`;
`PRETRAINED_ROOT` defaults to `$SCRATCH/datasets/pretrained`), and SigLIP2 loads from `SIGLIP_ROOT`
or the Hugging Face cache. The model comes from `MODEL_CONFIG` (default
`experiments/common/model_configs/base.yaml`, shared by all benchmarks); other overrides are
listed in the header of `experiments/common/train_hi3r_vla.sh`. Outputs go to
`$SCRATCH/datasets/Hi3R-VLA_exprs/robocasa24/<data config name>/`.

### 4. Evaluate

Protocol: 50 random scenes per task, replanning every 16 actions, client seeds
7000, 8000 and 9000. Scenes follow Cosmos Policy: episodes 0–9, 10–19, 20–29,
30–39 and 40–49 use layout/style pairs (1, 1), (2, 2), (4, 4), (6, 9) and (7, 10),
with object split B.

```bash
# One job, three seeds:
sbatch job_scripts/jz/robocasa24/3_evaluation/eval_robocasa24.slurm "$CHECKPOINT" \
  --args.tasks OpenDrawer CoffeeSetupMug [--args.save_video]
# One job per task with the seeds it still misses (run inside tmux on a login node):
bash job_scripts/jz/robocasa24/3_evaluation/launch_eval_robocasa24.sh "7000 8000 9000" "$CHECKPOINT"

# On an allocated node:
SEEDS="7000 8000" bash experiments/robocasa24/2_evaluation/eval_robocasa24.sh "$CHECKPOINT" \
  --args.tasks OpenDrawer --args.replan_steps 16
```

A job starts one policy server and runs its seeds one after another; within a seed,
`NUM_CLIENTS` (default 3; 1 = one sequential client) simulation clients share the server,
client `k` running the episodes `i % NUM_CLIENTS == k` of every task. Each episode is
seeded and reset on its own, so the split does not change it (the default `stream` action
noise still depends on the server's request order, as it does when an evaluation resumes;
`--args.action_noise_mode fixed` does not).

Results go to `<checkpoint-parent>/results/<checkpoint-name>/seed<seed>/`:
`episodes.jsonl` has one record per rollout and `runs/*-summary.json` per-task
success rates. Rerunning the same command skips completed episodes.

To roll out from the initial states of converted training episodes:

```bash
bash experiments/robocasa24/2_evaluation/eval_robocasa24.sh "$CHECKPOINT" \
  --args.tasks OpenDrawer --args.init_mode train_state \
  --args.train_dataset_root robot_data/robocasa24/lerobot_rgbd/OpenDrawer \
  [--args.train_episodes 0 4 10]
```

For several tasks, replace the dataset arguments with
`--args.train_manifest episodes.json`, where the file maps each task to
`{"dataset_root": ..., "episodes": [...]}` (`episodes` optional).
