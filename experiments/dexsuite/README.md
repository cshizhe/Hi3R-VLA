# DexSuite

DexSuite ([code](https://github.com/anashoussaini/Dexsuite),
[docs](https://dexsuite.readthedocs.io/), [datasets](https://huggingface.co/dexsuite),
paper arXiv:2610.37799, under review) is a dexterous manipulation framework on the
[Genesis](https://github.com/Genesis-Embodied-AI/Genesis) simulator with a Gymnasium API. One task
definition runs on any arm/end-effector pair. The benchmark has 11 single-arm tasks in two tracks and
16 task-embodiment pairs, with LeRobot v3.0 datasets recorded at 20 Hz. We train one multi-task policy on
the 14 pairs of `all_tasks.yaml` and evaluate each pair on 3 seeds x 50 episodes, as in the benchmark
protocol. The simulator and the converter/client run in the `dexsuite` environment; training and the
policy server run in `hi3r_vla`.

Checked against DexSuite `7a943de` (2026-11-03, package version 0.1.1).

## Installation and datasets

### 1. Paths

```bash
export DEXSUITE_SRC=/path/to/Dexsuite
export DEXSUITE_DATA=$SCRATCH/datasets/robot_data/dexsuite/lerobot

mkdir -p "$(dirname "$DEXSUITE_SRC")" "$DEXSUITE_DATA"
# Configs use robot_data/... relative to the Hi3R-VLA repository root; run there once:
# ln -s $SCRATCH/datasets/robot_data robot_data
```

### 2. Simulator environment

DexSuite `7a943de`, Python 3.11, Genesis `0.4.3` (Quadrants `0.4.4`), PyTorch `2.7.1+cu126`, and
**LeRobot `0.3.3`**, the writer of every Hi3R-VLA `lerobot_rgbd` dataset (all other simulator
envs and `hi3r_vla` use it). Python 3.11 is needed because recent `mink` requires Python >= 3.11.
The cu126 torch build covers V100 (sm_70), A100 and H100. The cu128 builds drop sm_70.

```bash
git clone https://github.com/anashoussaini/Dexsuite.git "$DEXSUITE_SRC"
git -C "$DEXSUITE_SRC" checkout 7a943de57b9525d9aeb6ff2ae4d8793dc35a7ad3

conda create -n dexsuite -c conda-forge python=3.11 pip -y
conda activate dexsuite

# CUDA torch first, inside lerobot 0.3.3's bounds (torch<2.8, torchvision<0.23, torchcodec<0.6),
# so that genesis-world / lerobot do not pull another build.
python -m pip install --index-url https://download.pytorch.org/whl/cu126 \
  "torch==2.7.1" "torchvision==0.22.1" "torchcodec==0.5"

# Core only, NOT [datasets]: that extra pins lerobot==0.4.4 (LeRobot v3.0 writer, DexSuite's own
# recorder), which conflicts with the v2.1 writer below. Editable install from the clone: the PyPI
# wheel leaves out the close_window_spray assets.
python -m pip install -e "$DEXSUITE_SRC"

# Converter and client: LeRobot v2.1 writer, depth codec (PyAV), LMDB masks, ZeroMQ client.
python -m pip install "lerobot==0.3.3" lmdb msgpack msgpack-numpy easydict pyzmq \
  tyro filelock termcolor tqdm imageio imageio-ffmpeg

# genesis-world requires opencv-python and lerobot requires opencv-python-headless, and both
# install the same cv2 module. Keep only the headless build (Genesis imports cv2 lazily).
python -m pip uninstall -y opencv-python opencv-python-headless
python -m pip install opencv-python-headless

# lerobot 0.3.3 stores (1,)-shaped columns (next.reward, ...) through float(array([x])), which NumPy 2.4
# rejects; opencv-python-headless 5 and pandas 3 need NumPy 2.
python -m pip install "numpy>=2.0,<2.4"

python -m pip check   # expected: "genesis-world requires opencv-python" only
python -m pip freeze > "$DEXSUITE_DATA/installed-packages.txt"
git -C "$DEXSUITE_SRC" rev-parse HEAD > "$DEXSUITE_DATA/dexsuite-revision.txt"
```

What DexSuite's requirements are used for, from the imports at `7a943de`:

| requirement | needed | why |
|---|---|---|
| `torch`, `numpy`, `gymnasium`, `pyyaml`, `cattrs` | yes | tensors, env API, YAML configs and options. `lerobot==0.3.3` moves gymnasium to `<1.0` (0.29.x). DexSuite only uses `gym.Env` / `spaces`. |
| `genesis-world==0.4.3` and **all** its dependencies | yes | core modules import `igl`, `tetgen`, `coacd`, `OpenEXR`, `z3`, `skimage`, `fast_simplification`, `pygltflib`, `numba`, `PyOpenGL`, `pyglet`, `freetype` at module level, so the list cannot be trimmed |
| `mink`, `quadprog` (+ `qpsolvers`, `mujoco`) | yes | IK backend and QP solver of `osc_pose_abs_quat`, the controller of every dataset |
| `pynput` | no, but harmless | keyboard teleop only (`dexsuite/devices`, imported lazily). It comes with `pip install -e`. |
| `[datasets]` = `lerobot==0.4.4`, `h5py` | **no, conflicts** | DexSuite's recorder (`utils/lerobot_logger.py`) and the robomimic HDF5 export only |
| `[spacemouse]`, `[vive]`, `[manus]`, `[devices]` | no | teleoperation hardware |
| robomimic, `ruff`, `pytest` | no | upstream baselines and development |

- NumPy 2.0–2.3: nothing here needs the NumPy 1.x ABI (unlike the robosuite/SAPIEN environments),
  but NumPy 2.4 breaks the lerobot 0.3.3 writer (`TypeError: only 0-dimensional arrays can be
  converted to Python scalars` in `save_episode`).
- `import genesis` warns `'torch<2.8.0' is not supported`. This is only a warning. Genesis 0.4.3
  keeps an old-torch path (`IS_OLD_TORCH` in the rigid/kinematic solvers and the collider), which
  only matters when a partial reset passes integer `envs_idx` (`n_envs > 1`). There it uses the
  generic indexing path instead of the in-place fast path. torch 2.7.1 is kept because
  `lerobot==0.3.3` requires `torch<2.8`, `torchvision<0.23` and `torchcodec<0.6`.
- The clone is 800 MB (assets included). Do not `pip install dexsuite` from PyPI in addition.
- `hi3r_vla` is never installed here. It is imported from the checkout through `PYTHONPATH`.

### LeRobot formats

| | DexSuite on the Hub | Hi3R-VLA `lerobot_rgbd` |
|---|---|---|
| codebase version / writer | v3.0 / `lerobot>=0.4` | v2.1 / `lerobot==0.3.3` (`data_prep/*_to_lerobot`) |
| files | `data/chunk-*/file-*.parquet` and `videos/<key>/chunk-*/file-*.mp4`, many episodes per file, `meta/episodes/*.parquet` | `data/chunk-*/episode_*.parquet` and `videos/chunk-*/<key>/episode_*.mp4`, `meta/episodes.jsonl` |
| keys | `obs.state.*`, `obs.cameras.<cam>.{rgb,depth}`, `action` | `observation.state`, `action`, `action.absolute`, `observation.images.<cam>{,_depth}`, `observation.camera_intrinsics.<cam>`, `observation.camera_from_world.<cam>`, `observation.camera_depth_range.<cam>` (`hi3r_vla/data/data_generation_schema/contract.py`) |
| RGB / depth | AV1 video / float32 lists in parquet (no-hit = 20 m) | video / 12-bit log HEVC video over [0.01, 8] m (no-hit encoded at 8 m, valid ≤ 7.9 m) |
| calibration, masks | none | per-frame K and world→camera (OpenCV), optional `segmasks/` LMDB (written for dataset completeness, not read by training) |
| quaternions | wxyz, arm action = offset from the episode's initial flange pose | xyzw, largest-magnitude component positive, absolute poses in the declared world frame |

So the source datasets cannot be loaded with the `lerobot==0.3.3` of these environments, and
installing `lerobot==0.4.4` next to it is not possible. A converter reads the v3.0 files directly:
`pyarrow` for `data/` and `meta/episodes/`, and PyAV for the AV1 videos, cut per episode by
`from_timestamp` / `to_timestamp`. It then writes v2.1 with `LeRobotDataset.create` from 0.3.3,
like `data_prep/dexjoco_to_lerobot`. Two inputs cannot be taken from the files:

- wrist extrinsics and segmentation: render them in Genesis.
- depth for `reach_franka_robotiq`, `pick_place_pan_franka_allegro` and the scripted sets:
  re-render it by replaying the episode in Genesis. Re-rendering every pair by replay, as for
  DexJoCo/RoboTwin, also fixes the image resolution. DexSuite has no restore-scene API, so a replay
  has to set the initial object poses from `obs.state.other.*` at frame 0 and execute the recorded
  actions. How faithful that replay is has not been measured yet.

### 3. Headless rendering and caches

Genesis renders cameras with its OpenGL rasterizer. On GPU nodes, use the NVIDIA EGL driver:

```bash
export PYOPENGL_PLATFORM=egl
# Genesis caches under $XDG_CACHE_HOME/genesis (or $GS_CACHE_FILE_PATH), by default in ~/.cache;
# keep it off the small $HOME quota.
export XDG_CACHE_HOME=$SCRATCH/.cache
```

The first `ds.make` in a fresh cache compiles the Genesis kernels (about 1 min), and later runs reuse
them. Compute nodes have no Internet access, but DexSuite needs none: all assets are in the clone.
Keep `render_mode=None` (the default), since `"human"` opens a viewer. Without a GPU, Genesis falls
back to the CPU backend, which is only good enough for smoke tests.

### 4. Demonstrations

On a login node (compute nodes have no Internet access), download the 14 human-teleoperation
datasets of the benchmark (16.8 GB):

```bash
for repo in \
  reach_franka_robotiq reach_franka_allegro \
  lift_franka_franka_umi_tacticle lift_franka_allegro \
  push_franka_franka_umi_tacticle push_franka_allegro \
  pick_place_franka_franka_umi_tacticle pick_place_franka_allegro \
  stack_franka_franka_umi_tacticle stack_franka_allegro \
  pick_place_mug_franka_allegro pick_place_pan_franka_allegro \
  drill_to_point_franka_allegro pick_place_fruit_franka_allegro; do
  hf download "dexsuite/$repo" --repo-type dataset --local-dir "$DEXSUITE_DATA/$repo"
done
# Optional: the same names with _mg (200 eps each, 71.5 GB) or _scripted (UMI, 6.9 GB).
```

```text
$DEXSUITE_DATA/<repo>/
  meta/{info.json, env_config.json, action_layout.json, stats.json, tasks.parquet, episodes/}
  data/chunk-000/file-*.parquet
  videos/obs.cameras.{front,wrist}.rgb/chunk-000/file-*.mp4
```

These are LeRobot v3.0 folders. Read them with `pyarrow` and PyAV (see "LeRobot formats"), not
with the installed `lerobot==0.3.3`.

### 5. Quick check (optional)

Import and data check, from the Hi3R-VLA repository root. It renders nothing, so it is safe on a
login node:

```bash
PYTHONPATH="$PWD" PYOPENGL_PLATFORM=egl python - <<'PY'
import json, os
from importlib.metadata import version
from pathlib import Path

import av, lmdb, msgpack, numpy as np, pyarrow.parquet as pq, zmq
import dexsuite  # imports genesis and registers the tasks
from dexsuite.core.registry import ENV_REG
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # 0.3.3 writer
from hi3r_vla.data.codecs.depth_video import DepthEncoding

print({p: version(p) for p in ("dexsuite", "genesis-world", "quadrants", "mink", "torch", "lerobot", "numpy", "av")})
print(len(ENV_REG), "tasks")  # 31

root = Path(os.environ["DEXSUITE_DATA"]) / "lift_franka_allegro"
print(json.loads((root / "meta/action_layout.json").read_text())["segments"])
episodes = pq.read_table(next((root / "meta/episodes").rglob("*.parquet"))).to_pandas()
data = pq.read_table(sorted((root / "data").rglob("*.parquet"))[0],
                     columns=["episode_index", "action", "obs.cameras.front.depth"])
print(len(episodes), data.num_rows, np.asarray(data.column("action")[0].as_py()).shape)  # 50, ..., (23,)
video = av.open(str(sorted((root / "videos/obs.cameras.front.rgb").rglob("*.mp4"))[0]))
frame = next(video.decode(video=0)).to_ndarray(format="rgb24")
print(video.streams.video[0].codec_context.name, frame.shape)  # libdav1d (224, 224, 3)
PY
```

Simulator check. It compiles kernels and renders, so run it on a GPU node (for example in an
interactive `srun` allocation):

```bash
PYOPENGL_PLATFORM=egl python - <<'PY'
import dexsuite as ds
env = ds.make("lift", manipulator="franka", gripper="allegro",
              arm_control="osc_pose_abs_quat", modalities=("rgb", "depth"))
obs, info = env.reset(seed=0)
# expect (23,) and front/wrist rgb (224, 224, 3), depth (224, 224)
print(env.action_space.shape, {k: {m: tuple(v.shape) for m, v in c.items()} for k, c in obs["cameras"].items()})
obs, r, term, trunc, info = env.step(env.action_space.sample())
env.close()
PY
```

## Hi3R-VLA

### 1. Convert to LeRobot RGB-D

Each released dataset is replayed in Genesis from its first recorded frame and re-rendered at 256 px
(front + wrist RGB-D, calibration, entity masks). State and actions are the TCP pose
`[xyz, xyzw]` in the robot-base world frame followed by the gripper/hand block. Details are in
[`data_prep/dexsuite_to_lerobot/README.md`](../../data_prep/dexsuite_to_lerobot/README.md); the
wrapper is `hi3r_vla/robot_envs/dexsuite_utils`.

```bash
# 14-task array (one V100 each); existing outputs are skipped.
mkdir -p slurm_logs
sbatch job_scripts/jz/dexsuite/1_data_generation/convert.slurm

# One task, or a smoke test (--max-episodes 2 --resolution 64), on a compute node:
bash data_prep/dexsuite_to_lerobot/convert.sh --task reach_franka_robotiq \
  --output-root robot_data/dexsuite/lerobot_rgbd/reach_franka_robotiq

# hi3r_vla or dexsuite environment, no simulator needed; writes data_prep/dexsuite_to_lerobot/SUCCESS_STATS.md
python data_prep/dexsuite_to_lerobot/success_stats.py
```

### 2. Data configs and statistics

`experiments/dexsuite/data_configs/`: `all_tasks.yaml` (14 tasks) and one config per end-effector,
`allegro.yaml` (9), `umi.yaml` (4) and `robotiq.yaml` (1), with the same settings. `DexsuiteRGBDDataset`
makes the arm slot 0 of the arm-major tensors; with rot6d the per-arm width is 25 (Allegro), 11 (UMI) or
10 (Robotiq). Mixed widths train together: the collator pads to `max_state_dim`/`max_action_dim`, and the
flow loss and its noise only use each sample's `valid_action_dim`. The model sees no embodiment id: the
hand shows in the point cloud, and the instructions of the Allegro and UMI variants of a task are the same.

The state/action statistics are computed per end-effector because the widths differ; `all_tasks.yaml`
uses the three files. The workspace `[-0.05, 0.9] x [-0.65, 0.65] x [0, 0.9]` m (robot-base frame)
holds the TCP range of every task, `[0.11, 0.74] x [-0.52, 0.49] x [0.01, 0.72]` m, padded for the hand and
held objects, plus the drill wall (y 0.39-0.53). The arena is fixed (`dexsuite/models/arena/arena.yaml`, no
randomization), so the table top lies at z -0.0056 to -0.0028 in every task and in evaluation; z >= 0 drops
it with the floor (z = -0.83) and the flush hot plate of `pick_place_pan`, and keeps the goal markers and
most of the kitchen mat (top at about 0.004 m).

```bash
# TCP xyz range per task (hi3r_vla environment, login node is fine):
python data_prep/repo_stat_state_xyz.py \
  --repo-paths $(ls -d robot_data/dexsuite/lerobot_rgbd/*_franka_*) \
  --output-file robot_data/dexsuite/lerobot_rgbd/stats/state_xyz_stats.json

# stats/{allegro,umi,robotiq}_rot6d_absolute.json, one array element per end-effector:
mkdir -p slurm_logs
sbatch job_scripts/jz/dexsuite/2_training/stats_rgbd.slurm
```

### 3. Train

`experiments/dexsuite/1_training/train_hi3r_vla.sh` sets the DexSuite defaults (`all_tasks.yaml`,
`base.yaml`, 50 epochs) and runs the shared recipe `experiments/common/train_hi3r_vla.sh`,
whose knobs (`DATA_CONFIG`, `MODEL_TAG`, `NUM_TRAIN_EPOCHS`, `PER_DEVICE_BATCH_SIZE`, `RESUME_FROM_CHECKPOINT`,
...) pass through the environment. The successful frames are 76k (all_tasks), 52k (allegro), 22k (umi)
and 2.1k (robotiq), so 50 epochs on all_tasks.yaml are about 30k steps at global batch 128 (100 epochs
gave the same task-mean success, 87.3 vs 86.9); scale `NUM_TRAIN_EPOCHS` for the per-end-effector configs. Outputs go to
`$SCRATCH/datasets/Hi3R-VLA_exprs/dexsuite/<data config>/<run>/`.

```bash
# After the stats job (section 2). The job script defaults to the 2-hour dev QoS; pass a longer one:
sbatch --qos=qos_gpu_h100-t3 --time=20:00:00 job_scripts/jz/dexsuite/2_training/train_hi3r_vla.slurm
sbatch --qos=qos_gpu_h100-t3 --time=20:00:00 \
  --export=ALL,DATA_CONFIG=experiments/dexsuite/data_configs/allegro.yaml \
  job_scripts/jz/dexsuite/2_training/train_hi3r_vla.slurm
```

### 4. Evaluate

The policy server (`scripts/run_server.py`, `hi3r_vla` environment) and the Genesis client
(`experiments/dexsuite/2_evaluation/run_dexsuite_client.py`, `dexsuite` environment) run on one GPU node.
The client sends `repo_id` = task, so a checkpoint trained on `all_tasks.yaml` serves every end-effector
with its own widths and statistics.

- Episode k of client seed s resets DexSuite with seed `s + k` (its object and goal sampling). The
  default seeds are 7000/8000/9000 with 50 episodes per task, matching DexSuite's "3 seeds x 50 episodes".
- UMI push goals are sampled at cube +0.20 m y, as in all released push demos. DexSuite 0.1.1 samples them
  at -0.20 m, so `DexSuiteEnv` overrides the offset.
- An episode stops at the first success (DexSuite/robomimic `terminate_on_success`), on a task failure
  (`terminated` without success, e.g. leaving the workspace; `termination_reason: failure`), at the
  env's HORIZON or at `--args.max_steps` (`timeout`). The effective horizon is `min(max_steps, HORIZON)`.
  The default 600 is the longest HORIZON, so every env runs its own: reach 100, push/pick_place 200,
  drill 300, pick_place_mug/fruit 400, pick_place_pan 500, lift/stack 600. `--args.max_steps 400`
  reproduces DexSuite's robomimic rollout cap (`config/rollouts/standard.yaml`), which shortens
  lift/stack/pick_place_pan; 26 of the 45 successful stack_franka_allegro demos run past 300 steps and 6 past 400.
  The launcher and the summarizer compare this effective horizon per task (summarizer `--max-steps`, default
  600), so a new cap reruns and reports only the tasks it changes.
- The policy sees front + wrist RGB-D rendered at 256 px (`--args.image_size`, the training resolution);
  actions are re-planned every `--args.replan_steps` (16) steps.
- `--args.init_mode train_state` restores converted training episodes (the converter's restore) instead
  of sampling scenes.
- The Genesis GPU solver accumulates with atomics: a seed fixes the scene, but two rollouts of the same
  episode can differ.

```bash
# All 14 tasks, one job per task running its unfinished seeds (run inside tmux on a login node; it waits for dev QoS slots):
bash job_scripts/jz/dexsuite/3_evaluation/launch_eval_dexsuite.sh "7000 8000 9000" /path/to/checkpoint

# Selected tasks in one job (seeds from SEEDS, default "7000 8000 9000"):
sbatch job_scripts/jz/dexsuite/3_evaluation/eval_dexsuite.slurm /path/to/checkpoint \
  --args.tasks lift_franka_allegro reach_franka_robotiq --args.save_video

# Interactively on a GPU node (2-episode smoke test):
bash experiments/dexsuite/2_evaluation/eval_dexsuite.sh /path/to/checkpoint \
  --args.tasks reach_franka_robotiq --args.num_trials_per_task 2 --args.save_video

# Per-task success table (one column per checkpoint, mean ± std over seeds):
python experiments/dexsuite/2_evaluation/summarize_per_task.py /path/to/experiment
```

The seeds of a job run one after the other against one policy server, whose start takes about 7 minutes,
and a failed seed does not stop the next ones. Results go to
`<checkpoint-parent>/results/<checkpoint-name>/seed<seed>/` (`episodes.jsonl`, `runs/`, `videos/`); rerunning
skips completed episodes.

Upstream: [DexSuite](https://github.com/anashoussaini/Dexsuite),
[documentation](https://dexsuite.readthedocs.io/), [datasets](https://huggingface.co/dexsuite).
