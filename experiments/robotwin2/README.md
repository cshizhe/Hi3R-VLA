# RoboTwin 2.0

RoboTwin 2.0 ([code](https://github.com/RoboTwin-Platform/RoboTwin),
[paper](https://arxiv.org/abs/2506.18088), [docs](https://robotwin-platform.github.io/doc/),
[leaderboard](https://robotwin-platform.github.io/leaderboard)) is a SAPIEN 3 benchmark of 50 bimanual
tabletop tasks on the Aloha-AgileX robot (two 6-DoF arms with parallel grippers), with expert demonstrations
planned by cuRobo. We follow the leaderboard protocol: one policy co-trained on the 50 official `demo_clean`
demonstrations of every task (2,500 demos), 100 trials per task under `demo_clean` ("easy") and
`demo_randomized` ("hard"). The simulator and the converter run in the `robotwin2` environment; training and
the policy server run in `hi3r_vla`.

## Installation and datasets

### 1. Paths

```bash
export ROBOTWIN2_SRC=/path/to/RoboTwin   # default: ../RoboTwin, next to the Hi3R-VLA repository
export ROBOTWIN2_DATA=$SCRATCH/datasets/robot_data/robotwin2

mkdir -p "$(dirname "$ROBOTWIN2_SRC")" "$ROBOTWIN2_DATA"
# Configs use robot_data/... relative to the Hi3R-VLA repository root; run there:
ln -s $SCRATCH/datasets/robot_data robot_data
```

The wrapper (`hi3r_vla/robot_envs/robotwin2_utils`) reads `ROBOTWIN2_SRC` when the first task is built:
RoboTwin resolves `./assets`, `./env_cfg` and `./data` relative to its root, so the wrapper adds the
checkout to `sys.path` and changes the working directory to it. The wrapper, the shell and the Slurm
scripts all default to `../RoboTwin`, next to the repository; export the variable only for another checkout.

### 2. Simulator environment

RoboTwin `main` (September 2026 or later, XPolicyLab layout), Python 3.10, SAPIEN `3.0.0b1`, mplib
`0.2.1`, cuRobo `v0.7.8`, torch `2.4.1` (cu121), NumPy `1.26.4`, and the dataset writer of LeRobot
`0.3.3`. Everything below runs on a login node (compute nodes have no Internet access).

Upstream's `scripts/requirements.txt` and `_install.sh` are not used as is. Only what the task code,
the converter and the client import is installed; left out are the description generator (`azure`,
`openai`, `pydantic`, `matplotlib`), XPolicyLab and its policy servers (`websockets`, `zarr`, `wandb`,
`moviepy`, `rich`, `pyglet`), `pytorch3d` (point-cloud FPS, imported lazily), the second OpenCV wheel
and the `ffmpeg` PyPI shim. LeRobot is installed without its dependencies: its requirements
(`torchvision>=0.21`) would replace torch 2.4.1, which cuRobo is compiled against, and pull training
and hardware packages (`diffusers`, `wandb`, `rerun-sdk`, `torchcodec`, ...); the dataset writer only
needs `datasets`, `huggingface_hub`, `jsonlines`, `packaging`, `av`, `pyarrow` and `torchvision`.

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git "$ROBOTWIN2_SRC"
git -C "$ROBOTWIN2_SRC" rev-parse HEAD > "$ROBOTWIN2_DATA/robotwin-revision.txt"

conda create -n robotwin2 python=3.10 -y
conda activate robotwin2

# Pins that no later install may move: cuRobo is built against this torch and the RoboTwin
# extensions (sapien, mplib) need the NumPy 1.x ABI. torch 2.4.1 on PyPI is a CUDA 12.1 build.
# sapien imports pkg_resources, which setuptools dropped after 80, so setuptools is pinned too.
printf 'torch==2.4.1\ntorchvision==0.19.1\nnumpy==1.26.4\nsetuptools==69.5.1\n' > "$ROBOTWIN2_DATA/pip-constraints.txt"
export PIP_CONSTRAINT="$ROBOTWIN2_DATA/pip-constraints.txt"

# Simulator and planners (toppra comes with mplib). envs/ imports open3d, h5py, imageio and
# trimesh at module level, so they are needed even though no point cloud or HDF5 is written.
python -m pip install setuptools torch torchvision numpy "sapien==3.0.0b1" "mplib==0.2.1" "transforms3d==0.4.2" \
  "opencv-python==4.10.0.84" "scipy==1.10.1" "gymnasium==0.29.1" "trimesh==4.4.3" "open3d==0.18.0" \
  "imageio==2.34.2" "h5py>=3.8" pyyaml

# The two source patches of upstream's _install.sh are required:
sapien_dir=$(python -c 'import sapien, os; print(os.path.dirname(sapien.__file__))')
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$sapien_dir/wrapper/urdf_loader.py"
mplib_dir=$(python -c 'import mplib, os; print(os.path.dirname(mplib.__file__))')
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "$mplib_dir/planner.py"

# cuRobo (expert planner) is built from source: a CUDA toolkit matching torch's cu121 is needed at build
# time, and the extension must cover every GPU it will run on (V100 7.0, A100 8.0, H100 9.0).
# Jean Zay login nodes give each user 1 CPU and 5 GB of memory: cuRobo's default `nvcc --threads=8`
# over three architectures exceeds it and nvcc is OOM-killed (silent exit code 255), so compile serially.
module load cuda/12.1.1
export TORCH_CUDA_ARCH_LIST="7.0;8.0;9.0" MAX_JOBS=1
git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git "$ROBOTWIN2_SRC/envs/curobo"
sed -i 's/"--threads=8"/"--threads=1"/' "$ROBOTWIN2_SRC/envs/curobo/setup.py"
python -m pip install ninja
python -m pip install -e "$ROBOTWIN2_SRC/envs/curobo" --no-build-isolation
python -m pip install warp-lang==1.12.0

# Converter and client: LeRobot dataset writer, depth codec (PyAV), LMDB masks, ZeroMQ client.
python -m pip install --no-deps "lerobot==0.3.3"
python -m pip install "datasets>=2.19,<=3.6.0" "huggingface_hub[cli]>=0.34.2" jsonlines "packaging>=24.2" \
  "av==16.0.1" "pyarrow==19.0.1" "pandas<3" lmdb msgpack msgpack-numpy easydict pyzmq tyro filelock \
  termcolor tqdm imageio-ffmpeg

unset PIP_CONSTRAINT
python -m pip freeze > "$ROBOTWIN2_DATA/installed-packages.txt"
```

- `hi3r_vla` is never installed here. It is imported from the checkout through `PYTHONPATH`.
- `pip check` reports the LeRobot requirements that were left out on purpose (`diffusers`, `wandb`,
  `torchvision>=0.21`, ...). Only `lerobot.datasets` is imported here; its image augmentations use the
  torchvision 0.21 transform API and are not used by the converter.
- The PyAV wheel bundles FFmpeg with `libx265`, which the depth videos need; no system or conda FFmpeg
  is required (the quick check below tests the encoder). `imageio-ffmpeg` is only for the optional
  evaluation videos.
- `hf download` (assets and demonstrations below) comes with `huggingface_hub[cli]`.

### 3. Assets

~15 GB (`background_texture.zip` 11 GB, `objects.zip` 3.7 GB, `embodiments.zip` 0.2 GB), kept under
`$ROBOTWIN2_DATA` and linked into the checkout. Download on a login node:

```bash
mkdir -p "$ROBOTWIN2_DATA/assets" && cd "$ROBOTWIN2_DATA/assets"
hf download TianxingChen/RoboTwin2.0 background_texture.zip embodiments.zip objects.zip \
  --repo-type dataset --local-dir .
for archive in background_texture embodiments objects; do unzip -q "$archive.zip" && rm "$archive.zip"; done
for folder in background_texture embodiments objects; do
  ln -s "$ROBOTWIN2_DATA/assets/$folder" "$ROBOTWIN2_SRC/assets/$folder"
done
cd "$ROBOTWIN2_SRC" && python scripts/update_embodiment_config_path.py   # writes absolute paths into curobo*.yml
```

`update_embodiment_config_path.py` turns `assets/embodiments/**/*_tmp.yml` into `*.yml` with the checkout
path substituted; rerun it after moving the checkout. The `assets/objects/objaverse/pencil` folder is
known upstream to hang the renderer on some GPUs; delete it if `pick_*` scenes freeze.

### 4. Official demonstrations

The converter uses the scene seeds (`seed.txt`), actions (`data/*.hdf5`), instructions and
placeholders of the 50 `demo_clean` episodes per task; the images are re-rendered. On a login node, from the Hi3R-VLA repository root:

```bash
mkdir -p "$ROBOTWIN2_DATA/raw"
cd /path/to/Hi3R-VLA   # the repository root
for task in $(python3 -c 'import runpy; print(*runpy.run_path("hi3r_vla/robot_envs/robotwin2_utils/tasks.py")["TASKS"])'); do
  hf download TianxingChen/RoboTwin2.0 "dataset/$task/demo_clean.zip" \
    --repo-type dataset --local-dir "$ROBOTWIN2_DATA/raw"
  mkdir -p "$ROBOTWIN2_DATA/raw/demo_clean/$task"
  unzip -q -o "$ROBOTWIN2_DATA/raw/dataset/$task/demo_clean.zip" -d "$ROBOTWIN2_DATA/raw/demo_clean/$task"
done
# The archives store their directories without the execute bit; without this they cannot be entered.
chmod -R u+rwX,g+rX "$ROBOTWIN2_DATA/raw/demo_clean"
```

```text
$ROBOTWIN2_DATA/raw/demo_clean/<task>/<task>/aloha_agilex/
  seed.txt                         # scene seeds of episodes 0..49, space separated, in episode order
  scene_info.json                  # {"episode_<i>": object descriptors, clutter, textures}
  data/episode_%07d.hdf5           # XPolicyLab v1.0: state/, action/, vision/<cam>/colors (JPEG bytes)
  video/episode_%07d.mp4
  instruction/episode_%07d.json    # {"seen": [...], "unseen": [...]}
```

The converter reads this folder directly (`--raw-root`, default `robot_data/robotwin2/raw/demo_clean`).

### 5. Headless rendering

SAPIEN renders offscreen through Vulkan, so no X server is needed (keep `DISPLAY` unset), but the node
must have the NVIDIA Vulkan ICD (`/usr/share/vulkan/icd.d/nvidia_icd.json`).
`python $ROBOTWIN2_SRC/scripts/test_render.py` prints `Render Well` when rendering works.

Upstream reports renderer hangs on A- and H-series GPUs (SAPIEN issue 219, RoboTwin issue 83), so data
generation runs on V100 and the evaluation launcher takes `GPU_TYPE`. On A100, almost all the crashes and
freezes we saw involved pure-black colours, so `RoboTwin2Env` makes two rendering-only changes, without
modifying the RoboTwin checkout:

- pure-black target objects are drawn as `(0.01, 0.01, 0.01)`;
- pure-black texels of the `demo_randomized` background textures are loaded as 1 (of 255).

Seeds, layouts and instructions are unchanged. `eval_robotwin2.sh` also restarts a stalled client
(`STALL_TIMEOUT`, default 1800 s; at most `MAX_CLIENT_RESTARTS`, default 3), which resumes from
`episodes.jsonl`. `RoboTwin2Env` also silences the per-step `step: n / limit` print of `take_action`.

### 6. Quick check (optional)

From the Hi3R-VLA repository root, in `robotwin2`. This renders nothing, so it is safe on a login node:

```bash
PYTHONPATH="$PWD" python - <<'PY'
import importlib, os, sys
from importlib.metadata import version
from pathlib import Path

for m in ("sapien", "mplib", "curobo", "lerobot.datasets.lerobot_dataset", "lmdb", "msgpack", "av",
          "hi3r_vla.robot_envs.robotwin2_utils.tasks", "hi3r_vla.robot_envs.robotwin2_utils.actions",
          "hi3r_vla.data.codecs.depth_video", "hi3r_vla.data.data_generation_schema.segmasks",
          "hi3r_vla.utils.server_client"):
    importlib.import_module(m)
print({p: version(p) for p in ("sapien", "mplib", "torch", "numpy", "lerobot")})
importlib.import_module("av").codec.Codec("libx265", "w")  # raises if the depth video encoder is missing

src = Path(os.environ["ROBOTWIN2_SRC"])
sys.path.insert(0, str(src)); os.chdir(src)
import envs  # noqa: E402  (imports the task registry; no scene is created)
print("tasks:", len(list((src / "envs").glob("[a-z]*.py"))) - 1, "embodiment config:",
      (src / "assets/embodiments/aloha-agilex/config.yml").is_file())
raw = Path(os.environ["ROBOTWIN2_DATA"]) / "raw/demo_clean"
print({p.name: len((p / p.name / "aloha_agilex/seed.txt").read_text().split()) for p in sorted(raw.iterdir())})  # expect 50 each
PY
```

Upstream: [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin),
[installation docs](https://robotwin-platform.github.io/doc/usage/robotwin-install.html),
[dataset](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0).

## Hi3R-VLA

### 1. Convert to LeRobot RGB-D

The converter replays the extracted official episodes (Installation, step 4) in scenes rebuilt from
their seeds.

```bash
mkdir -p slurm_logs
# 50-task array (one V100 each); existing outputs are skipped.
sbatch job_scripts/jz/robotwin2/1_data_generation/convert.slurm
```

Outputs go to `robot_data/robotwin2/lerobot_rgbd/<task>`. Single-task commands, frames, actions and the
output layout: [data_prep/robotwin2_to_lerobot](../../data_prep/robotwin2_to_lerobot/README.md).

Replay success per task, written episodes, frames per episode and EEF drift against the official states:

```bash
# hi3r_vla environment, no simulator needed; writes data_prep/robotwin2_to_lerobot/SUCCESS_STATS.md
python data_prep/robotwin2_to_lerobot/success_stats.py
```

Every official episode succeeded upstream, so most replays should too; a replay that diverges (TOPP
timing between the 15 Hz targets changes contacts) is written with `episode.success = false` and dropped by
the data configs (`unsuccessful_episodes: drop`).

### 2. Normalization statistics

In `hi3r_vla`, on a compute node:

```bash
# Optional: EEF xyz range per task (both arms), to choose points_workspace in the data configs.
python data_prep/repo_stat_state_xyz.py \
  --repo-paths robot_data/robotwin2/lerobot_rgbd/* \
  --output-file robot_data/robotwin2/lerobot_rgbd/stats/state_xyz_stats.json

python -c 'import json, sys, numpy as np
stats = list(json.load(open(sys.argv[1])).values())
low = np.min([s["min"] for s in stats], axis=0)
high = np.max([s["max"] for s in stats], axis=0)
print(" x ".join(f"[{a:.2f}, {b:.2f}]" for a, b in zip(low, high)), "m")' \
  robot_data/robotwin2/lerobot_rgbd/stats/state_xyz_stats.json
# [-0.46, 0.56] x [-0.47, 0.19] x [0.52, 1.41] m

# Normalization stats over the 50 tasks of all_tasks_hold4.yaml.
python data_prep/prepare_rgbd_state_action_stats.py \
  --data-config experiments/robotwin2/data_configs/all_tasks_hold4.yaml \
  --output-file robot_data/robotwin2/lerobot_rgbd/stats/all_tasks_rot6d.json \
  --episode-fraction 0.2
```

`all_tasks_hold4.yaml` uses the workspace `[-0.7, 0.7] x [-0.9, 0.6] x [0.5, 1.6]` m in the RoboTwin world
frame: the table top (1.2 x 0.7 m around the origin at z 0.74), the arms from their base at y = -0.65 and
the space above; the wall at y = +1 is excluded. The EEF xyz of both arms over the 49 tasks converted by
2026-11-01 spans `[-0.46, 0.56] x [-0.47, 0.19] x [0.52, 1.41]` m (0.1/99.9 % of the per-episode ranges:
z 0.78..1.40), hence the z floor of 0.5. Check it with `viz_scripts/visualize_lerobot_rgbd.py --workspace`.

The data config uses `RobotwinRGBDDataset`, which splits the 28-D vectors per arm, so the stats are per-arm
width (16 with rot6d) pooled over the left and right arm rows, after point-cloud centering.

### 3. Train and evaluate

Training on Jean Zay (`hi3r_vla`, from the repository root, after the statistics, the point cache and the
PTv3 / SigLIP2 weights are staged; compute nodes are offline):

```bash
mkdir -p slurm_logs
# 50-task all_tasks_hold4.yaml with experiments/common/model_configs/base.yaml by default;
# DATA_CONFIG / MODEL_CONFIG / MODEL_TAG and the other knobs are listed in experiments/common/train_hi3r_vla.sh.
sbatch --qos=qos_gpu_h100-t3 --time=20:00:00 job_scripts/jz/robotwin2/2_training/train_hi3r_vla.slurm

# On an allocated node (same recipe; overrides are listed in experiments/common/train_hi3r_vla.sh):
bash experiments/robotwin2/1_training/train_hi3r_vla.sh
```

Runs go to `$SCRATCH/datasets/Hi3R-VLA_exprs/robotwin2/<data config>/<run name>`.

- **Data config**: `data_configs/all_tasks_hold4.yaml` holds the 50 tasks (`max_hold_frames: 4` caps frozen-target holds inside action chunks). It trains on absolute
  per-arm targets (`select_action_keys: [action]`, `is_delta_action: false`, no xyz prefix) at
  the native 240x320 resolution (`rgbd_augmentation.output_size: [240, 320]`). Every sample draws one of
  the episode's `seen` instructions (the dataset `task` text joins them with `<br>`).
- **Model config**: the shared `experiments/common/model_configs/base.yaml` (SigLIP2 image
  features injected in the PTv3 encoder; `max_num_arms: 2`). Robot tensors are arm-major
  (`RobotwinRGBDDataset`): one state token and one action sequence per arm, slot 0 = left, slot 1 = right,
  told apart by a learned arm embedding (arm ids (1, 0) keep id 0 = right as in DexJoCo). Per-arm widths are
  raw 14 `[eef xyz, quat, gripper, joint0..5]`, rot6d 16 and 19 with the next-state xyz prefix, so the shared
  `max_action_dim` / `max_state_dim` suffice. The gripper must stay at raw index 7: after rot6d it is
  `[9:10]`, the open_loss group. The three 240x320 views (head, wrist_left, wrist_right) are letterboxed to
  the SigLIP2 input, so `controller_image_token_grid: null` gives a 12x16 grid per camera.

#### Evaluation

The policy server runs in `hi3r_vla` and the client
(`experiments/robotwin2/2_evaluation/run_robotwin2_client.py`) in `robotwin2`; it mirrors the DexJoCo
client. On Jean Zay, from the repository root:

```bash
# One job per task, both leaderboard settings (run inside tmux; it waits for dev-QoS slots).
for config in demo_clean demo_randomized; do
  TASK_CONFIG=$config bash job_scripts/jz/robotwin2/3_evaluation/launch_eval_robotwin2.sh 0 /path/to/checkpoint
done

# Randomized scenes with the seen instructions (not a leaderboard setting):
TASK_CONFIG=demo_randomized bash job_scripts/jz/robotwin2/3_evaluation/launch_eval_robotwin2.sh 0 /path/to/checkpoint \
  --args.instruction_type seen

# Or one job for some tasks (TASK_CONFIG=demo_randomized selects the hard setting):
sbatch job_scripts/jz/robotwin2/3_evaluation/eval_robotwin2.slurm /path/to/checkpoint \
  --args.tasks beat_block_hammer place_empty_cup --args.save_video

# Training scenes (the seeds of converted episodes), one task or a JSON manifest {task: {dataset_root, episodes?}}:
sbatch job_scripts/jz/robotwin2/3_evaluation/eval_robotwin2.slurm /path/to/checkpoint \
  --args.tasks beat_block_hammer --args.init_mode train_state \
  --args.train_dataset_root robot_data/robotwin2/lerobot_rgbd/beat_block_hammer [--args.train_episodes 0 4]

# Per-task table (hi3r_vla environment, no simulator), one setting per call:
python experiments/robotwin2/2_evaluation/summarize_per_task.py /path/to/run [--scene demo_clean|demo_randomized|demo_randomized_seen] \
  [--seed 0] [--replan-steps 16] [--action-type qpos|ee]
```

- **Clients per GPU**: a job runs `NUM_CLIENTS` (default 3) clients against one policy server on its GPU.
  Client `j` runs the episodes `i % NUM_CLIENTS == j` of every task (`--args.shard_index j --args.num_shards
  NUM_CLIENTS`); all clients share the `run_id` and `episodes.jsonl`, so resuming works with any client count.
  The server answers requests in arrival order. With `action_noise_mode stream` the interleaving changes which
  noise draw a request gets (statistically equivalent; use `fixed` for per-request determinism). Clients get
  one OpenMP thread each, the server the remaining cores; job log lines carry a `[client j]` prefix. In the
  2026-11-18 A100 profile (beat_block_hammer, `demo_randomized`, one client) a 16-action chunk took 0.86 s of
  simulation, 0.4 s of rendering and 0.57 s of inference, so one server saturates near 3 clients.
- **Protocol**: trial `k` of client seed `s` scans seeds upward from `100000 * (1 + s)`, running the
  expert on each candidate and skipping those where it fails, exactly as upstream; the seed used and the
  number skipped are recorded. 100 trials per task, seed 0 by default (the leaderboard reports one seed).
  `--args.task_config demo_randomized` selects the hard setting. The instruction type defaults to the task
  config's `eval_instruction`, as upstream (`demo_clean` seen, `demo_randomized` unseen;
  `--args.instruction_type seen|unseen` overrides it); the instruction of a trial is drawn as upstream does
  (`random.Random(f"{seed}:select")` over the templates filled with the expert run's object descriptions).
- **Randomized scenes with seen instructions**: `demo_randomized` with `--args.instruction_type seen` is
  not a leaderboard setting; it separates the effect of the scene randomization from that of the unseen
  instructions. Its seeds and scenes are those of the hard setting (same trial cache) and its results share
  the hard setting's folder under another `run_id`. `launch_eval_robotwin2.sh` compares `instruction_type`
  when skipping complete tasks. `summarize_per_task.py --scene demo_randomized_seen` reports these runs and
  `--scene demo_randomized` only the unseen ones.
- **Trial cache**: the expert check depends only on the task, task config and seed, so its outcome (seed,
  expert `info` placeholders, skipped seeds) is stored per task in
  `robot_data/robotwin2/eval_trials/<task_config>/seed<s>/<task>.json` (`--args.trial_cache_dir` changes
  the root). Trial `k` reads entry `k`; a missing entry is found online and appended under a file lock, so
  the first evaluation of a task builds the cache and later checkpoints skip the expert runs. The file
  records the sapien/mplib versions; delete it after changing the RoboTwin or planner installation.
- **Actions**: the server returns `[T, 28]` chunks in the dataset layout. The client executes the first
  `replan_steps` (default 16 of 32): with `--args.action_type qpos` (default) the joint and gripper part of
  each row goes to `take_action(action_type="qpos")`; with `ee` the EEF pose and gripper part goes to
  `take_action(action_type="ee")`, which plans every target with cuRobo and is much slower. The request's
  `repo_id` is the task name: it selects the per-task config, including the arm layout. Both action types
  share the result folder: their runs differ in `run_id`, `launch_eval_robotwin2.sh` compares `action_type`
  when skipping complete tasks, and `summarize_per_task.py --action-type` (default `qpos`) selects one.
- **Termination**: success (`eval_success`, checked after every simulation step), or `step_lim`
  `take_action` calls (the task's step limit). Observations are rendered at chunk boundaries only.
- **Outputs**: `<checkpoint-parent>/results/<checkpoint-name>/<task_config>/seed<seed>/episodes.jsonl` (one
  record per trial, file-locked and resumable per `run_id`), `runs/<run_id>-*.json` (protocol and summary),
  plus `videos/` (`--args.save_video`, the three cameras side by side).

#### Arm-major robot tensors

`RobotwinRGBDDataset` (`hi3r_vla/data/robot/data_rgbd.py`) splits the raw 28-D vectors per arm right after
the temporal lookup: `states [2, 16]` and `actions [2, T, 16]` with rot6d (`[2, T, 19]` with the next-state
xyz prefix), `action_is_pad [2, T]` and `arm_ids [2]`. Slot 0 is the left arm and slot 1 the right arm
(the upstream order); the arm ids are `(1, 0)`, so that id 0 is the right arm and id 1 the left arm as in
DexJoCo. Each arm's vector is `[EEF xyz, EEF quat xyzw, gripper, joint0..joint5]`: centering, the
z-rotation augmentation, rotation conversion and normalization act on the `[0:7]` pose, the gripper at
index 7 is the `open_loss` group, and the six joint targets pass through. At inference the processor merges
the per-arm predictions back into the 28-D layout, from which the client takes either the joints + gripper
(`qpos`) or the pose + gripper (`ee`).
