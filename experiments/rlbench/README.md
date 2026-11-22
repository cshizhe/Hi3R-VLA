# RLBench Benchmark

This directory contains the installation, data preparation, training, and evaluation instructions for the RLBench benchmark.


## Install RLBench

```bash
conda create -n rlbench python==3.10
```

Follow [instructions](https://github.com/vlc-robot/robot-3dlotus/blob/main/INSTALL.md) to install Pyrep and RLBench.
Then add the evaluation client dependencies (PyRep/RLBench need NumPy 1.x):

```bash
pip install "numpy<2" torch scipy pillow "opencv-python-headless<4.12" \
  einops pyzmq msgpack msgpack-numpy tyro easydict filelock imageio imageio-ffmpeg \
  termcolor tqdm jsonlines
```

## RLBench Data Generation

1. Follow the [robot-3dlotus data generation pipeline](https://github.com/vlc-robot/robot-3dlotus/blob/main/DATAGEN.md) to generate microsteps.
2. Convert the microsteps to the Hi3R-VLA RGB-D LeRobot layout with
   [`data_prep/rlbench_to_lerobot/README_RGBD.md`](../../data_prep/rlbench_to_lerobot/README_RGBD.md).

## Training

Hi3R-VLA trains on calibrated RGB-D keystep data converted with
[`data_prep/rlbench_to_lerobot/README_RGBD.md`](../../data_prep/rlbench_to_lerobot/README_RGBD.md).
The default data config, `data_configs/hybridvla_10tasks.yaml`, reads the merged
`robot_data/rlbench/lerobot_rgbd/hybridvla_10tasks` repository (ten taskvars, front RGB-D camera,
next-keyframe absolute EEF actions with the terminal stop transition); its evaluation taskvars are
`assets/rlbench/hybridvla_10tasks.json`. Another data config is selected with `DATA_CONFIG`.

All entries of a config share one statistics file and one point cache, both inside the dataset
directory (`robot_data/rlbench/lerobot_rgbd/hybridvla_10tasks/`): `stats/rot6d.json` and
`point_cache/` (namespaced by repository and geometry).

### Statistics

The data YAML loads centered state/action mean and standard deviation statistics from
`state_action_norm_file`; that JSON must exist before training. Generate it from the
repository root in the `hi3r_vla` environment, inside a compute or CPU allocation (it decodes
every RGB-D frame and reconstructs its point cloud; not on a login node):

```bash
conda activate hi3r_vla
python data_prep/prepare_rgbd_state_action_stats.py \
  --data-config experiments/rlbench/data_configs/hybridvla_10tasks.yaml \
  --output-file robot_data/rlbench/lerobot_rgbd/hybridvla_10tasks/stats/rot6d.json \
  --episode-fraction 1.0 --seed 0 \
  --dataset-workers 4 --num-workers 8 \
  --use-point-cache
```

For another config, change the two paths together.
The output path must match the YAML's `state_action_norm_file`. Statistics are computed with
`augment_pc_rot=0` whatever the YAML sets; `--episode-fraction 0.01` gives a quick smoke test,
and `--use-point-cache` also warms the YAML's `point_cache_dir` for training.

### Launch

`experiments/rlbench/1_training/train_hi3r_vla.sh` sets the RLBench defaults and runs the
shared payload [`experiments/common/train_hi3r_vla.sh`](../common/train_hi3r_vla.sh), which
documents every environment knob (GPUs, batch size, epochs, `NPOINTS`, `AUGMENT_PC_ROT`,
checkpoints, resume, multi-node). The RLBench defaults are `DATA_CONFIG=hybridvla_10tasks.yaml`,
`MODEL_CONFIG=experiments/common/model_configs/base.yaml`, and
`NUM_TRAIN_EPOCHS=1000`.
The default model encodes text and the front RGB view with SigLIP2
(`google/siglip2-so400m-patch16-256`, injected into the PTv3 encoder and used as controller camera
tokens). Training runs offline, so stage that checkpoint first: either in the Hugging Face hub
cache, or under `SIGLIP_ROOT/<model basename>` with `SIGLIP_ROOT` exported. Use
`MODEL_CONFIG=experiments/common/model_configs/no_image.yaml` for the text-only,
points-only variant.

There is no RLBench-specific model config. Keystep data needs one-step actions, so pass
`action_chunk_size=1` (plus any ablation keys) after a single `--model-overrides`
flag, and name the run with `MODEL_TAG`:

```bash
conda activate hi3r_vla
MODEL_TAG=base_ck1 bash experiments/rlbench/1_training/train_hi3r_vla.sh \
    --model-overrides action_chunk_size=2
# Ablation: rotation augmentation and a different point memory.
AUGMENT_PC_ROT=30 MODEL_TAG=base_ck1_e4 bash experiments/rlbench/1_training/train_hi3r_vla.sh \
    --model-overrides action_chunk_size=2 point_memory_mode=e4
```

A repeated `--model-overrides` flag replaces the earlier list. Runs are written to
`$SCRATCH/datasets/Hi3R-VLA_exprs/rlbench/<data config basename>/<run name>`
(`OUTPUT_ROOT` overrides the parent). On Jean Zay, submit the same payload with
[`job_scripts/jz/rlbench/2_training/train_hi3r_vla.slurm`](../../job_scripts/jz/rlbench/2_training/train_hi3r_vla.slurm):

```bash
sbatch --qos=qos_gpu_h100-t3 --time=20:00:00 --export=ALL,MODEL_TAG=base_ck1 \
    job_scripts/jz/rlbench/2_training/train_hi3r_vla.slurm \
    --model-overrides action_chunk_size=2
```

The entrypoint automatically resumes the latest numeric `checkpoint-N` below an existing output
directory. `RESUME_FROM_CHECKPOINT` selects an exact Trainer checkpoint (or `last`);
`MODEL_NAME_OR_PATH` initializes from a native composite Hi3R-VLA checkpoint; it is ignored
once the output directory holds a Trainer checkpoint, which is resumed instead. Such a warm start
truncates or pads the action-step and camera-slot embeddings to the requested `action_chunk_size` and
`controller_image_max_cameras` and logs the change, and takes the requested
`controller_image_token_grid` (pooling has no weights); every other architecture key, including
`max_num_arms`, must match the checkpoint. Final exports are named `checkpoint-final-GLOBAL_STEP`.

## Inference

We use client-server evaluation so the policy can run in the `hi3r_vla` environment while the
RLBench simulator runs in its own environment inside Singularity + xvfb.
[`2_evaluation/eval_rlbench.sh`](2_evaluation/eval_rlbench.sh) starts both inside the current
allocation (it never submits a job):

```bash
CKPT=<run_dir>/checkpoint-final-40000
# All HybridVLA-10Tasks taskvars, 100 episodes each, seed 100.
bash experiments/rlbench/2_evaluation/eval_rlbench.sh "$CKPT"
# One taskvar, another seed, with videos.
TASKVAR=pick_and_lift+0 SEED=200 NUM_EPISODES=25 \
    bash experiments/rlbench/2_evaluation/eval_rlbench.sh "$CKPT" --args.save_video
# Every evaluated checkpoint and seed of the run.
python experiments/rlbench/2_evaluation/summarize_rlbench.py <run_dir>
```

Its header lists the environment knobs (`SEED`, `TASKVAR`, `TASKVAR_FILE`, `TASKS`,
`EPISODE_ALLOCATION`, `NUM_EPISODES`, `ACTION_NOISE_MODE`, `SERVER_PYTHON`, `CLIENT_PYTHON`,
`SIF_IMAGE`, `OUTPUT_DIR`, ...).

**Protocol.** The payload defaults to `--args.replan_steps 1`, `--args.max_steps 25`, and workspace
clipping. Client arguments after the checkpoint come later and win. Keep `replan_steps` no larger
than the checkpoint's `action_chunk_size`; the server runs batch size one.

**Inputs.** The client sends RGB, metric depth, OpenCV intrinsics, and world-to-camera transforms for
all four RLBench views. The checkpoint's `processor_config.json`, saved from the training data
config (evaluation takes no separate data config), selects the views in `select_video_keys`
(`front` for HybridVLA-10Tasks), normalizes the state, unnormalizes the actions, converts the
predicted EEF rotation back to RLBench xyzw quaternions, and restores the point center for absolute
actions. An empty `repo_id` selects the first repository saved in the checkpoint.

**Episode budget.** `EPISODE_ALLOCATION=taskvar` (default) runs `NUM_EPISODES` per taskvar.
`EPISODE_ALLOCATION=task` runs `NUM_EPISODES` per task, split evenly over the task's variations in
`TASKVAR_FILE`: each gets `NUM_EPISODES // V`, and the remainder goes to variations drawn from
`(SEED, task)`; with more variations than episodes a
seeded subset of variations runs one episode each. A task-allocated task runs all its variations in
one simulator process.

| Benchmark | `TASKVAR_FILE` | `EPISODE_ALLOCATION` | `NUM_EPISODES` |
|---|---|---|---|
| HybridVLA-10Tasks | `assets/rlbench/hybridvla_10tasks.json` (default) | `taskvar` | per taskvar |

**Seeds.** Every episode reseeds the simulator with
`SEED * 1_000_000 + variation * 1_000 + episode` before `task.reset()`, so its scene depends only on
the seed, variation, and episode index: not on earlier episodes (some tasks, e.g. `water_plants`,
draw random numbers while stepping), on the checkpoint, or on how taskvars are grouped. Different
checkpoints therefore see the same scenes for the same `SEED`. The policy's flow-matching noise is a
server-side stream shared by the parallel simulator processes; `ACTION_NOISE_MODE=fixed` reuses the
server seed for every request instead.

**Results.** Each taskvar appends one row (`task`, `variation`, `num_episodes`, `sr`, `checkpoint`,
`seed`, `episode_allocation`, and `task_num_episodes` for task allocation) to
`<checkpoint-parent>/results/<checkpoint-name>/seed<SEED>/results.jsonl`. The client skips taskvars
already recorded there for the same checkpoint path, seed, allocation, and episode count, so an
interrupted run resumes per taskvar; rows written before per-episode seeding (no `seed` field) are
re-evaluated. Use another `OUTPUT_DIR` to keep protocols apart.

**Summary.** `summarize_rlbench.py <run_dir>` scans `results/*/seed*` (and the older `preds/seed*`
layouts) and prints, per checkpoint, the seeds, episodes per taskvar (`N/task` for task allocation),
completed taskvars (or tasks), and the mean success rate with the sample std of the per-seed
means, followed by a taskvar x checkpoint table of `mean±std` over seeds.
The taskvar set is every taskvar found in the results, or the JSON list given with `--taskvar-file`.
`--by-task` merges the variations of each task into one episode-weighted success rate; it is the
default for task-allocated results (`--no-by-task` turns it off), where a task is complete once its
episodes reach the budget. Incomplete means are marked `*`:

```bash
python experiments/rlbench/2_evaluation/summarize_rlbench.py <run_dir> \
    --taskvar-file assets/rlbench/hybridvla_10tasks.json
```

Pass a checkpoint directory to restrict it to that checkpoint, `--seeds 100 200` to keep only
those evaluation seeds, and `--episodes N` to keep only rows with `N` episodes.

On Jean Zay, `eval_rlbench.slurm` runs the payload once per seed in `SEEDS`, and
`launch_eval_rlbench.sh` submits one dev-QoS job per taskvar (per task with
`EPISODE_ALLOCATION=task`), skipping completed ones:

```bash
sbatch --export=ALL,SEEDS="100 200 300" job_scripts/jz/rlbench/3_evaluation/eval_rlbench.slurm "$CKPT"
bash job_scripts/jz/rlbench/3_evaluation/launch_eval_rlbench.sh 100 "$CKPT"
```
