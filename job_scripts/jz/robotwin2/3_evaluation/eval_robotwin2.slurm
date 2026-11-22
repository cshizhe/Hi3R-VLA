#!/usr/bin/env bash
# Evaluate a Hi3R-VLA checkpoint on RoboTwin 2.0 with client seed 0 by default (trial seeds scan from
# 100000 * (1 + seed), the leaderboard protocol; the leaderboard reports one seed).
# Override seeds with SEEDS (space-separated), the setting with TASK_CONFIG=demo_clean|demo_randomized.
# NUM_CLIENTS (default 3) simulation clients share the GPU and one policy server, splitting the episodes of
# every task (episode i runs on client i % NUM_CLIENTS); NUM_CLIENTS=1 runs them in one client.
#
# Usage (from the repository root):
#   sbatch job_scripts/jz/robotwin2/3_evaluation/eval_robotwin2.slurm <checkpoint> [--args.tasks <task>...] [client args...]
# Without --args.tasks, the 50 tasks run in one job; launch_eval_robotwin2.sh submits one job per task.
#
# Examples:
#   # Two tasks, with videos, hard setting
#   TASK_CONFIG=demo_randomized sbatch job_scripts/jz/robotwin2/3_evaluation/eval_robotwin2.slurm /path/to/checkpoint \
#       --args.tasks beat_block_hammer place_empty_cup --args.save_video
#
#   # Rebuild training scenes (single task, seeds of the converted episodes)
#   sbatch job_scripts/jz/robotwin2/3_evaluation/eval_robotwin2.slurm /path/to/checkpoint \
#       --args.tasks beat_block_hammer --args.init_mode train_state \
#       --args.train_dataset_root robot_data/robotwin2/lerobot_rgbd/beat_block_hammer
#
# Common client args: --args.replan_steps N (default here: 16), --args.save_video, --args.save_time,
# --args.instruction_type seen|unseen
# (default: the task config's eval_instruction, demo_clean seen and demo_randomized unseen),
# --args.action_type ee. Do not pass --args.seed or --args.task_config: use SEEDS and TASK_CONFIG.
# Results: <checkpoint-parent>/results/<checkpoint-name>/<task_config>/seed<seed>/
# Trial seeds: robot_data/robotwin2/eval_trials/<task_config>/seed<seed>/<task>.json, generated on first use.
# Upstream reports renderer hangs on A/H-series GPUs; GPU_TYPE in launch_eval_robotwin2.sh selects the partition.
#SBATCH --job-name=robotwin2-eval
# Account: submit with -A <project>@a100 (or export SBATCH_ACCOUNT).
#SBATCH -C a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --cpus-per-gpu=8
#SBATCH --time=2:00:00
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --gres=gpu:1
#SBATCH --hint=nomultithread
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.out

set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: sbatch $0 <checkpoint> [--args.tasks <task>...] [client args...]" >&2
    exit 2
fi
CHECKPOINT=$1
shift

NUM_TRIALS_PER_TASK=100
REPLAN_STEPS=16
TASK_CONFIG=${TASK_CONFIG:-demo_clean}
read -ra SEEDS <<< "${SEEDS:-0}"

module purge
cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-hi3r_vla}"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROBOTWIN2_SRC="${ROBOTWIN2_SRC:-$PWD/../RoboTwin}"

# The payload sets offline/rendering env, picks a free loopback port, and
# writes to <checkpoint-parent>/results/<checkpoint-name>/<task_config>/seed<seed>/.
for seed in "${SEEDS[@]}"; do
    srun --ntasks=1 bash experiments/robotwin2/2_evaluation/eval_robotwin2.sh \
        "$CHECKPOINT" \
        --args.seed "$seed" \
        --args.task_config "$TASK_CONFIG" \
        --args.num_trials_per_task "$NUM_TRIALS_PER_TASK" \
        --args.replan_steps "$REPLAN_STEPS" \
        "$@"
done
