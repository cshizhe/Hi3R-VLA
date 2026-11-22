#!/usr/bin/env bash
# Evaluate a Hi3R-VLA checkpoint on DexJoCo (rand_obj) with client seeds 7000, 8000, 9000 by default
# (seed 0 with --args.init_mode train_state, whose initial states are fixed).
# Override them with SEEDS (space-separated), e.g. SEEDS="8000" sbatch ... The seeds run one after another
# against one policy server; NUM_CLIENTS (default 3) clients split the episodes of every task.
#
# Usage (from the repository root):
#   sbatch job_scripts/jz/dexjoco/3_evaluation/eval_dexjoco.slurm <checkpoint> [--args.tasks <task>...] [client args...]
# Without --args.tasks, the 10 PointWAM tasks run in one job; launch_eval_dexjoco.sh submits one job per task.
#
# Examples:
#   # Two tasks, with videos
#   sbatch job_scripts/jz/dexjoco/3_evaluation/eval_dexjoco.slurm /path/to/checkpoint \
#       --args.tasks water_plant bimanual_photograph --args.save_video
#
#   # Replay training initial states (single task, seed 0)
#   sbatch job_scripts/jz/dexjoco/3_evaluation/eval_dexjoco.slurm /path/to/checkpoint \
#       --args.tasks water_plant --args.init_mode train_state \
#       --args.train_dataset_root robot_data/dexjoco/lerobot_rgbd/water_plant
#
# Common client args: --args.replan_steps N (default here: 16), --args.save_video, --args.save_time,
# --args.randomize (rand_full).
# Do not pass --args.seed: set seeds with the SEEDS environment variable.
# Results: <checkpoint-parent>/results/<checkpoint-name>/seed<seed>/
#SBATCH --job-name=dexjoco-eval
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

NUM_TRIALS_PER_TASK=50
REPLAN_STEPS=16
default_seeds="7000 8000 9000"
# Training-state replay starts from fixed recorded states, so one seed suffices.
if [[ " $* " == *" --args.init_mode train_state "* || " $* " == *" --args.init_mode=train_state "* ]]; then
    default_seeds=0
fi
read -ra seed_list <<< "${SEEDS:-$default_seeds}"

module purge
cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-hi3r_vla}"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# The payload sets offline/rendering env, picks a free loopback port, starts one policy server and
# runs the seeds one after another with NUM_CLIENTS clients each, writing to
# <checkpoint-parent>/results/<checkpoint-name>/seed<seed>/.
SEEDS="${seed_list[*]}" srun --ntasks=1 bash experiments/dexjoco/2_evaluation/eval_dexjoco.sh \
    "$CHECKPOINT" \
    --args.num_trials_per_task "$NUM_TRIALS_PER_TASK" \
    --args.replan_steps "$REPLAN_STEPS" \
    "$@"
