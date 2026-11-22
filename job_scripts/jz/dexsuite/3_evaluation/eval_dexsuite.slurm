#!/usr/bin/env bash
# Evaluate a Hi3R-VLA checkpoint on DexSuite with client seeds 7000, 8000, 9000 by default
# (seed 0 with --args.init_mode train_state, whose initial states are fixed).
# Override them with SEEDS (space-separated), e.g. SEEDS="8000" sbatch ...
# The seeds run one after the other against one policy server, so only the first pays its start-up.
#
# Usage (from the repository root):
#   sbatch job_scripts/jz/dexsuite/3_evaluation/eval_dexsuite.slurm <checkpoint> [--args.tasks <task>...] [client args...]
# Without --args.tasks, the 14 tasks run in one job; launch_eval_dexsuite.sh submits one job per task.
#
# Examples:
#   # Two tasks, with videos
#   sbatch job_scripts/jz/dexsuite/3_evaluation/eval_dexsuite.slurm /path/to/checkpoint \
#       --args.tasks lift_franka_allegro reach_franka_robotiq --args.save_video
#
#   # Replay training initial states (single task, seed 0)
#   sbatch job_scripts/jz/dexsuite/3_evaluation/eval_dexsuite.slurm /path/to/checkpoint \
#       --args.tasks lift_franka_allegro --args.init_mode train_state \
#       --args.train_dataset_root robot_data/dexsuite/lerobot_rgbd/lift_franka_allegro
#
# Common client args: --args.replan_steps N (default here: 16), --args.max_steps N (default 600: each env's HORIZON),
# --args.save_video, --args.save_time. Do not pass --args.seed: set seeds with the SEEDS environment variable.
# Results: <checkpoint-parent>/results/<checkpoint-name>/seed<seed>/
#SBATCH --job-name=dexsuite-eval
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
export SEEDS=${SEEDS:-$default_seeds}

module purge
cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-hi3r_vla}"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# The payload sets offline/rendering env, picks a free loopback port, runs every seed of SEEDS and
# writes to <checkpoint-parent>/results/<checkpoint-name>/seed<seed>/.
srun --ntasks=1 bash experiments/dexsuite/2_evaluation/eval_dexsuite.sh \
    "$CHECKPOINT" \
    --args.num_trials_per_task "$NUM_TRIALS_PER_TASK" \
    --args.replan_steps "$REPLAN_STEPS" \
    "$@"
