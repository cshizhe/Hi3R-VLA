#!/usr/bin/env bash
# One RoboTwin 2.0 task per array element, in registry order (hi3r_vla/robot_envs/robotwin2_utils/tasks.py).
# Submit from the repository root; see data_prep/robotwin2_to_lerobot/README.md. Each task rebuilds the scenes
# of its official demo_clean episodes (robot_data/robotwin2/raw/demo_clean/<task>) from their seeds, replays
# the official actions and records RGB-D. V100 nodes: upstream reports renderer hangs on A/H-series GPUs.
#SBATCH --job-name=robotwin2-convert
#SBATCH --array=0-49
# Account: submit with -A <project>@v100 (or export SBATCH_ACCOUNT).
#SBATCH --partition=gpu_p13
#SBATCH --qos=qos_gpu-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=slurm_logs/%A_%a.out
#SBATCH --error=slurm_logs/%A_%a.out

set -euo pipefail

module purge
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate robotwin2

export ROBOTWIN2_SRC="${ROBOTWIN2_SRC:-$PWD/../RoboTwin}"
DATA_ROOT="$SCRATCH/datasets/robot_data/robotwin2"
RAW_ROOT="$DATA_ROOT/raw/demo_clean"
OUTPUT_ROOT="$DATA_ROOT/lerobot_rgbd"
ARRAY_INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

# Read the lightweight registry without importing the simulator package.
TASK_NAMES=$(python -c 'import runpy; print("\n".join(runpy.run_path("hi3r_vla/robot_envs/robotwin2_utils/tasks.py")["TASKS"]))')
mapfile -t TASKS <<< "$TASK_NAMES"
if (( ARRAY_INDEX < 0 || ARRAY_INDEX >= ${#TASKS[@]} )); then
    echo "Array index $ARRAY_INDEX is outside the ${#TASKS[@]} registered tasks" >&2
    exit 1
fi
TASK_NAME="${TASKS[$ARRAY_INDEX]}"
SOURCE_ROOT="$RAW_ROOT/$TASK_NAME/$TASK_NAME/aloha_agilex"
if [[ ! -f "$SOURCE_ROOT/seed.txt" ]]; then
    echo "Missing $SOURCE_ROOT/seed.txt (extract the official demo_clean archive, see experiments/robotwin2/README.md)" >&2
    exit 1
fi
TASK_OUTPUT="$OUTPUT_ROOT/$TASK_NAME"
if [[ -e "$TASK_OUTPUT" ]]; then
    echo "Skipping $TASK_NAME: output already exists at $TASK_OUTPUT"
    exit 0
fi

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
unset DISPLAY
export SVT_LOG=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

mkdir -p "$OUTPUT_ROOT"

echo "Converting $TASK_NAME from $SOURCE_ROOT to $TASK_OUTPUT"
srun --ntasks=1 python data_prep/robotwin2_to_lerobot/convert.py \
    --task "$TASK_NAME" \
    --raw-root "$RAW_ROOT" \
    --output-root "$TASK_OUTPUT" \
    --repo-id "$TASK_NAME" \
    "$@"
