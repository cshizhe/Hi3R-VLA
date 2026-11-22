#!/usr/bin/env bash
# One released DexSuite dataset per array element, in registry order (hi3r_vla/robot_envs/dexsuite_utils/tasks.py).
# Submit from the repository root; see data_prep/dexsuite_to_lerobot/README.md.
#SBATCH --job-name=dexsuite-convert
#SBATCH --array=0-13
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
conda activate dexsuite

DATA_ROOT="$SCRATCH/datasets/robot_data/dexsuite"
SOURCE_ROOT="$DATA_ROOT/lerobot"
OUTPUT_ROOT="$DATA_ROOT/lerobot_rgbd"
ARRAY_INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

# Read the lightweight registry without importing the simulator package.
TASK_NAMES=$(python -c 'import runpy; print("\n".join(runpy.run_path("hi3r_vla/robot_envs/dexsuite_utils/tasks.py")["TASKS"]))')
mapfile -t TASKS <<< "$TASK_NAMES"
if (( ARRAY_INDEX < 0 || ARRAY_INDEX >= ${#TASKS[@]} )); then
    echo "Array index $ARRAY_INDEX is outside the ${#TASKS[@]} registered tasks" >&2
    exit 1
fi
TASK_NAME="${TASKS[$ARRAY_INDEX]}"
if [[ ! -f "$SOURCE_ROOT/$TASK_NAME/meta/info.json" ]]; then
    echo "Missing released dataset for $TASK_NAME under $SOURCE_ROOT" >&2
    exit 1
fi
TASK_OUTPUT="$OUTPUT_ROOT/$TASK_NAME"
if [[ -e "$TASK_OUTPUT" ]]; then
    echo "Skipping $TASK_NAME: output already exists at $TASK_OUTPUT"
    exit 0
fi

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYOPENGL_PLATFORM=egl
export XDG_CACHE_HOME="$SCRATCH/.cache"  # Genesis kernel cache.
export SVT_LOG=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

mkdir -p "$OUTPUT_ROOT" "$XDG_CACHE_HOME"

echo "Converting $TASK_NAME from $SOURCE_ROOT/$TASK_NAME to $TASK_OUTPUT"
srun --ntasks=1 python data_prep/dexsuite_to_lerobot/convert.py \
    --task "$TASK_NAME" \
    --input-root "$SOURCE_ROOT" \
    --output-root "$TASK_OUTPUT" \
    --repo-id "$TASK_NAME" \
    "$@"
