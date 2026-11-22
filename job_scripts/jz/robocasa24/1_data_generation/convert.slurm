#!/usr/bin/env bash
# One task per array element, in alphabetical order from the RoboCasa-24 registry.
# Submit from the repository root; see data_prep/robocasa24_to_lerobot/README.md.
#SBATCH --job-name=rc24-convert
#SBATCH --array=0-23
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
conda activate robocasa24

DATA_ROOT="$SCRATCH/datasets/robot_data/robocasa24"
SOURCE_ROOT="$DATA_ROOT/v0.1"
OUTPUT_ROOT="$DATA_ROOT/lerobot_rgbd"
ARRAY_INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

# Read the lightweight registry without importing the simulator package.
TASK_NAMES=$(python -c 'import runpy; print("\n".join(sorted(runpy.run_path("hi3r_vla/robot_envs/robocasa24_utils/tasks.py")["TASKS"])))')
mapfile -t TASKS <<< "$TASK_NAMES"
if (( ARRAY_INDEX < 0 || ARRAY_INDEX >= ${#TASKS[@]} )); then
    echo "Array index $ARRAY_INDEX is outside the ${#TASKS[@]} registered tasks" >&2
    exit 1
fi
TASK_NAME="${TASKS[$ARRAY_INDEX]}"
mapfile -d '' -t HDF5_FILES < <(find "$SOURCE_ROOT" -type f -path "*/$TASK_NAME/*/demo.hdf5" -print0)
if (( ${#HDF5_FILES[@]} != 1 )); then
    echo "Expected one demo.hdf5 for $TASK_NAME under $SOURCE_ROOT, found ${#HDF5_FILES[@]}" >&2
    exit 1
fi
TASK_OUTPUT="$OUTPUT_ROOT/$TASK_NAME"
if [[ -e "$TASK_OUTPUT" ]]; then
    echo "Skipping $TASK_NAME: output already exists at $TASK_OUTPUT"
    exit 0
fi

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export SVT_LOG=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

mkdir -p "$OUTPUT_ROOT"

echo "Converting $TASK_NAME from ${HDF5_FILES[0]} to $TASK_OUTPUT"
srun --ntasks=1 python data_prep/robocasa24_to_lerobot/convert.py \
    --hdf5 "${HDF5_FILES[0]}" \
    --output-root "$TASK_OUTPUT" \
    --repo-id "$TASK_NAME" \
    --image-writer-threads "${IMAGE_WRITER_THREADS:-8}" \
    "$@"
