#!/usr/bin/env bash
# Hi3R-VLA state/action statistics of DexSuite, one array element per embodiment (their widths differ):
# 0 = allegro, 1 = umi, 2 = robotiq (experiments/dexsuite/data_configs/<name>.yaml), written to
# robot_data/dexsuite/lerobot_rgbd/stats/<name>_rot6d_absolute.json; all_tasks.yaml reuses the three files.
# Submit from the repository root:
#   mkdir -p slurm_logs && sbatch job_scripts/jz/dexsuite/2_training/stats_rgbd.slurm
#SBATCH --job-name=dexsuite-stats
#SBATCH --array=0-2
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
conda activate "${CONDA_ENV:-hi3r_vla}"
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1

EMBODIMENTS=(allegro umi robotiq)
name="${EMBODIMENTS[${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}]}"

python data_prep/prepare_rgbd_state_action_stats.py \
    --data-config "experiments/dexsuite/data_configs/${name}.yaml" \
    --output-file "robot_data/dexsuite/lerobot_rgbd/stats/${name}_rot6d_absolute.json" \
    --dataset-workers 8 \
    --num-workers 8 \
    --use-point-cache
