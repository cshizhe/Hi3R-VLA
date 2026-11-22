#!/usr/bin/env bash
# Hi3R-VLA state/action statistics of one DexJoCo data config (20% of the episodes per task).
# Submit from the repository root (sbatch input variables override the #SBATCH lines below):
#   sbatch job_scripts/jz/dexjoco/2_training/stats_rgbd.slurm <data.yaml> <output.json>
#   e.g. experiments/dexjoco/data_configs/all_tasks_delta.yaml robot_data/dexjoco/lerobot_rgbd/stats/all_tasks_rot6d_delta.json
# A config that does not select action.absolute also writes <output stem>_absolute.json next to the output,
# so keep the output name distinct from all_tasks_rot6d.json (whose companion is the absolute stats file).
#SBATCH --job-name=dexjoco-stats
# Account: submit with -A <project>@h100 (or export SBATCH_ACCOUNT).
#SBATCH -C h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=24
#SBATCH --hint=nomultithread
#SBATCH --time=2:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.out

set -euo pipefail

data_config=${1:?Usage: stats_rgbd.slurm <data.yaml> <output.json>}
output_file=${2:?Usage: stats_rgbd.slurm <data.yaml> <output.json>}

module purge
cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-hi3r_vla}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=1

python data_prep/prepare_rgbd_state_action_stats.py \
    --data-config "$data_config" \
    --output-file "$output_file" \
    --episode-fraction 0.2 \
    --dataset-workers 8 \
    --num-workers 16 \
    --use-point-cache
