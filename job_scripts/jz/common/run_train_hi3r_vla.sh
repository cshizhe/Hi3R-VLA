#!/usr/bin/env bash
# Jean Zay body of the Hi3R-VLA training launchers (job_scripts/jz/<benchmark>/2_training/train_hi3r_vla.slurm).
# Run inside the Slurm batch script: sets up the hi3r_vla environment, then starts the cluster-agnostic
# payload experiments/<benchmark>/1_training/train_hi3r_vla.sh once per node, which starts one
# Accelerate worker per GPU. Recipe knobs (DATA_CONFIG, MODEL_CONFIG, MODEL_TAG, NPOINTS, ...) are
# documented in experiments/common/train_hi3r_vla.sh and pass through the environment.
# Usage: bash job_scripts/jz/common/run_train_hi3r_vla.sh <benchmark> [training args]

set -euo pipefail

benchmark=$1
shift

module purge
module load cuda/12.8.0
module load gcc/11.3.1

cd "$SLURM_SUBMIT_DIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-hi3r_vla}"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false WANDB_MODE=offline
# 16 workers per GPU fit the 24 physical cores per H100 that the launchers request.
export DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-16}

srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 \
    bash "experiments/${benchmark}/1_training/train_hi3r_vla.sh" "$@"
