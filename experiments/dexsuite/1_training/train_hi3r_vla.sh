#!/usr/bin/env bash
# Hi3R-VLA on DexSuite RGB-D data. Knobs and examples: experiments/common/train_hi3r_vla.sh.
# Jean Zay launcher: job_scripts/jz/dexsuite/2_training/train_hi3r_vla.slurm (same recipe).
# Usage: [ENV=value ...] bash experiments/dexsuite/1_training/train_hi3r_vla.sh [training args]
# Example (Allegro tasks only):
#   DATA_CONFIG=experiments/dexsuite/data_configs/allegro.yaml \
#       bash experiments/dexsuite/1_training/train_hi3r_vla.sh
# Needs the per-end-effector stats (job_scripts/jz/dexsuite/2_training/stats_rgbd.slurm) first.

export BENCHMARK=dexsuite
export DATA_CONFIG=${DATA_CONFIG:-experiments/dexsuite/data_configs/all_tasks.yaml}    # 14 tasks
export MODEL_CONFIG=${MODEL_CONFIG:-experiments/common/model_configs/base.yaml}
# Successful frames: all_tasks 76k, allegro 52k, umi 22k, robotiq 2.1k. 50 epochs on all_tasks.yaml are
# ~3.8M samples (~30k steps at global batch 128); 100 epochs scored the same (87.3 vs 86.9 task mean).
export NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-50}
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../common/train_hi3r_vla.sh" "$@"
