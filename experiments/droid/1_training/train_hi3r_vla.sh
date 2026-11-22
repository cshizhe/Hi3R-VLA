#!/usr/bin/env bash
# Hi3R-VLA pretraining on DROID RGB-D data. Knobs and examples: experiments/common/train_hi3r_vla.sh.
# Jean Zay launcher: job_scripts/jz/droid/2_training/train_hi3r_vla.slurm (same recipe).
# Usage: [ENV=value ...] bash experiments/droid/1_training/train_hi3r_vla.sh [training args]
# Example (delta actions instead of absolute goals):
#   DATA_CONFIG=experiments/droid/data_configs/droid_pretraining.yaml \
#       bash experiments/droid/1_training/train_hi3r_vla.sh

export BENCHMARK=droid
export DATA_CONFIG=${DATA_CONFIG:-experiments/droid/data_configs/droid_pretraining_absolute.yaml}
export MODEL_CONFIG=${MODEL_CONFIG:-experiments/common/model_configs/base.yaml}
# 10,096,224 frames: one epoch is 39,439 steps at a global batch of 256 (4 GPUs x 64).
export NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../common/train_hi3r_vla.sh" "$@"
