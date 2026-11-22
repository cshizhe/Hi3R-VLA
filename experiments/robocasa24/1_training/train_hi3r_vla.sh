#!/usr/bin/env bash
# Hi3R-VLA on RoboCasa24 RGB-D data. Knobs and examples: experiments/common/train_hi3r_vla.sh.
# Usage: [ENV=value ...] bash experiments/robocasa24/1_training/train_hi3r_vla.sh [training args]
# Outputs go under the data config basename, e.g. .../OpenDrawer and .../OpenDrawer_absolute.

export BENCHMARK=robocasa24
export DATA_CONFIG=${DATA_CONFIG:-experiments/robocasa24/data_configs/single_task/OpenDrawer.yaml}
export MODEL_CONFIG=${MODEL_CONFIG:-experiments/common/model_configs/base.yaml}
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../common/train_hi3r_vla.sh" "$@"
