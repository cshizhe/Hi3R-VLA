#!/usr/bin/env bash
# Hi3R-VLA on RLBench keystep RGB-D data. Knobs and examples: experiments/common/train_hi3r_vla.sh.
# Usage: [ENV=value ...] bash experiments/rlbench/1_training/train_hi3r_vla.sh [training args]
# Keystep data needs one-step actions; pass them with a run-specific MODEL_TAG, e.g.
#   MODEL_TAG=base_ck1 bash experiments/rlbench/1_training/train_hi3r_vla.sh \
#       --model-overrides action_chunk_size=1
# Put all pairs after one --model-overrides flag; a repeated flag replaces the earlier list.
# Outputs go under the data config basename, e.g. .../rlbench/hybridvla_10tasks.
# NUM_TRAIN_EPOCHS defaults to 1000 here (~82k steps at global batch 64 on hybridvla_10tasks).

export BENCHMARK=rlbench
export DATA_CONFIG=${DATA_CONFIG:-experiments/rlbench/data_configs/hybridvla_10tasks.yaml}
export MODEL_CONFIG=${MODEL_CONFIG:-experiments/common/model_configs/base.yaml}
export NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1000}
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../common/train_hi3r_vla.sh" "$@"
