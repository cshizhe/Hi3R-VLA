#!/usr/bin/env bash
# Hi3R-VLA on RoboTwin 2.0 RGB-D data. Knobs and examples: experiments/common/train_hi3r_vla.sh.
# Jean Zay launcher: job_scripts/jz/robotwin2/2_training/train_hi3r_vla.slurm (same recipe).
# Usage: [ENV=value ...] bash experiments/robotwin2/1_training/train_hi3r_vla.sh [training args]
# Example (chunk-16 ablation):
#   MODEL_TAG=base_chunk16 \
#       bash experiments/robotwin2/1_training/train_hi3r_vla.sh --model-overrides action_chunk_size=16

export BENCHMARK=robotwin2
export DATA_CONFIG=${DATA_CONFIG:-experiments/robotwin2/data_configs/all_tasks_hold4.yaml}    # 50 tasks
export MODEL_CONFIG=${MODEL_CONFIG:-experiments/common/model_configs/base.yaml}
# ~2,500 episodes of ~200 frames on all_tasks_hold4.yaml.
export NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-25}
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../common/train_hi3r_vla.sh" "$@"
