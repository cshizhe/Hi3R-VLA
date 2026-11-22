#!/usr/bin/env bash
# Hi3R-VLA on DexJoCo RGB-D data. Knobs and examples: experiments/common/train_hi3r_vla.sh.
# Jean Zay launcher: job_scripts/jz/dexjoco/2_training/train_hi3r_vla.slurm (same recipe).
# Usage: [ENV=value ...] bash experiments/dexjoco/1_training/train_hi3r_vla.sh [training args]
# Example (chunk-16 ablation):
#   MODEL_TAG=base_chunk16 \
#       bash experiments/dexjoco/1_training/train_hi3r_vla.sh --model-overrides action_chunk_size=16

export BENCHMARK=dexjoco
export DATA_CONFIG=${DATA_CONFIG:-experiments/dexjoco/data_configs/all_tasks.yaml}    # 10 PointWAM tasks
export MODEL_CONFIG=${MODEL_CONFIG:-experiments/common/model_configs/base.yaml}
# ~11M samples on all_tasks.yaml, about the PointWAM fine-tuning budget (60k x 192).
export NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-25}
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../common/train_hi3r_vla.sh" "$@"
