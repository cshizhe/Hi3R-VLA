#!/usr/bin/env bash
# Hi3R-VLA training on RLBench (Jean Zay). Submit from the repository root:
#   sbatch [sbatch options] [--export=ALL,KEY=VALUE,...] job_scripts/jz/rlbench/2_training/train_hi3r_vla.slurm [training args]
# sbatch options: --qos=qos_gpu_h100-dev|t3|t4 (<= 2h|20h|100h) with --time, --nodes=N, --gres=gpu:G (G <= 4).
#   More GPUs keep PER_DEVICE_BATCH_SIZE, so the global batch and the run name grow.
# Environment (defaults in experiments/rlbench/1_training/train_hi3r_vla.sh, then experiments/common/train_hi3r_vla.sh):
#   DATA_CONFIG (hybridvla_10tasks.yaml), MODEL_CONFIG (base.yaml), MODEL_TAG (model config basename),
#   NUM_TRAIN_EPOCHS (1000), PER_DEVICE_BATCH_SIZE (64), GRADIENT_ACCUMULATION_STEPS (1), LEARNING_RATE (1e-4), WEIGHT_DECAY (0.05),
#   NPOINTS (4096), AUGMENT_PC_ROT (data config), SAVE_STEPS (5000), SAVE_TOTAL_LIMIT (10), LATEST_SAVE_STEPS (100),
#   DATALOADER_NUM_WORKERS (16), RESUME_FROM_CHECKPOINT, MODEL_NAME_OR_PATH, PTV3_PRETRAINED (1; 0 = from scratch),
#   SIGLIP_ROOT, PRETRAINED_ROOT, PTV3_UTONIA_CKPT, EXPR_ROOT, OUTPUT_ROOT, MASTER_PORT (multi-node).
# Training args are appended to scripts/train_hi3r_vla.py. Keystep data needs one-step actions, passed with
#   --model-overrides action_chunk_size=1 [KEY=VALUE ...] (YAML values; all pairs after one flag;
#   set MODEL_TAG so the run gets its own output directory).
# Example:
#   sbatch --qos=qos_gpu_h100-t3 --time=20:00:00 --export=ALL,MODEL_TAG=base_ck1 \
#       job_scripts/jz/rlbench/2_training/train_hi3r_vla.slurm --model-overrides action_chunk_size=1
#SBATCH --job-name=rlb-hi3r-vla
# Account: submit with -A <project>@h100 (or export SBATCH_ACCOUNT).
#SBATCH -C h100
#SBATCH --qos=qos_gpu_h100-dev #t3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=24
#SBATCH --hint=nomultithread
#SBATCH --time=2:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.out

set -euo pipefail

export DATA_CONFIG=${DATA_CONFIG:-experiments/rlbench/data_configs/hybridvla_10tasks.yaml}
exec bash "$SLURM_SUBMIT_DIR/job_scripts/jz/common/run_train_hi3r_vla.sh" rlbench "$@"
