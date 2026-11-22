#!/bin/bash
# Download the pretrained backbones of Hi3R-VLA: the Utonia PTv3 checkpoint and SigLIP2.
#
# Compute nodes have no internet; submit it to a partition that has it, or run the hf download
# commands below on a login node:
#   sbatch -A <project>@cpu --partition=<partition with internet> job_scripts/jz/download_models.slurm
#
# Files land in $PRETRAINED_ROOT (default $SCRATCH/datasets/pretrained), the default of the
# training launchers: $PRETRAINED_ROOT/Pointcept-Utonia/utonia.pth and
# $PRETRAINED_ROOT/<basename of each SIGLIP2_MODELS id>; pass SIGLIP_ROOT=$PRETRAINED_ROOT to the
# training launchers (they otherwise read the HF hub cache). Present files are skipped.
#
#SBATCH --job-name=hi3r-download-models
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.out

set -euo pipefail

source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-hi3r_vla}"
pretrained_root="${PRETRAINED_ROOT:-$SCRATCH/datasets/pretrained}"
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
# This is the one job that must reach the network.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE

echo "=== Pointcept/Utonia : utonia.pth"
# Only the single checkpoint file, not the 6+ GB pretraining snapshot of the repo.
if [ -f "$pretrained_root/Pointcept-Utonia/utonia.pth" ]; then
    echo "already present, skipping"
else
    hf download --repo-type model Pointcept/Utonia utonia.pth \
        --local-dir "$pretrained_root/Pointcept-Utonia"
fi

for siglip_model in ${SIGLIP2_MODELS:-google/siglip2-so400m-patch16-256}; do
    siglip_dir="$pretrained_root/${siglip_model##*/}"
    echo "=== ${siglip_model} -> ${siglip_dir}"
    # Weights, config, and the Gemma tokenizer; skip the duplicate SentencePiece/flax files.
    hf download --repo-type model "${siglip_model}" \
        --include "*.json" "*.safetensors" "tokenizer.model" \
        --local-dir "${siglip_dir}"
done
echo "Job completed successfully"
