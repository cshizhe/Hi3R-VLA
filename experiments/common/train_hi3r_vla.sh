#!/usr/bin/env bash
# Shared Hi3R-VLA training payload (run in the hi3r_vla env). Benchmark payloads
# (experiments/<benchmark>/1_training/train_hi3r_vla.sh) set their defaults and exec this file.
# Usage: BENCHMARK=<name> DATA_CONFIG=<data.yaml> [ENV=value ...] bash experiments/common/train_hi3r_vla.sh [training args]
# Topology: one invocation per node, each starting one Accelerate worker per GPU of its node. Outside
# Slurm, or in a one-node job, run it directly. In a multi-node job, start it once per node with
# `srun --ntasks-per-node=1`; the node rank is SLURM_NODEID and the rendezvous runs on the first
# node of the job on MASTER_PORT (default 10000 + job id % 10001). The global batch, which names the
# run, is nodes x GPUs per node x PER_DEVICE_BATCH_SIZE x GRADIENT_ACCUMULATION_STEPS.
# Required: BENCHMARK (names the default output root), DATA_CONFIG.
# MODEL_CONFIG: default experiments/common/model_configs/base.yaml (the released Hi3R-VLA; one YAML
#   per architecture ablation); MODEL_TAG names the run (default: config basename).
# Other overrides (defaults): GPUS (GPUs per node; Slurm GPUs on the node, else 1), PER_DEVICE_BATCH_SIZE (64), GRADIENT_ACCUMULATION_STEPS (1),
#   NUM_TRAIN_EPOCHS (100), LEARNING_RATE (1e-4; named in the run, lr<value>), WEIGHT_DECAY (0.05; other values tag the run wd<value>), NPOINTS (4096),
#   AUGMENT_PC_ROT (data config), SAVE_STEPS (5000), SAVE_TOTAL_LIMIT (10), LATEST_SAVE_STEPS (100),
#   DATALOADER_NUM_WORKERS (8), RESUME_FROM_CHECKPOINT, MODEL_NAME_OR_PATH (Hi3R-VLA checkpoint to
#   initialize from), SIGLIP_ROOT (SigLIP2 download root; unset: HF hub cache), PRETRAINED_ROOT
#   (${SCRATCH:-$HOME}/datasets/pretrained), PTV3_UTONIA_CKPT ($PRETRAINED_ROOT/Pointcept-Utonia/utonia.pth),
#   PTV3_PRETRAINED (1; 0 trains the PTv3 backbone from scratch and tags the run ptv3.scratch, so also set it
#   when resuming such a run), EXPR_ROOT (${SCRATCH:-$HOME}/datasets/Hi3R-VLA_exprs),
#   OUTPUT_ROOT (default $EXPR_ROOT/<BENCHMARK>/<data config basename>), MASTER_PORT.
# Arguments are appended to the training command. Model config keys can be overridden with
# --model-overrides KEY=VALUE ... (YAML values; all pairs after one flag, since a repeated flag
# replaces the earlier list); give such runs their own MODEL_TAG so they get their own output directory.

set -euo pipefail

repository_root=${REPOSITORY_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
cd "${repository_root}"
export PYTHONPATH="${repository_root}:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
# Dataloader workers reset only torch threads; keep numpy/BLAS single-threaded
# so parallel workers do not oversubscribe the allocated CPUs.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

benchmark=${BENCHMARK:?Set BENCHMARK, e.g. robocasa24}
data_config=${DATA_CONFIG:?Set DATA_CONFIG to a data YAML}
model_config=${MODEL_CONFIG:-experiments/common/model_configs/base.yaml}
for config in "${data_config}" "${model_config}"; do
    [[ -f "${config}" ]] || { echo "Config not found: ${config}" >&2; exit 2; }
done

num_nodes=${SLURM_JOB_NUM_NODES:-1}
gpus_per_node=${GPUS:-${SLURM_GPUS_ON_NODE:-1}}
num_gpus=$((num_nodes * gpus_per_node))
per_device_batch_size=${PER_DEVICE_BATCH_SIZE:-64}
gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS:-1}
global_batch_size=$((num_gpus * per_device_batch_size * gradient_accumulation_steps))
accelerate_args=(
    --num_processes "${num_gpus}"
    --num_machines "${num_nodes}"
    --mixed_precision bf16
    --dynamo_backend no
)
if [[ "${num_nodes}" -gt 1 ]]; then
    # Without one task per node, the missing nodes never join and the rendezvous hangs.
    if [[ "${SLURM_STEP_NUM_TASKS:-}" != "${num_nodes}" ]]; then
        echo "A ${num_nodes}-node job must start this payload with srun --ntasks-per-node=1." >&2
        exit 2
    fi
    # Port 0 (free port) only works for a local rendezvous.
    master_port=${MASTER_PORT:-0}
    [[ "${master_port}" != 0 ]] || master_port=$((10000 + SLURM_JOB_ID % 10001))
    accelerate_args=(
        --multi_gpu
        --machine_rank "${SLURM_NODEID}"
        --main_process_ip "${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)}"
        --main_process_port "${master_port}"
        "${accelerate_args[@]}"
    )
elif [[ "${num_gpus}" -gt 1 ]]; then
    accelerate_args=(--multi_gpu --main_process_port "${MASTER_PORT:-0}" "${accelerate_args[@]}")
fi

model_tag=${MODEL_TAG:-$(basename "${model_config%.*}")}
learning_rate=${LEARNING_RATE:-1e-4}
weight_decay=${WEIGHT_DECAY:-0.05}
wd_tag=
[[ "${weight_decay}" == 0.05 ]] || wd_tag=_wd${weight_decay}
num_train_epochs=${NUM_TRAIN_EPOCHS:-100}
max_steps=  # when set, train for this many optimizer steps instead of num_train_epochs
if [[ -n "${max_steps}" ]]; then
    schedule_args=(--max-steps "${max_steps}")
    schedule_tag=step${max_steps}
else
    schedule_args=(--num-train-epochs "${num_train_epochs}")
    schedule_tag=epoch${num_train_epochs}
fi
save_steps=${SAVE_STEPS:-5000}
save_total_limit=${SAVE_TOTAL_LIMIT:-10}
# Rolling latest-checkpoint for resuming after a wall-time kill; not counted in save_total_limit.
latest_save_steps=${LATEST_SAVE_STEPS:-100}
seed=42

npoints=${NPOINTS:-4096}    # overrides max_npoints of every dataset in the data config
# AUGMENT_PC_ROT overrides augment_pc_rot (max z rotation, degrees) of every dataset; when unset,
# the data config values are kept (schema default 0) and named in the run, e.g. aug.rot0 or aug.rot0-180.
augment_pc_rot=${AUGMENT_PC_ROT:-}
augment_args=()
if [[ -n "${augment_pc_rot}" ]]; then
    augment_args=(--augment-pc-rot "${augment_pc_rot}")
else
    augment_pc_rot=$(python -c 'import sys, yaml; datasets = yaml.safe_load(open(sys.argv[1]))["lerobot_datasets"]; print(*sorted({d.get("augment_pc_rot", 0) for d in datasets}), sep="-")' "${data_config}")
fi

pretrained_root=${PRETRAINED_ROOT:-${SCRATCH:-$HOME}/datasets/pretrained}
siglip_root=${SIGLIP_ROOT:-}
ptv3_checkpoint=${PTV3_UTONIA_CKPT:-${pretrained_root}/Pointcept-Utonia/utonia.pth}
ptv3_pretrained=${PTV3_PRETRAINED:-1}
ptv3_tag=
[[ "${ptv3_pretrained}" == 1 ]] || ptv3_tag=_ptv3.scratch
model_args=()
if [[ -n "${MODEL_NAME_OR_PATH:-}" ]]; then
    model_args+=(--model-name-or-path "${MODEL_NAME_OR_PATH}")
elif [[ -z "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    # SigLIP2 loads <SIGLIP_ROOT>/<basename of siglip_model_name>, or, with SIGLIP_ROOT unset,
    # the cached Hugging Face hub snapshot of siglip_model_name.
    [[ -n "${siglip_root}" ]] && model_args+=(--siglip-pretrained-root "${siglip_root}")
    if [[ "${ptv3_pretrained}" == 1 ]]; then
        [[ -f "${ptv3_checkpoint}" ]] || { echo "Checkpoint not found: ${ptv3_checkpoint}" >&2; exit 2; }
        model_args+=(--ptv3-checkpoint-path "${ptv3_checkpoint}")
    fi
fi
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    model_args+=(--resume-from-checkpoint "${RESUME_FROM_CHECKPOINT}")
fi

run_name="model.${model_tag}${ptv3_tag}_lr${learning_rate}${wd_tag}_${schedule_tag}_bsz${global_batch_size}_aug.rot${augment_pc_rot}_npoints.${npoints}"
output_root=${OUTPUT_ROOT:-${EXPR_ROOT:-${SCRATCH:-$HOME}/datasets/Hi3R-VLA_exprs}/${benchmark}/$(basename "${data_config%.*}")}
output_dir=${output_root}/${run_name}

echo "Nodes: ${num_nodes}; GPUs: ${num_gpus}; batch per GPU: ${per_device_batch_size}; gradient accumulation: ${gradient_accumulation_steps}; global batch: ${global_batch_size}"
echo "Data config: ${data_config}"
echo "Model config: ${model_config}"
echo "Output directory: ${output_dir}"

command=(accelerate launch "${accelerate_args[@]}" scripts/train_hi3r_vla.py
    --output-dir "${output_dir}"
    --data-path "${data_config}"
    --model-config "${model_config}"
    --max-npoints "${npoints}"
    "${augment_args[@]}"
    "${model_args[@]}"
    --download-videos false
    --dataloader-num-workers "${DATALOADER_NUM_WORKERS:-8}"
    --dataloader-persistent-workers true
    --dataloader-prefetch-factor 4
    --per-device-train-batch-size "${per_device_batch_size}"
    --gradient-accumulation-steps "${gradient_accumulation_steps}"
    --learning-rate "${learning_rate}"
    --weight-decay "${weight_decay}"
    --warmup-steps 0.03
    --lr-scheduler-type cosine_with_min_lr
    --lr-scheduler-kwargs '{"min_lr": 1e-8}'
    "${schedule_args[@]}"
    --bf16 true
    --fp16 false
    --tf32 true
    --gradient-checkpointing false
    --remove-unused-columns false
    --ddp-find-unused-parameters false
    --save-strategy steps
    --save-steps "${save_steps}"
    --save-total-limit "${save_total_limit}"
    --latest-save-steps "${latest_save_steps}"
    --logging-steps 100
    --max-grad-norm 3
    --report-to tensorboard
    --seed "${seed}"
    --run-name "${run_name}"
)
command+=("$@")

"${command[@]}"
