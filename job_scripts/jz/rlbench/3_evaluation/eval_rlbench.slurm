#!/usr/bin/env bash
# Evaluate a Hi3R-VLA checkpoint on RLBench (Jean Zay): policy server + CoppeliaSim client in Singularity
# + xvfb, once per seed in SEEDS (default "100"). Submit from the repository root:
#   sbatch [sbatch options] [--export=ALL,KEY=VALUE,...] job_scripts/jz/rlbench/3_evaluation/eval_rlbench.slurm <checkpoint> [client args...]
# Environment (defaults in experiments/rlbench/2_evaluation/eval_rlbench.sh): SEEDS, TASKVAR (one taskvar;
#   unset: all of TASKVAR_FILE), TASKVAR_FILE (assets/rlbench/hybridvla_10tasks.json), TASKS (tasks to keep),
#   EPISODE_ALLOCATION (taskvar | task: NUM_EPISODES per task split over its variations), NUM_EPISODES (100),
#   NUM_WORKERS (4), NUM_DENOISE_STEPS (10), ACTION_NOISE_MODE (stream | fixed), OUTPUT_DIR.
#   Do not pass --args.seed: set seeds with SEEDS.
# Examples:
#   sbatch job_scripts/jz/rlbench/3_evaluation/eval_rlbench.slurm /path/to/checkpoint-final-40000
#   sbatch --export=ALL,SEEDS="100 200 300" job_scripts/jz/rlbench/3_evaluation/eval_rlbench.slurm /path/to/checkpoint
#   sbatch --export=ALL,TASKVAR=pick_and_lift+0,NUM_EPISODES=25 job_scripts/jz/rlbench/3_evaluation/eval_rlbench.slurm \
#       /path/to/checkpoint --args.save_video
# Defaults to the H100 dev QoS (2 h limit); results resume per taskvar, so resubmit or narrow with TASKVAR/NUM_EPISODES.
# For a full run in one job: sbatch --qos=qos_gpu_h100-t3 --time=20:00:00 ...
# One job per taskvar (or per task) in the dev QoS: job_scripts/jz/rlbench/3_evaluation/launch_eval_rlbench.sh.
# Results: <checkpoint-parent>/results/<checkpoint-name>/seed<seed>/results.jsonl
#SBATCH --job-name=rlb-eval
# Account: submit with -A <project>@h100 (or export SBATCH_ACCOUNT).
#SBATCH -C h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.out

set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: sbatch $0 <checkpoint> [client args...]" >&2
    exit 2
fi
CHECKPOINT=$1
shift
read -ra SEEDS <<< "${SEEDS:-100}"

module purge
module load singularity
cd "$SLURM_SUBMIT_DIR"

server_env=${SERVER_ENV:-$HOME/miniconda3/envs/${CONDA_ENV:-hi3r_vla}}
export SERVER_PYTHON=${SERVER_PYTHON:-$server_env/bin/python}
export CLIENT_PYTHON=${CLIENT_PYTHON:-$HOME/miniconda3/envs/rlbench/bin/python}
export SIF_IMAGE=${SIF_IMAGE:-$SINGULARITY_ALLOWED_DIR/nvcuda_v2.sif}
# Use conda FFmpeg; loading arch/h100 here would hide the Singularity module.
export LD_LIBRARY_PATH="$server_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME="$SCRATCH/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export XDG_RUNTIME_DIR="$SCRATCH/tmp/runtime-$SLURM_JOB_ID"
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

# One server per seed: the server seeds its RNG at startup, so flow-matching noise stays reproducible.
for seed in "${SEEDS[@]}"; do
    SEED=$seed srun --ntasks=1 bash experiments/rlbench/2_evaluation/eval_rlbench.sh "$CHECKPOINT" "$@"
done
