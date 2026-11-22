#!/usr/bin/env bash
# Evaluate a Hi3R-VLA checkpoint on RLBench: policy server in the hi3r_vla env, CoppeliaSim client in
# the rlbench env inside Singularity + xvfb. Run inside a compute allocation; it submits no jobs.
# Usage: [ENV=value ...] bash experiments/rlbench/2_evaluation/eval_rlbench.sh <checkpoint> [client args...]
# Environment (defaults):
#   SEED (100; server and client seed, per-episode scene seeds derive from it; do not pass --args.seed),
#   TASKVAR (one taskvar, e.g. pick_and_lift+0; unset: every taskvar of TASKVAR_FILE),
#   TASKVAR_FILE (assets/rlbench/hybridvla_10tasks.json), TASKS (space-separated tasks of TASKVAR_FILE to keep),
#   EPISODE_ALLOCATION (taskvar: NUM_EPISODES per taskvar; task: NUM_EPISODES per task, split evenly over its
#   variations), NUM_EPISODES (100), NUM_WORKERS (4 parallel simulator processes, one per taskvar
#   or, with task allocation, per task), NUM_DENOISE_STEPS (10), ACTION_NOISE_MODE (stream; fixed reuses the
#   server seed for every request),
#   SERVER_PYTHON (<conda base>/envs/hi3r_vla), CLIENT_PYTHON (<conda base>/envs/rlbench),
#   SIF_IMAGE (${SINGULARITY_ALLOWED_DIR:-$SCRATCH/singularity_images}/nvcuda_v2.sif), PORT (free loopback port),
#   OUTPUT_DIR (<checkpoint-parent>/results/<checkpoint-name>/seed<SEED>).
# The client defaults below (rgbd_camera observations, replan/max steps, workspace clipping) come before the
# client args, so a later client value wins, e.g. --args.save_video or --args.num_episodes 1.
# The client appends one row per taskvar to <OUTPUT_DIR>/results.jsonl and skips taskvars already there for
# this checkpoint path, seed and episode count; summarize a run with
# experiments/rlbench/2_evaluation/summarize_rlbench.py <run_dir>.
set -euo pipefail

if (( $# < 1 )) || [[ "$1" == -h || "$1" == --help ]]; then
    sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi
checkpoint=$(realpath -- "$1")
shift
[[ -d "$checkpoint" ]] || { echo "Checkpoint not found: $checkpoint" >&2; exit 2; }

repository_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$repository_root"

server_python=${SERVER_PYTHON:-$(conda info --base)/envs/${CONDA_ENV:-hi3r_vla}/bin/python}
client_python=${CLIENT_PYTHON:-$(conda info --base)/envs/rlbench/bin/python}
sif_image=${SIF_IMAGE:-${SINGULARITY_ALLOWED_DIR:-${SCRATCH:-}/singularity_images}/nvcuda_v2.sif}
[[ -f "$sif_image" ]] || { echo "RLBench Singularity image not found: $sif_image (set SIF_IMAGE)" >&2; exit 2; }

export PYTHONPATH="$repository_root${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
# CoppeliaSim ships its own shared libraries; COPPELIASIM_ROOT comes from the user's shell setup.
export SINGULARITYENV_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${COPPELIASIM_ROOT:-}"
export SINGULARITYENV_PYTHONPATH="$PYTHONPATH"

seed=${SEED:-100}
if [[ -n "${TASKVAR:-}" ]]; then
    task_args=(--args.taskvar "$TASKVAR")
else
    task_args=(--args.taskvar_file "$(realpath -- "${TASKVAR_FILE:-assets/rlbench/hybridvla_10tasks.json}")")
fi
if [[ -n "${TASKS:-}" ]]; then
    read -ra tasks <<< "$TASKS"
    task_args+=(--args.tasks "${tasks[@]}")
fi
output_dir=${OUTPUT_DIR:-$(dirname -- "$checkpoint")/results/$(basename -- "$checkpoint")/seed$seed}
mkdir -p "$output_dir"

# The container sees the repository, the checkpoint (processor_config.json) and the output directory.
binds=()
add_bind() {
    local path bound
    path=$(readlink -f -- "$1")
    for bound in "${binds[@]}"; do
        if [[ "$path" == "$bound" || "$path" == "$bound"/* ]]; then
            return 0
        fi
    done
    binds+=("$path")
}
for root in "$HOME" "${WORK:-}" "${SCRATCH:-}" "${DSDIR:-}"; do
    if [[ -n "$root" && -d "$root" ]]; then
        add_bind "$root"
    fi
done
for path in "$repository_root" "$checkpoint" "$output_dir"; do
    add_bind "$path"
done
bind_list=$(IFS=,; echo "${binds[*]}")

host=127.0.0.1
port=${PORT:-$("$server_python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')}
echo "checkpoint=$checkpoint seed=$seed port=$port output=$output_dir"

server_pid=
client_pid=
cleanup() {
    local status=$?
    trap - EXIT INT TERM
    for pid in "${client_pid:-}" "${server_pid:-}"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
    sleep 2
    for pid in "${client_pid:-}" "${server_pid:-}"; do
        if [[ -n "$pid" ]]; then
            kill -9 "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Unbuffered, so a server traceback reaches the log before cleanup kills the process.
PYTHONUNBUFFERED=1 "$server_python" -u scripts/run_server.py \
    --args.pretrained_path "$checkpoint" \
    --args.seed "$seed" \
    --args.num_denoise_steps "${NUM_DENOISE_STEPS:-10}" \
    --args.host "$host" \
    --args.port "$port" &
server_pid=$!

singularity exec --bind "$bind_list" --nv "$sif_image" \
    xvfb-run -a "$client_python" experiments/rlbench/2_evaluation/run_rlbench_client.py \
    "${task_args[@]}" \
    --args.seed "$seed" \
    --args.host "$host" --args.port "$port" \
    --args.pretrained_path "$checkpoint" \
    --args.replan_steps 1 \
    --args.max_steps 25 \
    --args.clip_within_workspace \
    --args.episode_allocation "${EPISODE_ALLOCATION:-taskvar}" \
    --args.num_episodes "${NUM_EPISODES:-100}" \
    --args.action_noise_mode "${ACTION_NOISE_MODE:-stream}" \
    --args.num_workers "${NUM_WORKERS:-4}" \
    --args.save_dir "$output_dir" \
    "$@" &
client_pid=$!

# A server crash must also stop a client blocked on inference.
status=0
wait -n -p finished_pid "$server_pid" "$client_pid" || status=$?
if [[ "${finished_pid:-}" == "$server_pid" ]]; then
    echo "Policy server exited before the evaluation client (status $status)." >&2
    exit 1
fi
exit "$status"
