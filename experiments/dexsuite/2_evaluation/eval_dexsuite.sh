#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )) || [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    echo "Usage: $0 <checkpoint> [client args...]" >&2
    echo "Example: $0 /path/to/checkpoint --args.tasks lift_franka_allegro reach_franka_robotiq --args.replan_steps 16" >&2
    echo "Default tasks: the 14 DexSuite tasks (dexsuite_utils.tasks.TASKS)." >&2
    echo "Training-state example:" >&2
    echo "  $0 /path/to/checkpoint --args.tasks lift_franka_allegro --args.init_mode train_state --args.train_dataset_root robot_data/dexsuite/lerobot_rgbd/lift_franka_allegro --args.train_episodes 0 4 10" >&2
    echo "Omit --args.train_episodes to evaluate all converted episodes once." >&2
    echo "--args.train_dataset_root supports one task only. For multiple tasks, use a JSON manifest" >&2
    echo "(task -> {dataset_root, optional episodes}): --args.train_manifest /path/to/episodes.json" >&2
    echo "Seeds: SERVER_SEED=7; client precedence: --args.seed > SEEDS (space-separated) > CLIENT_SEED > SEED > 7000." >&2
    echo "Several seeds run one after the other against one policy server; a failed seed does not stop the next." >&2
    echo "Example: SERVER_SEED=7 SEEDS=\"7000 8000 9000\" $0 /path/to/checkpoint" >&2
    echo "Default output: <checkpoint-parent>/results/<checkpoint-name>/seed<client-seed>/ (OUTPUT_DIR overrides it; runs stay separate by run_id)." >&2
    echo "Episode k resets the scene with seed <client-seed> + k (DexSuite's object and goal sampling)." >&2
    echo "Episodes stop at the first success, a task failure, the env HORIZON or --args.max_steps (default 600, so each env runs its own HORIZON)." >&2
    echo "--args.action_noise_mode fixed uses SERVER_SEED for each action chunk (Hi3R-VLA); default: stream." >&2
    echo "--args.save_time enables per-episode timing in episodes.jsonl for either initialization mode (default: off)." >&2
    echo "--args.action_type {auto,delta,absolute}: auto (default) uses absolute for checkpoints trained on action.absolute." >&2
    if (( $# > 0 )); then
        exit 0
    fi
    exit 2
fi
checkpoint=$(realpath -- "$1")
shift
[[ -d "$checkpoint" ]] || { echo "Checkpoint not found: $checkpoint" >&2; exit 2; }

repository_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$repository_root"

conda_base=$(conda info --base)
server_python=${SERVER_PYTHON:-$conda_base/envs/${CONDA_ENV:-hi3r_vla}/bin/python}
client_python=${CLIENT_PYTHON:-$conda_base/envs/dexsuite/bin/python}
export PYTHONPATH="$repository_root${PYTHONPATH:+:$PYTHONPATH}"

export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYOPENGL_PLATFORM=egl
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$SCRATCH/.cache}  # Genesis kernel cache, off the $HOME quota.

host=127.0.0.1
# Choose a free loopback port; site launchers can supply PORT when required.
port=${PORT:-$("$server_python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')}
echo "port=$port"

server_seed=${SERVER_SEED:-7}
read -ra client_seeds <<< "${SEEDS:-${CLIENT_SEED:-${SEED:-7000}}}"
# Resolve CLI seed overrides before constructing the default output directories.
client_args=()
while (( $# )); do
    case "$1" in
        --args.seed)
            if (( $# < 2 )); then
                echo "--args.seed requires a value" >&2
                exit 2
            fi
            client_seeds=("$2")
            shift 2
            ;;
        --args.seed=*)
            client_seeds=("${1#*=}")
            shift
            ;;
        *) client_args+=("$1"); shift ;;
    esac
done
num_denoise_steps=${NUM_DENOISE_STEPS:-10}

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

# Unbuffered so a slow or stalled server start shows how far it got.
PYTHONUNBUFFERED=1 "$server_python" scripts/run_server.py \
    --args.pretrained_path "$checkpoint" \
    --args.seed "$server_seed" \
    --args.num_denoise_steps "$num_denoise_steps" \
    --args.host "$host" \
    --args.port "$port" &
server_pid=$!

# Job scripts put the hi3r_vla env's lib/ on LD_LIBRARY_PATH for the server. Its libGL/libGLdispatch would
# shadow the system GL libraries that Genesis' EGL renderer needs (segfault), so the client must not inherit it.
status=0
for client_seed in "${client_seeds[@]}"; do
    output_dir=${OUTPUT_DIR:-$(dirname -- "$checkpoint")/results/$(basename -- "$checkpoint")/seed$client_seed}
    env -u LD_LIBRARY_PATH "$client_python" experiments/dexsuite/2_evaluation/run_dexsuite_client.py \
        --args.output_dir "$output_dir" \
        --args.seed "$client_seed" \
        --args.pretrained_path "$checkpoint" \
        --args.server_seed "$server_seed" \
        --args.num_denoise_steps "$num_denoise_steps" \
        --args.host "$host" --args.port "$port" \
        "${client_args[@]}" &
    client_pid=$!

    # A server crash must also stop a client blocked on inference.
    client_status=0
    wait -n -p finished_pid "$server_pid" "$client_pid" || client_status=$?
    if [[ "${finished_pid:-}" == "$server_pid" ]]; then
        echo "Policy server exited before the evaluation client of seed $client_seed (status $client_status)." >&2
        exit 1
    fi
    # The next seeds still run; the job reports the failure at the end.
    if (( client_status )); then
        echo "Evaluation client of seed $client_seed failed (status $client_status)." >&2
        status=$client_status
    fi
done
exit "$status"
