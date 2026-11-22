#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )) || [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    echo "Usage: $0 <checkpoint> [client args...]" >&2
    echo "Example: $0 /path/to/checkpoint --args.tasks water_plant bimanual_photograph --args.replan_steps 16" >&2
    echo "Default tasks: the 10 PointWAM tasks (dexjoco_utils.tasks.POINTWAM_TASKS), rand_obj scenes." >&2
    echo "Training-state example:" >&2
    echo "  $0 /path/to/checkpoint --args.tasks water_plant --args.init_mode train_state --args.train_dataset_root robot_data/dexjoco/lerobot_rgbd/water_plant --args.train_episodes 0 4 10" >&2
    echo "Omit --args.train_episodes to evaluate all converted episodes once." >&2
    echo "--args.train_dataset_root supports one task only. For multiple tasks, use a JSON manifest:" >&2
    echo "  $0 /path/to/checkpoint --args.tasks water_plant click_mouse --args.init_mode train_state --args.train_manifest /path/to/episodes.json" >&2
    echo "See experiments/dexjoco/README.md for the manifest format; do not combine train_manifest with train_dataset_root or train_episodes." >&2
    echo "Seeds: SERVER_SEED=7; SEEDS=\"a b ...\" runs the client seeds one after another against one server," >&2
    echo "  else one seed with precedence --args.seed > CLIENT_SEED > SEED > 7000." >&2
    echo "NUM_CLIENTS (default 3) clients share the policy server, each running every NUM_CLIENTS-th episode of every task." >&2
    echo "Example: SERVER_SEED=7 CLIENT_SEED=8000 $0 /path/to/checkpoint" >&2
    echo "Default output: <checkpoint-parent>/results/<checkpoint-name>/seed<client-seed>/ (OUTPUT_DIR overrides it for one seed)." >&2
    echo "Episode k resets the scene with seed <client-seed> + k (object placement and table height)." >&2
    echo "--args.randomize selects rand_full; --args.randomize_dynamics randomizes friction, stiffness and mass." >&2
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
client_python=${CLIENT_PYTHON:-$conda_base/envs/dexjoco/bin/python}
export PYTHONPATH="$repository_root${PYTHONPATH:+:$PYTHONPATH}"

export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

host=127.0.0.1
# Choose a free loopback port; site launchers can supply PORT when required.
port=${PORT:-$("$server_python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')}
echo "port=$port"

server_seed=${SERVER_SEED:-7}
# Client seeds run one after another against one policy server: SEEDS (space-separated), else one seed
# with precedence --args.seed > CLIENT_SEED > SEED > 7000.
read -ra seeds <<< "${SEEDS:-${CLIENT_SEED:-${SEED:-7000}}}"
client_args=()
while (( $# )); do
    case "$1" in
        --args.seed)
            (( $# >= 2 )) || { echo "--args.seed requires a value" >&2; exit 2; }
            seeds=("$2")
            shift 2
            ;;
        --args.seed=*)
            seeds=("${1#*=}")
            shift
            ;;
        *) client_args+=("$1"); shift ;;
    esac
done
(( ${#seeds[@]} )) || { echo "No client seed given" >&2; exit 2; }
if [[ -n "${OUTPUT_DIR:-}" ]] && (( ${#seeds[@]} > 1 )); then
    echo "OUTPUT_DIR takes one seed; got SEEDS=${seeds[*]}" >&2
    exit 2
fi
num_denoise_steps=${NUM_DENOISE_STEPS:-10}

# Clients run the episodes i % NUM_CLIENTS == k of every task against one policy server, which answers
# their requests in arrival order. Each client is a single-threaded simulation loop and gets one OpenMP
# thread; the server's CPU preprocessing gets the remaining cores of the allocation.
num_clients=${NUM_CLIENTS:-3}
(( num_clients >= 1 )) || { echo "NUM_CLIENTS must be positive, got: $num_clients" >&2; exit 2; }
cores=$(nproc)
server_threads=$(( cores > num_clients ? cores - num_clients : 1 ))
echo "seeds=${seeds[*]} clients=$num_clients cores=$cores server_threads=$server_threads"

server_pid=
client_pids=()
cleanup() {
    local status=$? pid
    trap - EXIT INT TERM
    for pid in "${client_pids[@]}" "$server_pid"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
    sleep 2
    for pid in "${client_pids[@]}" "$server_pid"; do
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
OMP_NUM_THREADS=$server_threads PYTHONUNBUFFERED=1 "$server_python" scripts/run_server.py \
    --args.pretrained_path "$checkpoint" \
    --args.seed "$server_seed" \
    --args.num_denoise_steps "$num_denoise_steps" \
    --args.host "$host" \
    --args.port "$port" &
server_pid=$!

exit_status=0
for seed in "${seeds[@]}"; do
    output_dir=${OUTPUT_DIR:-$(dirname -- "$checkpoint")/results/$(basename -- "$checkpoint")/seed$seed}
    echo "seed=$seed output_dir=$output_dir"
    client_pids=()
    for (( i = 0; i < num_clients; i++ )); do
        # Unbuffered so prints stay in order with stderr (tqdm, logging); every line carries the seed and
        # client index because the clients share the job log.
        OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 "$client_python" experiments/dexjoco/2_evaluation/run_dexjoco_client.py \
            --args.output_dir "$output_dir" \
            --args.seed "$seed" \
            --args.pretrained_path "$checkpoint" \
            --args.server_seed "$server_seed" \
            --args.num_denoise_steps "$num_denoise_steps" \
            --args.host "$host" --args.port "$port" \
            --args.client_index "$i" --args.num_clients "$num_clients" \
            "${client_args[@]}" > >(sed -u "s/^/[s$seed c$i] /") 2>&1 &
        client_pids[i]=$!
    done
    # The next seed starts when every client of this one has finished.
    while (( ${#client_pids[@]} )); do
        # A server crash must also stop clients blocked on inference.
        status=0 finished_pid=
        wait -n -p finished_pid "$server_pid" "${client_pids[@]}" || status=$?
        if [[ "${finished_pid:-}" == "$server_pid" ]]; then
            echo "Policy server exited before the evaluation clients (status $status)." >&2
            exit 1
        fi
        for i in "${!client_pids[@]}"; do
            if [[ "${finished_pid:-}" == "${client_pids[i]}" ]]; then
                # A failed client (e.g. error episodes) stops neither the others nor the next seed.
                (( status == 0 )) || { echo "Seed $seed client $i exited with status $status." >&2; exit_status=$status; }
                unset 'client_pids[i]'
            fi
        done
    done
done
exit "$exit_status"
