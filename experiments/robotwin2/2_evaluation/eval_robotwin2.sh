#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )) || [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    echo "Usage: $0 <checkpoint> [client args...]" >&2
    echo "Example: $0 /path/to/checkpoint --args.tasks beat_block_hammer place_empty_cup --args.replan_steps 16" >&2
    echo "Default tasks: the 50 RoboTwin 2.0 tasks (robotwin2_utils.tasks.TASKS), demo_clean scenes." >&2
    echo "--args.task_config demo_randomized selects the hard setting. Instructions follow the task config's eval_instruction" >&2
    echo "(demo_clean seen, demo_randomized unseen) unless --args.instruction_type seen|unseen is given." >&2
    echo "Expert-checked trial seeds are cached in robot_data/robotwin2/eval_trials/<task_config>/seed<seed>/<task>.json" >&2
    echo "(--args.trial_cache_dir overrides the root): read when present, extended online otherwise." >&2
    echo "Training-scene example:" >&2
    echo "  $0 /path/to/checkpoint --args.tasks beat_block_hammer --args.init_mode train_state --args.train_dataset_root robot_data/robotwin2/lerobot_rgbd/beat_block_hammer --args.train_episodes 0 4 10" >&2
    echo "Omit --args.train_episodes to evaluate all converted episodes once." >&2
    echo "--args.train_dataset_root supports one task only. For multiple tasks, use a JSON manifest:" >&2
    echo "  $0 /path/to/checkpoint --args.tasks beat_block_hammer click_bell --args.init_mode train_state --args.train_manifest /path/to/episodes.json" >&2
    echo "See experiments/robotwin2/README.md for the manifest format; do not combine train_manifest with train_dataset_root or train_episodes." >&2
    echo "Seeds: SERVER_SEED=7; client precedence: --args.seed > CLIENT_SEED > SEED > 0 (trial seeds scan from 100000 * (1 + seed))." >&2
    echo "Default output: <checkpoint-parent>/results/<checkpoint-name>/<task_config>/seed<client-seed>/ (OUTPUT_DIR overrides it)." >&2
    echo "--args.action_noise_mode fixed uses SERVER_SEED for each action chunk (Hi3R-VLA); default: stream." >&2
    echo "--args.save_time enables per-episode timing in episodes.jsonl for either initialization mode (default: off)." >&2
    echo "--args.action_type {auto,qpos,ee}: auto (default) executes the joint targets; ee plans the predicted EEF poses." >&2
    echo "ROBOTWIN2_SRC (default: RoboTwin next to this repository) must point to the RoboTwin checkout." >&2
    echo "NUM_CLIENTS (default 3) clients share one policy server, each running every NUM_CLIENTS-th episode of every task." >&2
    echo "A client whose heartbeat is older than STALL_TIMEOUT s (default 1800) is restarted, at most MAX_CLIENT_RESTARTS (3) times each." >&2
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
client_python=${CLIENT_PYTHON:-$conda_base/envs/robotwin2/bin/python}
export PYTHONPATH="$repository_root${PYTHONPATH:+:$PYTHONPATH}"

export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export ROBOTWIN2_SRC="${ROBOTWIN2_SRC:-$repository_root/../RoboTwin}"
[[ -d "$ROBOTWIN2_SRC/envs" ]] || { echo "RoboTwin checkout not found: $ROBOTWIN2_SRC" >&2; exit 2; }
unset DISPLAY   # SAPIEN renders offscreen through Vulkan

host=127.0.0.1
# Choose a free loopback port; site launchers can supply PORT when required.
port=${PORT:-$("$server_python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')}
echo "port=$port"

server_seed=${SERVER_SEED:-7}
client_seed=${CLIENT_SEED:-${SEED:-0}}
task_config=demo_clean
# Resolve CLI seed / task_config overrides before constructing the default output directory.
client_args=()
while (( $# )); do
    case "$1" in
        --args.seed)
            (( $# >= 2 )) || { echo "--args.seed requires a value" >&2; exit 2; }
            client_seed=$2
            shift 2
            ;;
        --args.seed=*)
            client_seed=${1#*=}
            shift
            ;;
        --args.task_config)
            (( $# >= 2 )) || { echo "--args.task_config requires a value" >&2; exit 2; }
            task_config=$2
            client_args+=("$1" "$2")
            shift 2
            ;;
        --args.task_config=*)
            task_config=${1#*=}
            client_args+=("$1")
            shift
            ;;
        *) client_args+=("$1"); shift ;;
    esac
done
num_denoise_steps=${NUM_DENOISE_STEPS:-10}

output_dir=${OUTPUT_DIR:-$(dirname -- "$checkpoint")/results/$(basename -- "$checkpoint")/$task_config/seed$client_seed}

# Clients run the episodes i % NUM_CLIENTS == k of every task against one policy server, which answers their
# requests in arrival order. Each client is a single-threaded simulation loop and gets one OpenMP thread;
# the server's CPU preprocessing gets the remaining cores of the allocation.
num_clients=${NUM_CLIENTS:-3}
(( num_clients >= 1 )) || { echo "NUM_CLIENTS must be positive, got: $num_clients" >&2; exit 2; }
cores=$(nproc)
server_threads=$(( cores > num_clients ? cores - num_clients : 1 ))
echo "clients=$num_clients cores=$cores server_threads=$server_threads"

# Stall watchdog: on A100 the ray tracer can freeze inside a native call (Xid 109) without exiting. Each
# client touches its heartbeat file while it makes progress (every simulation step, at most every 10 s, also
# while waiting for the server); when it is older than STALL_TIMEOUT seconds that client is killed and
# restarted, and the restart resumes from episodes.jsonl (the interrupted episode runs again). The server and
# the other clients keep running.
stall_timeout=${STALL_TIMEOUT:-1800}
max_restarts=${MAX_CLIENT_RESTARTS:-3}
heartbeats=() restarts=() client_pids=()
for (( i = 0; i < num_clients; i++ )); do
    heartbeats[i]=$(mktemp "${TMPDIR:-/tmp}/robotwin2-heartbeat.XXXXXX")
    restarts[i]=0
done

server_pid=
sleeper_pid=
cleanup() {
    local status=$? pid
    trap - EXIT INT TERM
    rm -f "${heartbeats[@]}"
    for pid in "$sleeper_pid" "${client_pids[@]}" "$server_pid"; do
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

start_client() {
    local i=$1
    touch "${heartbeats[i]}"
    # Unbuffered so client prints stay in order with stderr (tqdm, logging) and survive a crash; every line
    # carries the client index because the clients share the job log.
    OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 "$client_python" experiments/robotwin2/2_evaluation/run_robotwin2_client.py \
        --args.output_dir "$output_dir" \
        --args.seed "$client_seed" \
        --args.pretrained_path "$checkpoint" \
        --args.server_seed "$server_seed" \
        --args.num_denoise_steps "$num_denoise_steps" \
        --args.host "$host" --args.port "$port" \
        --args.heartbeat_file "${heartbeats[i]}" \
        --args.shard_index "$i" --args.num_shards "$num_clients" \
        "${client_args[@]}" > >(sed -u "s/^/[client $i] /") 2>&1 &
    client_pids[i]=$!
}

for (( i = 0; i < num_clients; i++ )); do
    start_client "$i"
done
exit_status=0
while (( ${#client_pids[@]} )); do
    # A server crash must also stop clients blocked on inference; the sleeper paces the stall check.
    sleep 60 &
    sleeper_pid=$!
    status=0 finished_pid=
    wait -n -p finished_pid "$server_pid" "${client_pids[@]}" "$sleeper_pid" || status=$?
    if [[ "${finished_pid:-}" == "$server_pid" ]]; then
        echo "Policy server exited before the evaluation clients (status $status)." >&2
        exit 1
    fi
    for i in "${!client_pids[@]}"; do
        if [[ "${finished_pid:-}" == "${client_pids[i]}" ]]; then
            # A failed shard (e.g. error episodes) does not stop the others; the job reports it at the end.
            (( status == 0 )) || { echo "Evaluation client $i exited with status $status." >&2; exit_status=$status; }
            unset 'client_pids[i]'
        fi
    done
    if [[ "${finished_pid:-}" != "$sleeper_pid" ]]; then
        kill "$sleeper_pid" 2>/dev/null || true
        wait "$sleeper_pid" 2>/dev/null || true
    fi
    for i in "${!client_pids[@]}"; do
        age=$(( $(date +%s) - $(stat -c %Y "${heartbeats[i]}") ))
        if (( age > stall_timeout )); then
            if (( restarts[i] >= max_restarts )); then
                echo "Evaluation client $i stalled for ${age}s after ${restarts[i]} restarts; giving up." >&2
                exit 1
            fi
            restarts[i]=$(( restarts[i] + 1 ))
            echo "Evaluation client $i stalled for ${age}s (renderer freeze?); restarting it (${restarts[i]}/$max_restarts)." >&2
            kill -9 "${client_pids[i]}" 2>/dev/null || true
            wait "${client_pids[i]}" 2>/dev/null || true
            start_client "$i"
        fi
    done
done
exit "$exit_status"
