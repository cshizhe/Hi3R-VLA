#!/usr/bin/env bash
# Submit eval_dexsuite.slurm once per DexSuite task (14 single-task jobs), each running the given client seeds,
# keeping at most MAX_DEV_JOBS (default 10) of your jobs in the selected dev QoS queued or
# running at once. Existing jobs in that QoS count towards the limit.
# GPU_TYPE=a100 (default), h100 or v100 picks the partition: the jobs are submitted with
# -A <ACCOUNT>@<gpu> -C <gpu> --qos=qos_gpu_<gpu>-<QOS_TIER> (v100: -C v100-32g --qos=qos_gpu-<QOS_TIER>), overriding the job script's #SBATCH lines
# (ACCOUNT, your Slurm project, is required).
# CONSTRAINT replaces -C: GPU_TYPE=v100 CONSTRAINT="v100-16g|v100-32g" runs on any gpu_p13 V100 (16 or 32 GB);
# GPU_TYPE=v100 alone asks for 32 GB cards.
# QOS_TIER=dev (default) throttles jobs by MAX_DEV_JOBS; QOS_TIER=t3 submits every task at once.
# TIME_LIMIT sets the job time limit (default: the QoS maximum, 2:00:00 for dev and 20:00:00 for t3).
#
# Usage (from a login node; it waits for free slots, so run it inside tmux/screen):
#   bash job_scripts/jz/dexsuite/3_evaluation/launch_eval_dexsuite.sh "<seed> [<seed> ...]" <checkpoint> [client args...]
#
# Examples:
#   bash job_scripts/jz/dexsuite/3_evaluation/launch_eval_dexsuite.sh "7000 8000 9000" /path/to/checkpoint
#   GPU_TYPE=v100 CONSTRAINT="v100-16g|v100-32g" bash job_scripts/jz/dexsuite/3_evaluation/launch_eval_dexsuite.sh "7000 8000 9000" /path/to/checkpoint
#   GPU_TYPE=h100 bash job_scripts/jz/dexsuite/3_evaluation/launch_eval_dexsuite.sh 7000 /path/to/checkpoint
#   TASKS="lift_franka_allegro reach_franka_robotiq" bash job_scripts/jz/dexsuite/3_evaluation/launch_eval_dexsuite.sh \
#       8000 /path/to/checkpoint --args.save_video
#
# Do not pass --args.tasks or --args.seed. TASKS (space-separated) restricts the task list and
# POLL_SECONDS (default 300) sets the squeue polling interval.
# All jobs append to <checkpoint-parent>/results/<checkpoint-name>/seed<seed>/episodes.jsonl
# (file-locked); resubmitting a task skips its completed episodes.
# Random-scene seeds already complete there are dropped from the task's job (no job when none is left):
# a seed is complete when one run in that folder with the same replan_steps has an ok record for every episode index
# below num_trials_per_task (the job script's values unless overridden in the client args), each with the episode
# horizon min(max_steps, env HORIZON); a new max_steps thus only reruns the tasks whose horizon changes. The folder
# identifies the checkpoint, so runs evaluated from a copy at another path count; other protocol
# fields (server seed, denoise steps, ...) are not compared. Train-state runs are always submitted.
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: $0 \"<seed> [<seed> ...]\" <checkpoint> [client args...]" >&2
    exit 2
fi
read -ra seeds <<< "$1"
checkpoint=$2
shift 2

max_jobs=${MAX_DEV_JOBS:-10}
gpu=${GPU_TYPE:-a100}
case "$gpu" in
    a100|h100) constraint=$gpu qos_prefix=qos_gpu_$gpu ;;
    # V100 QoS names carry no GPU type; part of the V100 nodes only has 16 GB cards.
    v100) constraint=v100-32g qos_prefix=qos_gpu ;;
    *) echo "GPU_TYPE must be a100, h100 or v100, got: $gpu" >&2; exit 2 ;;
esac
tier=${QOS_TIER:-dev}
case "$tier" in
    dev) time_limit=${TIME_LIMIT:-2:00:00} ;;
    t3) time_limit=${TIME_LIMIT:-20:00:00} ;;
    *) echo "QOS_TIER must be dev or t3, got: $tier" >&2; exit 2 ;;
esac
qos=$qos_prefix-$tier
# Command-line options take precedence over the job script's #SBATCH lines.
sbatch_args=(-A "${ACCOUNT:?Set ACCOUNT to your Slurm project}@$gpu" -C "${CONSTRAINT:-$constraint}" --qos="$qos" --time="$time_limit")
poll_seconds=${POLL_SECONDS:-300}

repository_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
# sbatch runs from the repository root: the job uses $SLURM_SUBMIT_DIR and writes slurm_logs/.
cd "$repository_root"
slurm_script=job_scripts/jz/dexsuite/3_evaluation/eval_dexsuite.slurm
if [[ -n "${TASKS:-}" ]]; then
    read -ra tasks <<< "$TASKS"
else
    # tasks.py has no imports, so any Python 3 can read the task list.
    read -ra tasks <<< "$(python3 -c 'import runpy, sys; print(*runpy.run_path(sys.argv[1])["TASKS"])' \
        hi3r_vla/robot_envs/dexsuite_utils/tasks.py)"
fi

# Last value of a client option in the arguments, else the default: last_arg <name> <default> "$@".
last_arg() {
    local name=$1 value=$2
    shift 2
    while (( $# )); do
        case "$1" in
            "$name") (( $# > 1 )) && value=$2 ;;
            "$name"=*) value=${1#*=} ;;
        esac
        shift
    done
    echo "$value"
}

# The job script passes its defaults before the client args, so a later client value wins.
replan_steps=$(last_arg --args.replan_steps "$(sed -n 's/^REPLAN_STEPS=//p' "$slurm_script")" "$@")
num_trials=$(last_arg --args.num_trials_per_task "$(sed -n 's/^NUM_TRIALS_PER_TASK=//p' "$slurm_script")" "$@")
# The client default; "None" uses each env's own HORIZON.
max_steps=$(last_arg --args.max_steps 600 "$@")
declare -A complete_tasks=()  # seed -> tasks already complete
if [[ $(last_arg --args.init_mode random "$@") == random ]]; then
    checkpoint_path=$(realpath -- "$checkpoint")
    for seed in "${seeds[@]}"; do
        result_dir=$(dirname -- "$checkpoint_path")/results/$(basename -- "$checkpoint_path")/seed$seed
        complete_tasks[$seed]=$(python3 - "$result_dir" "$replan_steps" "$num_trials" "$max_steps" <<'EOF'
import json, runpy, sys
from pathlib import Path

result_dir, replan_steps, num_trials = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
max_steps = None if sys.argv[4] == "None" else int(sys.argv[4])
registry = runpy.run_path("hi3r_vla/robot_envs/dexsuite_utils/tasks.py")
env_horizons = {task: registry["ENV_HORIZONS"][spec["env_task"]] for task, spec in registry["TASK_SPECS"].items()}
runs = set()
for path in result_dir.glob("runs/*.json"):
    if path.name.endswith("-summary.json"):
        continue
    manifest = json.loads(path.read_text())
    protocol = manifest["protocol"]
    if "init_mode" not in protocol and protocol["replan_steps"] == replan_steps:
        runs.add(manifest["run_id"])
done = {}
if runs and (result_dir / "episodes.jsonl").is_file():
    for line in open(result_dir / "episodes.jsonl", encoding="utf-8"):
        record = json.loads(line) if line.strip() else {}
        if record.get("run_id") not in runs or record.get("task_name") not in env_horizons:
            continue
        env_horizon = env_horizons[record["task_name"]]
        horizon = env_horizon if max_steps is None else min(max_steps, env_horizon)
        if record.get("status", "ok") == "ok" and record.get("horizon") == horizon:
            done.setdefault((record["run_id"], record["task_name"]), set()).add(int(record["episode_idx"]))
print(*sorted({task for (_, task), indices in done.items() if indices >= set(range(num_trials))}))
EOF
        )
    done
fi

# Jobs of this user in the dev QoS; a failed squeue counts as full so the loop waits.
count_dev_jobs() {
    local jobs
    jobs=$(squeue -h -u "$USER" -q "$qos" -o %i) || { echo "$max_jobs"; return; }
    grep -c . <<< "$jobs" || true
}

sbatch_error=$(mktemp)
trap 'rm -f "$sbatch_error"' EXIT

echo "Submitting ${#tasks[@]} tasks with seeds ${seeds[*]} ($qos, time limit $time_limit)"
for task in "${tasks[@]}"; do
    pending=()
    for seed in "${seeds[@]}"; do
        if [[ " ${complete_tasks[$seed]:-} " == *" $task "* ]]; then
            echo "skip $task seed $seed: $num_trials episodes already complete (replan_steps=$replan_steps, max_steps=$max_steps)"
        else
            pending+=("$seed")
        fi
    done
    (( ${#pending[@]} )) || continue
    seed_tag=$(IFS=-; echo "${pending[*]}")
    while true; do
        while [[ $tier == dev ]] && (( $(count_dev_jobs) >= max_jobs )); do
            sleep "$poll_seconds"
        done
        if job_id=$(SEEDS="${pending[*]}" sbatch --parsable "${sbatch_args[@]}" --job-name "dexsuite-$task-s$seed_tag" \
                "$slurm_script" "$checkpoint" --args.tasks "$task" "$@" 2> "$sbatch_error"); then
            break
        fi
        cat "$sbatch_error" >&2
        # The QoS caps submitted (queued + running) jobs per user; another submission between the
        # count and sbatch (e.g. a second launcher) can fill the last slot, so wait and retry.
        if ! grep -q QOSMaxSubmitJobPerUserLimit "$sbatch_error"; then
            echo "sbatch failed for $task; stopping (earlier tasks stay submitted)" >&2
            exit 1
        fi
        echo "$(date '+%F %T') submit limit reached for $task; retrying in ${poll_seconds}s" >&2
        sleep "$poll_seconds"
    done
    echo "$(date '+%F %T') submitted $task seeds ${pending[*]}: job $job_id"
done
echo "All ${#tasks[@]} tasks submitted"
