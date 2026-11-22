#!/usr/bin/env bash
# Submit eval_robotwin2.slurm once per RoboTwin 2.0 task (50 single-task jobs) for one client seed and one
# setting (TASK_CONFIG=demo_clean, default, or demo_randomized), keeping at most MAX_DEV_JOBS (default 10)
# of your jobs in the selected dev QoS queued or running at once. Existing jobs in that QoS count towards
# the limit.
# GPU_TYPE=a100 (default), h100 or v100 picks the partition: the jobs are submitted with
# -A <ACCOUNT>@<gpu> -C <gpu> --qos=qos_gpu_<gpu>-<QOS_TIER> (v100: -C v100-32g --qos=qos_gpu-<QOS_TIER>), overriding the job script's #SBATCH lines
# (ACCOUNT, your Slurm project, is required).
# CONSTRAINT replaces -C: GPU_TYPE=v100 CONSTRAINT="v100-16g|v100-32g" runs on any gpu_p13 V100 (16 or 32 GB);
# GPU_TYPE=v100 alone asks for 32 GB cards.
# Upstream reports renderer hangs on A/H-series GPUs; watch the first jobs.
# QOS_TIER=dev (default) throttles jobs by MAX_DEV_JOBS; QOS_TIER=t3 submits every task at once.
# TIME_LIMIT sets the job time limit (default: the QoS maximum, 2:00:00 for dev and 20:00:00 for t3).
#
# Usage (from a login node; it waits for free slots, so run it inside tmux/screen):
#   bash job_scripts/jz/robotwin2/3_evaluation/launch_eval_robotwin2.sh <seed> <checkpoint> [client args...]
#
# Examples:
#   bash job_scripts/jz/robotwin2/3_evaluation/launch_eval_robotwin2.sh 0 /path/to/checkpoint
#   GPU_TYPE=v100 CONSTRAINT="v100-16g|v100-32g" bash job_scripts/jz/robotwin2/3_evaluation/launch_eval_robotwin2.sh 0 /path/to/checkpoint
#   TASK_CONFIG=demo_randomized bash job_scripts/jz/robotwin2/3_evaluation/launch_eval_robotwin2.sh 0 /path/to/checkpoint
#   TASKS="beat_block_hammer place_empty_cup" bash job_scripts/jz/robotwin2/3_evaluation/launch_eval_robotwin2.sh \
#       0 /path/to/checkpoint --args.save_video
#
# NUM_CLIENTS (default 3, see eval_robotwin2.slurm) reaches the jobs through the submission environment.
# Do not pass --args.tasks, --args.seed or --args.task_config. TASKS (space-separated) restricts the task
# list and POLL_SECONDS (default 300) sets the squeue polling interval.
# All jobs append to <checkpoint-parent>/results/<checkpoint-name>/<task_config>/seed<seed>/episodes.jsonl
# (file-locked); resubmitting a task skips its completed episodes.
# Random-scene tasks already complete there are not submitted: a task is complete when one run in
# that folder with the same replan_steps, action_type and instruction_type has an ok record for every episode index below
# num_trials_per_task (the job script's values unless overridden in the client args). The folder
# identifies the checkpoint and the setting, so runs evaluated from a copy at another path count; other
# protocol fields (server seed, denoise steps, ...) are not compared. Train-state runs
# are always submitted.
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: $0 <seed> <checkpoint> [client args...]" >&2
    exit 2
fi
seed=$1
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
task_config=${TASK_CONFIG:-demo_clean}
case "$task_config" in
    demo_clean|demo_randomized) ;;
    *) echo "TASK_CONFIG must be demo_clean or demo_randomized, got: $task_config" >&2; exit 2 ;;
esac
# Command-line options take precedence over the job script's #SBATCH lines.
sbatch_args=(-A "${ACCOUNT:?Set ACCOUNT to your Slurm project}@$gpu" -C "${CONSTRAINT:-$constraint}" --qos="$qos" --time="$time_limit")
poll_seconds=${POLL_SECONDS:-300}

repository_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
# sbatch runs from the repository root: the job uses $SLURM_SUBMIT_DIR and writes slurm_logs/.
cd "$repository_root"
slurm_script=job_scripts/jz/robotwin2/3_evaluation/eval_robotwin2.slurm
if [[ -n "${TASKS:-}" ]]; then
    read -ra tasks <<< "$TASKS"
else
    # tasks.py has no imports, so any Python 3 can read the task list.
    read -ra tasks <<< "$(python3 -c 'import runpy, sys; print(*runpy.run_path(sys.argv[1])["TASKS"])' \
        hi3r_vla/robot_envs/robotwin2_utils/tasks.py)"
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
# The client resolves action_type auto to qpos before recording it.
action_type=$(last_arg --args.action_type auto "$@")
[[ $action_type == auto ]] && action_type=qpos
# The client resolves instruction_type auto to the task config's eval_instruction before recording it.
instruction_type=$(last_arg --args.instruction_type auto "$@")
if [[ $instruction_type == auto ]]; then
    [[ $task_config == demo_clean ]] && instruction_type=seen || instruction_type=unseen
fi
complete_tasks=
if [[ $(last_arg --args.init_mode random "$@") == random ]]; then
    checkpoint_path=$(realpath -- "$checkpoint")
    result_dir=$(dirname -- "$checkpoint_path")/results/$(basename -- "$checkpoint_path")/$task_config/seed$seed
    complete_tasks=$(python3 - "$result_dir" "$replan_steps" "$num_trials" "$task_config" "$action_type" "$instruction_type" <<'EOF2'
import json, sys
from pathlib import Path

result_dir, replan_steps, num_trials = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
task_config, action_type, instruction_type = sys.argv[4], sys.argv[5], sys.argv[6]
runs = set()
for path in result_dir.glob("runs/*.json"):
    if path.name.endswith("-summary.json"):
        continue
    manifest = json.loads(path.read_text())
    protocol = manifest["protocol"]
    if ("init_mode" not in protocol and protocol["replan_steps"] == replan_steps
            and protocol.get("task_config") == task_config and protocol.get("action_type") == action_type
            and protocol.get("instruction_type") == instruction_type):
        runs.add(manifest["run_id"])
done = {}
if runs and (result_dir / "episodes.jsonl").is_file():
    for line in open(result_dir / "episodes.jsonl", encoding="utf-8"):
        record = json.loads(line) if line.strip() else {}
        if record.get("run_id") in runs and record.get("status", "ok") == "ok":
            done.setdefault((record["run_id"], record["task_name"]), set()).add(int(record["episode_idx"]))
print(*sorted({task for (_, task), indices in done.items() if indices >= set(range(num_trials))}))
EOF2
    )
fi

# Jobs of this user in the dev QoS; a failed squeue counts as full so the loop waits.
count_dev_jobs() {
    local jobs
    jobs=$(squeue -h -u "$USER" -q "$qos" -o %i) || { echo "$max_jobs"; return; }
    grep -c . <<< "$jobs" || true
}

sbatch_error=$(mktemp)
trap 'rm -f "$sbatch_error"' EXIT

echo "Submitting ${#tasks[@]} tasks with seed $seed, setting $task_config ($qos, time limit $time_limit)"
for task in "${tasks[@]}"; do
    if [[ " $complete_tasks " == *" $task "* ]]; then
        echo "skip $task: $num_trials episodes already complete (replan_steps=$replan_steps, task_config=$task_config)"
        continue
    fi
    while true; do
        while [[ $tier == dev ]] && (( $(count_dev_jobs) >= max_jobs )); do
            sleep "$poll_seconds"
        done
        if job_id=$(SEEDS=$seed TASK_CONFIG=$task_config sbatch --parsable "${sbatch_args[@]}" \
                --job-name "robotwin2-$task-$task_config-s$seed" \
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
    echo "$(date '+%F %T') submitted $task: job $job_id"
done
echo "All ${#tasks[@]} tasks submitted"
