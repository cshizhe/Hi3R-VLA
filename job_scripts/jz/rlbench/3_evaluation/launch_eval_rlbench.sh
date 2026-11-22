#!/usr/bin/env bash
# Submit eval_rlbench.slurm once per RLBench taskvar (EPISODE_ALLOCATION=taskvar, default) or once per task
# (EPISODE_ALLOCATION=task: NUM_EPISODES per task, split over its variations) for one seed, keeping at most MAX_DEV_JOBS
# (default 10) of your jobs in the selected dev QoS queued or running at once. Existing jobs in that
# QoS count towards the limit. GPU_TYPE=a100 (default), h100 or v100 picks the partition: the jobs are
# submitted with -A <ACCOUNT>@<gpu> -C <gpu> --qos=qos_gpu_<gpu>-<QOS_TIER> (v100: -C v100-32g --qos=qos_gpu-<QOS_TIER>) --time=<limit> and the partition's
# cores per GPU, overriding the job script's #SBATCH lines (ACCOUNT, your Slurm project, is required). One job runs in one
# simulator process, so lower NUM_EPISODES if a taskvar (or task) does not finish within the limit.
# CONSTRAINT replaces -C: GPU_TYPE=v100 CONSTRAINT="v100-16g|v100-32g" runs on any gpu_p13 V100 (16 or 32 GB);
# GPU_TYPE=v100 alone asks for 32 GB cards.
# QOS_TIER=dev (default) throttles jobs by MAX_DEV_JOBS; QOS_TIER=t3 submits every job at once.
# TIME_LIMIT sets the job time limit (default: the QoS maximum, 2:00:00 for dev and 20:00:00 for t3).
#
# Usage (from a login node; it waits for free slots, so run it inside tmux/screen):
#   bash job_scripts/jz/rlbench/3_evaluation/launch_eval_rlbench.sh <seed> <checkpoint> [client args...]
#
# Examples:
#   bash job_scripts/jz/rlbench/3_evaluation/launch_eval_rlbench.sh 100 /path/to/checkpoint-final-40000
#   GPU_TYPE=v100 CONSTRAINT="v100-16g|v100-32g" bash job_scripts/jz/rlbench/3_evaluation/launch_eval_rlbench.sh 100 /path/to/checkpoint-final-40000
#   TASKVARS="close_box+0 stack_wine+0" NUM_EPISODES=25 \
#       bash job_scripts/jz/rlbench/3_evaluation/launch_eval_rlbench.sh 200 /path/to/checkpoint --args.save_video
#
# Do not pass --args.taskvar, --args.tasks, --args.seed or --args.num_episodes. TASKVARS (space-separated,
# taskvar allocation only) replaces the taskvars of TASKVAR_FILE (default assets/rlbench/hybridvla_10tasks.json);
# NUM_EPISODES (default 100) and the other eval_rlbench.sh variables pass through the environment.
# POLL_SECONDS (default 300) sets the squeue polling interval. All jobs append to
# <checkpoint-parent>/results/<checkpoint-name>/seed<seed>/results.jsonl (file-locked). A taskvar is not
# submitted when a row for this checkpoint path, seed and NUM_EPISODES exists; a task when its rows for this
# checkpoint, seed and task budget sum to NUM_EPISODES episodes.
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: $0 <seed> <checkpoint> [client args...]" >&2
    exit 2
fi
seed=$1
checkpoint=$(realpath -- "$2")
shift 2
[[ -d "$checkpoint" ]] || { echo "Checkpoint not found: $checkpoint" >&2; exit 2; }

max_jobs=${MAX_DEV_JOBS:-10}
gpu=${GPU_TYPE:-a100}
case "$gpu" in
    a100) constraint=a100 qos_prefix=qos_gpu_a100 cpus_per_gpu=8 ;;
    h100) constraint=h100 qos_prefix=qos_gpu_h100 cpus_per_gpu=24 ;;
    # V100 QoS names carry no GPU type; part of the V100 nodes only has 16 GB cards.
    v100) constraint=v100-32g qos_prefix=qos_gpu cpus_per_gpu=8 ;;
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
sbatch_args=(-A "${ACCOUNT:?Set ACCOUNT to your Slurm project}@$gpu" -C "${CONSTRAINT:-$constraint}" --qos="$qos" --time="$time_limit" --cpus-per-gpu="$cpus_per_gpu")
poll_seconds=${POLL_SECONDS:-300}

repository_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
# sbatch runs from the repository root: the job uses $SLURM_SUBMIT_DIR and writes slurm_logs/.
cd "$repository_root"
slurm_script=job_scripts/jz/rlbench/3_evaluation/eval_rlbench.slurm
allocation=${EPISODE_ALLOCATION:-taskvar}
num_episodes=${NUM_EPISODES:-100}
taskvar_file=${TASKVAR_FILE:-assets/rlbench/hybridvla_10tasks.json}
case "$allocation" in
    taskvar)
        if [[ -n "${TASKVARS:-}" ]]; then
            read -ra units <<< "$TASKVARS"
        else
            read -ra units <<< "$(python3 -c 'import json, sys; print(*json.load(open(sys.argv[1])))' "$taskvar_file")"
        fi
        unit_env=TASKVAR
        ;;
    task)
        # One job per task, in taskvar-file order.
        read -ra units <<< "$(python3 -c 'import json, sys; print(*dict.fromkeys(t.rsplit("+", 1)[0] for t in json.load(open(sys.argv[1]))))' "$taskvar_file")"
        unit_env=TASKS
        ;;
    *) echo "EPISODE_ALLOCATION must be taskvar or task, got: $allocation" >&2; exit 2 ;;
esac

result_file=$(dirname -- "$checkpoint")/results/$(basename -- "$checkpoint")/seed$seed/results.jsonl
complete_units=
if [[ -f "$result_file" ]]; then
    complete_units=$(python3 - "$result_file" "$checkpoint" "$seed" "$num_episodes" "$allocation" <<'EOF'
import json, sys

path, checkpoint, seed, num_episodes, allocation = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
rows = [row for row in rows if row.get("checkpoint") == checkpoint and row.get("seed") == seed]
if allocation == "taskvar":
    done = {f"{row['task']}+{row['variation']}" for row in rows
            if row.get("episode_allocation", "taskvar") == "taskvar" and row["num_episodes"] == num_episodes}
else:
    # Latest row per variation; a task is done when its episodes reach the budget.
    latest = {(row["task"], row["variation"]): row["num_episodes"]
              for row in rows if row.get("task_num_episodes") == num_episodes}
    totals = {}
    for (task, _), count in latest.items():
        totals[task] = totals.get(task, 0) + count
    done = {task for task, total in totals.items() if total >= num_episodes}
print(*sorted(done))
EOF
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

echo "Submitting ${#units[@]} ${allocation}s with seed $seed ($qos, time limit $time_limit)"
for unit in "${units[@]}"; do
    if [[ " $complete_units " == *" $unit "* ]]; then
        echo "skip $unit: already in $result_file"
        continue
    fi
    while true; do
        while [[ $tier == dev ]] && (( $(count_dev_jobs) >= max_jobs )); do
            sleep "$poll_seconds"
        done
        if job_id=$(env SEEDS="$seed" "$unit_env=$unit" sbatch --parsable "${sbatch_args[@]}" \
                --job-name "rlb-$unit-s$seed" "$slurm_script" "$checkpoint" "$@" 2> "$sbatch_error"); then
            break
        fi
        cat "$sbatch_error" >&2
        # The QoS caps submitted (queued + running) jobs per user; another submission between the
        # count and sbatch (e.g. a second launcher) can fill the last slot, so wait and retry.
        if ! grep -q QOSMaxSubmitJobPerUserLimit "$sbatch_error"; then
            echo "sbatch failed for $unit; stopping (earlier jobs stay submitted)" >&2
            exit 1
        fi
        echo "$(date '+%F %T') submit limit reached for $unit; retrying in ${poll_seconds}s" >&2
        sleep "$poll_seconds"
    done
    echo "$(date '+%F %T') submitted $unit: job $job_id"
done
echo "All ${#units[@]} ${allocation}s submitted"
