#!/usr/bin/env bash
# Run inside a user-managed compute allocation; this script submits no jobs.
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
script_dir="$repo_root/data_prep/rlbench_to_lerobot"

usage() {
    cat <<'EOF'
Usage:
  bash prepare_microsteps.sh \
    --input-dir MICROSTEPS_ROOT \
    --output-dir LEROBOT_PARENT \
    --taskvar-file TASKVARS_JSON \
    --data-config STATS_CONFIG_YAML \
    --stats-output-file STATS_JSON [options]

Paths and output:
  --input-dir DIR       RLBench microsteps root. It contains TASK/variationN/
                        directories, not one task/variation directory.
  --output-dir DIR      Parent directory for the converted LeRobot dataset.
  --taskvar-file JSON   JSON list such as ["pick_and_lift+0", "stack_blocks+1"].
                        Each taskvar becomes one repo-id and is written to
                        OUTPUT_DIR/TASKVAR.
  --data-config YAML    Hi3R-VLA RGB-D data YAML used by the statistics stage.
  --stats-output-file JSON
                        State/action statistics written after conversion.

Conversion options:
  --cameras CAMERA [...]       Default: front wrist left_shoulder right_shoulder
  --keep-stop-action           Include the terminal self-transition.
  --min-depth-video-frames N   Repeat the final depth frame until N frames (default: 3).
  --fps N                      Default: 20
  --image-writer-threads N     Default: 8
  --image-writer-processes N   Default: 0

Statistics options:
  --episode-fraction F         Default: 1.0
  --seed N                     Default: 0
  --dataset-workers N          Default: 4
  --num-workers N              Default: 4
  --include-quantiles
  --use-point-cache
  --action-override-slice START END   May be repeated.
EOF
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

require_value() {
    [[ $# -ge 2 && $2 != --* ]] || fail "$1 requires a value"
}

absolute_path() {
    realpath -m -- "$1"
}

input_dir=
output_dir=
taskvar_file=
data_config=
stats_output_file=
cameras=(front wrist left_shoulder right_shoulder)
convert_options=(--fps 20 --min-depth-video-frames 3 --image-writer-threads 8 --image-writer-processes 0)
stats_options=(--episode-fraction 1.0 --seed 0 --dataset-workers 4 --num-workers 4)

while (($#)); do
    case "$1" in
        --help|-h)
            usage
            exit 0
            ;;
        --input-dir|--output-dir|--taskvar-file|--data-config|--stats-output-file)
            require_value "$@"
            variable=${1#--}
            variable=${variable//-/_}
            printf -v "$variable" '%s' "$2"
            shift 2
            ;;
        --cameras)
            shift
            cameras=()
            while (($#)) && [[ $1 != --* ]]; do
                cameras+=("$1")
                shift
            done
            ((${#cameras[@]})) || fail "--cameras requires at least one camera"
            ;;
        --keep-stop-action)
            convert_options+=("$1")
            shift
            ;;
        --fps|--min-depth-video-frames|--image-writer-threads|--image-writer-processes)
            require_value "$@"
            convert_options+=("$1" "$2")
            shift 2
            ;;
        --episode-fraction|--seed|--dataset-workers|--num-workers)
            require_value "$@"
            stats_options+=("$1" "$2")
            shift 2
            ;;
        --include-quantiles|--use-point-cache)
            stats_options+=("$1")
            shift
            ;;
        --action-override-slice)
            [[ $# -ge 3 && $2 != --* && $3 != --* ]] || fail "--action-override-slice requires START END"
            stats_options+=("$1" "$2" "$3")
            shift 3
            ;;
        *)
            fail "Unknown argument: $1 (see --help)"
            ;;
    esac
done

for variable in input_dir output_dir taskvar_file data_config stats_output_file; do
    [[ -n ${!variable} ]] || fail "Missing --${variable//_/-}"
done

input_dir=$(absolute_path "$input_dir")
output_dir=$(absolute_path "$output_dir")
taskvar_file=$(absolute_path "$taskvar_file")
data_config=$(absolute_path "$data_config")
stats_output_file=$(absolute_path "$stats_output_file")

[[ -d $input_dir ]] || fail "Missing input directory: $input_dir"
[[ -f $taskvar_file ]] || fail "Missing taskvar file: $taskvar_file"
[[ -f $data_config ]] || fail "Missing stats config: $data_config"
[[ $input_dir != "$output_dir" && $input_dir != "$output_dir/"* && $output_dir != "$input_dir/"* ]] || fail 'Output directory and source data must not overlap'

taskvars_json=$(python -c 'import json, re, sys; values=json.load(open(sys.argv[1], encoding="utf-8")); assert isinstance(values, list) and values, "taskvar file must contain a non-empty JSON list"; assert all(isinstance(value, str) and re.fullmatch(r"[^+/\s]+\+\d+", value) for value in values), "taskvars must use TASK+VARIATION format"; assert len(values) == len(set(values)), "taskvars must be distinct"; print("\n".join(values))' "$taskvar_file")
mapfile -t taskvars <<< "$taskvars_json"
for taskvar in "${taskvars[@]}"; do
    repo_dir=$(absolute_path "$output_dir/$taskvar")
    [[ ! -e $repo_dir ]] || fail "Output repository already exists: $repo_dir"
    [[ $data_config != "$repo_dir/"* ]] || fail 'Keep the stats config outside the output repositories'
done

export PYTHONPATH="$repo_root"

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HDF5_USE_FILE_LOCKING=FALSE
export SVT_LOG=1

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

# export HI3R_VLA_DEPTH_ENCODE_THREADS=1

cd "$repo_root"

printf '[1/3] Export low-dimensional observations\n'
conda run --no-capture-output -n rlbench python \
    "$script_dir/export_low_dim_obs.py" \
    --source-root "$input_dir" \
    --cameras "${cameras[@]}"

for taskvar in "${taskvars[@]}"; do
    repo_id="$taskvar"
    repo_dir=$(absolute_path "$output_dir/$repo_id")
    printf '[2/3] Convert %s to %s\n' "$taskvar" "$repo_dir"
    conda run --no-capture-output -n "${CONDA_ENV:-hi3r_vla}" python \
        "$script_dir/convert_microsteps_rgbd_to_lerobot_v21.py" \
        --input-dir "$input_dir" \
        --taskvars "$taskvar" \
        --output-dir "$output_dir" \
        --repo-id "$repo_id" \
        --cameras "${cameras[@]}" \
        "${convert_options[@]}"
done

printf '[3/3] Compute state/action statistics\n'
conda run --no-capture-output -n "${CONDA_ENV:-hi3r_vla}" python \
    "$repo_root/data_prep/prepare_rgbd_state_action_stats.py" \
    --data-config "$data_config" \
    --output-file "$stats_output_file" \
    "${stats_options[@]}"

printf 'Completed: datasets=%s; stats=%s\n' "$output_dir" "$stats_output_file"
