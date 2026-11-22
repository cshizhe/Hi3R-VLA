#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export ROBOTWIN2_SRC="${ROBOTWIN2_SRC:-$repo_root/../RoboTwin}"
unset DISPLAY
export SVT_LOG=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

conda run --no-capture-output -n robotwin2 python \
  "$repo_root/data_prep/robotwin2_to_lerobot/convert.py" "$@"
