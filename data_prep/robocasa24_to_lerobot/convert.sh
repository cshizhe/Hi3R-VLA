#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export SVT_LOG=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

conda run --no-capture-output -n robocasa24 python \
  "$repo_root/data_prep/robocasa24_to_lerobot/convert.py" "$@"
