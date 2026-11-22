#!/usr/bin/env python3
"""Report DexSuite per-task success rates with one column per checkpoint.

Rows follow the 14 tasks of ``dexsuite_utils.tasks.TASKS`` (other evaluated tasks are appended). Each
seed's rate pools its runs; cells report mean ± std across seeds (std omitted for one seed). ``--seed``
restricts the report to the given seeds (default: all seeds) and ``--replan-steps`` to runs with that
client replan interval (read from the run manifests). ``--max-steps`` (default 600: each env's own
HORIZON; 400 for DexSuite's robomimic cap) keeps episodes capped at min(max_steps, HORIZON), so runs
with different caps are not pooled. One table is printed per init mode.
"""

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# Both files are plain Python without heavy imports; the RoboCasa-24 summarizer is benchmark-agnostic.
REGISTRY = runpy.run_path(str(ROOT / "hi3r_vla/robot_envs/dexsuite_utils/tasks.py"))
SUMMARIZER = runpy.run_path(str(ROOT / "experiments/robocasa24/2_evaluation/summarize_per_task.py"))

if __name__ == "__main__":
    horizons = {task: REGISTRY["ENV_HORIZONS"][spec["env_task"]] for task, spec in REGISTRY["TASK_SPECS"].items()}
    SUMMARIZER["main"](REGISTRY["TASKS"], __doc__, horizons=horizons)
