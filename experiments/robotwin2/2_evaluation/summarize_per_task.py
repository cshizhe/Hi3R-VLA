#!/usr/bin/env python3
"""Report RoboTwin 2.0 per-task success rates with one column per checkpoint.

Rows follow the 50 tasks of the registry. Each seed's rate pools its runs; cells report mean ± std across
seeds (std omitted for one seed). ``--seed`` restricts the report to the given client seeds (default: all)
and ``--replan-steps`` to runs with that client replan interval (read from the run manifests). ``--scene``
keeps runs of one setting: ``demo_clean`` (default, "easy"), ``demo_randomized`` ("hard") or
``demo_randomized_seen`` (the hard scenes with seen instructions, not a leaderboard setting); the leaderboard
average is the mean of the first two tables' averages. ``--action-type`` keeps runs that executed
the predicted actions as joint targets (``qpos``, default) or EEF poses (``ee``). One table is printed per
init mode.
"""

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# Both files are plain Python without heavy imports; the RoboCasa-24 summarizer is benchmark-agnostic.
TASKS = runpy.run_path(str(ROOT / "hi3r_vla/robot_envs/robotwin2_utils/tasks.py"))["TASKS"]
SUMMARIZER = runpy.run_path(str(ROOT / "experiments/robocasa24/2_evaluation/summarize_per_task.py"))
# Client protocol values that identify each setting.
SCENES = {
    "demo_clean": dict(task_config="demo_clean", instruction_type="seen"),
    "demo_randomized": dict(task_config="demo_randomized", instruction_type="unseen"),
    "demo_randomized_seen": dict(task_config="demo_randomized", instruction_type="seen"),
}

if __name__ == "__main__":
    SUMMARIZER["main"](TASKS, __doc__, SCENES, {"action_type": ("qpos", "ee")})
