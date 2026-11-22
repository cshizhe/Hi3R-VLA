#!/usr/bin/env python3
"""Report DexJoCo per-task success rates with one column per checkpoint.

Rows follow the 10 PointWAM tasks (other evaluated tasks are appended). Each seed's rate pools its
runs; cells report mean ± std across seeds (std omitted for one seed). ``--seed`` restricts the
report to the given seeds (default: all seeds) and ``--replan-steps`` to runs with that client
replan interval (read from the run manifests). ``--scene`` keeps runs of one scene setting:
``rand_obj`` (default), ``rand_full`` (``--args.randomize``) or ``rand_dynamics``
(``--args.randomize_dynamics``); runs with both options are not reported. One table is printed per
init mode.
"""

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# Both files are plain Python without heavy imports; the RoboCasa-24 summarizer is benchmark-agnostic.
TASKS = runpy.run_path(str(ROOT / "hi3r_vla/robot_envs/dexjoco_utils/tasks.py"))["POINTWAM_TASKS"]
SUMMARIZER = runpy.run_path(str(ROOT / "experiments/robocasa24/2_evaluation/summarize_per_task.py"))
# Client protocol values that identify each scene setting.
SCENES = {
    "rand_obj": dict(randomize=False, randomize_dynamics=False),
    "rand_full": dict(randomize=True, randomize_dynamics=False),
    "rand_dynamics": dict(randomize=False, randomize_dynamics=True),
}

if __name__ == "__main__":
    SUMMARIZER["main"](TASKS, __doc__, SCENES)
