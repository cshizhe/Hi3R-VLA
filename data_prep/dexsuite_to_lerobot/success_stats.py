"""Write replay success statistics of converted DexSuite task repositories as Markdown.

Reads ``meta/extras/episode_outcomes.jsonl`` and ``provenance.json`` of every converted
``<root>/<task>``. An episode succeeds if any replayed step succeeds; "final" counts episodes
successful at their last step and "held" those that succeeded only while the last action was
repeated (``--extend-steps``); "retried" counts successes kept from a noisy retry
(``--replay-attempts``, ``replay_attempt > 0``). Errors are source episodes that failed to read or replay and were
not written. Steps are frames per written episode; the drifts are per-episode maxima against the
recorded states (``replay_drift.{tcp_pos_m,object_pos_m}.max``).
"""
import argparse
from datetime import date
import json
from pathlib import Path
import runpy
import statistics

REPOSITORY = Path(__file__).resolve().parents[2]
# Read the registry without importing the simulator package.
REGISTRY = runpy.run_path(REPOSITORY / "hi3r_vla" / "robot_envs" / "dexsuite_utils" / "tasks.py")
TASKS, TASK_SPECS = REGISTRY["TASKS"], REGISTRY["TASK_SPECS"]
KEYS = ("episodes", "written", "success", "final", "held", "retried")


def task_stats(path):
    extras = path / "meta" / "extras"
    outcomes = [json.loads(line) for line in (extras / "episode_outcomes.jsonl").open()]
    provenance = json.loads((extras / "provenance.json").read_text())
    return {"episodes": len(outcomes) + len(provenance.get("failed_source_episode_indices", [])),
            "written": len(outcomes), "success": sum(o["success"] for o in outcomes),
            "final": sum(o["success_final"] for o in outcomes),
            "held": sum(o["success"] and o["first_success_step"] >= o["num_source_steps"] for o in outcomes),
            "retried": sum(o["success"] and o.get("replay_attempt", 0) > 0 for o in outcomes),
            "steps": [o["num_frames"] for o in outcomes],
            "tcp": [o["replay_drift"]["tcp_pos_m"]["max"] for o in outcomes],
            "object": [o["replay_drift"]["object_pos_m"]["max"] for o in outcomes]}


def rate(stats):
    return f"{stats['success'] / stats['written']:.1%}" if stats["written"] else "-"


def steps(values):
    return f"{min(values)} | {sum(values) / len(values):.0f} | {max(values)}" if values else "- | - | -"


def drift(values):
    return f"{1e3 * statistics.median(values):.1f} | {1e3 * max(values):.1f}" if values else "- | -"


def row(stats):
    return (f"{stats['episodes']} | {stats['written']} | {stats['episodes'] - stats['written']} | {stats['success']} | "
            f"{stats['final']} | {stats['held']} | {stats['retried']} | {rate(stats)} | {steps(stats['steps'])} | {drift(stats['tcp'])} | "
            f"{drift(stats['object'])}")


def markdown(root):
    rows, pending, missing = [], [], []
    for task in TASKS:
        path = REPOSITORY / root / task
        if (path / "meta" / "extras" / "provenance.json").is_file():
            rows.append((task, task_stats(path)))
        elif path.with_name(f".{task}.partial").exists():
            pending.append(task)
        else:
            missing.append(task)
    header = ("| Episodes | Written | Errors | Success | Final | Held | Retried | Success rate | Min steps | Avg steps "
              "| Max steps | Median TCP drift (mm) | Max TCP drift (mm) | Median object drift (mm) "
              "| Max object drift (mm) |")
    rule = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = ["# DexSuite replay success", "",
             f"Generated on {date.today()} by `python data_prep/dexsuite_to_lerobot/success_stats.py` from "
             f"`{root}`. An episode succeeds if any replayed step succeeds; *final* counts episodes",
             "successful at their last step; *held* those that succeeded only while the last action was",
             "repeated (`--extend-steps`); *retried* those kept from a noisy retry (`--replay-attempts`); *errors* are source episodes that failed to read or replay and were",
             "skipped; steps are frames per written episode; drifts are per-episode maxima against the",
             "recorded states (object drift: max over the task's `*_pos` entries).", "",
             f"| Embodiment | Tasks converted {header}", f"|---|---:{rule}"]
    for category in ("allegro", "franka_umi_tacticle", "robotiq", "all"):
        tasks = [t for t in TASKS if category == "all" or TASK_SPECS[t]["gripper"] == category]
        group = [stats for task, stats in rows if task in tasks]
        total = {key: sum(stats[key] for stats in group) for key in KEYS}
        for key in ("steps", "tcp", "object"):
            total[key] = [value for stats in group for value in stats[key]]
        lines.append(f"| {category} | {len(group)}/{len(tasks)} | {row(total)} |")
    lines += ["", f"| Task {header}", f"|---{rule}"]
    lines += [f"| {task} | {row(stats)} |" for task, stats in rows]
    lines += ["", f"In progress ({len(pending)}): {', '.join(pending) or '-'}", "",
              f"Not converted ({len(missing)}): {', '.join(missing) or '-'}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="robot_data/dexsuite/lerobot_rgbd")
    parser.add_argument("--output", type=Path, help="Default: SUCCESS_STATS.md next to this script.")
    args = parser.parse_args()
    output = args.output or Path(__file__).with_name("SUCCESS_STATS.md")
    output.write_text(markdown(args.root))
    print(output)


if __name__ == "__main__":
    main()
