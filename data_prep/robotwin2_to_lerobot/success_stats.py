"""Write replay success statistics of converted RoboTwin 2.0 task repositories as Markdown.

Reads ``meta/extras/episode_outcomes.jsonl`` and ``failed_episodes.jsonl`` of every converted
``<root>/<task>``. An episode succeeds if any replayed step succeeds (the replay stops there). Errors are
official episodes that failed to read or replay (unstable scenes listed separately) and were not written.
Frames are samples per written episode; the EEF drift is the per-episode maximum error against the official
states (``replay_drift.eef_pos_m.max``). Needs no simulator.
"""
import argparse
from datetime import date
import json
from pathlib import Path
import runpy
import statistics

REPOSITORY = Path(__file__).resolve().parents[2]
# Read the registry without importing the simulator package.
TASKS = runpy.run_path(REPOSITORY / "hi3r_vla" / "robot_envs" / "robotwin2_utils" / "tasks.py")["TASKS"]
KEYS = ("episodes", "written", "unstable", "success")


def task_stats(path):
    extras = path / "meta" / "extras"
    outcomes = [json.loads(line) for line in (extras / "episode_outcomes.jsonl").open() if line.strip()]
    failed = [json.loads(line) for line in (extras / "failed_episodes.jsonl").open() if line.strip()]
    return {"episodes": len(outcomes) + len(failed), "written": len(outcomes),
            "unstable": sum(record["reason"] == "unstable" for record in failed),
            "success": sum(o["success"] for o in outcomes), "steps": [o["num_frames"] for o in outcomes],
            "drift": [o["replay_drift"]["eef_pos_m"]["max"] for o in outcomes]}


def rate(stats):
    return f"{stats['success'] / stats['written']:.1%}" if stats["written"] else "-"


def steps(values):
    return f"{min(values)} | {sum(values) / len(values):.0f} | {max(values)}" if values else "- | - | -"


def drift(values):
    return f"{1e3 * statistics.median(values):.1f} | {1e3 * max(values):.1f}" if values else "- | -"


def row(stats):
    errors = stats["episodes"] - stats["written"] - stats["unstable"]
    return (f"{stats['episodes']} | {stats['written']} | {stats['unstable']} | {errors} | {stats['success']} | "
            f"{rate(stats)} | {steps(stats['steps'])} | {drift(stats['drift'])}")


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
    header = ("| Episodes | Written | Unstable scenes | Other errors | Success | Success rate | Min frames "
              "| Avg frames | Max frames | Median EEF drift (mm) | Max EEF drift (mm) |")
    rule = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    total = {key: sum(stats[key] for _, stats in rows) for key in KEYS}
    total["steps"] = [n for _, stats in rows for n in stats["steps"]]
    total["drift"] = [d for _, stats in rows for d in stats["drift"]]
    lines = ["# RoboTwin 2.0 replay success", "",
             f"Generated on {date.today()} by `python data_prep/robotwin2_to_lerobot/success_stats.py` from "
             f"`{root}`. Episodes are the official demo_clean episodes, replayed by executing their actions",
             "(`take_action`, qpos) in the scene rebuilt from their seed; an episode succeeds if any replayed step",
             "succeeds. Unstable scenes and other errors were not written; frames are samples per written episode;",
             "the EEF drift is the per-episode maximum error against the official states.", "",
             f"| Tasks converted {header}", f"|---:{rule}", f"| {len(rows)}/{len(TASKS)} | {row(total)} |", "",
             f"| Task {header}", f"|---{rule}"]
    lines += [f"| {task} | {row(stats)} |" for task, stats in rows]
    lines += ["", f"In progress ({len(pending)}): {', '.join(pending) or '-'}", "",
              f"Not converted ({len(missing)}): {', '.join(missing) or '-'}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="robot_data/robotwin2/lerobot_rgbd")
    parser.add_argument("--output", type=Path, help="Default: SUCCESS_STATS.md next to this script.")
    args = parser.parse_args()
    output = args.output or Path(__file__).with_name("SUCCESS_STATS.md")
    output.write_text(markdown(args.root))
    print(output)


if __name__ == "__main__":
    main()
