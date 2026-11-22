#!/usr/bin/env python3
"""Report RoboCasa-24 per-task success rates with one column per checkpoint.

Each seed's rate pools its runs; cells report mean ± std across seeds (std omitted for
one seed). ``--seed`` restricts the report to the given seeds (default: all seeds) and
``--replan-steps`` to runs with that client replan interval (read from the run manifests).
One table is printed per init mode.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


TASK_ORDER = (
    "PnPCounterToCab", "PnPCabToCounter", "PnPCounterToSink", "PnPSinkToCounter",
    "PnPCounterToMicrowave", "PnPMicrowaveToCounter", "PnPCounterToStove", "PnPStoveToCounter",
    "OpenSingleDoor", "CloseSingleDoor", "OpenDoubleDoor", "CloseDoubleDoor",
    "OpenDrawer", "CloseDrawer",
    "TurnOnStove", "TurnOffStove", "TurnOnSinkFaucet", "TurnOffSinkFaucet", "TurnSinkSpout",
    "TurnOnMicrowave", "TurnOffMicrowave",
    "CoffeeSetupMug", "CoffeeServeMug", "CoffeePressButton",
)

# checkpoint-N, checkpoint-final-N, or either with a "-<tag>" suffix (e.g. a copy with patched configs).
CHECKPOINT = re.compile(r"checkpoint-(?:final-)?(\d+)(?:-.+)?")
MODES = (("train_state", "Train (train_state)"), ("random", "Test (random)"))


def load_episodes(checkpoint: Path) -> dict:
    """Match client retry semantics: keep the latest completed attempt if any."""
    episodes = {}
    for path in sorted(checkpoint.rglob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    print(f"Warning: skipping invalid JSON at {path}:{line_number}", file=sys.stderr)
                    continue
                if record.get("record_type", "episode") != "episode":
                    continue
                mode = record.get("init_mode", "random")
                if mode not in dict(MODES):
                    raise ValueError(f"{path}:{line_number}: unknown init_mode {mode!r}")
                # Different protocols (run IDs) remain distinct; shards and retries do not.
                key = (int(record["seed"]), mode, record.get("run_id"),
                       record["task_name"], int(record["episode_idx"]))
                previous = episodes.get(key)
                if previous is None or record.get("status", "ok") == "ok":
                    episodes[key] = record
                elif previous.get("status", "ok") != "ok":
                    episodes[key] = record
    return episodes


def run_protocols(checkpoint: Path) -> dict[str, dict]:
    """Map run_id -> protocol from the client's ``runs/<run_id>-*.json`` manifests."""
    protocols = {}
    for path in checkpoint.rglob("runs/*.json"):
        if path.name.endswith("-summary.json"):
            continue
        manifest = json.loads(path.read_text())
        protocols[manifest["run_id"]] = manifest["protocol"]
    return protocols


def seed_rates(per_seed: dict | None) -> dict:
    """Map seed -> success rate in percent, skipping seeds without evaluated episodes."""
    if per_seed is None:
        return {}
    return {seed: 100 * cell["successes"] / cell["total"] for seed, cell in per_seed.items() if cell["total"]}


def format_stats(rates: list[float], successes: int, total: int) -> str:
    """Mean over seeds with pooled counts; std and seed count are added for several seeds."""
    if not rates:
        return "-"
    if len(rates) == 1:
        return f"{rates[0]:.2f} ({successes}/{total})"
    return f"{mean(rates):.2f} ± {stdev(rates):.2f} ({successes}/{total}, {len(rates)} seeds)"


def print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    print(f"\n{title}")
    print(" | ".join(value.ljust(width) for value, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        if row[0] == "Average":
            print("-+-".join("-" * width for width in widths))
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths)))


def main(task_order: tuple[str, ...] = TASK_ORDER, description: str = __doc__,
         scenes: dict[str, dict] | None = None, options: dict[str, tuple[str, ...]] | None = None,
         horizons: dict[str, int] | None = None) -> None:
    """Print the tables; other benchmarks pass their own task order and description.

    ``scenes`` maps a scene name to the protocol values its runs must have; when given, ``--scene``
    selects one (default: the first) and drops runs without a manifest. ``options`` maps a protocol key
    to its values; each adds ``--<key>`` (default: the first value) keeping only runs with that value.
    ``horizons`` maps a task to its env horizon; when given, ``--max-steps`` (default: the longest
    horizon) keeps only episodes whose recorded ``horizon`` is ``min(max_steps, env horizon)``.
    """
    options = options or {}
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("result_folder", type=Path,
                        help="Results directory containing checkpoint-* folders, or its experiment parent.")
    parser.add_argument("--count-errors-as-failures", action="store_true",
                        help="Include error episodes in the success-rate denominator.")
    parser.add_argument("--seed", type=int, nargs="+",
                        help="Client seed(s) to report, e.g. --seed 7000 or --seed 7000 8000 (default: all).")
    parser.add_argument("--replan-steps", type=int,
                        help="Only report runs with this replan_steps (default: all runs).")
    if scenes:
        parser.add_argument("--scene", choices=list(scenes), default=next(iter(scenes)),
                            help="Only report runs with this scene setting (default: %(default)s).")
    for key, values in options.items():
        parser.add_argument(f"--{key.replace('_', '-')}", choices=values, default=values[0],
                            help=f"Only report runs with this {key} (default: %(default)s).")
    if horizons:
        parser.add_argument("--max-steps", type=int, default=max(horizons.values()),
                            help="Only report episodes capped at min(max_steps, env horizon) steps "
                                 "(default: %(default)s, each env's own horizon).")
    args = parser.parse_args()
    root = args.result_folder.expanduser()
    if (root / "results").is_dir():
        root /= "results"
    checkpoints = sorted(
        (path for path in root.iterdir() if path.is_dir() and CHECKPOINT.fullmatch(path.name)),
        key=lambda path: (int(CHECKPOINT.fullmatch(path.name)[1]), "final" in path.name, path.name),
    )
    if not checkpoints:
        parser.error(f"No checkpoint-* directories found in {root}")

    # counts[mode][task][checkpoint name][seed] -> {"successes", "total"}
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(
        lambda: defaultdict(lambda: {"successes": 0, "total": 0}))))
    canonical = {task.lower(): task for task in task_order}
    for checkpoint in checkpoints:
        protocols = run_protocols(checkpoint) if args.replan_steps is not None or scenes or options else {}
        for (seed, mode, run_id, task, _), record in load_episodes(checkpoint).items():
            if args.seed and seed not in args.seed:
                continue
            # Runs without a manifest have unknown settings and are dropped by the filters.
            protocol = protocols.get(run_id)
            if args.replan_steps is not None and (protocol or {}).get("replan_steps") != args.replan_steps:
                continue
            # Boolean options missing from older manifests predate the option and were off.
            if scenes and (protocol is None or any(protocol.get(key, False) != value
                                                   for key, value in scenes[args.scene].items())):
                continue
            if options and (protocol is None or any(protocol.get(key) != getattr(args, key) for key in options)):
                continue
            if horizons and task in horizons and record.get("horizon") != min(args.max_steps, horizons[task]):
                continue
            task = canonical.get(task.lower(), task)
            cell = counts[mode][task][checkpoint.name][seed]
            if record.get("status", "ok") == "ok":
                cell["total"] += 1
                cell["successes"] += int(record["success"])
            elif args.count_errors_as_failures:
                cell["total"] += 1

    print(f"Results: {root.resolve()}")
    print("Seeds: " + (", ".join(map(str, args.seed)) if args.seed else "all"))
    print(f"Replan steps: {'all' if args.replan_steps is None else args.replan_steps}")
    if horizons:
        print(f"Max steps: {args.max_steps}")
    if scenes:
        print(f"Scene: {args.scene}")
    for key in options:
        print(f"{key}: {getattr(args, key)}")
    print("Cells: success rate %, mean ± std across seeds (successes/episodes pooled over seeds and runs).")
    print("Errors " + ("count as failures." if args.count_errors_as_failures else "are excluded."))
    print("Average: per seed, the mean of per-task rates over tasks with records; then mean ± std across seeds.")
    names = [checkpoint.name.removeprefix("checkpoint-") for checkpoint in checkpoints]
    for mode, label in MODES:
        if mode not in counts:
            continue
        tasks = [*task_order, *sorted(set(counts[mode]) - set(task_order))]
        rows = [[task] for task in tasks]
        averages = []
        for checkpoint in checkpoints:
            task_means = defaultdict(list)  # seed -> per-task rates
            successes = total = 0
            for row, task in zip(rows, tasks):
                per_seed = counts[mode][task].get(checkpoint.name) or {}
                rates = seed_rates(per_seed)
                for seed, rate in rates.items():
                    task_means[seed].append(rate)
                task_successes = sum(cell["successes"] for cell in per_seed.values())
                task_total = sum(cell["total"] for cell in per_seed.values())
                successes += task_successes
                total += task_total
                row.append(format_stats(list(rates.values()), task_successes, task_total))
            seed_averages = [mean(values) for values in task_means.values()]
            averages.append(format_stats(seed_averages, successes, total))
        rows.append(["Average", *averages])
        print_table(label, ["Task", *names], rows)


if __name__ == "__main__":
    main()
