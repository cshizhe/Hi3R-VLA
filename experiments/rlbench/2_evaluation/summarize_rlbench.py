#!/usr/bin/env python3
"""Summarize RLBench evaluation results of one training run, per checkpoint.

The evaluation client appends one JSON row per taskvar (task, variation,
num_episodes, sr, checkpoint) to
``<run>/results/<checkpoint-name>/seed<N>/results.jsonl``. Older launchers wrote
``<run>/preds/seed<N>`` or ``<run>/<checkpoint-name>/preds/seed<N>``. This script
scans all three layouts below the run directory, groups rows by the checkpoint
recorded in each row and by seed, and prints:

- one line per checkpoint: seeds, episodes per taskvar (or ``N/task`` for task
  allocation), taskvars completed per seed, and the mean success rate (mean over
  seeds of the per-seed mean over taskvars, with the sample standard
  deviation of the per-seed means);
- a taskvar x checkpoint table of success rates as ``mean±std`` over seeds
  (sample std; the mean alone for one seed), ending with the same means.

With ``--by-task``, the variations of each task are merged into one success rate
weighted by their episodes, and the rows and the
mean are per task; it is the default when the results come from task allocation
(rows with ``task_num_episodes``), ``--no-by-task`` turns it off. The taskvar
set is ``--taskvar-file`` (a JSON list such as
``assets/rlbench/hybridvla_10tasks.json``; other taskvars are ignored) or, by
default, every taskvar found in the results. A task-allocated task is complete
when its episodes reach its budget (variations without allocated episodes are
not missing); any other unit is complete when all its taskvars are present. A
checkpoint whose seeds miss a unit gets its mean marked with ``*``. Passing a
checkpoint directory restricts the summary to that checkpoint.

Usage:
    python experiments/rlbench/2_evaluation/summarize_rlbench.py <run_dir> [--episodes 20]
        [--taskvar-file assets/rlbench/hybridvla_10tasks.json] [--by-task] [--seeds 100 200]
"""

import argparse
import glob
import json
import os
import re
import statistics as st


def checkpoint_sort_key(name: str) -> tuple:
    """Order checkpoint-N, then checkpoint-final-N, by step; other names last."""

    match = re.fullmatch(r"checkpoint-(final-)?(\d+)", name)
    return (0, int(match.group(2)), bool(match.group(1))) if match else (1, 0, name)


Row = tuple[float, int, int | None]  # (success rate in %, episodes, task episode budget or None)


def load_rows(run_dir: str, episodes: int | None) -> dict[str, dict[str, dict[str, Row]]]:
    """Return ``{checkpoint: {seed: {taskvar: Row}}}``."""

    patterns = ("results/*/seed*/results.jsonl", "preds/seed*/results.jsonl", "*/preds/seed*/results.jsonl")
    paths = sorted({path for pattern in patterns for path in glob.glob(os.path.join(run_dir, pattern))})
    results: dict[str, dict[str, dict[str, Row]]] = {}
    for path in paths:
        seed = os.path.basename(os.path.dirname(path)).removeprefix("seed")
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if episodes is not None and row.get("num_episodes") != episodes:
                continue
            checkpoint = os.path.basename(os.path.normpath(row["checkpoint"]))
            taskvar = f"{row['task']}+{row['variation']}"
            # A later row for the same checkpoint/seed/taskvar replaces the earlier one.
            results.setdefault(checkpoint, {}).setdefault(seed, {})[taskvar] = (
                row["sr"] * 100, row["num_episodes"], row.get("task_num_episodes")
            )
    return results


def unit_scores(rows: dict[str, Row], units: dict[str, list[str]], by_task: bool) -> dict[str, tuple[float, bool]]:
    """``{unit: (episode-weighted success rate, complete)}`` for one seed.

    A unit is one taskvar, or with ``by_task`` one task and its selected
    variations; units without any evaluated member are omitted. A task-allocated
    task is complete when its episodes reach its budget, any other unit when all
    its member taskvars are present.
    """

    scores = {}
    for unit, members in units.items():
        present = [rows[m] for m in members if m in rows]
        if present:
            total = sum(n for _, n, _ in present)
            budget = present[0][2]
            complete = total >= budget if by_task and budget is not None else len(present) == len(members)
            scores[unit] = (sum(sr * n for sr, n, _ in present) / total, complete)
    return scores


def format_mean_std(values: list[float], complete: bool) -> str:
    """``mean±std`` over seeds (sample std), or the mean alone for one seed; ``*`` marks incomplete."""

    if not values:
        return "-"
    text = f"{st.mean(values):.1f}" + (f"±{st.stdev(values):.1f}" if len(values) > 1 else "")
    return text + ("" if complete else "*")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="training run directory (or one checkpoint directory inside it)")
    parser.add_argument("--episodes", type=int, default=None,
                        help="only count rows with this number of episodes per taskvar (default: all rows)")
    parser.add_argument("--taskvar-file", default=None,
                        help="JSON list of the taskvars to summarize (default: every taskvar in the results)")
    parser.add_argument("--by-task", action=argparse.BooleanOptionalAction, default=None,
                        help="merge the variations of each task (episode-weighted) "
                             "(default: on for task-allocated results)")
    parser.add_argument("--seeds", nargs="+", default=None,
                        help="only summarize these evaluation seeds, e.g. --seeds 100 200 (default: all seeds)")
    args = parser.parse_args()

    run_dir = os.path.realpath(args.run_dir)
    only_checkpoint = None
    if re.fullmatch(r"checkpoint-(final-)?\d+", os.path.basename(run_dir)):
        run_dir, only_checkpoint = os.path.dirname(run_dir), os.path.basename(run_dir)

    results = load_rows(run_dir, args.episodes)
    if only_checkpoint is not None:
        results = {k: v for k, v in results.items() if k == only_checkpoint}
    if args.seeds is not None:
        results = {k: {seed: rows for seed, rows in v.items() if seed in args.seeds} for k, v in results.items()}
        results = {k: v for k, v in results.items() if v}
    if not results:
        raise SystemExit(f"no evaluation results under {run_dir}"
                         + (f" with num_episodes={args.episodes}" if args.episodes is not None else "")
                         + (f" for seeds {' '.join(args.seeds)}" if args.seeds is not None else ""))
    checkpoints = sorted(results, key=checkpoint_sort_key)
    found = sorted({t for per_seed in results.values() for rows in per_seed.values() for t in rows})
    if args.taskvar_file is None:
        expected, source = found, "all taskvars in the results"
    else:
        expected, source = json.load(open(args.taskvar_file, encoding="utf-8")), args.taskvar_file
        ignored = len(set(found) - set(expected))
        if ignored:
            source += f"; {ignored} other taskvars in the results ignored"
    budgets = {row[2] for per_seed in results.values() for rows in per_seed.values() for row in rows.values()}
    if args.by_task is None:
        args.by_task = budgets != {None}
    units: dict[str, list[str]] = {}
    for taskvar in expected:
        units.setdefault(taskvar.rsplit("+", 1)[0] if args.by_task else taskvar, []).append(taskvar)
    label = "task" if args.by_task else "taskvar"

    print(f"run: {run_dir}")
    print(f"taskvars: {len(expected)} ({source})" + (f"; summarized as {len(units)} tasks" if args.by_task else ""))
    print()
    # scores[checkpoint][seed] = {unit: (success rate, complete)}
    scores = {
        checkpoint: {seed: unit_scores(rows, units, args.by_task) for seed, rows in results[checkpoint].items()}
        for checkpoint in checkpoints
    }
    header = f"{'checkpoint':24s} {'seeds':14s} {'episodes':>8s} {label + 's':>9s} {'mean':>6s} {'std':>5s}"
    print(header)
    print("-" * len(header))
    any_incomplete = False
    mean_cells: dict[str, str] = {}  # mean±std per checkpoint for the table's MEAN row
    for checkpoint in checkpoints:
        per_seed = scores[checkpoint]
        # The mean is the mean of per-seed means over units; a seed is complete when every
        # selected taskvar is present.
        coverage = [sum(complete for _, complete in seed_scores.values()) for seed_scores in per_seed.values()]
        seed_means = [st.mean(sr for sr, _ in seed_scores.values()) for seed_scores in per_seed.values() if seed_scores]
        complete = min(coverage) == len(units)
        any_incomplete |= not complete
        mean_cells[checkpoint] = format_mean_std(seed_means, complete)
        done = f"{min(coverage)}" if min(coverage) == max(coverage) else f"{min(coverage)}-{max(coverage)}"
        mean = f"{st.mean(seed_means):5.1f}{'' if complete else '*'}" if seed_means else "    -"
        std = f"{st.stdev(seed_means):5.1f}" if len(seed_means) > 1 else "    -"
        rows = [row for per_seed_rows in results[checkpoint].values() for row in per_seed_rows.values()]
        task_budgets = sorted({b for _, _, b in rows if b is not None})
        episodes = ("/".join(map(str, task_budgets)) + "/task") if task_budgets else "/".join(
            map(str, sorted({n for _, n, _ in rows})))
        print(f"{checkpoint:24s} {','.join(sorted(per_seed, key=int)):14s} "
              f"{episodes:>8s} {f'{done}/{len(units)}':>9s} "
              f"{mean:>6s} {std}")
    print()

    names = [re.sub(r"^checkpoint-", "", c) for c in checkpoints]
    width = max(11, *(len(n) for n in names))
    unit_width = max(len(label), *(len(u) for u in units))
    header = f"{label:{unit_width}s} " + " ".join(f"{n:>{width}s}" for n in names)
    print(header)
    print("-" * len(header))
    for unit in units:
        cells = []
        for checkpoint in checkpoints:
            values = [seed_scores[unit] for seed_scores in scores[checkpoint].values() if unit in seed_scores]
            if values:
                complete = all(complete for _, complete in values)
                cells.append(f"{format_mean_std([sr for sr, _ in values], complete):>{width}s}")
            else:
                cells.append(f"{'-':>{width}s}")
        print(f"{unit:{unit_width}s} " + " ".join(cells))
    print("-" * len(header))
    cells = [f"{mean_cells[checkpoint]:>{width}s}" for checkpoint in checkpoints]
    print(f"{'MEAN':{unit_width}s} " + " ".join(cells))
    if any_incomplete:
        print(f"\n* incomplete: some {label}s are missing (or below their episode budget) for a seed, "
              f"so this value covers fewer {label}s" + (" or episodes." if args.by_task else "."))

if __name__ == "__main__":
    main()
