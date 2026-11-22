#!/usr/bin/env python
"""Remove training checkpoints that have no evaluation results.

Scans the given roots for experiment directories, i.e. directories that directly
contain ``checkpoint-<step>`` or ``checkpoint-final-<step>`` subdirectories.
A checkpoint is kept when a result refers to it by name, either as a
``results/**/<checkpoint-name>`` directory (e.g. RoboCasa) or in the
``checkpoint`` field of ``preds/*/results.jsonl`` lines (RLBench). Every other
file and directory (``latest-checkpoint``, ``runs``, configs, ...) is untouched.

Each experiment directory is printed with its kept and removable checkpoints and
the user is asked to confirm before anything is deleted.
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

CHECKPOINT = re.compile(r"checkpoint-(?:final-)?(\d+)")
SKIP_DIRS = {"results", "preds", "runs"}


def iter_expr_dirs(root: Path):
    """Yield directories that directly contain checkpoint-* subdirectories."""
    for dirpath, dirnames, _ in os.walk(root):
        checkpoints = [d for d in dirnames if CHECKPOINT.fullmatch(d)]
        if checkpoints:
            yield Path(dirpath), sorted(checkpoints, key=lambda d: (int(CHECKPOINT.fullmatch(d)[1]), "final" in d))
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not CHECKPOINT.fullmatch(d)]


def evaluated_checkpoints(expr_dir: Path) -> set[str]:
    """Collect checkpoint names referenced by results under ``results/`` or ``preds/``."""
    names = set()
    results_dir = expr_dir / "results"
    if results_dir.is_dir():
        for _, dirnames, _ in os.walk(results_dir):
            names.update(name for name in dirnames if CHECKPOINT.fullmatch(name))
    for jsonl in (expr_dir / "preds").glob("*/results.jsonl"):
        with open(jsonl) as f:
            for line in f:
                if line.strip():
                    names.add(os.path.basename(json.loads(line)["checkpoint"].rstrip("/")))
    return names


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f}{unit}"
        size /= 1024


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path, help="Folders to scan for experiment directories.")
    parser.add_argument("--dry-run", action="store_true", help="Only report, never prompt or delete.")
    parser.add_argument("--yes", action="store_true", help="Delete without prompting.")
    args = parser.parse_args()

    total_freed = 0
    for root in args.roots:
        for expr_dir, checkpoints in iter_expr_dirs(root.expanduser()):
            evaluated = evaluated_checkpoints(expr_dir)
            kept = [c for c in checkpoints if c in evaluated]
            removable = [c for c in checkpoints if c not in evaluated]
            if not removable:
                print(f"[clean] {expr_dir}: nothing to remove ({len(kept)} evaluated checkpoints)")
                continue
            sizes = {c: dir_size(expr_dir / c) for c in removable}
            print(f"\n{expr_dir}")
            print(f"  keep   ({len(kept)}): {', '.join(kept) or '-'}")
            print(f"  remove ({len(removable)}, {format_size(sum(sizes.values()))}): {', '.join(removable)}")
            if args.dry_run:
                continue
            if not args.yes and input("  Clean? [y/N] ").strip().lower() not in {"y", "yes"}:
                print("  skipped")
                continue
            for name in removable:
                shutil.rmtree(expr_dir / name)
            total_freed += sum(sizes.values())
            print(f"  removed {len(removable)} checkpoint dirs")
    print(f"\nTotal freed: {format_size(total_freed)}")


if __name__ == "__main__":
    main()
