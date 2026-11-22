"""Compute per-repository statistics for the first three state dimensions.

The input paths are LeRobot dataset roots, data directories, or individual
Parquet files. The script reads the raw ``observation.state`` column and
reports the XYZ prefix without applying dataset transforms.

Arm-major repositories store one pose per arm and every arm's xyz is read:
DexJoCo (``meta/info.json`` has ``dexjoco_replay``) through ``dexjoco_arm_layout``,
and any repository whose replay block carries an ``arm_layout`` (RoboTwin 2.0:
``robotwin2_replay``) through ``ArmLayout.from_dict``. The top-level
``min``/``max``/``mean``/``std`` pool all arms, and bimanual repositories also
report ``per_arm`` statistics in slot order.

Example:

    python data_prep/repo_stat_state_xyz.py \
        --repo-paths /path/to/repo_a /path/to/repo_b \
        --output-file /path/to/state_xyz_stats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hi3r_vla.data.transforms.arm_layout import ArmLayout, dexjoco_arm_layout


STATE_KEY = "observation.state"


class VectorStatsAccumulator:
    """Accumulate min, max, mean, and population variance for 3D vectors."""

    def __init__(self) -> None:
        self.count = 0
        self.mean: np.ndarray | None = None
        self.m2: np.ndarray | None = None
        self.minimum: np.ndarray | None = None
        self.maximum: np.ndarray | None = None

    def update(self, values: np.ndarray, source: str) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError(f"{source}: expected XYZ values with shape [N, 3], got {values.shape}")
        if len(values) == 0:
            return
        if not np.isfinite(values).all():
            raise ValueError(f"{source}: state XYZ contains non-finite values")

        batch_count = len(values)
        batch_mean = values.mean(axis=0)
        batch_m2 = ((values - batch_mean) ** 2).sum(axis=0)
        batch_min = values.min(axis=0)
        batch_max = values.max(axis=0)

        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            self.minimum = batch_min
            self.maximum = batch_max
            return

        assert self.mean is not None
        assert self.m2 is not None
        assert self.minimum is not None
        assert self.maximum is not None
        total_count = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * batch_count / total_count
        self.m2 = self.m2 + batch_m2 + delta * delta * self.count * batch_count / total_count
        self.minimum = np.minimum(self.minimum, batch_min)
        self.maximum = np.maximum(self.maximum, batch_max)
        self.count = total_count

    def result(self) -> dict[str, list[float]]:
        if self.count == 0 or self.mean is None or self.m2 is None:
            raise ValueError("No state values were found")
        if self.minimum is None or self.maximum is None:
            raise ValueError("No state min/max values were found")

        return {
            "min": self.minimum.tolist(),
            "max": self.maximum.tolist(),
            "mean": self.mean.tolist(),
            "std": np.sqrt(np.maximum(self.m2 / self.count, 0.0)).tolist(),
        }


def _find_parquet_files(repo_path: Path) -> list[Path]:
    """Find raw Parquet files under a LeRobot root or data directory."""

    if not repo_path.exists():
        raise FileNotFoundError(f"Repository path does not exist: {repo_path}")
    if repo_path.is_file():
        if repo_path.suffix != ".parquet":
            raise ValueError(f"{repo_path}: expected a .parquet file")
        return [repo_path]

    search_root = repo_path / "data" if (repo_path / "data").is_dir() else repo_path
    return sorted(search_root.rglob("*.parquet"))


def _find_info_file(repo_path: Path) -> Path | None:
    """Find the nearest LeRobot metadata file for a supplied repository path."""

    candidate = repo_path.parent if repo_path.is_file() else repo_path
    for parent in (candidate, *candidate.parents):
        info_file = parent / "meta" / "info.json"
        if info_file.is_file():
            return info_file
    return None


def _read_info(repo_path: Path) -> dict[str, Any]:
    info_file = _find_info_file(repo_path)
    if info_file is None:
        return {}
    with info_file.open(encoding="utf-8") as infile:
        info: Any = json.load(infile)
    return info if isinstance(info, dict) else {}


def _repo_id(repo_path: Path, info: dict[str, Any]) -> str:
    repo_id = info.get("repo_id")
    if isinstance(repo_id, str) and repo_id:
        return repo_id

    fallback = repo_path.parent.name if repo_path.is_file() else repo_path.name
    if not fallback:
        raise ValueError(f"Could not determine repo id from {repo_path}")
    return fallback


def _arm_layout_factory(info: dict[str, Any]):
    """Raw width -> ``ArmLayout`` for arm-major repositories, else None."""

    if "dexjoco_replay" in info:
        return dexjoco_arm_layout
    for block in info.values():
        if isinstance(block, dict) and isinstance(block.get("arm_layout"), dict):
            layout = ArmLayout.from_dict(block["arm_layout"])
            return lambda raw_dim: layout
    return None


def _read_state_xyz(parquet_file: Path, state_key: str, layout_factory) -> np.ndarray:
    """Read one Parquet state column as per-arm XYZ ``[N, A, 3]``.

    Generic repositories keep the XYZ prefix (``A = 1``); arm-major repositories
    take each arm's xyz from their ``ArmLayout``.
    """

    dataframe = pd.read_parquet(parquet_file, columns=[state_key])
    if state_key not in dataframe.columns:
        raise KeyError(f"{parquet_file}: missing required column {state_key!r}")
    if len(dataframe) == 0:
        return np.empty((0, 1, 3), dtype=np.float64)

    states = np.stack(
        [np.asarray(value, dtype=np.float64).reshape(-1) for value in dataframe[state_key]]
    )
    if layout_factory is not None:
        # [A, N, arm_dim] -> [N, A, 3]
        return layout_factory(states.shape[1]).split(states)[..., :3].transpose(1, 0, 2)
    if states.shape[1] < 3:
        raise ValueError(f"{parquet_file}: state has {states.shape[1]} dimensions; at least 3 are required")
    return states[:, None, :3]


def stat_repo(
    repo_path: Path, parquet_files: list[Path], state_key: str = STATE_KEY
) -> tuple[str, dict[str, Any]]:
    """Compute state XYZ statistics for one repository path, pooled over arms."""

    info = _read_info(repo_path)
    layout_factory = _arm_layout_factory(info)
    pooled = VectorStatsAccumulator()
    per_arm: list[VectorStatsAccumulator] = []
    for parquet_file in parquet_files:
        xyz = _read_state_xyz(parquet_file, state_key, layout_factory)
        if len(xyz) == 0:
            continue
        pooled.update(xyz.reshape(-1, 3), str(parquet_file))
        if not per_arm:
            per_arm = [VectorStatsAccumulator() for _ in range(xyz.shape[1])]
        for arm, accumulator in enumerate(per_arm):
            accumulator.update(xyz[:, arm], str(parquet_file))

    stats: dict[str, Any] = pooled.result()
    if len(per_arm) > 1:
        stats["per_arm"] = [accumulator.result() for accumulator in per_arm]
    return _repo_id(repo_path, info), stats


def stat_repositories(
    repo_paths: list[Path],
    output_file: Path,
    state_key: str = STATE_KEY,
) -> dict[str, dict[str, Any]]:
    """Compute and write one XYZ stats object per repository."""

    output: dict[str, dict[str, Any]] = {}
    for repo_path in repo_paths:
        parquet_files = _find_parquet_files(repo_path)
        if not parquet_files:
            # Globs over a dataset root also match non-repository folders (e.g. stats/).
            print(f"Skipping {repo_path}: no Parquet files")
            continue
        repo_id, stats = stat_repo(repo_path, parquet_files, state_key=state_key)
        if repo_id in output:
            raise ValueError(f"Duplicate repo id {repo_id!r}; repository paths must have unique ids")
        output[repo_id] = stats

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as outfile:
        json.dump(output, outfile, indent=2)
        outfile.write("\n")
    return output


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-repository statistics for the first three raw state dimensions."
    )
    parser.add_argument(
        "--repo_paths",
        "--repo-paths",
        type=Path,
        nargs="+",
        required=True,
        help="LeRobot repository roots, data directories, or Parquet files.",
    )
    parser.add_argument(
        "--output_file",
        "--output-file",
        type=Path,
        required=True,
        help="Destination JSON file.",
    )
    parser.add_argument(
        "--state_key",
        "--state-key",
        default=STATE_KEY,
        help=f"Raw state column to read (default: {STATE_KEY}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    results = stat_repositories(args.repo_paths, args.output_file, state_key=args.state_key)
    print(f"Wrote statistics for {len(results)} repositories to {args.output_file}")
