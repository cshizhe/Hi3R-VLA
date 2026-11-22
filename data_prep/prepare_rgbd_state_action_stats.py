"""Compute state/action statistics in the RGB-D centered point frame.

The script loads every ``LeRobotRGBDDataset`` entry from one data YAML, disables
existing normalization, and computes moments from the tensors returned by the
dataset. State/action coordinates therefore include point-cloud centering and
the configured end-effector rotation conversion. Arm-major datasets
(``DexjocoRGBDDataset``: ``states [A,S]``, ``actions [A,T,D]``) contribute every
arm's row to one per-arm-width statistic, pooled over arms.

Example:

.. code-block:: bash

    python data_prep/prepare_rgbd_state_action_stats.py \
        --data-config path/to/data.yaml \
        --output-file $WORK/hi3r_vla/stats/rgbd.json \
        --episode-fraction 0.25 \
        --dataset-workers 8 \
        --num-workers 8 \
        --action-override-slice 10 15

The episode fraction is applied independently to each dataset. Its default is
``1.0``, which uses every episode available to that YAML entry.

When every dataset also stores an absolute EEF goal ``action.absolute`` that the
YAML does not select, the same pass computes its statistics in the same centered
frame (xyz centered like the state) and writes them to
``<output stem>_absolute.json``. That file is a drop-in ``state_action_norm_file``
for configs selecting ``action.absolute``; the same ``--action-override-slice``
values apply.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import multiprocessing
import os
import random
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from lerobot.constants import HF_LEROBOT_HOME
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from hi3r_vla.constants import ACTION_ABSOLUTE, POINT_FROM_WORLD
from hi3r_vla.data.robot.multi_data import load_single_lerobot_dataset
from hi3r_vla.data.robot.data_rgbd import LeRobotRGBDDataset
from hi3r_vla.data.robot.registry import get_robot_dataset_class
from hi3r_vla.data.schema import DataConfig, LerobotConfig


CHUNK_SIZE = 1
# Std below this marks a constant dimension (float32 jitter of a fixed value is ~1e-6) and becomes 1,
# so mean/std normalization does not amplify the jitter.
MIN_STD = 1e-4
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
ROTATION_DIMS = {"quat": 4, "euler": 3, "rot6d": 6}
NON_NORMALIZED_ROTATIONS = {"quat", "rot6d"}


class VectorStatsAccumulator:
    """Accumulate per-dimension population moments in float64."""

    def __init__(self, name: str, keep_values: bool = False) -> None:
        self.name = name
        self.keep_values = keep_values
        self.count = 0
        self.dim: int | None = None
        self.mean: np.ndarray | None = None
        self.m2: np.ndarray | None = None
        self.minimum: np.ndarray | None = None
        self.maximum: np.ndarray | None = None
        self.arrays: list[np.ndarray] = []

    def update(self, values: torch.Tensor | np.ndarray, *, source: str) -> None:
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        array = np.asarray(values).astype(np.float64, copy=False)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2:
            raise ValueError(
                f"{source}: expected {self.name} with shape [N,D], got {array.shape}."
            )
        if array.shape[0] == 0:
            return
        if not np.isfinite(array).all():
            raise ValueError(f"{source}: {self.name} contains non-finite values.")
        if self.dim is None:
            self.dim = array.shape[1]
        elif array.shape[1] != self.dim:
            raise ValueError(
                f"{source}: {self.name} dim {array.shape[1]} does not match {self.dim}."
            )

        batch_count = array.shape[0]
        batch_mean = array.mean(axis=0)
        batch_m2 = array.var(axis=0) * batch_count
        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            self.minimum = array.min(axis=0)
            self.maximum = array.max(axis=0)
            if self.keep_values:
                self.arrays.append(array)
            return

        assert self.mean is not None and self.m2 is not None
        assert self.minimum is not None and self.maximum is not None
        total_count = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * batch_count / total_count
        self.m2 += batch_m2 + delta * delta * self.count * batch_count / total_count
        self.minimum = np.minimum(self.minimum, array.min(axis=0))
        self.maximum = np.maximum(self.maximum, array.max(axis=0))
        self.count = total_count
        if self.keep_values:
            self.arrays.append(array)

    def result(self) -> dict[str, list[float]]:
        if self.count == 0 or self.mean is None or self.m2 is None:
            raise ValueError(f"No valid values were accumulated for {self.name}.")
        assert self.minimum is not None and self.maximum is not None
        std = np.sqrt(np.maximum(self.m2 / self.count, 0.0))
        std[std < MIN_STD] = 1.0
        stats = {
            "min": self.minimum.tolist(),
            "max": self.maximum.tolist(),
            "mean": self.mean.tolist(),
            "std": std.tolist(),
        }
        if self.keep_values:
            values = np.concatenate(self.arrays)
            quantiles = np.quantile(values, list(QUANTILES.values()), axis=0)
            stats.update(
                {name: quantiles[index].tolist() for index, name in enumerate(QUANTILES)}
            )
        return stats


def select_episode_ids(
    episode_ids: Sequence[int], fraction: float, seed: int
) -> list[int]:
    """Randomly select a reproducible fraction of one dataset's episodes."""

    if not episode_ids:
        raise ValueError("The dataset episode subset is empty.")
    count = max(1, math.ceil(len(episode_ids) * fraction))
    return sorted(random.Random(seed).sample(list(episode_ids), count))


@contextmanager
def deterministic_sample_seed(seed: int) -> Iterator[None]:
    """Temporarily seed Python, NumPy, and Torch dataset augmentations."""

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


class StatsSampleDataset(Dataset):
    """Expose only the state/action fields needed by the stats accumulator."""

    def __init__(
        self, datasets: Sequence[Any], *, seed: int, absolute_action: bool = False
    ) -> None:
        self.datasets = list(datasets)
        self.seed = seed
        self.absolute_action = absolute_action
        self.total_frames = sum(len(dataset) for dataset in self.datasets)
        running_total = 0
        self.cumulative_sizes = []
        for dataset in self.datasets:
            running_total += len(dataset)
            self.cumulative_sizes.append(running_total)

    def __len__(self) -> int:
        return self.total_frames

    def __getitem__(
        self, index: int
    ) -> tuple[int, int, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None]:
        dataset_index = bisect.bisect_right(self.cumulative_sizes, index)
        previous_size = (
            0 if dataset_index == 0 else self.cumulative_sizes[dataset_index - 1]
        )
        frame_index = index - previous_size
        sample_seed = self.seed + dataset_index * self.total_frames + frame_index
        dataset = self.datasets[dataset_index]
        with deterministic_sample_seed(sample_seed):
            sample = dataset[frame_index]
        states = sample.get("states")
        absolute = None
        if self.absolute_action:
            # CHUNK_SIZE=1: the chunk is this row's own action, never padded.
            # Per arm [A,1,D_arm]; a single-vector dataset has A=1.
            absolute = dataset.split_arms(
                dataset._hf_columns([ACTION_ABSOLUTE])[frame_index][ACTION_ABSOLUTE]
                .reshape(1, -1)
                .clone()
            )
            # augment_pc_rot=0 is pinned, so point_from_world is a pure translation
            # and the goal quaternion is unchanged, as for the state.
            absolute[..., :3] += sample[POINT_FROM_WORLD][:3, 3]
            if dataset.converted_rot_type != "quat":
                absolute = dataset.convert_eef_rotation_tensor(absolute)
            absolute = absolute.reshape(-1, absolute.shape[-1]).numpy()
        return (
            dataset_index,
            frame_index,
            None if states is None else states.detach().cpu().numpy(),
            sample["actions"].detach().cpu().numpy(),
            sample["action_is_pad"].detach().cpu().numpy(),
            absolute,
        )


def _initialize_stats_worker(_: int) -> None:
    """Avoid nested Torch thread pools in data-loading worker processes."""

    torch.set_num_threads(1)


def _identity_collate(sample: Any) -> Any:
    """Keep small NumPy results out of Torch shared-memory IPC."""

    return sample


def _available_episode_ids(config: LerobotConfig) -> list[int]:
    dataset_path = Path(config.root or HF_LEROBOT_HOME) / config.repo_id
    metadata = LeRobotDatasetMetadata(config.repo_id, dataset_path)
    episodes = getattr(metadata, "episodes", None)
    if episodes:
        return sorted(int(episode) for episode in episodes)
    return list(range(int(metadata.total_episodes)))


def _load_rgbd_dataset_for_stats(
    dataset_index: int,
    *,
    configs: Sequence[LerobotConfig],
    episode_fraction: float,
    seed: int,
    use_point_cache: bool,
) -> tuple[Any, int, int]:
    """Select episodes and initialize one dataset in a loader process."""

    config = configs[dataset_index]
    candidate_episode_ids = config.episodes or _available_episode_ids(config)
    episode_ids = select_episode_ids(
        candidate_episode_ids, episode_fraction, seed + dataset_index
    )
    # augment_pc_rot=0 is pinned on purpose: the stats then describe the EVAL-time distribution
    # (the served processor never rotates) and one file serves a whole sweep.
    stats_config = replace(
        config,
        episodes=episode_ids,
        state_action_norm_file=None,
        # The next-state xyz prefix is derived after the base action has been
        # normalized. It must not become part of action_mean/std: training
        # applies those statistics to the original action, while the prefix
        # uses state_mean/std independently for RoPE geometry.
        prepend_next_state_xyz=False,
        weight=None,
        augment_pc_rot=0,
        point_cache_dir=config.point_cache_dir if use_point_cache else None,
    )
    dataset = load_single_lerobot_dataset(
        0,
        data_configs=[stats_config],
        image_transforms=None,
        download_videos=False,
        video_backend=None,
        chunk_size=CHUNK_SIZE,
    )
    return dataset, len(episode_ids), len(candidate_episode_ids)


def load_rgbd_datasets(
    data_config_path: Path,
    *,
    episode_fraction: float,
    seed: int,
    dataset_workers: int | None = None,
    use_point_cache: bool = False,
) -> tuple[list[Any], list[int]]:
    """Load every configured RGB-D dataset with normalization disabled."""

    if not 0 < episode_fraction <= 1:
        raise ValueError("episode_fraction must satisfy 0 < fraction <= 1.")
    configs = DataConfig.from_yaml(str(data_config_path)).lerobot_datasets
    if not configs:
        raise ValueError("The data config contains no lerobot_datasets entries.")
    for config in configs:
        # LeRobotRGBDDataset or one of its subclasses (e.g. RoboCasaRGBDDataset).
        if not issubclass(get_robot_dataset_class(config.class_name), LeRobotRGBDDataset):
            raise ValueError(
                "All entries must use class_name: LeRobotRGBDDataset (or a subclass); "
                f"{config.repo_id!r} uses {config.class_name!r}."
            )

    if dataset_workers is None:
        dataset_workers = int(os.environ.get("DATASET_NUM_PROCESSES", 8))
    if dataset_workers < 0:
        raise ValueError("dataset_workers must be non-negative.")
    num_processes = min(max(dataset_workers, 1), len(configs))
    print(
        f"Loading {len(configs)} RGB-D datasets with {num_processes} "
        f"process{'es' if num_processes != 1 else ''}."
    )
    load_dataset = partial(
        _load_rgbd_dataset_for_stats,
        configs=configs,
        episode_fraction=episode_fraction,
        seed=seed,
        use_point_cache=use_point_cache,
    )
    indices = range(len(configs))
    if num_processes == 1:
        results = list(
            tqdm(
                (load_dataset(index) for index in indices),
                total=len(configs),
                desc="Loading RGB-D datasets",
                unit="dataset",
            )
        )
    else:
        with multiprocessing.Pool(processes=num_processes) as pool:
            results = list(
                tqdm(
                    pool.imap(load_dataset, indices),
                    total=len(configs),
                    desc="Loading RGB-D datasets",
                    unit="dataset",
                )
            )

    datasets = []
    episode_counts = []
    for config, (dataset, episode_count, candidate_count) in zip(configs, results):
        datasets.append(dataset)
        episode_counts.append(episode_count)
        print(
            f"Selected {episode_count}/{candidate_count} episodes "
            f"from {config.repo_id}."
        )
    return datasets, episode_counts


def _validate_dataset_contracts(datasets: Sequence[Any]) -> tuple[bool, str]:
    contracts = {
        (
            bool(dataset.is_action_eef),
            bool(dataset.is_delta_action),
            str(dataset.converted_rot_type),
        )
        for dataset in datasets
    }
    if len(contracts) != 1:
        raise ValueError(
            "Datasets combined into one stats file must share is_action_eef, "
            "is_delta_action, and converted_rot_type."
        )
    is_action_eef, _, converted_rot_type = contracts.pop()
    if converted_rot_type not in ROTATION_DIMS:
        raise ValueError(f"Unsupported converted rotation type: {converted_rot_type!r}.")
    return is_action_eef, converted_rot_type


def _leave_rotation_unnormalized(
    stats: dict[str, list[float]], converted_rot_type: str
) -> None:
    rotation_dim = ROTATION_DIMS[converted_rot_type]
    start, end = 3, 3 + rotation_dim
    _override_stats_slice(
        stats,
        start,
        end,
        name="EEF rotation",
    )


def _action_output(
    raw_stats: dict[str, list[float]], stats: dict[str, list[float]]
) -> dict[str, list[float]]:
    return {
        **{
            f"action_{key}": value
            for key, value in raw_stats.items()
            if key not in {"mean", "std"}
        },
        "action_raw_mean": raw_stats["mean"],
        "action_raw_std": raw_stats["std"],
        "action_mean": stats["mean"],
        "action_std": stats["std"],
    }


def _copy_stats(stats: dict[str, list[float]]) -> dict[str, list[float]]:
    """Copy per-dimension statistics before applying post-processing overrides."""

    return {key: list(values) for key, values in stats.items()}


def _override_stats_slice(
    stats: dict[str, list[float]], start: int, end: int, *, name: str
) -> None:
    """Set one half-open vector slice to zero mean and unit standard deviation."""

    mean_dim = len(stats["mean"])
    std_dim = len(stats["std"])
    if start < 0 or start >= end or end > mean_dim or end > std_dim:
        raise ValueError(
            f"{name} slice [{start},{end}) is invalid for vector dims "
            f"mean={mean_dim}, std={std_dim}."
        )
    size = end - start
    stats["mean"][start:end] = [0.0] * size
    stats["std"][start:end] = [1.0] * size


def compute_datasets_stats(
    datasets: Sequence[Any],
    *,
    episode_counts: Sequence[int],
    seed: int,
    include_quantiles: bool = False,
    action_override_slices: Sequence[tuple[int, int]] = (),
    num_workers: int = 0,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Combine centered state/action moments from compatible RGB-D datasets.

    Raw means and standard deviations are retained separately from the final
    values used for normalization. Explicit action slices are applied to the
    final action statistics after the built-in rotation handling. The second
    output holds the same statistics with ``action.absolute`` as the action, or
    is None when not every dataset stores it unselected.
    """

    if len(datasets) != len(episode_counts) or not datasets:
        raise ValueError("datasets and episode_counts must be non-empty and aligned.")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative.")
    if any(dataset.state_action_norm is not None for dataset in datasets):
        raise ValueError("Dataset normalization must be disabled while computing stats.")
    is_action_eef, converted_rot_type = _validate_dataset_contracts(datasets)
    absolute_action = is_action_eef and all(
        ACTION_ABSOLUTE in dataset.meta.features
        and ACTION_ABSOLUTE not in dataset.select_action_keys
        for dataset in datasets
    )

    state_acc = VectorStatsAccumulator("state", keep_values=include_quantiles)
    action_acc = VectorStatsAccumulator("action", keep_values=include_quantiles)
    absolute_acc = VectorStatsAccumulator(ACTION_ABSOLUTE, keep_values=include_quantiles)
    stats_dataset = StatsSampleDataset(datasets, seed=seed, absolute_action=absolute_action)
    total_frames = len(stats_dataset)
    loader_options: dict[str, Any] = {
        "batch_size": None,
        "collate_fn": _identity_collate,
        "num_workers": num_workers,
        "pin_memory": False,
    }
    if num_workers:
        loader_options.update(
            persistent_workers=True,
            prefetch_factor=2,
            worker_init_fn=_initialize_stats_worker,
        )
    loader = DataLoader(stats_dataset, **loader_options)
    progress = tqdm(total=total_frames, desc="Computing centered RGB-D stats", unit="frame")
    state_presence: bool | None = None

    for dataset_index, frame_index, states, actions, action_is_pad, absolute in loader:
        source = f"dataset {dataset_index}, frame {frame_index}"

        has_state = states is not None
        if state_presence is None:
            state_presence = has_state
        elif state_presence != has_state:
            raise ValueError(f"{source}: state presence is inconsistent across datasets.")
        if states is not None:
            state_acc.update(states.reshape(-1, states.shape[-1]), source=source)

        if action_is_pad.shape != actions.shape[:-1]:
            raise ValueError(
                f"{source}: expected actions [...,T,D] and action_is_pad [...,T], got "
                f"{actions.shape} and {action_is_pad.shape}."
            )
        # Arm-major samples fold their arms into the row axis.
        actions = actions.reshape(-1, actions.shape[-1])
        action_acc.update(actions[~action_is_pad.reshape(-1).astype(np.bool_)], source=source)
        if absolute is not None:
            absolute_acc.update(absolute, source=source)
        progress.update()
    progress.close()

    def finalize_action(acc: VectorStatsAccumulator) -> dict[str, list[float]]:
        raw_stats = acc.result()
        stats = _copy_stats(raw_stats)
        if is_action_eef and converted_rot_type in NON_NORMALIZED_ROTATIONS:
            _leave_rotation_unnormalized(stats, converted_rot_type)
        for start, end in action_override_slices:
            _override_stats_slice(stats, start, end, name="Action override")
        return _action_output(raw_stats, stats)

    state_raw_stats: dict[str, list[float]] | None = None
    state_stats: dict[str, list[float]] | None = None
    if state_acc.count:
        state_raw_stats = state_acc.result()
        state_stats = _copy_stats(state_raw_stats)

    if (
        is_action_eef
        and converted_rot_type in NON_NORMALIZED_ROTATIONS
        and state_stats is not None
    ):
        _leave_rotation_unnormalized(state_stats, converted_rot_type)

    output: dict[str, Any] = {
        **finalize_action(action_acc),
        "num_datasets": len(datasets),
        "num_episodes": sum(episode_counts),
        "num_episodes_by_dataset": list(episode_counts),
        "num_frames": total_frames,
        "num_action_samples": action_acc.count,
        "stats_seed": seed,
    }
    if state_raw_stats is not None and state_stats is not None:
        output.update(
            {
                **{
                    f"state_{key}": value
                    for key, value in state_raw_stats.items()
                    if key not in {"mean", "std"}
                },
                "state_raw_mean": state_raw_stats["mean"],
                "state_raw_std": state_raw_stats["std"],
                "state_mean": state_stats["mean"],
                "state_std": state_stats["std"],
            }
        )
        output["num_state_samples"] = state_acc.count
    absolute_output = None
    if absolute_action:
        absolute_output = {
            **output,
            **finalize_action(absolute_acc),
            "num_action_samples": absolute_acc.count,
        }
    return output, absolute_output


def prepare_stats(
    data_config_path: Path,
    output_file: Path,
    episode_fraction: float = 1.0,
    seed: int = 0,
    include_quantiles: bool = False,
    num_workers: int = 0,
    dataset_workers: int | None = None,
    use_point_cache: bool = False,
    action_override_slices: Sequence[tuple[int, int]] = (),
) -> dict[str, Any]:
    """Load all datasets, compute combined statistics, and write JSON."""

    datasets, episode_counts = load_rgbd_datasets(
        data_config_path,
        episode_fraction=episode_fraction,
        seed=seed,
        dataset_workers=dataset_workers,
        use_point_cache=use_point_cache,
    )
    output, absolute_output = compute_datasets_stats(
        datasets,
        episode_counts=episode_counts,
        seed=seed,
        include_quantiles=include_quantiles,
        action_override_slices=action_override_slices,
        num_workers=num_workers,
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    absolute_file = output_file.with_name(f"{output_file.stem}_absolute{output_file.suffix}")
    for path, stats in ((output_file, output), (absolute_file, absolute_output)):
        if stats is None:
            continue
        stats["episode_fraction"] = episode_fraction
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(stats, stream, indent=2)
            stream.write("\n")
    if absolute_output is not None:
        print(f"Saved {ACTION_ABSOLUTE} stats to {absolute_file}.")
    return output


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute centered RGB-D state/action statistics from a data YAML."
    )
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--episode-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dataset-workers",
        type=int,
        default=None,
        help=(
            "Number of processes used to initialize datasets; defaults to "
            "DATASET_NUM_PROCESSES or 8."
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of worker processes used to load and reconstruct RGB-D frames.",
    )
    parser.add_argument(
        "--use-point-cache",
        action="store_true",
        help="Use point_cache_dir values from the data YAML; disabled by default.",
    )
    parser.add_argument(
        "--include-quantiles",
        action="store_true",
        help="Also compute q01/q10/q50/q90/q99; this keeps values in memory.",
    )
    parser.add_argument(
        "--action-override-slice",
        dest="action_override_slices",
        action="append",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help=(
            "Set the final action mean/std to 0/1 for the half-open slice "
            "[START, END); may be repeated."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    stats = prepare_stats(
        data_config_path=args.data_config,
        output_file=args.output_file,
        episode_fraction=args.episode_fraction,
        seed=args.seed,
        include_quantiles=args.include_quantiles,
        action_override_slices=[
            tuple(bounds) for bounds in (args.action_override_slices or [])
        ],
        num_workers=args.num_workers,
        dataset_workers=args.dataset_workers,
        use_point_cache=args.use_point_cache,
    )
    print(
        f"Saved stats from {stats['num_datasets']} datasets, {stats['num_episodes']} "
        f"episodes, and {stats['num_frames']} frames to {args.output_file}."
    )
