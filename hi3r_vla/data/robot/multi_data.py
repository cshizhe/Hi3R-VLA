import bisect
import json
import multiprocessing
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

import torch
from lerobot.constants import ACTION, HF_LEROBOT_HOME
from lerobot.datasets.lerobot_dataset import (
    LeRobotDatasetMetadata,
    MultiLeRobotDataset as BaseMultiLeRobotDataset,
)
from torch.utils.data import ConcatDataset
from tqdm import tqdm

from hi3r_vla.data.robot.contract import RepoContract
from hi3r_vla.data.robot import data_rgbd  # noqa: F401 (registers the RGB-D dataset classes)
from hi3r_vla.data.robot.registry import get_robot_dataset_class
from hi3r_vla.data.schema import LerobotConfig


class MultiLeRobotDataset(BaseMultiLeRobotDataset):
    """A dataset consisting of multiple underlying `LeRobotDataset`.
    The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
    structure of `LeRobotDataset`.
    """

    def __init__(
        self,
        data_configs: list[LerobotConfig],
        image_transforms: Callable | None = None,
        download_videos: bool = True,
        video_backend: str | None = None,
        chunk_size: int = 32,
        max_state_dim: int = 64,
        **kwargs: Any,
    ):
        self.data_configs = data_configs
        self.chunk_size = chunk_size
        self.max_state_dim = max_state_dim
        self.disabled_features = set()

        datasets = self.load_datasets(
            image_transforms=image_transforms,
            download_videos=download_videos,
            video_backend=video_backend,
            chunk_size=chunk_size,
        )
        self._datasets = datasets
        self.repo_ids = [ds.repo_id for ds in self._datasets]
        print(f"successfully load dataset {len(self.repo_ids)}/{len(data_configs)}:\n{self.repo_ids} ")

        self.image_transforms = image_transforms
        self.build_repo_index()

    def load_datasets(
        self,
        image_transforms: Callable | None,
        download_videos: bool,
        video_backend: str | None,
        chunk_size: int,
    ):
        num_processes = min(int(os.environ.get("DATASET_NUM_PROCESSES", 8)), len(self.data_configs))
        print(f"* load {len(self.data_configs)} lerobot datasets with {num_processes} processes ...")
        fn = partial(
            load_single_lerobot_dataset,
            data_configs=self.data_configs,
            image_transforms=image_transforms,
            download_videos=download_videos,
            video_backend=video_backend,
            chunk_size=chunk_size,
        )

        indices = range(len(self.data_configs))
        if num_processes <= 1:
            return list(
                tqdm(
                    (fn(idx) for idx in indices),
                    total=len(self.data_configs),
                    desc="Loading lerobot datasets",
                )
            )

        with multiprocessing.Pool(processes=num_processes) as pool:
            return list(
                tqdm(
                    pool.imap(fn, indices),
                    total=len(self.data_configs),
                    desc="Loading lerobot datasets",
                )
            )

    def build_repo_index(self):
        self._repo_ids_index = {repo_id: i for i, repo_id in enumerate(self.repo_ids)}
        self.cumulative_sizes = ConcatDataset.cumsum(self._datasets)

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")

        # A failed sample (empty workspace crop, corrupt video, ...) is reported and resampled.
        max_retries = 10
        last_error = None
        for attempt in range(max_retries + 1):
            dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
            if dataset_idx == 0:
                sample_idx = idx
            else:
                sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
            try:
                dataset = self._datasets[dataset_idx]
                return dataset[sample_idx]
            except Exception as e:
                last_error = e
                print(
                    f"[warn] cannot load {self.repo_ids[dataset_idx]} sample_idx {sample_idx} "
                    f"(attempt {attempt + 1}/{max_retries + 1}); resampling: "
                    f"{type(e).__name__}: {e}"
                )
                if attempt == max_retries:
                    break
                idx = np.random.randint(len(self))

        raise RuntimeError(f"Failed to load a sample after {max_retries + 1} attempts.") from last_error

    @property
    def repo_contracts(self) -> dict[str, RepoContract]:
        """Hi3R-VLA per-repository contracts (RGB-D datasets only), keyed by ``repo_id``."""

        datasets_by_repo = {dataset.repo_id: dataset for dataset in self._datasets}
        contracts = {}
        for data_config in self.data_configs:
            dataset = datasets_by_repo[data_config.repo_id]
            repo_id = data_config.repo_id.replace("/", ".")
            arm_layout = getattr(dataset, "arm_layout", None)
            if arm_layout is not None:
                state_dim = action_dim = dataset.arm_vector_dim
            else:
                state_dim = sum(dataset.meta.features[key]["shape"][0] for key in dataset.select_state_keys)
                action_dim = sum(dataset.meta.features[key]["shape"][0] for key in dataset.select_action_keys)
            norm = None
            if data_config.state_action_norm_file is not None:
                with open(data_config.state_action_norm_file) as stream:
                    norm = json.load(stream)
            contracts[repo_id] = RepoContract(
                repo_id=repo_id,
                select_video_keys=list(dataset.select_video_keys),
                camera_roles=list(dataset.camera_roles),
                select_state_keys=list(dataset.select_state_keys),
                select_action_keys=list(dataset.select_action_keys),
                state_dim=int(state_dim),
                action_dim=int(action_dim),
                is_action_eef=bool(data_config.is_action_eef),
                is_delta_action=bool(data_config.is_delta_action),
                prepend_next_state_xyz=bool(dataset.prepend_next_state_xyz),
                converted_rot_type=data_config.converted_rot_type or "quat",
                point_frame=dataset.point_frame,
                state_action_norm=norm,
                arm_layout=arm_layout,
                data_contract=dataset.meta.info.get("pointact_data_contract"),
            )
        return contracts


def load_single_lerobot_dataset(
    idx,
    data_configs: list[LerobotConfig],
    image_transforms: Callable | None = None,
    download_videos: bool = True,
    video_backend: str | None = None,
    chunk_size: int = 32,
):
    """load a single lerobot dataset"""
    data_config = data_configs[idx]
    data_path = Path(data_config.root or HF_LEROBOT_HOME) / data_config.repo_id
    meta = LeRobotDatasetMetadata(data_config.repo_id, data_path)
    select_action_keys = data_config.select_action_keys or [
        k for k in meta.features if k.startswith(ACTION)
    ]
    delta_timestamps = {k: [i / meta.fps for i in range(0, chunk_size)] for k in select_action_keys}

    dataset_args = {}
    for arg_key, arg_value in data_config.__dict__.items():
        if arg_key != 'class_name':
            dataset_args[arg_key] = arg_value
    dataset_args.update({
        "root": data_path,
        "image_transforms": image_transforms,
        "delta_timestamps": delta_timestamps,
        "download_videos": download_videos,
        "video_backend": video_backend,
    })

    dataset_cls = get_robot_dataset_class(data_config.class_name)
    return dataset_cls(**dataset_args)
