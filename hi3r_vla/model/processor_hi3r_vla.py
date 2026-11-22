"""Checkpoint-serializable RGB-D inference processor for Hi3R-VLA."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from easydict import EasyDict

from hi3r_vla.constants import (
    CAMERA_FROM_POINT,
    DEPTH_IMAGES,
    DEPTH_IS_VALID,
    INTRINSICS,
    RGB_IMAGES,
)
from hi3r_vla.data.robot.contract import RepoContract
from hi3r_vla.data.transforms.point_frame import (
    cap_points,
    center_point_frame,
    depth_validity,
    filter_frame_points,
)
from hi3r_vla.data.transforms.pointcloud import camera_from_point_frame, reconstruct_point_cloud
from hi3r_vla.data.transforms.rgbd import RGBDAugmentationConfig, augment_rgbd
from hi3r_vla.utils.rotation import convert_rotation
from hi3r_vla.utils.xyz_geometry import xyz_normalization_stats

from .configuration_hi3r_vla import Hi3RVLAConfig

LOGGER = logging.getLogger(__name__)


class Hi3RVLAProcessor:
    """Apply the saved per-repository contracts (``RepoContract``) to live observations.

    Observations are brought to the training geometry with the same functions
    the dataset uses (``transforms/point_frame.py``): views are resized to the
    contract's ``output_size`` with the intrinsics update, depth is validated
    against ``observation.camera_depth_range.<cam>`` (cameras without it keep
    every positive depth and are warned once), and the points are cropped,
    voxelized, outlier-filtered, capped and centered as in training.
    """

    processor_config_name = "processor_config.json"

    def __init__(
        self,
        config: Hi3RVLAConfig | None = None,
        repos: Mapping[str, RepoContract | Mapping[str, Any]] | None = None,
        **kwargs,
    ) -> None:
        self.config = config or Hi3RVLAConfig(**kwargs)
        self.repos: dict[str, RepoContract] = {
            repo_id: contract if isinstance(contract, RepoContract) else RepoContract.from_dict(contract)
            for repo_id, contract in (repos or {}).items()
        }
        self._warned_depth_range: set[tuple[str, str]] = set()

    def save_pretrained(self, save_directory: str | Path) -> None:
        """Save the model config together with the training dataset contracts."""

        output = Path(save_directory)
        output.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(output)
        with open(output / self.processor_config_name, "w", encoding="utf-8") as stream:
            json.dump(
                {
                    "processor_class": type(self).__name__,
                    "repos": {repo_id: contract.to_dict() for repo_id, contract in self.repos.items()},
                },
                stream,
                indent=2,
                sort_keys=True,
            )
            stream.write("\n")

    @classmethod
    def from_pretrained(cls, path: str | Path, **kwargs) -> "Hi3RVLAProcessor":
        """Load the processor contract written into a training checkpoint."""

        path = Path(path)
        processor_path = path / cls.processor_config_name
        if not processor_path.is_file():
            raise FileNotFoundError(
                f"Hi3R-VLA checkpoint {path} has no {cls.processor_config_name}. "
                "Evaluate a checkpoint saved by the Hi3R-VLA training entrypoint."
            )
        config = Hi3RVLAConfig.from_pretrained(path)
        with open(processor_path, encoding="utf-8") as stream:
            repos = json.load(stream)["repos"]
        return cls(config=config, repos=repos, **kwargs)

    def contract(self, repo_id: str | None) -> RepoContract:
        """The saved contract of ``repo_id`` (``/`` or ``.`` separated), or the first one."""

        if not repo_id:
            return next(iter(self.repos.values()))
        return self.repos[repo_id.replace("/", ".")]

    @staticmethod
    def _convert_state_rotation(state: np.ndarray, contract: RepoContract) -> np.ndarray:
        """Convert raw xyzw EEF state rotation to the checkpoint representation."""

        rotation_type = contract.converted_rot_type
        if not contract.is_action_eef or rotation_type == "quat":
            return state
        convert_kwargs = {"quat_order_src": "xyzw"}
        if rotation_type == "euler":
            convert_kwargs["euler_order_dst"] = "xyz"
        rotation = convert_rotation(state[..., 3:7], "quat", rotation_type, **convert_kwargs)
        return np.concatenate([state[..., :3], rotation, state[..., 7:]], axis=-1)

    @staticmethod
    def _convert_action_rotation_to_quat(action: np.ndarray, contract: RepoContract) -> np.ndarray:
        """Convert checkpoint EEF actions back to xyzw quaternions."""

        rotation_type = contract.converted_rot_type
        if not contract.is_action_eef or rotation_type == "quat":
            return action
        rotation_end = 6 if rotation_type == "euler" else 9
        convert_kwargs = {"quat_order_dst": "xyzw"}
        if rotation_type == "euler":
            convert_kwargs["euler_order_src"] = "xyz"
        quaternion = convert_rotation(action[..., 3:rotation_end], rotation_type, "quat", **convert_kwargs)
        return np.concatenate([action[..., :3], quaternion, action[..., rotation_end:]], axis=-1)

    @staticmethod
    def _camera_value(batch: Mapping, *keys: str):
        """First present key of a per-camera observation (batch values are lists, batch_size=1)."""
        for key in keys:
            value = batch.get(key)
            if value is not None:
                return value[0]
        raise KeyError(f"Observation batch has none of {keys}.")

    @staticmethod
    def _depth_tensor(value) -> torch.Tensor:
        """(H, W) float32 metric depth from (H, W), (H, W, 1) or (1, H, W) arrays."""
        depth = torch.as_tensor(np.asarray(value), dtype=torch.float32)
        if depth.ndim == 3:
            depth = depth[..., 0] if depth.shape[-1] == 1 else depth[0]
        return depth

    @staticmethod
    def _rgb_tensor(value) -> torch.Tensor:
        """Convert uint8 or normalized floating-point RGB to ``[3, H, W]``.

        Integer RGB observations use the camera convention ``[0, 255]`` and
        are scaled explicitly. Floating-point observations must already use
        the training convention ``[0, 1]``; inferring their scale from the
        maximum value can silently corrupt low-valued uint8 or malformed
        inputs.
        """
        array = np.array(value, copy=True)
        if array.dtype == np.uint8:
            rgb = torch.from_numpy(array).to(torch.float32) / 255.0
        elif np.issubdtype(array.dtype, np.floating):
            if not np.isfinite(array).all():
                raise ValueError("Floating-point RGB input contains NaN or Inf.")
            if array.size and (array.min() < 0 or array.max() > 1):
                raise ValueError(
                    "Floating-point RGB input must have values in [0, 1]."
                )
            rgb = torch.from_numpy(array).to(torch.float32)
        else:
            raise TypeError("RGB input must be uint8 or floating point.")

        if rgb.ndim == 3 and rgb.shape[-1] == 3:
            rgb = rgb.permute(2, 0, 1)
        if rgb.ndim != 3 or rgb.shape[0] != 3:
            raise ValueError("RGB input must have shape [H, W, 3] or [3, H, W].")
        return rgb

    def _camera_views(
        self, batch: Mapping, contract: RepoContract
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calibrated views ``(rgb [C,3,H,W], depth [C,H,W], depth_is_valid, intrinsics [C,3,3], camera_from_world [C,4,4])``.

        Two client namings are accepted per camera: ``observation.images.<cam>_image``
        + ``observation.depths.<cam>`` (RLBench rgbd_camera client) and the RGB-D
        dataset contract ``observation.images.<cam>`` + ``observation.images.<cam>_depth``.
        A camera without either depth key is RGB-only, as in training: zero depth,
        all invalid, identity geometry. Views are resized to the contract's
        ``output_size`` with the training transform.
        """

        rgb_images = torch.stack(
            [
                self._rgb_tensor(
                    self._camera_value(batch, f"observation.images.{role}_image", f"observation.images.{role}")
                )
                for role in contract.camera_roles
            ]
        )
        num_cameras = len(contract.camera_roles)
        depth_images = torch.zeros(num_cameras, *rgb_images.shape[-2:])
        intrinsics = torch.eye(3).repeat(num_cameras, 1, 1)
        camera_from_world = torch.eye(4).repeat(num_cameras, 1, 1)
        # Depth validity range per camera; (0, inf) without a client range, so only
        # 0 = no hit (RGB-D contract) is dropped. RGB-only rows never become valid.
        depth_range = torch.tensor([[0.0, float("inf")]]).repeat(num_cameras, 1)
        camera_has_depth = torch.zeros(num_cameras, dtype=torch.bool)
        for index, role in enumerate(contract.camera_roles):
            depth_keys = (f"observation.depths.{role}", f"observation.images.{role}_depth")
            if all(batch.get(key) is None for key in depth_keys):
                continue
            camera_has_depth[index] = True
            depth_images[index] = self._depth_tensor(self._camera_value(batch, *depth_keys))
            intrinsics[index] = torch.as_tensor(
                batch[f"observation.camera_intrinsics.{role}"][0], dtype=torch.float32
            )
            camera_from_world[index] = torch.as_tensor(
                batch[f"observation.camera_from_world.{role}"][0], dtype=torch.float32
            )
            client_range = batch.get(f"observation.camera_depth_range.{role}")
            if client_range is not None:
                depth_range[index] = torch.as_tensor(np.asarray(client_range[0], dtype=np.float32)).reshape(2)
            elif (contract.repo_id, role) not in self._warned_depth_range:
                self._warned_depth_range.add((contract.repo_id, role))
                LOGGER.warning(
                    "%s: no observation.camera_depth_range.%s; training filtered depth by the "
                    "dataset's [near, far] range, inference keeps every positive depth.",
                    contract.repo_id, role,
                )
        depth_is_valid = depth_validity(depth_images, depth_range, camera_has_depth)
        depth_is_valid &= depth_images > 0
        # The training resize (no crop, no color jitter, no depth noise), which
        # also updates the intrinsics and re-applies the depth range.
        rgb_images, depth_images, depth_is_valid, intrinsics, _ = augment_rgbd(
            rgb_images, depth_images, depth_is_valid, intrinsics, depth_range,
            RGBDAugmentationConfig(output_size=contract.point_frame.output_size, color_operations=()),
        )
        return rgb_images, depth_images, depth_is_valid, intrinsics, camera_from_world

    def _prepare_robot_inputs(
        self,
        batch: Mapping,
        points_workspace: Mapping | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[dict[str, Any], np.ndarray, RepoContract]:
        tasks = batch["task"]
        assert len(tasks) == 1, "Hi3R-VLA inference only supports batch_size=1."

        repo_ids = batch.get("repo_id")
        contract = self.contract(repo_ids[0] if repo_ids else None)
        repo_id = contract.repo_id
        data_contract = contract.data_contract
        if data_contract and data_contract.get("reference_frame") == "robot_base_per_frame":
            if "observation.base_from_world" in batch:
                raise ValueError("This checkpoint expects cameras already in the robot base frame.")
            state_shape = np.asarray(batch["observation.state"][0]).shape
            if contract.select_state_keys and state_shape != (data_contract["state_dim"],):
                raise ValueError(
                    f"Observation state {state_shape} does not match the checkpoint's compact "
                    f"data contract state_dim={data_contract['state_dim']}."
                )
        if self.config.ptv3_in_channels != 6:
            raise ValueError(
                f"{repo_id}: Hi3R-VLA requires six-channel XYZRGB points "
                f"but the model expects {self.config.ptv3_in_channels}."
            )
        rgb_images, depth_images, depth_is_valid, intrinsics, camera_from_world = self._camera_views(
            batch, contract
        )
        points = reconstruct_point_cloud(rgb_images, depth_images, depth_is_valid, intrinsics, camera_from_world)
        # Request overrides are recorded with evaluation rollouts; absent means checkpoint behavior.
        point_frame = contract.point_frame
        if points_workspace is not None:
            point_frame = replace(point_frame, points_workspace=points_workspace)
        outlier_override = batch.get("point_radius_outlier_removal", [False])[0]
        points = filter_frame_points(points, point_frame, outlier_override)
        (points,) = cap_points(points, point_frame.max_npoints, generator=generator)
        points, point_from_world = center_point_frame(points)
        point_center = -point_from_world[:3, 3]

        state = None
        if contract.select_state_keys:
            state = np.concatenate(
                [np.asarray(batch[key][0]) for key in contract.select_state_keys], axis=-1
            )
            if contract.arm_layout is not None:
                # Arm-major [A, D_arm]: every arm's pose sits at [0:7].
                state = contract.arm_layout.split(state)
            if contract.is_action_eef:
                state[..., :3] -= point_center.numpy()
            state = self._convert_state_rotation(state, contract)
            norm_info = contract.state_action_norm
            if norm_info is not None:
                state = (state - np.asarray(norm_info["state_mean"])) / np.asarray(
                    norm_info["state_std"]
                )
            state = torch.as_tensor(state, dtype=torch.float32)
            # [1, max_state_dim] for single-vector datasets, [1, A, max_state_dim] per arm.
            padded_state = torch.zeros(*state.shape[:-1], self.config.max_state_dim)
            padded_state[..., : state.shape[-1]] = state
            state = padded_state[None]

        model_action_dim = contract.action_dim + (3 if contract.prepend_next_state_xyz else 0)
        if model_action_dim > self.config.max_action_dim:
            raise ValueError(
                f"Action width {model_action_dim} exceeds max_action_dim={self.config.max_action_dim}."
            )
        packed = {
            "points": points,
            "npoints_in_batch": torch.tensor([points.shape[0]], dtype=torch.long),
            "instruction": tasks,
            "valid_action_dim": torch.tensor([model_action_dim], dtype=torch.long),
        }
        if state is not None:
            packed["states"] = state
        if contract.arm_layout is not None:
            packed["arm_ids"] = torch.tensor([contract.arm_layout.arm_ids], dtype=torch.long)
            packed["num_arms"] = torch.tensor([contract.arm_layout.num_arms], dtype=torch.long)
        if self.config.uses_xyz_normalization:
            if contract.action_dim < 3:
                raise ValueError("Spatial encoding requires three valid action components for xyz.")
            if contract.select_state_keys and self.config.use_robot_state and contract.state_dim < 3:
                raise ValueError("Spatial encoding requires three valid state components for xyz.")
            stats = xyz_normalization_stats(
                contract.state_action_norm,
                is_action_eef=contract.is_action_eef,
                is_delta_action=contract.is_delta_action,
                include_state=self.config.use_robot_state and state is not None,
                prepend_next_state_xyz=contract.prepend_next_state_xyz,
            )
            packed.update({key: value[None] for key, value in stats.items()})
        if self.config.uses_visual_trunk:
            packed.update(
                {
                    RGB_IMAGES: rgb_images,
                    DEPTH_IMAGES: depth_images,
                    DEPTH_IS_VALID: depth_is_valid,
                    INTRINSICS: intrinsics,
                    CAMERA_FROM_POINT: camera_from_point_frame(camera_from_world, point_from_world),
                    "ncameras_in_batch": torch.tensor([len(contract.camera_roles)], dtype=torch.long),
                }
            )
        return packed, point_center.numpy(), contract

    @torch.no_grad()
    def select_action(
        self,
        model,
        batch: Mapping,
        points_workspace: Mapping | None = None,
        action_noise_seed: int | None = None,
        **_: Any,
    ) -> EasyDict:
        """Sample one action chunk from a calibrated RGB-D observation.

        ``action [1,T,D]`` is in the dataset's own vector layout: per-arm
        predictions of an arm-major dataset are merged back (``arm_layout``).
        """

        # ``action_noise_seed`` makes the request deterministic: it seeds the point
        # subsampling (CPU) and the flow noise (model device).
        packed, point_center, contract = self._prepare_robot_inputs(
            batch,
            points_workspace=points_workspace,
            generator=(
                None if action_noise_seed is None
                else torch.Generator().manual_seed(action_noise_seed)
            ),
        )
        inputs = {
            key: value.to(model.device) if isinstance(value, torch.Tensor) else value
            for key, value in packed.items()
        }
        if action_noise_seed is not None:
            inputs["action_noise_generator"] = torch.Generator(device=model.device).manual_seed(action_noise_seed)
        # Preserve float32 camera geometry while matching mixed-precision model
        # weights at linear and convolution boundaries.
        with torch.autocast(
            device_type=model.device.type,
            dtype=model.dtype,
            enabled=model.dtype in (torch.float16, torch.bfloat16),
        ):
            model_output = model(**inputs)
            sampled_actions = model_output.actions
        # The xyz prefix participates in every flow step, but is not executed.
        action_offset = 3 if contract.prepend_next_state_xyz else 0
        # Arm-major [A,T,D]; a single-vector dataset occupies arm slot 0 only.
        actions = (
            sampled_actions[0, :, :, action_offset:action_offset + contract.action_dim]
            .detach()
            .cpu()
            .float()
            .numpy()
        )
        norm_info = contract.state_action_norm
        if norm_info is not None:
            actions = actions * np.asarray(norm_info["action_std"]) + np.asarray(
                norm_info["action_mean"]
            )
        actions = self._convert_action_rotation_to_quat(actions, contract)
        if contract.is_action_eef and not contract.is_delta_action:
            actions[..., :3] += point_center
        actions = actions[0] if contract.arm_layout is None else contract.arm_layout.merge(actions)
        return EasyDict({"action": actions[None]})


__all__ = ["Hi3RVLAProcessor"]
