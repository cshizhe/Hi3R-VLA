"""Batch collation for Hi3R-VLA RGB-D samples."""

import torch

from hi3r_vla.constants import (
    CAMERA_FROM_POINT,
    INTRINSICS,
    POINT_VISIBILITY,
    RGB_IMAGES,
)


class Hi3RVLADataCollator:
    """Batch Hi3R-VLA samples.

    Concatenate point clouds and, for image-conditioned variants, camera tensors.
    Packed counts recover the original samples. State and action vectors are
    right-padded to the widths saved in the model config; ``valid_action_dim``
    retains each sample's unpadded action width. With ``max_num_arms == 1`` the
    robot tensors keep the single-vector layout ``actions [B,T,D]``,
    ``action_is_pad [B,T]``, ``states [B,S]``. With ``max_num_arms > 1`` they are
    arm-major: a sample's ``[T,D]`` actions become arm slot 0 and ``[A,T,D]``
    samples (``arm_ids [A]``) keep their slots; the arm axis is padded to
    ``max_num_arms`` with zeros, ``action_is_pad=True`` and ``arm_ids=0``, giving
    ``actions [B,A,T,D]``, ``action_is_pad [B,A,T]``, ``states [B,A,S]``,
    ``arm_ids [B,A]`` and ``num_arms [B]``. The per-episode ``is_success`` flag
    is stacked to ``[B]`` when the samples carry it.
    """

    # Image-injection inputs: images, geometry, and the dataset's precomputed
    # per-point camera visibility (no depth images at training time).
    _camera_tensor_keys = (
        RGB_IMAGES,
        INTRINSICS,
        CAMERA_FROM_POINT,
    )

    def __init__(
        self,
        *,
        max_state_dim: int,
        max_action_dim: int,
        max_num_arms: int = 1,
        include_camera_inputs: bool = True,
        include_xyz_normalization: bool = False,
    ) -> None:
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.max_num_arms = max_num_arms
        self.include_camera_inputs = include_camera_inputs
        self.include_xyz_normalization = include_xyz_normalization

    @staticmethod
    def _pad_last_dim(value: torch.Tensor, target_dim: int) -> torch.Tensor:
        padded = value.new_zeros(*value.shape[:-1], target_dim)
        padded[..., : value.shape[-1]] = value
        return padded

    def _pad_arms(self, value: torch.Tensor, fill) -> torch.Tensor:
        """Pad the leading arm axis of ``[A,...]`` to ``max_num_arms`` with ``fill``."""

        if value.shape[0] > self.max_num_arms:
            raise ValueError(f"A sample has {value.shape[0]} arms but max_num_arms={self.max_num_arms}.")
        padded = value.new_full((self.max_num_arms, *value.shape[1:]), fill)
        padded[: value.shape[0]] = value
        return padded

    def _arm_major(self, examples: list[dict]) -> dict:
        """Arm-major robot tensors; single-vector samples become arm slot 0."""

        actions, is_pad, arm_ids, states = [], [], [], []
        for example in examples:
            action = example["actions"]
            if action.ndim == 2:
                action, pad = action[None], example["action_is_pad"][None]
                ids = torch.zeros(1, dtype=torch.long)
                state = example["states"][None] if "states" in example else None
            else:
                pad, ids = example["action_is_pad"], example["arm_ids"]
                state = example.get("states")
            actions.append(self._pad_arms(self._pad_last_dim(action, self.max_action_dim), 0))
            is_pad.append(self._pad_arms(pad.to(torch.bool), True))
            arm_ids.append(self._pad_arms(ids, 0))
            if state is not None:
                states.append(self._pad_arms(self._pad_last_dim(state, self.max_state_dim), 0))
        batch = {
            "actions": torch.stack(actions),
            "action_is_pad": torch.stack(is_pad),
            "arm_ids": torch.stack(arm_ids),
            "num_arms": torch.tensor(
                [example["actions"].shape[0] if example["actions"].ndim == 3 else 1 for example in examples],
                dtype=torch.long,
            ),
        }
        if states:
            batch["states"] = torch.stack(states)
        return batch

    def __call__(self, examples: list[dict]) -> dict:
        if not examples:
            raise ValueError("Cannot collate an empty Hi3R-VLA batch.")

        point_counts = torch.tensor(
            [int(example["points"].shape[0]) for example in examples],
            dtype=torch.long,
        )
        valid_action_dim = torch.tensor(
            [example["actions"].shape[-1] for example in examples],
            dtype=torch.long,
        )
        has_states = ["states" in example for example in examples]
        if any(has_states) and not all(has_states):
            raise ValueError("states must be present in either every sample or none.")
        if self.max_num_arms > 1:
            robot = self._arm_major(examples)
        else:
            if any(example["actions"].ndim != 2 for example in examples):
                raise ValueError("Arm-major samples need max_num_arms > 1 in the model config.")
            robot = {
                "actions": torch.stack(
                    [self._pad_last_dim(example["actions"], self.max_action_dim) for example in examples]
                ),
                "action_is_pad": torch.stack(
                    [example["action_is_pad"] for example in examples]
                ).to(torch.bool),
            }
            if all(has_states):
                robot["states"] = torch.stack(
                    [self._pad_last_dim(example["states"], self.max_state_dim) for example in examples]
                )

        batch = {
            "points": torch.cat([example["points"] for example in examples]),
            "npoints_in_batch": point_counts,
            "instruction": [example["instruction"] for example in examples],
            **robot,
            "valid_action_dim": valid_action_dim,
        }
        if self.include_camera_inputs:
            missing = [
                key
                for key in (*self._camera_tensor_keys, POINT_VISIBILITY)
                if key not in examples[0]
            ]
            if missing:
                raise ValueError(
                    f"Image injection needs {missing} in every sample; call "
                    "LeRobotRGBDDataset.enable_camera_inputs on the training datasets."
                )
            batch.update(
                {
                    key: torch.cat([example[key] for example in examples], dim=0)
                    for key in self._camera_tensor_keys
                }
            )
            # [N_b, C_b] per sample -> point-major, camera-fastest pair order.
            batch[POINT_VISIBILITY] = torch.cat(
                [example[POINT_VISIBILITY].reshape(-1) for example in examples]
            ).to(torch.bool)
            batch["ncameras_in_batch"] = torch.tensor(
                [int(example[RGB_IMAGES].shape[0]) for example in examples],
                dtype=torch.long,
            )
        if self.include_xyz_normalization:
            prefixes = ("action", "state") if "state_xyz_mean" in examples[0] else ("action",)
            for prefix in prefixes:
                for suffix in ("mean", "std"):
                    key = f"{prefix}_xyz_{suffix}"
                    batch[key] = torch.stack([example[key] for example in examples])
        if "is_success" in examples[0]:
            batch["is_success"] = torch.stack(
                [example["is_success"] for example in examples]
            ).to(torch.bool)
        return batch
