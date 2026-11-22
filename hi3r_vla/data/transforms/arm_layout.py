"""Per-arm split of robot state/action vectors (arm-major layout).

A robot vector stores every arm's pose and hand values in one row. ``ArmLayout``
names, per arm, the raw half-open slices that form that arm's own vector
``[xyz, quat, ...]`` so that models see one vector per arm with the EEF pose at
``[0:7]``. Arm slot 0 is the only slot of a single-arm robot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ArmLayout:
    """Raw slices of every arm in a robot vector of width ``raw_dim``.

    ``slices[a]`` lists the half-open ``(start, end)`` raw slices concatenated
    into arm ``a``'s vector; every arm has the same width ``arm_dim``.
    ``arm_ids[a]`` is the arm-embedding index of slot ``a``.
    """

    arm_ids: tuple[int, ...]
    slices: tuple[tuple[tuple[int, int], ...], ...]
    raw_dim: int

    def __post_init__(self) -> None:
        widths = {sum(end - start for start, end in arm) for arm in self.slices}
        if len(self.arm_ids) != len(self.slices) or len(widths) != 1:
            raise ValueError("Every arm needs one id and the same vector width.")

    @property
    def num_arms(self) -> int:
        return len(self.arm_ids)

    @property
    def arm_dim(self) -> int:
        """Raw width of one arm's vector."""

        return sum(end - start for start, end in self.slices[0])

    def _indices(self) -> list[list[int]]:
        return [
            [index for start, end in arm for index in range(start, end)]
            for arm in self.slices
        ]

    def split(self, vector):
        """``[..., raw_dim]`` -> ``[A, ..., arm_dim]`` (torch or NumPy)."""

        parts = [vector[..., indices] for indices in self._indices()]
        return torch.stack(parts) if isinstance(vector, torch.Tensor) else np.stack(parts)

    def merge(self, per_arm):
        """``[A, ..., arm_dim]`` -> ``[..., raw_dim]``, the inverse of ``split``."""

        shape = (*per_arm.shape[1:-1], self.raw_dim)
        merged = (
            per_arm.new_zeros(shape)
            if isinstance(per_arm, torch.Tensor)
            else np.zeros(shape, dtype=per_arm.dtype)
        )
        for arm, indices in zip(per_arm, self._indices(), strict=True):
            merged[..., indices] = arm
        return merged

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_ids": list(self.arm_ids),
            "slices": [[list(item) for item in arm] for arm in self.slices],
            "raw_dim": self.raw_dim,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ArmLayout":
        return cls(
            arm_ids=tuple(int(item) for item in value["arm_ids"]),
            slices=tuple(
                tuple((int(start), int(end)) for start, end in arm) for arm in value["slices"]
            ),
            raw_dim=int(value["raw_dim"]),
        )


# DexJoCo: single-arm ``[tcp7, hand16]``; bimanual ``[right7, left7, right16, left16]``
# with arm 0 = right and arm 1 = left (``hi3r_vla.robot_envs.dexjoco_utils.actions``).
DEXJOCO_SINGLE_ARM = ArmLayout(arm_ids=(0,), slices=(((0, 23),),), raw_dim=23)
DEXJOCO_BIMANUAL = ArmLayout(
    arm_ids=(0, 1), slices=(((0, 7), (14, 30)), ((7, 14), (30, 46))), raw_dim=46
)


def dexjoco_arm_layout(raw_dim: int) -> ArmLayout:
    """DexJoCo layout from the raw state/action width (23 or 46)."""

    layouts = {layout.raw_dim: layout for layout in (DEXJOCO_SINGLE_ARM, DEXJOCO_BIMANUAL)}
    if raw_dim not in layouts:
        raise ValueError(f"DexJoCo vectors are 23-D or 46-D, got {raw_dim}.")
    return layouts[raw_dim]


# RoboTwin 2.0 (Aloha-AgileX): ``[left14, right14]``, per arm ``[xyz, xyzw, gripper, joint0..5]``.
# Slot 0 is the left arm (upstream order); the ids keep DexJoCo's convention id 0 = right, id 1 = left.
ROBOTWIN2_BIMANUAL = ArmLayout(arm_ids=(1, 0), slices=(((0, 14),), ((14, 28),)), raw_dim=28)


def robotwin2_arm_layout(raw_dim: int) -> ArmLayout:
    """RoboTwin 2.0 layout from the raw state/action width (28)."""

    if raw_dim != ROBOTWIN2_BIMANUAL.raw_dim:
        raise ValueError(f"RoboTwin 2.0 vectors are 28-D, got {raw_dim}.")
    return ROBOTWIN2_BIMANUAL


# DexSuite (single Franka): ``[tcp xyz, xyzw, gripper]`` with 16 Allegro joint angles (23-D), 2 UMI
# (9-D) or 1 Robotiq (8-D) gripper values (``hi3r_vla.robot_envs.dexsuite_utils.tasks``); arm slot 0, id 0.
DEXSUITE_RAW_DIMS = (23, 9, 8)


def dexsuite_arm_layout(raw_dim: int) -> ArmLayout:
    """DexSuite single-arm layout from the raw state/action width (23, 9 or 8)."""

    if raw_dim not in DEXSUITE_RAW_DIMS:
        raise ValueError(f"DexSuite vectors are 23-, 9- or 8-D, got {raw_dim}.")
    return ArmLayout(arm_ids=(0,), slices=(((0, raw_dim),),), raw_dim=raw_dim)


__all__ = ["ArmLayout", "DEXJOCO_BIMANUAL", "DEXJOCO_SINGLE_ARM", "DEXSUITE_RAW_DIMS", "ROBOTWIN2_BIMANUAL",
           "dexjoco_arm_layout", "dexsuite_arm_layout", "robotwin2_arm_layout"]
