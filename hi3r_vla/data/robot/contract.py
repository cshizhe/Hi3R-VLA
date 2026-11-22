"""Per-repository contract saved with a Hi3R-VLA checkpoint."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from hi3r_vla.data.transforms.arm_layout import ArmLayout
from hi3r_vla.data.transforms.point_frame import PointFrameConfig


@dataclass(frozen=True)
class RepoContract:
    """Everything the inference processor needs to replay one repository's training inputs.

    ``repo_id`` uses ``.`` in place of ``/``. ``camera_roles`` are the camera
    names of ``select_video_keys`` in order (``observation.images.<role>``).
    ``state_dim``/``action_dim`` are the vector widths after rotation
    conversion; with an ``arm_layout`` they are the per-arm widths of the
    arm-major tensors. ``state_action_norm`` is the raw normalization JSON
    (``state_mean/std``, ``action_mean/std`` as lists) or ``None``;
    ``data_contract`` is the dataset's ``pointact_data_contract`` metadata.
    """

    repo_id: str
    select_video_keys: list[str]
    camera_roles: list[str]
    select_state_keys: list[str]
    select_action_keys: list[str]
    state_dim: int
    action_dim: int
    is_action_eef: bool
    is_delta_action: bool
    prepend_next_state_xyz: bool
    converted_rot_type: str
    point_frame: PointFrameConfig
    state_action_norm: dict[str, Any] | None = None
    arm_layout: ArmLayout | None = None
    data_contract: dict[str, Any] | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        value = {name: getattr(self, name) for name in self.__dataclass_fields__}
        value["point_frame"] = self.point_frame.to_dict()
        value["arm_layout"] = None if self.arm_layout is None else self.arm_layout.to_dict()
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RepoContract":
        value = dict(value)
        value["point_frame"] = PointFrameConfig.from_dict(value["point_frame"])
        if value.get("arm_layout") is not None:
            value["arm_layout"] = ArmLayout.from_dict(value["arm_layout"])
        return cls(**value)


__all__ = ["RepoContract"]
