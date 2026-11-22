"""Affine metadata for recovering point-frame xyz from normalized robot inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor


def xyz_normalization_stats(
    norm: Mapping | None,
    *,
    is_action_eef: bool,
    is_delta_action: bool,
    include_state: bool,
    prepend_next_state_xyz: bool = False,
) -> dict[str, Tensor]:
    """Extract per-dataset ``[3]`` affines for absolute EEF query positions.

    Statistics invert normalization after frame augmentation and centering,
    not the original world/base-frame transform. No normalization means an
    explicit identity affine. Incomplete statistics are rejected in spatial encoding modes.
    A next-state xyz prefix uses state statistics independently of state tokens.
    """

    if not is_action_eef or (is_delta_action and not prepend_next_state_xyz):
        raise ValueError("Spatial encoding requires absolute EEF xyz or a next-state xyz prefix on delta actions.")
    result = {}
    for prefix in (("action", "state") if include_state else ("action",)):
        for suffix in ("mean", "std"):
            norm_prefix = "state" if prefix == "action" and prepend_next_state_xyz else prefix
            key = f"{norm_prefix}_{suffix}"
            if norm is None:
                value = torch.zeros(3) if suffix == "mean" else torch.ones(3)
            else:
                if key not in norm:
                    raise ValueError(f"Spatial encoding requires normalization statistic {key}.")
                value = torch.as_tensor(norm[key], dtype=torch.float32).squeeze()
                if value.ndim != 1 or value.numel() < 3:
                    raise ValueError(f"{key} must contain per-component statistics including xyz.")
                value = value[:3].clone()
            if not torch.isfinite(value).all() or (suffix == "std" and (value <= 0).any()):
                raise ValueError(f"{key} must be finite, with strictly positive standard deviations.")
            result[f"{prefix}_xyz_{suffix}"] = value
    return result


@dataclass(frozen=True)
class XYZNormalization:
    """Per-sample ``[B,3]`` affine tensors supplied by a collator or processor."""

    action_xyz_mean: Tensor
    action_xyz_std: Tensor
    state_xyz_mean: Tensor | None = None
    state_xyz_std: Tensor | None = None

    def denormalize(self, value: Tensor, prefix: str) -> Tensor:
        """Recover xyz, broadcasting over an optional action-horizon axis."""

        mean = getattr(self, f"{prefix}_xyz_mean")
        std = getattr(self, f"{prefix}_xyz_std")
        if mean is None or std is None:
            raise ValueError(f"Spatial encoding requires {prefix} xyz normalization metadata.")
        if mean.shape != (value.shape[0], 3) or std.shape != mean.shape or value.shape[-1] < 3:
            raise ValueError(f"{prefix} xyz affines must have shape [B,3] and inputs need xyz.")
        if value.ndim == 3:
            mean, std = mean[:, None], std[:, None]
        return value[..., :3].float() * std.float() + mean.float()
