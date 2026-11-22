"""Deterministic Euler sampling for the Hi3R-VLA flow field."""

from __future__ import annotations

import torch
from torch import Tensor

from hi3r_vla.utils.xyz_geometry import XYZNormalization

from .flow_matching import mask_invalid_action_dimensions


@torch.no_grad()
def euler_flow_sample(
    denoiser,
    shape: tuple[int, int, int, int],
    *,
    point_pyramid,
    text_memory: Tensor,
    text_is_pad: Tensor,
    states: Tensor | None = None,
    arm_ids: Tensor | None = None,
    num_arms: Tensor | None = None,
    xyz_normalization: XYZNormalization | None = None,
    valid_action_dim: Tensor,
    num_steps: int = 10,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Integrate the flow from noise to an action chunk ``shape=[B,A,T,D]``."""

    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    if device is None:
        device = text_memory.device
    if dtype is None:
        dtype = text_memory.dtype
    actions = torch.randn(shape, device=device, dtype=dtype, generator=generator)
    actions = mask_invalid_action_dimensions(actions, valid_action_dim)
    step = 1.0 / num_steps
    conditioning = denoiser.prepare_conditioning(text_memory, text_is_pad, point_pyramid)
    for index in range(num_steps):
        time = torch.full((shape[0],), index / num_steps, device=device, dtype=dtype)
        velocity = denoiser(
            actions,
            time,
            conditioning,
            states=states,
            arm_ids=arm_ids,
            num_arms=num_arms,
            xyz_normalization=xyz_normalization,
        )
        actions = actions + step * velocity
        actions = mask_invalid_action_dimensions(actions, valid_action_dim)
    return actions


__all__ = ["euler_flow_sample"]
