"""Velocity flow-matching target and loss for Hi3R-VLA."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FlowMatchingBatch:
    """A noisy action sample and its target velocity."""

    noisy_actions: Tensor
    time: Tensor
    velocity: Tensor


def _per_sample(value: Tensor, reference: Tensor) -> Tensor:
    """Reshape ``[B]`` to broadcast over the trailing axes of ``reference``."""

    return value.reshape(-1, *([1] * (reference.ndim - 1)))


def mask_invalid_action_dimensions(
    actions: Tensor, valid_action_dim: Tensor
) -> Tensor:
    """Zero invalid suffix dimensions in ``actions [B,...,D]``.

    ``valid_action_dim [B]`` gives the valid leading width for each sample.
    """

    dimensions = torch.arange(actions.shape[-1], device=actions.device)
    valid = dimensions < _per_sample(valid_action_dim, actions)
    return actions.masked_fill(~valid, 0)


def sample_flow_matching_batch(
    actions: Tensor,
    *,
    alpha: float = 1.5,
    beta: float = 1.0,
) -> FlowMatchingBatch:
    """Interpolate from Gaussian noise at t=0 to data at t=1 for v-prediction."""

    # actions.shape: [B,...,D], e.g. [B,A,T,D]
    noise = torch.randn_like(actions)
    # Constant valid parameters: skip argument validation, which syncs on CUDA.
    distribution = torch.distributions.Beta(
        torch.tensor(alpha, device=actions.device, dtype=actions.dtype),
        torch.tensor(beta, device=actions.device, dtype=actions.dtype),
        validate_args=False,
    )
    # Reverse the beta sample so the default Beta(1.5, 1.0) schedule emphasizes
    # the noise-dominated portion of the noise-to-data flow path.
    time = (1 - distribution.sample((actions.shape[0],))).clamp(1e-4, 1 - 1e-4)
    time_per_sample = _per_sample(time, actions)
    noisy_actions = (1 - time_per_sample) * noise + time_per_sample * actions
    flow_target = actions - noise
    return FlowMatchingBatch(
        noisy_actions=noisy_actions,
        time=time,
        velocity=flow_target,
    )


def masked_velocity_loss(
    velocity_prediction: Tensor,
    velocity_target: Tensor,
    action_is_pad: Tensor,
    valid_action_dim: Tensor,
    action_loss_groups: dict[str, list[int | None]],
    action_loss_weights: list[float] | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute v-loss over valid action dimensions and timesteps.

    Each valid timestep contributes one loss value obtained by summing its
    selected action dimensions. The final reduction is over valid timesteps
    across the batch, rather than over individual valid action scalars.
    Dimension weights multiply element-wise errors without changing the
    denominator. Group metrics are detached, unweighted, and use the same
    denominator as the total. Supplied weights have the full action width.
    """

    dimension = torch.arange(
        velocity_prediction.shape[-1], device=velocity_prediction.device
    )
    valid = (~action_is_pad[:, :, None]) & (
        dimension[None, None, :] < valid_action_dim[:, None, None]
    )
    squared_error = (velocity_prediction - velocity_target).square()
    valid_steps = (~action_is_pad).sum().clamp_min(1).to(squared_error.dtype)
    squared_error = squared_error.masked_fill(~valid, 0)
    weighted_error = squared_error
    if action_loss_weights is not None:
        # Broadcast dimension weights [D] over the batch and time axes [B,T,D].
        weighted_error = squared_error * squared_error.new_tensor(action_loss_weights)
    action_loss = weighted_error.sum() / valid_steps
    per_dimension = squared_error.detach().sum(dim=(0, 1)) / valid_steps
    group_losses = {
        name: per_dimension[start:end].sum()
        for name, (start, end) in action_loss_groups.items()
    }
    return action_loss, group_losses


__all__ = [
    "FlowMatchingBatch",
    "mask_invalid_action_dimensions",
    "masked_velocity_loss",
    "sample_flow_matching_batch",
]
