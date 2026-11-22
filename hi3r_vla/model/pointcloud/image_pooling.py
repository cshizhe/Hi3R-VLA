"""Spatial aggregation of per-point image attributes for Utonia stages."""

from __future__ import annotations

import torch
from torch import Tensor


def segment_mean(values: Tensor, cluster: Tensor, cluster_count: int) -> Tensor:
    """Mean-pool ``[N,C]`` values using compact cluster labels in ``[0,K)``."""

    if values.ndim != 2 or cluster.ndim != 1 or values.shape[0] != cluster.shape[0]:
        raise ValueError("values and cluster must align on their point axis.")
    if cluster_count < 0:
        raise ValueError("cluster_count must be non-negative.")
    pooled = values.new_zeros(cluster_count, values.shape[1])
    pooled.index_add_(0, cluster, values)
    count = torch.bincount(cluster, minlength=cluster_count).to(values.dtype)
    return pooled / count.clamp_min(1)[:, None]


__all__ = ["segment_mean"]
