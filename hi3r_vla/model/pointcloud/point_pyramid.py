"""Controller projections for selected finished Utonia point memories."""

from __future__ import annotations

from dataclasses import replace

import torch.nn as nn
from torch import Tensor

from ..tensor_structures import PointFeatureLevel, PointFeaturePyramid
from ..topology import POINT_MEMORY_LEVELS


class PointFeatureProjector(nn.Module):
    """Project selected Utonia memories to the shared controller width."""

    def __init__(
        self,
        channels: tuple[int, ...],
        hidden_size: int,
        levels: tuple[str, ...] = POINT_MEMORY_LEVELS,
    ) -> None:
        super().__init__()
        if len(channels) != 5:
            raise ValueError("Five point-memory channel sizes are required.")
        expected = tuple(name for name in POINT_MEMORY_LEVELS if name in levels)
        if not levels or len(set(levels)) != len(levels) or levels != expected:
            raise ValueError("levels must be a non-empty canonical point-memory subset.")
        self.levels = levels
        # Numeric keys preserve the active parameter names from the former
        # five-element ModuleList while omitting projections unused by this variant.
        self.projections = nn.ModuleDict(
            {
                str(index): nn.Sequential(
                    nn.LayerNorm(channels[index]),
                    nn.Linear(channels[index], hidden_size),
                )
                for index, name in enumerate(POINT_MEMORY_LEVELS)
                if name in levels
            }
        )

    def forward(self, pyramid: PointFeaturePyramid) -> PointFeaturePyramid:
        names = tuple(level.name for level in pyramid.levels)
        if names != self.levels:
            raise ValueError(
                f"Expected point memories {self.levels}, received {names}."
            )
        projected = tuple(
            PointFeatureLevel(
                name=level.name,
                feat=self.projections[str(POINT_MEMORY_LEVELS.index(level.name))](
                    level.feat
                ),
                coord=level.coord,
                batch_offsets=level.batch_offsets,
                max_points=level.max_points,
            )
            for level in pyramid.levels
        )
        # Keep the pooling maps so offsets can be pooled to the projected levels.
        return replace(pyramid, levels=projected)


__all__ = ["PointFeatureProjector"]
