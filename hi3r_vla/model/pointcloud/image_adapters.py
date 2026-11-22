"""Zero-initialized image residual adapters for the Utonia hierarchy."""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from ..topology import (
    DECODER_STAGE_NAMES,
    ENCODER_STAGE_NAMES,
)


class ImageResidualAdapter(nn.Module):
    """Map an ``image_dim`` image attribute to one Utonia stage without a scalar gate."""

    def __init__(self, out_channels: int, image_dim: int = 256) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(image_dim)
        self.proj = nn.Linear(image_dim, out_channels, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, image_feat: Tensor) -> Tensor:
        return self.proj(self.norm(image_feat))


class UtoniaImageAdapters(nn.Module):
    """Image residual adapters materialized for the selected injection variant."""

    def __init__(
        self,
        encoder_channels: tuple[int, ...],
        decoder_channels: tuple[int, ...],
        image_dim: int = 256,
        *,
        image_injection_mode: str = "encoder_decoder",
    ) -> None:
        super().__init__()
        if image_injection_mode == "none":
            active_encoder = ()
        elif image_injection_mode == "input":
            active_encoder = ENCODER_STAGE_NAMES[:1]
        else:
            active_encoder = ENCODER_STAGE_NAMES
        active_decoder = (
            DECODER_STAGE_NAMES
            if image_injection_mode == "encoder_decoder"
            else ()
        )
        encoder_channel_map = dict(
            zip(ENCODER_STAGE_NAMES, encoder_channels, strict=True)
        )
        decoder_channel_map = dict(
            zip(DECODER_STAGE_NAMES, decoder_channels, strict=True)
        )
        self.encoder = nn.ModuleDict(
            {
                name: ImageResidualAdapter(encoder_channel_map[name], image_dim)
                for name in active_encoder
            }
        )
        self.decoder = nn.ModuleDict(
            {
                name: ImageResidualAdapter(decoder_channel_map[name], image_dim)
                for name in active_decoder
            }
        )


__all__ = ["ImageResidualAdapter", "UtoniaImageAdapters"]
