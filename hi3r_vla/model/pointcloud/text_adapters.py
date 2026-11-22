"""Text cross-attention, attention pooling, and adaptive point normalization."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from hi3r_vla.model.ptv3.module import PointModule
from hi3r_vla.model.ptv3.structure import Point

from ..attention import FlashAttention, PackedAttentionMemory


class TextAttentionPool(nn.Module):
    """Pool original text features with one learned query per attention head.

    Keys are projected to ``[B,L,heads,head_dim]``. Each head pools the full
    unprojected text width, then a projection combines the ``[B,heads,H]``
    summaries into one ``[B,H]`` vector. Padding tokens receive zero weight.
    Every instruction has at least one valid token.
    """

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.text_norm = nn.LayerNorm(hidden_size)
        self.key_projection = nn.Linear(hidden_size, hidden_size)
        self.query = nn.Parameter(torch.empty(num_heads, self.head_dim))
        nn.init.normal_(self.query, std=0.02)
        self.output_projection = nn.Linear(num_heads * hidden_size, hidden_size)

    def forward(self, text_memory: Tensor, text_is_pad: Tensor) -> Tensor:
        keys = self.key_projection(self.text_norm(text_memory)).unflatten(
            -1, (self.num_heads, self.head_dim)
        )
        scores = torch.einsum("blhd,hd->bhl", keys, self.query) * self.head_dim**-0.5
        weights = scores.masked_fill(text_is_pad[:, None, :], -torch.inf).softmax(-1)
        summaries = torch.einsum("bhl,blc->bhc", weights, text_memory)
        return self.output_projection(summaries.flatten(1))


class PointTextAdaLN(PointModule):
    """Modulate an existing LayerNorm output with per-sample scale/shift.

    ``point["text_condition"]`` is the pooled ``[B,H]`` instruction vector;
    ``point.batch`` maps packed points to samples at the current resolution.
    The module is a no-op when the key is absent from the point. Zero
    scale/shift preserves the original pretrained LayerNorm, including its
    affine parameters.
    """

    condition_key = "text_condition"

    def __init__(self, point_channels: int, text_channels: int) -> None:
        super().__init__()
        self.projection = nn.Linear(text_channels, 2 * point_channels)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, point: Point) -> Point:
        # addict returns an empty Dict for missing attributes: test membership.
        if self.condition_key not in point:
            return point
        # Keep [B,2C] modulation in float32: the backward of the per-point gather
        # sums thousands of point gradients per sample, which bf16 would swamp.
        with torch.autocast(device_type=point.feat.device.type, enabled=False):
            scale, shift = self.projection(
                torch.nn.functional.silu(point[self.condition_key].float())
            ).chunk(2, dim=-1)
        point.feat = point.feat * (1 + scale[point.batch]) + shift[point.batch]
        if "sparse_conv_feat" in point:
            point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point


class PointTextCrossAttention(nn.Module):
    """Condition one point transformer block on its sample's valid text tokens.

    The point query is projected to the shared controller width so this module
    can be used for all Utonia stage widths.  Its output projection is zero
    initialized, making the residual branch a no-op at initialization.
    """

    def __init__(
        self,
        point_channels: int,
        text_channels: int,
        hidden_size: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.point_norm = nn.LayerNorm(point_channels)
        self.text_norm = nn.LayerNorm(text_channels)
        self.point_projection = nn.Linear(point_channels, hidden_size)
        self.text_projection = nn.Linear(text_channels, hidden_size)
        self.attention = FlashAttention(hidden_size, num_heads, dropout)
        self.output_projection = nn.Linear(hidden_size, point_channels)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        point_tokens: Tensor,
        point_cu_seqlens: Tensor,
        point_max_seqlen: int,
        text: PackedAttentionMemory,
    ) -> Tensor:
        """Return a residual aligned with packed ``point_tokens``.

        ``text`` holds the valid raw text tokens packed once per forward; the
        token-wise norm and projection commute with that packing.
        """

        if point_tokens.ndim != 2:
            raise ValueError("point_tokens must have shape [N,C].")
        if point_cu_seqlens.ndim != 1 or point_cu_seqlens.dtype != torch.int32:
            raise ValueError("point_cu_seqlens must be one-dimensional torch.int32.")
        if point_cu_seqlens.numel() != text.cu_seqlens.numel():
            raise ValueError("Point and text memories must contain the same batch size.")

        query = self.point_projection(self.point_norm(point_tokens))
        return self.output_projection(
            self.attention(
                query,
                point_cu_seqlens,
                point_max_seqlen,
                self.text_projection(self.text_norm(text.tokens)),
                text.cu_seqlens,
                text.max_seqlen,
            )
        )


__all__ = ["PointTextCrossAttention", "TextAttentionPool", "PointTextAdaLN"]
