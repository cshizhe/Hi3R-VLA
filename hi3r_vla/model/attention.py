"""Shared packed varlen attention (FlashAttention, SDPA fallback) used by Hi3R-VLA."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from hi3r_vla.utils.torch_utils import flash_attn_supported

from .rotary import RotaryEmbedding3D


@dataclass(frozen=True)
class PackedAttentionMemory:
    """Packed memory with optional additive K/V positions or cached rotary angles."""

    tokens: Tensor
    cu_seqlens: Tensor
    max_seqlen: int
    key_position: Tensor | None = None
    key_rotary: tuple[Tensor, Tensor] | None = None
    value_position: Tensor | None = None


@dataclass(frozen=True)
class ProjectedMemory:
    """Projected K/V ``[N,heads,head_dim]`` reusable across query calls.

    bf16 for the FlashAttention kernel, float32 on the SDPA fallback.

    ``value_rotated`` marks V rotated by the key angles (relative RoPE values).
    """

    key: Tensor
    value: Tensor
    cu_seqlens: Tensor
    max_seqlen: int
    value_rotated: bool = False


def pack_valid_tokens(
    values: Tensor,
    is_pad: Tensor,
    *,
    key_position: Tensor | None = None,
) -> PackedAttentionMemory:
    """Pack valid ``[B,L,H]`` tokens for FlashAttention varlen kernels."""

    if values.ndim != 3:
        raise ValueError("values must have shape [B,L,H].")
    if is_pad.shape != values.shape[:2] or is_pad.dtype != torch.bool:
        raise ValueError("is_pad must be bool with shape [B,L].")
    if is_pad.device != values.device:
        raise ValueError("values and is_pad must share a device.")
    if key_position is not None:
        if key_position.shape != values.shape or key_position.device != values.device:
            raise ValueError("key_position must match values shape and device.")

    valid = ~is_pad
    flat_indices = valid.flatten().nonzero(as_tuple=False).flatten()
    lengths = valid.sum(dim=1, dtype=torch.int32)
    cu_seqlens = torch.cat(
        (lengths.new_zeros(1), lengths.cumsum(dim=0, dtype=torch.int32))
    ).contiguous()
    flat_values = values.flatten(0, 1).index_select(0, flat_indices)
    flat_position = (
        key_position.flatten(0, 1).index_select(0, flat_indices)
        if key_position is not None
        else None
    )
    return PackedAttentionMemory(
        tokens=flat_values,
        cu_seqlens=cu_seqlens,
        max_seqlen=int(lengths.max().item()) if lengths.numel() else 0,
        key_position=flat_position,
    )


class FlashAttention(nn.Module):
    """Varlen multi-head attention: FlashAttention kernel or a float32 SDPA fallback.

    Devices that run flash-attn (Ampere or newer; see ``flash_attn_supported``)
    use its varlen kernel on bf16 Q/K/V. Other devices (e.g. V100) feed the same
    projections in float32 to ``F.scaled_dot_product_attention``, one call per
    sequence.
    """

    def __init__(self, hidden_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads.")
        try:
            from flash_attn import flash_attn_varlen_func
        except ImportError:
            flash_attn_varlen_func = None
        self.flash_attention = flash_attn_varlen_func
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    @staticmethod
    def _validate_layout(name: str, tokens: Tensor, cu_seqlens: Tensor, max_seqlen: int) -> None:
        if tokens.ndim != 2:
            raise ValueError(f"{name} tokens must have shape [N,H].")
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int32:
            raise ValueError(f"{name} cu_seqlens must be one-dimensional torch.int32.")
        if cu_seqlens.device != tokens.device:
            raise ValueError(f"{name} cu_seqlens and tokens must share a device.")
        if cu_seqlens.numel() < 2 or max_seqlen <= 0:
            raise ValueError(f"{name} must contain at least one non-empty sequence.")

    @staticmethod
    def _validate_kernel_dtype(name: str, value: Tensor) -> None:
        """Require the projected dtype accepted by FlashAttention kernels."""

        if value.dtype not in {torch.float16, torch.bfloat16}:
            raise ValueError(
                "Hi3R-VLA attention requires float16 or bfloat16 projected "
                f"{name} tensors; enable bf16/fp16 autocast."
            )

    def project_memory(
        self,
        memory_tokens: Tensor,
        memory_cu_seqlens: Tensor,
        memory_max_seqlen: int,
        *,
        key_position: Tensor | None = None,
        value_position: Tensor | None = None,
        rotary: RotaryEmbedding3D | None = None,
        key_rotary: tuple[Tensor, Tensor] | None = None,
        rotate_value: bool = False,
    ) -> ProjectedMemory:
        """Project ``[N,H]`` memory tokens to reusable K/V (bf16, or float32 on the fallback).

        Optional ``[N,H]`` positions are added to the memory before the K or V
        projection; passing the same tensor for both keeps one fused K/V matmul.
        With ``rotary``, K is rotated by ``key_rotary``; ``rotate_value`` also
        rotates V, and ``attend`` then rotates the output back by the query angles.
        """

        self._validate_layout("memory", memory_tokens, memory_cu_seqlens, memory_max_seqlen)
        if memory_tokens.shape[1] != self.hidden_size:
            raise ValueError("Memory tokens have the wrong hidden size.")
        for name, position in (("key_position", key_position), ("value_position", value_position)):
            if position is not None and (
                position.shape != memory_tokens.shape or position.device != memory_tokens.device
            ):
                raise ValueError(f"{name} must match memory_tokens shape and device.")
        if rotary is not None and key_rotary is None:
            raise ValueError("RoPE attention requires key angles.")
        if rotate_value and rotary is None:
            raise ValueError("Value rotation requires RoPE.")

        use_flash = flash_attn_supported(memory_tokens.device)
        with torch.autocast(
            device_type=memory_tokens.device.type, dtype=torch.bfloat16, enabled=use_flash
        ):
            key_input = memory_tokens if key_position is None else memory_tokens + key_position
            if value_position is key_position:
                # One K/V matmul keeps a single bf16 copy of the memory for backward;
                # separate projections would each save their own autocast copy.
                key, value = nn.functional.linear(
                    key_input,
                    torch.cat((self.k_proj.weight, self.v_proj.weight)),
                    torch.cat((self.k_proj.bias, self.v_proj.bias)),
                ).chunk(2, dim=-1)
            else:
                key = self.k_proj(key_input)
                value = self.v_proj(
                    memory_tokens if value_position is None else memory_tokens + value_position
                )
            key = key.reshape(-1, self.num_heads, self.head_dim).contiguous()
            value = value.reshape(-1, self.num_heads, self.head_dim).contiguous()
            if rotary is not None:
                key = rotary(key, key_rotary)
                if rotate_value:
                    value = rotary(value, key_rotary)
        if use_flash:
            self._validate_kernel_dtype("key", key)
            self._validate_kernel_dtype("value", value)
        return ProjectedMemory(
            key=key,
            value=value,
            cu_seqlens=memory_cu_seqlens,
            max_seqlen=memory_max_seqlen,
            value_rotated=rotate_value,
        )

    def attend(
        self,
        query_tokens: Tensor,
        query_cu_seqlens: Tensor,
        query_max_seqlen: int,
        memory: ProjectedMemory,
        *,
        query_position: Tensor | None = None,
        rotary: RotaryEmbedding3D | None = None,
        query_rotary: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Attend ``[Nq,H]`` queries to projected memory; outputs align with queries.

        With rotated values, the output is rotated by the conjugate query angles,
        so each value contributes ``R(theta_key - theta_query) v``: rotated by its
        relative position.
        """

        self._validate_layout("query", query_tokens, query_cu_seqlens, query_max_seqlen)
        if query_tokens.shape[1] != self.hidden_size:
            raise ValueError("Query tokens have the wrong hidden size.")
        if query_tokens.device != memory.key.device:
            raise ValueError("Query and memory tokens must share a device.")
        if query_cu_seqlens.numel() != memory.cu_seqlens.numel():
            raise ValueError("Query and memory must contain the same batch size.")
        if rotary is not None and query_rotary is None:
            raise ValueError("RoPE attention requires query angles.")

        use_flash = flash_attn_supported(query_tokens.device)
        with torch.autocast(
            device_type=query_tokens.device.type, dtype=torch.bfloat16, enabled=use_flash
        ):
            query_input = query_tokens if query_position is None else query_tokens + query_position
            query = self.q_proj(query_input).reshape(-1, self.num_heads, self.head_dim).contiguous()
            if rotary is not None:
                query = rotary(query, query_rotary)
            if query.dtype != memory.key.dtype or query.dtype != memory.value.dtype:
                raise ValueError("Projected Q, K, and V must share a dtype.")
            if use_flash:
                self._validate_kernel_dtype("query", query)
                output = self.flash_attention(
                    query,
                    memory.key,
                    memory.value,
                    query_cu_seqlens,
                    memory.cu_seqlens,
                    query_max_seqlen,
                    memory.max_seqlen,
                    dropout_p=self.dropout if self.training else 0.0,
                    causal=False,
                )
            else:
                output = self._sdpa(query, query_cu_seqlens, memory)
            if memory.value_rotated:
                output = rotary(output, query_rotary, conjugate=True)
        with torch.autocast(device_type=query_tokens.device.type, enabled=False):
            return self.out_proj(output.reshape(-1, self.hidden_size).float())

    def _sdpa(self, query: Tensor, query_cu_seqlens: Tensor, memory: ProjectedMemory) -> Tensor:
        """Attend packed ``[Nq,heads,head_dim]`` queries with one SDPA call per sequence.

        SDPA takes ``[heads,L,head_dim]`` and scales by ``1/sqrt(head_dim)``, like
        the FlashAttention kernel.
        """

        query_bounds = query_cu_seqlens.tolist()
        memory_bounds = memory.cu_seqlens.tolist()
        return torch.cat(
            [
                F.scaled_dot_product_attention(
                    query[q0:q1].transpose(0, 1),
                    memory.key[m0:m1].transpose(0, 1),
                    memory.value[m0:m1].transpose(0, 1),
                    dropout_p=self.dropout if self.training else 0.0,
                ).transpose(0, 1)
                for q0, q1, m0, m1 in zip(
                    query_bounds, query_bounds[1:], memory_bounds, memory_bounds[1:]
                )
            ]
        )

    def forward(
        self,
        query_tokens: Tensor,
        query_cu_seqlens: Tensor,
        query_max_seqlen: int,
        memory_tokens: Tensor,
        memory_cu_seqlens: Tensor,
        memory_max_seqlen: int,
        *,
        query_position: Tensor | None = None,
        key_position: Tensor | None = None,
        value_position: Tensor | None = None,
        rotary: RotaryEmbedding3D | None = None,
        query_rotary: tuple[Tensor, Tensor] | None = None,
        key_rotary: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Project the memory and attend in one call; see ``project_memory``."""

        if query_tokens.device != memory_tokens.device:
            raise ValueError("Query and memory tokens must share a device.")
        memory = self.project_memory(
            memory_tokens,
            memory_cu_seqlens,
            memory_max_seqlen,
            key_position=key_position,
            value_position=value_position,
            rotary=rotary,
            key_rotary=key_rotary,
        )
        return self.attend(
            query_tokens,
            query_cu_seqlens,
            query_max_seqlen,
            memory,
            query_position=query_position,
            rotary=rotary,
            query_rotary=query_rotary,
        )


__all__ = ["FlashAttention", "PackedAttentionMemory", "ProjectedMemory", "pack_valid_tokens"]
