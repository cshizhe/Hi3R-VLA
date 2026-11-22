"""Partial axial 3D RoPE for variable-length controller attention."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from hi3r_vla.utils.torch_utils import flash_attn_supported


class RotaryEmbedding3D(nn.Module):
    """Rotate paired head channels using continuous point-frame xyz.

    Q and K share this parameter-free mapping. Each axis gets an even number
    of channels; the remaining head channels are unchanged. Frequencies are
    built on the input device, avoiding runtime buffers during meta loading.
    """

    def __init__(self, head_dim: int, base: float = 100.0, coord_scale: float = 50.0):
        super().__init__()
        if head_dim < 6:
            raise ValueError("3D RoPE requires at least six channels per head.")
        if not math.isfinite(base) or base <= 0 or not math.isfinite(coord_scale) or coord_scale <= 0:
            raise ValueError("RoPE base and coordinate scale must be finite and positive.")
        self.pairs_per_axis = head_dim // 6
        self.rotary_dim = 6 * self.pairs_per_axis
        self.base = float(base)
        self.coord_scale = float(coord_scale)

    def angles(self, xyz: Tensor) -> tuple[Tensor, Tensor]:
        """Return FP32 cos/sin of shape ``[N,1,3,pairs_per_axis]`` for ``[N,3]`` xyz."""

        frequency = self.coord_scale * self.base ** (
            -torch.arange(self.pairs_per_axis, device=xyz.device, dtype=torch.float32)
            / self.pairs_per_axis
        )
        phase = xyz.float()[:, None, :, None] * frequency
        return phase.cos(), phase.sin()

    def forward(
        self, value: Tensor, angles: tuple[Tensor, Tensor], conjugate: bool = False
    ) -> Tensor:
        """Rotate projected ``[N,heads,head_dim]`` tensors and preserve their dtype.

        ``conjugate`` rotates by ``-angle``; it undoes a
        token's own rotation, e.g. on attention outputs over rotated values.
        """

        cos, sin = angles
        return _FusedAxialRotary.apply(value, cos.flatten(1), sin.flatten(1), conjugate)


# CUDA caps grid y at 65535 blocks; the kernel tiles 8 tokens per block.
_MAX_TOKENS_PER_LAUNCH = 1 << 18


def _rotate_(value: Tensor, cos: Tensor, sin: Tensor, conjugate: bool) -> Tensor:
    """Rotate ``value [N,heads,head_dim]`` in place with ``cos/sin [N,rotary_dim/2]``.

    Pair ``k`` is channels ``(2k, 2k+1)``, matching the axis-major ``[3,pairs]``
    angle layout; channels past ``rotary_dim`` are left untouched. Devices
    without flash-attn (see ``flash_attn_supported``) rotate in PyTorch instead
    of its Triton kernel.
    """

    if not flash_attn_supported(value.device):
        pairs = value[..., : 2 * cos.shape[1]].unflatten(-1, (-1, 2))
        even, odd = pairs.unbind(-1)
        cos, sin = cos[:, None], (-sin if conjugate else sin)[:, None]
        pairs.copy_(torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1))
        return value

    from flash_attn.ops.triton.rotary import apply_rotary

    for start in range(0, value.shape[0], _MAX_TOKENS_PER_LAUNCH):
        stop = start + _MAX_TOKENS_PER_LAUNCH
        apply_rotary(
            value[start:stop].unsqueeze(0),
            cos[start:stop],
            sin[start:stop],
            interleaved=True,
            inplace=True,
            conjugate=conjugate,
        )
    return value


class _FusedAxialRotary(torch.autograd.Function):
    """Fused RoPE that computes in FP32 registers and saves only cos/sin.

    The rotation is orthogonal, so its transpose is the conjugate rotation; the
    input gradient is therefore the opposite rotation of the output gradient.
    Angles are treated as constants.
    """

    @staticmethod
    def forward(ctx, value: Tensor, cos: Tensor, sin: Tensor, conjugate: bool) -> Tensor:
        ctx.save_for_backward(cos, sin)
        ctx.conjugate = conjugate
        return _rotate_(value.clone(), cos, sin, conjugate=conjugate)

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, None, None, None]:
        cos, sin = ctx.saved_tensors
        return _rotate_(grad.clone(), cos, sin, conjugate=not ctx.conjugate), None, None, None
