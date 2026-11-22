"""FlashAttention point-text-conditioned action-token denoiser."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from hi3r_vla.utils.xyz_geometry import XYZNormalization

from ..attention import (
    FlashAttention,
    PackedAttentionMemory,
    ProjectedMemory,
    pack_valid_tokens,
)
from ..rotary import RotaryEmbedding3D
from ..tensor_structures import PointFeaturePyramid
from ..topology import point_memory_schedule


class FourierPositionEncoder(nn.Module):
    """Shared MLP over axial Fourier features of metric xyz.

    Each axis ``x`` maps to ``sin(w_k x), cos(w_k x)`` with ``w_k = 2 pi / lambda_k``
    and ``lambda_k`` log-spaced from ``max_wavelength`` (coarse, unique over the
    workspace) to ``min_wavelength`` (finest resolvable detail), giving
    ``6 * num_frequencies`` features. Frequencies are rebuilt on the input device, so there is no buffer.
    """

    def __init__(
        self,
        hidden_size: int,
        num_frequencies: int,
        min_wavelength: float,
        max_wavelength: float,
    ) -> None:
        super().__init__()
        self.num_frequencies = int(num_frequencies)
        self.min_wavelength = float(min_wavelength)
        self.max_wavelength = float(max_wavelength)
        self.mlp = nn.Sequential(
            nn.Linear(6 * self.num_frequencies, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, xyz: Tensor) -> Tensor:
        """Map ``[...,3]`` xyz to ``[...,H]``."""

        wavelength = torch.logspace(
            math.log10(self.max_wavelength),
            math.log10(self.min_wavelength),
            self.num_frequencies,
            device=xyz.device,
            dtype=torch.float32,
        )
        omega = 2 * math.pi / wavelength
        # FP32 phases: fine wavelengths reach hundreds of radians.
        phase = xyz.float()[..., None] * omega
        return self.mlp(torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2))


def _action_cu_seqlens(batch_size: int, horizon: int, device: torch.device) -> Tensor:
    """Return fixed-width action boundaries for FlashAttention."""

    if batch_size <= 0 or horizon <= 0:
        raise ValueError("Action batches require positive batch size and horizon.")
    return torch.arange(
        0,
        (batch_size + 1) * horizon,
        horizon,
        dtype=torch.int32,
        device=device,
    )


def _arm_self_cu_seqlens(num_arms: Tensor, num_arm_slots: int, block: int) -> Tensor:
    """Self-attention boundaries that keep padded arm slots out of real tokens.

    Sample ``b`` owns ``num_arm_slots * block`` consecutive tokens, of which the
    first ``num_arms[b] * block`` are real. The real prefix and the padded tail
    become separate FlashAttention segments, so a padded slot never enters a
    real token's self-attention. With every slot occupied this equals
    ``_action_cu_seqlens``.
    """

    width = num_arm_slots * block
    starts = torch.arange(num_arms.shape[0], device=num_arms.device) * width
    boundaries = torch.stack((starts + num_arms.to(starts.dtype) * block, starts + width), dim=1)
    return torch.unique(torch.cat((starts.new_zeros(1), boundaries.flatten()))).to(torch.int32)


@dataclass(frozen=True)
class DenoiserConditioning:
    """Per-block projected text and point K/V.

    ``block_text_memories`` and ``block_point_memories`` hold each block's
    projected K/V; they depend only on the observation, so all flow steps reuse
    them.
    """

    block_text_memories: tuple[ProjectedMemory, ...]
    block_point_memories: tuple[ProjectedMemory, ...]


@dataclass(frozen=True)
class ActionTokens:
    """Embedded controller input before the first block.

    ``tokens [B,L,H]`` holds ``num_arm_slots`` arm blocks of ``block`` tokens
    each: one state token (when states are used) followed by the ``horizon``
    action tokens of that arm, so ``L = num_arm_slots * block``.
    ``time_condition [B,H]`` drives every block's FFN modulation.
    ``query_position [B*L,H]`` (MLP mode) and ``query_rotary`` (RoPE mode,
    angles of the flattened ``[B*L]`` metric xyz) are ``None`` without spatial
    encoding.
    """

    tokens: Tensor
    time_condition: Tensor
    horizon: int
    num_arm_slots: int
    block: int
    query_position: Tensor | None = None
    query_rotary: tuple[Tensor, Tensor] | None = None


def _time_embedding(time: Tensor, hidden_size: int) -> Tensor:
    """Sinusoidal ``[B,hidden_size]`` features of flow time ``t in [0,1]``.

    Periods are log-spaced from 4e-3 to 4.0 as in pi0, so phases span about
    1.6 to 1571 rad over ``t`` and nearby flow times stay distinguishable.
    """

    half = hidden_size // 2
    fraction = torch.arange(half, device=time.device, dtype=time.dtype) / max(half - 1, 1)
    frequencies = 2 * math.pi / (4e-3 * (4.0 / 4e-3) ** fraction)
    phase = time[:, None] * frequencies[None]
    embedding = torch.cat([phase.sin(), phase.cos()], dim=-1)
    if embedding.shape[-1] < hidden_size:
        embedding = F.pad(embedding, (0, hidden_size - embedding.shape[-1]))
    return embedding


class ActionDenoiserBlock(nn.Module):
    """Update controller tokens through self-attention and static-memory attention."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.action_self_norm = nn.LayerNorm(hidden_size)
        self.action_self_attention = FlashAttention(hidden_size, num_heads, dropout)
        for name in ("text", "point"):
            setattr(self, f"{name}_query_norm", nn.LayerNorm(hidden_size))
            setattr(self, f"{name}_memory_norm", nn.LayerNorm(hidden_size))
            setattr(self, f"{name}_attention", FlashAttention(hidden_size, num_heads, dropout))
        self.ff_norm = nn.LayerNorm(hidden_size)
        ff_hidden = int(hidden_size * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, ff_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden, hidden_size),
            nn.Dropout(dropout),
        )
        self.time_scale_shift = nn.Linear(hidden_size, 2 * hidden_size)
        nn.init.zeros_(self.time_scale_shift.weight)
        nn.init.zeros_(self.time_scale_shift.bias)

    def project_text_memory(self, text_memory: PackedAttentionMemory) -> ProjectedMemory:
        """Normalize and project this block's static text memory once."""

        return self.text_attention.project_memory(
            self.text_memory_norm(text_memory.tokens),
            text_memory.cu_seqlens,
            text_memory.max_seqlen,
        )

    def project_point_memory(
        self,
        point_memory: PackedAttentionMemory,
        rotary: RotaryEmbedding3D | None = None,
        rotate_value: bool = False,
    ) -> ProjectedMemory:
        """Normalize and project this block's static point memory once."""

        return self.point_attention.project_memory(
            self.point_memory_norm(point_memory.tokens),
            point_memory.cu_seqlens,
            point_memory.max_seqlen,
            key_position=point_memory.key_position,
            value_position=point_memory.value_position,
            rotary=rotary,
            key_rotary=point_memory.key_rotary,
            rotate_value=rotate_value,
        )

    def forward(
        self,
        tokens: Tensor,
        token_cu_seqlens: Tensor,
        point_memory: ProjectedMemory,
        time_condition: Tensor,
        *,
        text_memory: ProjectedMemory,
        query_position: Tensor | None = None,
        rotary: RotaryEmbedding3D | None = None,
        query_rotary: tuple[Tensor, Tensor] | None = None,
        self_cu_seqlens: Tensor | None = None,
    ) -> Tensor:
        """Apply one block while keeping point/text memories read-only.

        ``self_cu_seqlens`` optionally refines ``token_cu_seqlens`` for
        self-attention only (it isolates padded arm slots); cross-attention
        keeps one segment per sample to match the memories.
        """

        if tokens.ndim != 3:
            raise ValueError("controller tokens must have shape [B,L,H].")
        sequence_length = tokens.shape[1]
        if self_cu_seqlens is None:
            self_cu_seqlens = token_cu_seqlens
        self_tokens = self.action_self_norm(tokens).reshape(-1, tokens.shape[-1])
        tokens = tokens + self.action_self_attention(
            self_tokens,
            self_cu_seqlens,
            sequence_length,
            self_tokens,
            self_cu_seqlens,
            sequence_length,
            query_position=query_position,
            key_position=query_position,
            # Both sides share controller locations, including a concat state token.
            rotary=rotary,
            query_rotary=query_rotary,
            key_rotary=query_rotary,
        ).reshape_as(tokens)

        # Text (and any appended camera image tokens) has no physical xyz;
        # spatial encoding applies only to point attention.
        tokens = tokens + self.text_attention.attend(
            self.text_query_norm(tokens).reshape(-1, tokens.shape[-1]),
            token_cu_seqlens,
            sequence_length,
            text_memory,
        ).reshape_as(tokens)
        tokens = tokens + self.point_attention.attend(
            self.point_query_norm(tokens).reshape(-1, tokens.shape[-1]),
            token_cu_seqlens,
            sequence_length,
            point_memory,
            query_position=query_position,
            rotary=rotary,
            query_rotary=query_rotary,
        ).reshape_as(tokens)

        conditioned = self.ff_norm(tokens)
        scale, shift = self.time_scale_shift(time_condition).chunk(2, dim=-1)
        return tokens + self.ff(conditioned * (1 + scale[:, None]) + shift[:, None])


class PointActionDenoiser(nn.Module):
    """Multiscale FlashAttention action denoiser with separate static point and text memories.

    Inputs are arm-major: ``noisy_actions [B,A,T,D]``, ``states [B,A,S]``,
    ``arm_ids [B,A]`` and ``num_arms [B]`` (real arm slots per sample). Each arm
    contributes one state token and ``T`` action tokens; with ``max_num_arms > 1``
    a learned arm embedding is added to all of them and self-attention runs
    jointly over the real arms of a sample.
    """

    def __init__(
        self,
        action_dim: int,
        state_dim: int,
        hidden_size: int = 256,
        num_heads: int = 8,
        num_blocks: int = 10,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        point_memory_mode: str = "d0",
        controller_position_encoding: str = "none",
        action_chunk_size: int = 50,
        max_num_arms: int = 1,
        controller_rope_base: float = 100.0,
        controller_rope_coord_scale: float = 50.0,
        controller_point_value_position: bool = False,
        controller_position_num_frequencies: int = 16,
        controller_position_min_wavelength: float = 0.02,
        controller_position_max_wavelength: float = 4.0,
    ) -> None:
        super().__init__()
        if controller_position_encoding != "none" and (action_dim < 3 or 0 < state_dim < 3):
            raise ValueError("Spatial encoding requires three action/state xyz components.")
        self.hidden_size = hidden_size
        self.action_projection = nn.Linear(action_dim, hidden_size)
        self.trajectory_embedding = nn.Embedding(action_chunk_size, hidden_size)
        nn.init.normal_(self.trajectory_embedding.weight, mean=0.0, std=0.02)
        # Arm-slot identity for every state/action token; absent for single-arm models.
        self.arm_embedding = nn.Embedding(max_num_arms, hidden_size) if max_num_arms > 1 else None
        if self.arm_embedding is not None:
            nn.init.normal_(self.arm_embedding.weight, mean=0.0, std=0.02)
        self.state_projection = (
            nn.Linear(state_dim, hidden_size) if state_dim > 0 else None
        )
        if controller_position_encoding not in {"none", "mlp", "rope"}:
            raise ValueError("controller_position_encoding must be one of none, mlp, rope.")
        self.controller_position_encoding = controller_position_encoding
        self.point_value_position = controller_point_value_position
        # Clean xyz (points and a concat state token) share one encoder; noisy
        # action xyz gets its own. Both are reused across blocks.
        position_encoders = (
            [
                FourierPositionEncoder(
                    hidden_size,
                    controller_position_num_frequencies,
                    controller_position_min_wavelength,
                    controller_position_max_wavelength,
                )
                for _ in range(2)
            ]
            if controller_position_encoding == "mlp"
            else [None, None]
        )
        self.position_encoder, self.action_position_encoder = position_encoders
        self.time_projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.blocks = nn.ModuleList(
            [
                ActionDenoiserBlock(
                    hidden_size, num_heads, mlp_ratio, dropout,
                )
                for _ in range(num_blocks)
            ]
        )
        self.block_memory_names = point_memory_schedule(num_blocks, point_memory_mode)
        self.output_projection = nn.Linear(hidden_size, action_dim)
        self.rotary = (
            RotaryEmbedding3D(
                hidden_size // num_heads,
                controller_rope_base,
                controller_rope_coord_scale,
            )
            if controller_position_encoding == "rope"
            else None
        )

    def prepare_conditioning(
        self,
        text_memory: Tensor,
        text_is_pad: Tensor,
        point_pyramid: PointFeaturePyramid,
    ) -> DenoiserConditioning:
        """Pack static point and text memories once for every flow step."""

        # Keep packed controller memories in float32 even under Trainer's
        # outer bfloat16 autocast context.
        with torch.autocast(device_type=text_memory.device.type, enabled=False):
            text_memory_packed = pack_valid_tokens(
                text_memory.float(), text_is_pad
            )
            controller_memories: dict[str, PackedAttentionMemory] = {}
            for name in dict.fromkeys(self.block_memory_names):
                level = point_pyramid.level(name)
                feat, coord = level.feat.float(), level.coord
                cu_seqlens, max_seqlen = level.batch_offsets, level.max_points
                point_position = (
                    self.position_encoder(coord)
                    if self.position_encoder is not None
                    else None
                )
                controller_memories[name] = PackedAttentionMemory(
                    tokens=feat,
                    cu_seqlens=cu_seqlens.to(dtype=torch.int32).contiguous(),
                    max_seqlen=max_seqlen,
                    key_position=point_position,
                    value_position=(
                        point_position
                        if self.point_value_position and self.position_encoder is not None
                        else None
                    ),
                    key_rotary=self.rotary.angles(coord) if self.rotary is not None else None,
                )
            # Text and point K/V depend only on the observation: project them once per block.
            block_text_memories = tuple(
                block.project_text_memory(text_memory_packed) for block in self.blocks
            )
            block_point_memories = tuple(
                block.project_point_memory(
                    controller_memories[name],
                    self.rotary,
                    rotate_value=self.point_value_position and self.rotary is not None,
                )
                for block, name in zip(self.blocks, self.block_memory_names, strict=True)
            )
        return DenoiserConditioning(
            block_text_memories=block_text_memories,
            block_point_memories=block_point_memories,
        )

    def embed_actions(
        self,
        noisy_actions: Tensor,
        time: Tensor,
        *,
        states: Tensor | None = None,
        arm_ids: Tensor | None = None,
        xyz_normalization: XYZNormalization | None = None,
    ) -> ActionTokens:
        """Build float32 controller input tokens and their spatial encodings.

        ``noisy_actions [B,A,T,D]`` and ``states [B,A,S]`` are arm-major and
        ``arm_ids [B,A]`` selects the arm embedding when one is built. Tokens
        are laid out per arm block ``[state_a, a_0 .. a_{T-1}]`` and flattened
        to ``[B, A*block, H]``. Call under disabled autocast, as ``forward`` does.
        """

        noisy_actions = noisy_actions.float()
        time = time.float()
        if states is not None:
            states = states.float()

        batch_size, num_arm_slots, horizon, _ = noisy_actions.shape
        if horizon > self.trajectory_embedding.num_embeddings:
            raise ValueError("Action horizon exceeds the configured action chunk size.")
        action = self.action_projection(noisy_actions)
        positions = torch.arange(horizon, device=action.device)
        action = action + self.trajectory_embedding(positions)
        arm = None
        if self.arm_embedding is not None:
            if arm_ids is None:
                raise ValueError("The arm embedding requires arm_ids.")
            # [B,A,1,H] broadcast over every token of the arm block.
            arm = self.arm_embedding(arm_ids)[:, :, None]
            action = action + arm
        state_token = None
        if states is not None and self.state_projection is not None:
            state_token = self.state_projection(states)[:, :, None]
            if arm is not None:
                state_token = state_token + arm
            action = torch.cat((state_token, action), dim=2)
        block = action.shape[2]
        time_condition = self.time_projection(
            _time_embedding(time, self.hidden_size)
        )
        action = action.flatten(1, 2) + time_condition[:, None]

        query_rotary = None
        query_position = None
        if self.controller_position_encoding != "none":
            if xyz_normalization is None:
                raise ValueError("Spatial encoding requires xyz normalization metadata.")
            # Metric noisy xyz in the centered point frame, [B,A,T,3].
            action_xyz = xyz_normalization.denormalize(
                noisy_actions.flatten(1, 2), "action"
            ).view(batch_size, num_arm_slots, horizon, 3)
            query_xyz, state_xyz = action_xyz, None
            if state_token is not None:
                state_xyz = xyz_normalization.denormalize(states, "state")[:, :, None]
                query_xyz = torch.cat((state_xyz, action_xyz), dim=2)
            if self.position_encoder is not None:
                query_position = self.action_position_encoder(action_xyz)
                if state_xyz is not None:
                    # The clean state token shares the point encoder.
                    query_position = torch.cat(
                        (self.position_encoder(state_xyz), query_position), dim=2
                    )
                query_position = query_position.reshape(-1, self.hidden_size)
            if self.rotary is not None:
                query_rotary = self.rotary.angles(query_xyz.reshape(-1, 3))
        return ActionTokens(
            tokens=action,
            time_condition=time_condition,
            horizon=horizon,
            num_arm_slots=num_arm_slots,
            block=block,
            query_position=query_position,
            query_rotary=query_rotary,
        )

    def decode_actions(
        self, tokens: Tensor, num_arm_slots: int, block: int, horizon: int
    ) -> Tensor:
        """Map final ``[B,L,H]`` tokens to ``[B,A,T,D]`` velocities, dropping state tokens."""

        action = tokens.view(tokens.shape[0], num_arm_slots, block, -1)[:, :, block - horizon:]
        return self.output_projection(action)

    def forward(
        self,
        noisy_actions: Tensor,
        time: Tensor,
        conditioning: DenoiserConditioning,
        *,
        states: Tensor | None = None,
        arm_ids: Tensor | None = None,
        num_arms: Tensor | None = None,
        xyz_normalization: XYZNormalization | None = None,
    ) -> Tensor:
        """Predict action velocities ``[B,A,T,D]``.

        ``num_arms [B]`` counts the real arm slots of each sample; padded slots
        are kept out of self-attention (see ``_arm_self_cu_seqlens``).
        """

        # All flow-matching arithmetic besides FlashAttention Q/K/V executes in
        # float32. ``FlashAttention.forward`` introduces its own nested bfloat16
        # autocast region for the kernel inputs.
        with torch.autocast(device_type=noisy_actions.device.type, enabled=False):
            embedded = self.embed_actions(
                noisy_actions,
                time,
                states=states,
                arm_ids=arm_ids,
                xyz_normalization=xyz_normalization,
            )
            action = embedded.tokens
            action_cu_seqlens = _action_cu_seqlens(
                action.shape[0], action.shape[1], action.device
            )
            self_cu_seqlens = (
                _arm_self_cu_seqlens(num_arms, embedded.num_arm_slots, embedded.block)
                if num_arms is not None and embedded.num_arm_slots > 1
                else action_cu_seqlens
            )
            for block, text_memory, point_memory in zip(
                self.blocks,
                conditioning.block_text_memories,
                conditioning.block_point_memories,
                strict=True,
            ):
                action = block(
                    action,
                    action_cu_seqlens,
                    point_memory,
                    embedded.time_condition,
                    text_memory=text_memory,
                    query_position=embedded.query_position,
                    rotary=self.rotary,
                    query_rotary=embedded.query_rotary,
                    self_cu_seqlens=self_cu_seqlens,
                )
            return self.decode_actions(
                action, embedded.num_arm_slots, embedded.block, embedded.horizon
            )


__all__ = [
    "FourierPositionEncoder",
    "ActionDenoiserBlock",
    "ActionTokens",
    "DenoiserConditioning",
    "FlashAttention",
    "PointActionDenoiser",
]
