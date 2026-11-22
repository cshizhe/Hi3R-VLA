"""Canonical Hi3R-VLA stage and point-memory topology names."""

from __future__ import annotations

ENCODER_STAGE_NAMES = ("E0", "E1", "E2", "E3", "E4")
DECODER_STAGE_NAMES = ("D0", "D1", "D2", "D3")
POINT_MEMORY_LEVELS = ("E4", "D3", "D2", "D1", "D0")
POINT_MEMORY_MODE_LEVELS = {
    "e4": ("E4",),
    "d0": ("D0",),
    "all_scales": POINT_MEMORY_LEVELS,
    "all_scales_seq": POINT_MEMORY_LEVELS,
}
# Controller point-memory token selection modes; "none" keeps every token.


def point_memory_channels(
    encoder_channels: Sequence[int], decoder_channels: Sequence[int]
) -> tuple[int, ...]:
    """Return channels in canonical ``E4, D3, D2, D1, D0`` order."""

    return (
        encoder_channels[4],
        decoder_channels[3],
        decoder_channels[2],
        decoder_channels[1],
        decoder_channels[0],
    )


def point_memory_schedule(num_blocks: int, mode: str) -> tuple[str, ...]:
    """Assign one point memory to each controller block.

    ``e4`` and ``d0`` reuse their single selected memory for every block.
    ``all_scales`` cycles through the canonical coarse-to-fine order. In
    contrast, ``all_scales_seq`` assigns contiguous coarse-to-fine groups;
    when blocks do not divide evenly across scales, the coarser scales receive
    one additional block.
    """

    if num_blocks <= 0:
        raise ValueError("num_blocks must be positive.")
    try:
        levels = POINT_MEMORY_MODE_LEVELS[mode]
    except KeyError as exc:
        raise ValueError(f"Unknown point-memory mode {mode!r}.") from exc
    if mode == "all_scales":
        return tuple(levels[index % len(levels)] for index in range(num_blocks))
    if mode == "all_scales_seq":
        blocks_per_level, remainder = divmod(num_blocks, len(levels))
        return tuple(
            level
            for index, level in enumerate(levels)
            for _ in range(blocks_per_level + int(index < remainder))
        )
    return levels * num_blocks


__all__ = [
    "DECODER_STAGE_NAMES",
    "ENCODER_STAGE_NAMES",
    "POINT_MEMORY_LEVELS",
    "POINT_MEMORY_MODE_LEVELS",
    "point_memory_channels",
    "point_memory_schedule",
]
