"""RLBench key-step discovery and transition construction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _is_stopped_array(
    gripper_open: np.ndarray,
    joint_velocities: np.ndarray,
    frame_index: int,
    stopped_buffer: int,
    velocity_tolerance: float,
) -> bool:
    next_is_not_final = frame_index < len(gripper_open) - 2
    gripper_state_no_change = (
        frame_index < len(gripper_open) - 2
        and gripper_open[frame_index] == gripper_open[frame_index + 1]
        and gripper_open[frame_index]
        == gripper_open[max(0, frame_index - 1)]
        and gripper_open[max(0, frame_index - 2)]
        == gripper_open[max(0, frame_index - 1)]
    )
    small_delta = np.allclose(
        joint_velocities[frame_index],
        0.0,
        atol=velocity_tolerance,
    )
    return (
        stopped_buffer <= 0
        and small_delta
        and next_is_not_final
        and gripper_state_no_change
    )


def discover_keyframes_from_arrays(
    gripper_open: np.ndarray,
    joint_velocities: np.ndarray,
    *,
    velocity_tolerance: float = 0.1,
    stopped_buffer_size: int = 4,
    final_merge_window: int = 2,
) -> list[int]:
    """Discover RLBench keyframes from dependency-free numeric arrays."""

    gripper_open = np.asarray(gripper_open)
    joint_velocities = np.asarray(joint_velocities)
    if gripper_open.ndim != 1 or len(gripper_open) == 0:
        raise ValueError("gripper_open must be a non-empty [T] array.")
    if joint_velocities.ndim != 2 or len(joint_velocities) != len(gripper_open):
        raise ValueError("joint_velocities must have shape [T,J].")
    if velocity_tolerance <= 0:
        raise ValueError("velocity_tolerance must be positive.")
    if stopped_buffer_size < 0:
        raise ValueError("stopped_buffer_size must be non-negative.")
    if final_merge_window < 0:
        raise ValueError("final_merge_window must be non-negative.")

    keyframes: list[int] = []
    previous_gripper_open = gripper_open[0]
    stopped_buffer = 0
    for frame_index, current_gripper_open in enumerate(gripper_open):
        stopped = _is_stopped_array(
            gripper_open,
            joint_velocities,
            frame_index,
            stopped_buffer,
            velocity_tolerance,
        )
        gripper_changed = current_gripper_open != previous_gripper_open
        is_terminal = frame_index == len(gripper_open) - 1
        if frame_index != 0 and (gripper_changed or is_terminal or stopped):
            keyframes.append(frame_index)
        stopped_buffer = stopped_buffer_size if stopped else stopped_buffer - 1
        previous_gripper_open = current_gripper_open

    if len(keyframes) > 1 and keyframes[-1] - keyframes[-2] < final_merge_window:
        keyframes.pop(-2)
    return keyframes


def build_transition_frame_ids_from_arrays(
    gripper_open: np.ndarray,
    joint_velocities: np.ndarray,
    *,
    keep_stop_action: bool = False,
    **discovery_kwargs: Any,
) -> tuple[list[int], list[int]]:
    """Build current-to-next-keyframe indices from numeric arrays."""

    keyframes = discover_keyframes_from_arrays(
        gripper_open,
        joint_velocities,
        **discovery_kwargs,
    )
    control_frame_ids = [0, *[frame_id for frame_id in keyframes if frame_id != 0]]
    if len(control_frame_ids) < 2:
        raise ValueError(
            "A demonstration must contain an initial frame and a target keyframe."
        )
    current_frame_ids = control_frame_ids[:-1]
    target_frame_ids = control_frame_ids[1:]
    if keep_stop_action:
        current_frame_ids = [*current_frame_ids, control_frame_ids[-1]]
        target_frame_ids = [*target_frame_ids, control_frame_ids[-1]]
    return current_frame_ids, target_frame_ids


def build_transition_frame_ids_from_keyframes(
    keyframe_ids: Sequence[int] | np.ndarray,
    frame_count: int,
    *,
    keep_stop_action: bool = False,
) -> tuple[list[int], list[int]]:
    """Build transitions from keyframe ids already exported in the NPZ.

    This path intentionally performs no keyframe discovery. Stage A has already
    computed and persisted the ids, so Stage B only validates their bounds and
    pairs the initial frame with each successive keyframe.
    """

    if frame_count <= 0:
        raise ValueError("frame_count must be positive.")
    keyframe_array = np.asarray(keyframe_ids)
    if keyframe_array.ndim != 1:
        raise ValueError("keyframe_ids must have shape [K].")
    if not np.issubdtype(keyframe_array.dtype, np.integer):
        raise ValueError("keyframe_ids must contain integer frame indices.")
    keyframes = [int(frame_id) for frame_id in keyframe_array.tolist()]
    if not keyframes:
        raise ValueError("A demonstration must contain a target keyframe.")
    if any(frame_id <= 0 or frame_id >= frame_count for frame_id in keyframes):
        raise ValueError(
            f"Keyframe ids must be strictly inside [1, {frame_count}); "
            f"got {keyframes}."
        )
    if any(next_id <= current_id for current_id, next_id in zip(keyframes, keyframes[1:])):
        raise ValueError(f"Keyframe ids must be strictly increasing; got {keyframes}.")

    control_frame_ids = [0, *keyframes]
    current_frame_ids = control_frame_ids[:-1]
    target_frame_ids = control_frame_ids[1:]
    if keep_stop_action:
        current_frame_ids.append(control_frame_ids[-1])
        target_frame_ids.append(control_frame_ids[-1])
    return current_frame_ids, target_frame_ids


def discover_keyframes(
    demo: Sequence[Any],
    **discovery_kwargs: Any,
) -> list[int]:
    """Discover keyframes from an RLBench-like observation sequence."""

    if len(demo) == 0:
        raise ValueError("Cannot discover keyframes in an empty demonstration.")
    gripper_open = np.asarray([obs.gripper_open for obs in demo])
    joint_velocities = np.asarray([obs.joint_velocities for obs in demo])
    return discover_keyframes_from_arrays(
        gripper_open,
        joint_velocities,
        **discovery_kwargs,
    )


def build_control_frame_ids(
    demo: Sequence[Any],
    **discovery_kwargs: Any,
) -> list[int]:
    """Return the initial frame followed by all discovered keyframes."""

    keyframes = discover_keyframes(demo, **discovery_kwargs)
    return [0, *[frame_id for frame_id in keyframes if frame_id != 0]]


def build_transition_frame_ids(
    demo: Sequence[Any],
    *,
    keep_stop_action: bool = False,
    **discovery_kwargs: Any,
) -> tuple[list[int], list[int]]:
    """Return aligned current-frame and next-keyframe target indices."""

    if len(demo) == 0:
        raise ValueError("Cannot build transitions from an empty demonstration.")
    gripper_open = np.asarray([obs.gripper_open for obs in demo])
    joint_velocities = np.asarray([obs.joint_velocities for obs in demo])
    return build_transition_frame_ids_from_arrays(
        gripper_open,
        joint_velocities,
        keep_stop_action=keep_stop_action,
        **discovery_kwargs,
    )
