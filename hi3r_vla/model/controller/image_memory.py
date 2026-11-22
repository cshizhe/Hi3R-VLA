"""Selected camera patch tokens appended to the controller text memory."""

from __future__ import annotations

from collections.abc import Sequence

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


class ControllerImageMemory(nn.Module):
    """Turn selected cameras' fused feature maps into controller memory tokens.

    Cameras are addressed by their local index within each sample, i.e. their
    position in the dataset's ``select_video_keys``; the packed camera axis is
    sample-major in that order. ``camera_indices`` fixes the slots to those
    local indices, which every sample must provide; ``None`` ("all") gives
    ``num_slots`` slots holding each sample's cameras ``0 .. C_b-1``, with the
    slots beyond ``C_b`` padded. Each selected ``[H,Hf,Wf]`` map is first cropped
    to the patches overlapping the letterbox content box (dropping padding-only
    rows/columns; a no-op for images with the input's aspect ratio), then
    optionally pooled to ``token_grid`` ``(h, w)`` by adaptive average pooling and
    offset by a learned embedding of its camera slot; the maps already have the
    controller width ``hidden_size``, so there is no projection. Tokens
    are ordered camera slot major, then row-major over the grid, and carry no
    3D position: the controller reads them through its text cross attention.
    """

    def __init__(
        self,
        hidden_size: int,
        camera_indices: Sequence[int] | None,
        num_slots: int,
        token_grid: tuple[int, int] | None = None,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.token_grid = None if token_grid is None else tuple(token_grid)
        # A plain tuple rather than a buffer: it is derived from the config, and
        # checkpoint loading would cast a buffer in this fp32-kept module to float.
        self.camera_indices = None if camera_indices is None else tuple(camera_indices)
        self.num_slots = num_slots
        self.camera_embedding = nn.Embedding(num_slots, hidden_size)
        nn.init.normal_(self.camera_embedding.weight, mean=0.0, std=0.02)

    def forward(
        self, camera_feature_maps: Tensor, camera_offsets: Tensor, content_box_xyxy: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return float32 tokens ``[B,S*P,H]`` and their ``is_pad [B,S*P]`` (True for padded slots).

        ``camera_feature_maps [sum(C_b),H,Hf,Wf]`` are the fused per-camera maps
        and ``camera_offsets [B+1]`` their per-sample boundaries.
        ``content_box_xyxy [sum(C_b),4]`` is the half-open letterbox content box in
        input pixels; all cameras share it because they are stacked at one size.
        """

        slots = (
            torch.arange(self.num_slots, device=camera_offsets.device)
            if self.camera_indices is None
            else camera_offsets.new_tensor(self.camera_indices)
        )
        # [B,S] packed camera index of every slot; valid where the sample owns it.
        index = camera_offsets[:-1, None] + slots[None]
        is_valid = index < camera_offsets[1:, None]
        if self.camera_indices is not None:
            if not bool(is_valid.all()):
                raise ValueError(
                    "controller_image_cameras selects a camera that a sample does not provide."
                )
        elif bool((torch.diff(camera_offsets) > self.num_slots).any()):
            raise ValueError(
                "A sample has more cameras than controller_image_max_cameras slots."
            )
        # Padded slots gather one of the sample's own cameras; their tokens are masked.
        index = torch.where(is_valid, index, camera_offsets[:-1, None])
        # Patches overlapping the content box; P is the cropped grid's token count.
        x0, y0, x1, y1 = content_box_xyxy[0].tolist()
        rows = slice(math.floor(y0 / self.patch_size), math.ceil(y1 / self.patch_size))
        columns = slice(math.floor(x0 / self.patch_size), math.ceil(x1 / self.patch_size))
        maps = camera_feature_maps[index.flatten()][..., rows, columns]
        if self.token_grid is not None:
            maps = F.adaptive_avg_pool2d(maps, self.token_grid)
        batch_size, num_slots = index.shape
        # [B,S,P,H] -> [B,S*P,H]
        tokens = maps.flatten(2).transpose(1, 2).reshape(batch_size, num_slots, -1, maps.shape[1])
        tokens = tokens.float() + self.camera_embedding.weight[None, :, None]
        tokens = tokens.flatten(1, 2)
        is_pad = (~is_valid)[:, :, None].expand(-1, -1, tokens.shape[1] // num_slots).flatten(1)
        return tokens, is_pad


__all__ = ["ControllerImageMemory"]
