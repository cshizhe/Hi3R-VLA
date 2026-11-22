"""Batch-first adapter around a frozen SigLIP2 text tower."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from transformers.models.siglip.configuration_siglip import SiglipTextConfig
from transformers.models.siglip.modeling_siglip import SiglipEncoder, SiglipTextEmbeddings

from .vision_trunk import siglip_module_config

TEXT_MEMORY_CACHE_SIZE = 1024


class SigLIPTextTower(nn.Module):
    """Official SigLIP text modules, named like ``text_model.*`` minus ``head.*``."""

    def __init__(self, config: SiglipTextConfig) -> None:
        super().__init__()
        self.embeddings = SiglipTextEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)


class SigLIPTextEncoder(nn.Module):
    """Adapt the SigLIP2 text tower to the Hi3R-VLA text-memory contract.

    Instructions are lowercased and padded to the full ``max_position_embeddings``
    context (64) without an attention mask, which matches SigLIP pretraining:
    the tower is bidirectional and attends to padding. ``forward`` returns
    ``(memory, text_is_pad)`` with memory ``[B,L+1,d_model]``: the first ``L``
    positions are the batch-trimmed tokens through EOS, and the last one is the
    final context position, which SigLIP pools for its contrastive embedding and
    is always valid. ``text_is_pad=True`` marks padding.

    The pretrained ``final_layer_norm`` and a new ``resizer`` (text width to
    ``d_model``) are always trainable; ``trainable_layers`` additionally trains
    the last Transformer blocks. With frozen blocks, full-context features
    before ``final_layer_norm`` are cached per instruction, keyed by device,
    weight dtype, autocast and inference mode. The tokenizer is attached by the
    checkpoint loader or ``Hi3RVLAModel.from_pretrained``.
    """

    def __init__(
        self, text_config: dict[str, Any], d_model: int, trainable_layers: int = 0
    ) -> None:
        super().__init__()
        config = siglip_module_config(text_config, SiglipTextConfig)
        self.context_length = config.max_position_embeddings
        self.text_model = SigLIPTextTower(config)
        self.resizer = nn.Linear(config.hidden_size, d_model)
        self.tokenizer = None
        self._memory_cache: OrderedDict[tuple, Tensor] = OrderedDict()
        self._register_load_state_dict_pre_hook(self._clear_memory_cache)
        self.text_model._register_load_state_dict_pre_hook(self._clear_memory_cache)
        self.trainable_layers = 0
        self.configure_trainable_layers(trainable_layers)

    def _clear_memory_cache(self, *_) -> None:
        self._memory_cache.clear()

    def _apply(self, fn, recurse: bool = True):
        """Invalidate cached features when moving or casting model weights."""

        self._clear_memory_cache()
        return super()._apply(fn, recurse=recurse)

    def configure_trainable_layers(self, trainable_layers: int) -> None:
        """Train the output adaptation and optionally the last Transformer blocks."""

        layers = self.text_model.encoder.layers
        if not 0 <= trainable_layers <= len(layers):
            raise ValueError(
                f"SigLIP text trainable_layers must be between 0 and {len(layers)}, "
                f"got {trainable_layers}."
            )
        self.text_model.requires_grad_(False)
        if trainable_layers:
            layers[-trainable_layers:].requires_grad_(True)
        self.text_model.final_layer_norm.requires_grad_(True)
        self.resizer.requires_grad_(True)
        self.trainable_layers = int(trainable_layers)
        self._clear_memory_cache()
        self.train(self.training)

    def train(self, mode: bool = True):
        """Keep frozen Transformer blocks in eval mode during parent training."""

        nn.Module.train(self, mode)
        self.text_model.embeddings.eval()
        for layer in self.text_model.encoder.layers[: len(self.text_model.encoder.layers) - self.trainable_layers]:
            layer.eval()
        return self

    def _encode_token_batch(self, input_ids: Tensor) -> Tensor:
        """Return Transformer features ``[B,context_length,width]`` before final LN."""

        with torch.set_grad_enabled(torch.is_grad_enabled() and self.trainable_layers > 0):
            hidden = self.text_model.embeddings(input_ids=input_ids)
            for layer in self.text_model.encoder.layers:
                hidden = layer(hidden, None)
            return hidden

    def forward(self, text: str | Sequence[str], device: torch.device | None = None):
        """Tokenize and encode instructions, truncating to the SigLIP context."""

        if self.tokenizer is None:
            raise RuntimeError("SigLIPTextEncoder has no tokenizer; load a SigLIP checkpoint first.")
        text = [text] if isinstance(text, str) else list(text)
        target_device = device or next(self.parameters()).device
        input_ids = self.tokenizer(
            [string.lower() for string in text],
            padding="max_length",
            max_length=self.context_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids
        # Right padding: the last non-pad position holds EOS.
        eos_position = ((input_ids != self.tokenizer.pad_token_id).sum(-1) - 1).to(target_device)
        length = int(eos_position.max().item()) + 1
        hidden = self._cached_memory(text, input_ids, target_device)
        hidden = torch.cat([hidden[:, :length], hidden[:, -1:]], dim=1)
        memory = self.resizer(self.text_model.final_layer_norm(hidden))
        text_is_pad = torch.cat(
            [
                torch.arange(length, device=target_device) > eos_position[:, None],
                eos_position.new_zeros(len(text), 1, dtype=torch.bool),
            ],
            dim=1,
        )
        return memory, text_is_pad

    def _cached_memory(self, text: list[str], input_ids: Tensor, device: torch.device) -> Tensor:
        """Cache frozen full-context features ``[B,context_length,width]``."""

        if self.trainable_layers:
            return self._encode_token_batch(input_ids.to(device))
        device = torch.device(device)
        autocast = torch.is_autocast_enabled(device.type) if device.type in ("cuda", "cpu") else False
        mode = (str(device), self.text_model.embeddings.token_embedding.weight.dtype, autocast,
                torch.get_autocast_dtype(device.type) if autocast else None, torch.is_inference_mode_enabled())
        missing = list(dict.fromkeys(string for string in text if (string, *mode) not in self._memory_cache))
        if missing:
            rows = [text.index(string) for string in missing]
            encoded = self._encode_token_batch(input_ids[rows].to(device))
            for string, row in zip(missing, encoded):
                self._memory_cache[(string, *mode)] = row.clone()  # not a view pinning the whole batch
        for string in text:
            self._memory_cache.move_to_end((string, *mode))
        hidden = torch.stack([self._memory_cache[(string, *mode)] for string in text])
        while len(self._memory_cache) > TEXT_MEMORY_CACHE_SIZE:
            self._memory_cache.popitem(last=False)
        return hidden


__all__ = ["SigLIPTextEncoder", "SigLIPTextTower"]
