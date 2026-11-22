"""Load an official SigLIP2 checkpoint directory into the Hi3R-VLA adapters."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from torch import Tensor, nn
from transformers import AutoTokenizer, SiglipConfig, SiglipModel

# Checkpoint subdirectory holding the SigLIP tokenizer of a saved Hi3R-VLA model.
SIGLIP_TOKENIZER_DIR = "siglip_tokenizer"


def _validate_component(
    name: str,
    source: Mapping[str, Tensor],
    target: Mapping[str, Tensor],
) -> None:
    """Require exact keys and tensor shapes before mutating either module."""

    missing = sorted(target.keys() - source.keys())
    unexpected = sorted(source.keys() - target.keys())
    mismatched = [
        (key, tuple(source[key].shape), tuple(target[key].shape))
        for key in sorted(source.keys() & target.keys())
        if source[key].shape != target[key].shape
    ]
    if missing or unexpected or mismatched:
        raise RuntimeError(
            f"Invalid {name} checkpoint: missing={missing}, "
            f"unexpected={unexpected}, shape_mismatches={mismatched}"
        )


def read_siglip_architecture(checkpoint_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Return the serialized text/vision tower configs of a local SigLIP checkpoint."""

    config = SiglipConfig.from_pretrained(checkpoint_dir, local_files_only=True)
    return {
        "siglip_text_config": config.text_config.to_dict(),
        "siglip_vision_config": config.vision_config.to_dict(),
    }


def load_siglip_tokenizer(path: str | Path):
    """Load the SigLIP2 Gemma tokenizer from a local directory."""

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def load_siglip_checkpoint(
    text_encoder: nn.Module,
    visual_trunk: nn.Module | None,
    checkpoint_dir: str | Path,
) -> None:
    """Atomically load SigLIP text (and optionally vision) weights and the tokenizer.

    ``checkpoint_dir`` is a local ``hf download`` of a fixed-resolution SigLIP2
    model (``model_type: siglip``). Pooling heads and ``logit_scale/bias`` are
    not part of the Hi3R-VLA adapters and are dropped; every other key and shape
    must match exactly before either module is mutated.
    """

    model = SiglipModel.from_pretrained(checkpoint_dir, local_files_only=True)
    text_state = {
        key: value
        for key, value in model.text_model.state_dict().items()
        if not key.startswith("head.")
    }
    _validate_component("SigLIP text", text_state, text_encoder.text_model.state_dict())
    vision_state = None
    if visual_trunk is not None:
        vision_state = {
            key: value
            for key, value in model.vision_model.state_dict().items()
            if not key.startswith("head.")
        }
        _validate_component("SigLIP vision", vision_state, visual_trunk.state_dict())
    tokenizer = load_siglip_tokenizer(checkpoint_dir)

    text_encoder.text_model.load_state_dict(text_state, strict=True)
    if visual_trunk is not None:
        visual_trunk.load_state_dict(vision_state, strict=True)
    text_encoder.tokenizer = tokenizer


__all__ = ["SIGLIP_TOKENIZER_DIR", "load_siglip_checkpoint", "load_siglip_tokenizer", "read_siglip_architecture"]
