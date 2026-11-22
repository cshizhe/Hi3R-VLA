"""Training-run helpers: checkpoints, run metadata, and logging."""

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers.trainer import TRAINER_STATE_NAME
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from hi3r_vla.train.trainer import LATEST_CHECKPOINT_DIR


def log_trainable_parameters(model, logger) -> None:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = trainable_params / total_params * 100 if total_params else 0
    logger.warning(
        f"{total_params=}, {trainable_params=}, [{trainable_pct}%]",
        main_process_only=True,
    )


def compute_dtype(training_args) -> torch.dtype:
    """Return the floating-point dtype requested by training arguments."""

    if training_args.bf16:
        return torch.bfloat16
    if training_args.fp16:
        return torch.float16
    return torch.float32


def _numbered_checkpoints(output_dir: Path) -> list[Path]:
    """Return the ``checkpoint-N`` folders under ``output_dir``."""

    return [
        path
        for path in output_dir.glob(f"{PREFIX_CHECKPOINT_DIR}-*")
        if re.fullmatch(rf"{PREFIX_CHECKPOINT_DIR}-\d+", path.name) and path.is_dir()
    ]


def _checkpoint_step(path: Path) -> int | None:
    """Return the global step of a complete Trainer checkpoint, else ``None``.

    Trainer writes ``trainer_state.json`` last, so it marks a finished save.
    """

    state_path = path / TRAINER_STATE_NAME
    return json.loads(state_path.read_text())["global_step"] if state_path.is_file() else None


def find_resume_checkpoint(output_dir: str | Path) -> str | None:
    """Return the most advanced complete Trainer checkpoint under ``output_dir``.

    ``latest-checkpoint`` is preferred, then ``latest-checkpoint.old`` (left by a
    save interrupted mid-swap), then ``checkpoint-N``; a numbered checkpoint wins
    only when its step is higher, e.g. after a kill between a milestone save and
    the next latest save.
    """

    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return None
    candidates = [output_dir / LATEST_CHECKPOINT_DIR, output_dir / f"{LATEST_CHECKPOINT_DIR}.old"]
    candidates += _numbered_checkpoints(output_dir)
    steps = {path: step for path in candidates if (step := _checkpoint_step(path)) is not None}
    # max() keeps the first of equal steps, i.e. the candidate order above.
    return str(max(steps, key=steps.get)) if steps else None


def remove_incomplete_checkpoints(output_dir: str | Path) -> list[Path]:
    """Delete ``checkpoint-N`` folders without ``trainer_state.json``.

    A job killed mid-save leaves such a folder; it cannot be resumed but would
    still count toward ``save_total_limit``.
    """

    incomplete = [path for path in _numbered_checkpoints(Path(output_dir)) if _checkpoint_step(path) is None]
    for path in incomplete:
        shutil.rmtree(path)
    return incomplete


def save_training_arguments(
    training_args, output_dir: str | Path | None = None
) -> Path:
    """Save a stable JSON copy of the effective training arguments."""

    output_dir = Path(output_dir or training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "training_args.json"
    with open(output_path, "w", encoding="utf-8") as stream:
        json.dump(training_args.to_dict(), stream, indent=2, sort_keys=True)
        stream.write("\n")
    return output_path


def save_data_config(
    data_path: str, output_dir: str | Path, dataset_overrides: dict[str, Any] | None = None
) -> Path:
    """Save the source data YAML into the run directory once.

    ``dataset_overrides`` (e.g. ``max_npoints``, ``augment_pc_rot``) are written into
    every ``lerobot_datasets`` entry of the saved copy, matching the per-dataset
    overrides applied at training time; the source YAML is never modified.
    """

    source = Path(data_path).expanduser().resolve()
    destination = Path(output_dir) / "data_config.yaml"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    if not dataset_overrides:
        shutil.copy2(source, destination)
        return destination
    with source.open() as f:
        raw = yaml.safe_load(f)
    for entry in raw.get("lerobot_datasets") or []:
        entry.update(dataset_overrides)
    with destination.open("w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)
    return destination


def save_model_config(model_config: str | Path, output_dir: str | Path) -> Path:
    """Save the model YAML passed with ``--model-config`` into the run directory once."""

    destination = Path(output_dir) / "model_config.yaml"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(Path(model_config).expanduser(), destination)
    return destination


def add_handler_to_logger(logger):
    """Attach an INFO console handler to an Accelerate ``MultiProcessAdapter`` logger."""

    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger
