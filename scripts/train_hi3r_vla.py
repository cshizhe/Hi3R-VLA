"""Standalone training entrypoint for Hi3R-VLA."""

from __future__ import annotations

import inspect
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# The SigLIP2 fast tokenizer runs in the main process; DataLoader workers forked
# after its first call would otherwise warn and disable its thread pool.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import yaml
from accelerate.logging import get_logger
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from transformers import HfArgumentParser, TrainerCallback, TrainingArguments, set_seed

from hi3r_vla.data.collators import Hi3RVLADataCollator
from hi3r_vla.data.robot.contract import RepoContract
from hi3r_vla.data.robot.multi_data import MultiLeRobotDataset
from hi3r_vla.data.schema import DataConfig
from hi3r_vla.model.configuration_hi3r_vla import (
    Hi3RVLAConfig,
)
from hi3r_vla.model.modeling_hi3r_vla import Hi3RVLAModel
from hi3r_vla.model.pointcloud.text_adapters import PointTextAdaLN
from hi3r_vla.model.processor_hi3r_vla import Hi3RVLAProcessor
from hi3r_vla.model.vision import read_siglip_architecture
from hi3r_vla.train.script_utils import (
    add_handler_to_logger,
    compute_dtype,
    find_resume_checkpoint,
    log_trainable_parameters,
    remove_incomplete_checkpoints,
    save_data_config,
    save_model_config,
    save_training_arguments,
)
from hi3r_vla.train.trainer import LATEST_CHECKPOINT_DIR, VLATrainer


LOGGER = add_handler_to_logger(get_logger(__name__, log_level="INFO"))
# Weights, config, and the Gemma tokenizer; matches job_scripts/jz/download_models.slurm.
SIGLIP_DOWNLOAD_PATTERNS = ["*.json", "*.safetensors", "tokenizer.model"]


@dataclass
class Hi3RVLATrainingArguments(TrainingArguments):
    """Training and RGB-D dataset settings for Hi3R-VLA.

    The architecture is not part of these arguments: it comes from the
    ``--model-config`` YAML (Hi3RVLAConfig arguments) for a fresh model, or
    from the checkpoint config when resuming or warm-starting.
    """

    data_path: str | None = field(
        default=None, metadata={"help": "Path to a Hi3R-VLA data YAML."}
    )
    model_config: str | None = field(
        default=None,
        metadata={
            "help": "Model YAML of Hi3RVLAConfig arguments; copied into the run directory. "
            "Required for a fresh model, checked against the checkpoint otherwise."
        },
    )
    model_overrides: list[str] = field(
        default_factory=list,
        metadata={"help": "KEY=VALUE pairs (YAML values) applied on top of --model-config."},
    )
    max_npoints: int | None = field(
        default=None,
        metadata={
            "help": "If set, overrides max_npoints of every lerobot dataset in the data YAML."
        },
    )
    augment_pc_rot: int | None = field(
        default=None,
        metadata={
            "help": "If set, overrides augment_pc_rot (max random z rotation in degrees) of "
            "every lerobot dataset in the data YAML."
        },
    )
    model_name_or_path: str | None = None
    siglip_pretrained_root: str | None = field(
        default=None,
        metadata={
            "help": "Directory of local SigLIP2 downloads; loads "
            "<root>/<basename of siglip_model_name> (e.g. siglip2-so400m-patch16-256). "
            "Unset: the cached Hugging Face hub snapshot of siglip_model_name. A missing "
            "checkpoint is downloaded from the Hugging Face hub unless HF_HUB_OFFLINE=1."
        },
    )
    ptv3_checkpoint_path: str | None = None
    auto_resume: bool = True
    latest_save_steps: int | None = field(
        default=None,
        metadata={
            "help": "If set and > 0, also save a resumable checkpoint to latest-checkpoint every this many "
            "steps, outside --save-total-limit; it is removed when training finishes."
        },
    )
    text_trainable_layers: int = field(
        default=0,
        metadata={
            "help": "Final Transformer blocks of the SigLIP2 text encoder to "
            "fine-tune; the output LayerNorm and resizer always train."
        },
    )

    lerobot_data_video_backend: str = "torchcodec"
    download_videos: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.output_dir:
            raise ValueError("Hi3R-VLA training requires --output-dir.")
        if not self.data_path:
            raise ValueError("Hi3R-VLA training requires --data-path.")
        if self.gradient_checkpointing:
            raise ValueError(
                "Hi3R-VLA does not yet implement activation checkpointing; "
                "set --gradient-checkpointing false."
            )
        if not self.bf16 and not self.fp16:
            raise ValueError(
                "Hi3R-VLA controller requires CUDA FlashAttention; set --bf16 "
                "true or --fp16 true."
            )
        # Hi3RVLAModel.forward accepts a packed keyword contract. Removing
        # columns based on its **kwargs signature would discard required tensors.
        self.remove_unused_columns = False


class CurrentStepIntervalsCallback(TrainerCallback):
    """Use this run's logging/eval/save intervals when resuming.

    Trainer replaces its state with the checkpoint's ``trainer_state.json``,
    which stores the intervals of the run that wrote it. This callback runs
    after that load and recomputes them from the current arguments.
    """

    def on_train_begin(self, args, state, control, **kwargs):
        state.compute_steps(args, state.max_steps)


def parse_args() -> Hi3RVLATrainingArguments:
    """Parse the standalone Hi3R-VLA training arguments."""

    parser = HfArgumentParser(Hi3RVLATrainingArguments)
    (args,) = parser.parse_args_into_dataclasses()
    return args


def parameter_counts_by_component(model: torch.nn.Module) -> dict[str, tuple[int, int]]:
    """Return total and trainable parameter counts for each top-level component."""

    return {
        name: (
            sum(parameter.numel() for parameter in module.parameters()),
            sum(
                parameter.numel()
                for parameter in module.parameters()
                if parameter.requires_grad
            ),
        )
        for name, module in model.named_children()
    }


def log_parameter_summary(model: torch.nn.Module) -> None:
    """Log global and top-level trainable parameter counts on the main process."""

    log_trainable_parameters(model, LOGGER)
    for name, (total, trainable) in parameter_counts_by_component(model).items():
        LOGGER.info(
            f"parameters[{name}]: total={total:,}, trainable={trainable:,}",
            main_process_only=True,
        )


# Hi3RVLAConfig arguments that the training script sets, not the model YAML.
RUNTIME_CONFIG_KEYS = {
    "action_loss_groups",
    "ptv3_in_channels",
    "text_trainable_layers",
    "vl_checkpoint_path",
    "siglip_text_config",
    "siglip_vision_config",
    "ptv3_checkpoint_path",
}
# Keys that a warm start adapts to the requested model config: index-embedding
# sizes, and the weightless pooling grid of the controller image tokens.
WARM_START_RESIZABLE_KEYS = (
    "action_chunk_size",
    "controller_image_max_cameras",
    "controller_image_token_grid",
)


def read_model_config(args: Hi3RVLATrainingArguments) -> dict[str, Any] | None:
    """Return the requested Hi3RVLAConfig arguments, or None without a YAML."""

    if not args.model_config:
        if args.model_overrides:
            raise ValueError("--model-overrides requires --model-config.")
        return None
    with open(args.model_config, encoding="utf-8") as stream:
        values = yaml.safe_load(stream) or {}
    for item in args.model_overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--model-overrides expects KEY=VALUE, got {item!r}.")
        values[key] = yaml.safe_load(value)
    # PretrainedConfig keeps unknown kwargs as attributes, so reject typos here.
    known = set(inspect.signature(Hi3RVLAConfig.__init__).parameters) - {"self", "kwargs"}
    unknown = sorted(set(values) - (known - RUNTIME_CONFIG_KEYS))
    if unknown:
        raise ValueError(f"{args.model_config}: unknown Hi3RVLAConfig arguments {unknown}.")
    return values


def _find_siglip_checkpoint(name: str, local_dir: Path | None) -> Path | None:
    """Return the staged SigLIP2 directory if it holds a config and weights, else None.

    A hub-cache snapshot directory exists as soon as a download starts, so a
    partial (interrupted or in-progress) snapshot is treated as missing.
    """

    if local_dir is None:
        try:
            local_dir = Path(snapshot_download(name, local_files_only=True))
        except LocalEntryNotFoundError:
            return None
    if (local_dir / "config.json").is_file() and any(local_dir.glob("*.safetensors")):
        return local_dir
    return None


def resolve_siglip_checkpoint(args: Hi3RVLATrainingArguments, name: str) -> Path:
    """Return a local SigLIP2 checkpoint directory, downloading it if it is missing.

    With ``--siglip-pretrained-root`` the checkpoint lives at
    ``<root>/<basename of name>``; otherwise in the Hugging Face hub cache
    (HF_HOME / HF_HUB_CACHE). The main process looks up (and, if needed,
    downloads or resumes) the checkpoint before the other ranks look it up, so
    every rank sees the completed files and reaches the same barrier. Downloading
    fails under ``HF_HUB_OFFLINE=1``.
    """

    local_dir = (
        Path(args.siglip_pretrained_root) / name.split("/")[-1]
        if args.siglip_pretrained_root
        else None
    )
    with args.main_process_first(local=False, desc=f"SigLIP2 {name} lookup"):
        checkpoint_dir = _find_siglip_checkpoint(name, local_dir)
        if checkpoint_dir is None:
            LOGGER.info(f"Downloading SigLIP2 checkpoint {name} from the Hugging Face hub")
            checkpoint_dir = Path(
                snapshot_download(name, allow_patterns=SIGLIP_DOWNLOAD_PATTERNS, local_dir=local_dir)
            )
    return checkpoint_dir


def resolve_model_config(
    args: Hi3RVLATrainingArguments,
    requested: dict[str, Any] | None,
    pretrained_path: str | None,
    warm_start: bool,
) -> Hi3RVLAConfig:
    """Build a fresh config from the YAML, or load and check the checkpoint config.

    A checkpoint fixes the architecture: every requested value except
    ``action_loss_weights`` (re-applied after loading) must match it. A warm
    start additionally takes ``WARM_START_RESIZABLE_KEYS`` from the request;
    ``build_model`` applies them to the model after a strict load.
    """

    if not pretrained_path:
        if requested is None:
            raise ValueError("A fresh Hi3R-VLA model requires --model-config.")
        checkpoint_path = resolve_siglip_checkpoint(
            args,
            requested.get("siglip_model_name")
            or inspect.signature(Hi3RVLAConfig.__init__).parameters["siglip_model_name"].default,
        )
        return Hi3RVLAConfig(
            **requested,
            **read_siglip_architecture(checkpoint_path),
            text_trainable_layers=args.text_trainable_layers,
            vl_checkpoint_path=str(checkpoint_path),
            ptv3_checkpoint_path=args.ptv3_checkpoint_path,
        )
    config = Hi3RVLAConfig.from_pretrained(pretrained_path)
    if requested is not None:
        # Runtime fields (e.g. SigLIP2 sub-configs) are not in the YAML; take them
        # from the checkpoint so the comparison config is complete.
        runtime = {name: getattr(config, name) for name in RUNTIME_CONFIG_KEYS}
        expected = Hi3RVLAConfig(**requested, **runtime)

        def normalize(value: Any) -> Any:
            return json.loads(json.dumps(value))

        resizable = WARM_START_RESIZABLE_KEYS if warm_start else ()
        mismatches = [
            f"{name}: checkpoint={getattr(config, name, None)!r}, requested={getattr(expected, name)!r}"
            for name in requested
            if name != "action_loss_weights"
            and name not in resizable
            and normalize(getattr(config, name, None)) != normalize(getattr(expected, name))
        ]
        if mismatches:
            raise ValueError(
                f"Checkpoint {pretrained_path} and {args.model_config} differ: "
                + "; ".join(mismatches)
            )
        for name in resizable:
            if name in requested:
                setattr(config, name, getattr(expected, name))
    return config


def resolve_resume_checkpoint(args: Hi3RVLATrainingArguments) -> str | None:
    """Resolve an explicit or automatic Trainer checkpoint without mutating it."""

    requested = args.resume_from_checkpoint
    if requested and requested != "last":
        checkpoint = Path(requested)
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {checkpoint}")
        return str(checkpoint)

    last_checkpoint = find_resume_checkpoint(args.output_dir)
    if requested == "last" and last_checkpoint is None:
        raise FileNotFoundError(
            f"No Trainer checkpoint was found under {args.output_dir}."
        )
    if requested == "last" or args.auto_resume:
        return last_checkpoint
    return None


def _validate_checkpoint_action_layout(
    checkpoint: str, repos: dict[str, RepoContract], warm_start: bool
) -> None:
    """Prevent silently shifting action components when loading existing weights.

    A checkpoint without a saved ``arm_layout`` (or ``None``) matches a single-arm
    layout: its tensors differ from the single-vector layout only by the arm axis.
    A warm start skips repos absent from the checkpoint, which saved no layout to
    compare (e.g. a bimanual benchmark initialized from a single-arm pretraining).
    """

    processor_path = Path(checkpoint) / Hi3RVLAProcessor.processor_config_name
    saved = {}
    if processor_path.is_file():
        with processor_path.open(encoding="utf-8") as stream:
            saved = json.load(stream).get("repos", {})
    for repo_id, contract in repos.items():
        if warm_start and repo_id not in saved:
            continue
        saved_contract = saved.get(repo_id, {})
        if bool(saved_contract.get("prepend_next_state_xyz", False)) != contract.prepend_next_state_xyz:
            raise ValueError(
                f"{repo_id}: checkpoint and dataset prepend_next_state_xyz differ. "
                "Start a fresh run without this checkpoint for the new action layout."
            )
        layout = None if contract.arm_layout is None else contract.arm_layout.to_dict()
        saved_layout = saved_contract.get("arm_layout")
        if (layout or {}).get("slices", [[[0, 0]]]) != (saved_layout or {}).get("slices", [[[0, 0]]]):
            if layout is not None and saved_layout is None and len(layout["arm_ids"]) == 1:
                continue
            raise ValueError(
                f"{repo_id}: checkpoint and dataset arm_layout differ. "
                "Start a fresh run without this checkpoint for the new action layout."
            )


def configure_active_image_modules(model: Hi3RVLAModel) -> None:
    """Restore encoder trainability and enable active image/text conditioning.

    Transformers may replace parameters while loading a checkpoint through the
    meta device, which does not reliably preserve ``requires_grad``. Reapply
    the configured text policy and the frozen visual-trunk contract before
    constructing optimizer groups.
    """

    model.text_encoder.configure_trainable_layers(model.config.text_trainable_layers)
    if model.perception_encoder is not None:
        model.perception_encoder.trunk._freeze()
    adapters = model.point_backbone.image_adapters
    for module in (*adapters.encoder.values(), *adapters.decoder.values()):
        module.requires_grad_(True)
    if model.config.point_text_conditioning == "cross_attention":
        model.point_backbone.text_adapters.requires_grad_(True)
    if model.point_backbone.text_pooler is not None:
        model.point_backbone.text_pooler.requires_grad_(True)
        for module in model.point_backbone.modules():
            if isinstance(module, PointTextAdaLN):
                module.requires_grad_(True)
    denoiser = model.action_denoiser
    for module in (
        model.controller_image_memory,
        denoiser.position_encoder,
        denoiser.action_position_encoder,
    ):
        if module is not None:
            module.requires_grad_(True)


def _resize_embedding(name: str, old: torch.nn.Embedding, size: int) -> torch.nn.Embedding:
    """Return ``old`` with ``size`` rows: extra rows are dropped, new ones appended.

    Kept rows are the first ``min(old, size)``; appended rows use the
    ``N(0, 0.02)`` initialization of the fresh trajectory and camera embeddings.
    """

    if size == old.num_embeddings:
        LOGGER.info(f"Warm start: {name} keeps {size} rows", main_process_only=True)
        return old
    new = torch.nn.Embedding(size, old.embedding_dim).to(old.weight)
    torch.nn.init.normal_(new.weight, mean=0.0, std=0.02)
    kept = min(old.num_embeddings, size)
    new.weight.data[:kept] = old.weight.data[:kept]
    action = "truncated" if size < old.num_embeddings else f"padded {size - kept} new rows"
    LOGGER.info(
        f"Warm start: {name} resized from {old.num_embeddings} to {size} rows ({action})",
        main_process_only=True,
    )
    return new


def resize_warm_start_embeddings(model: Hi3RVLAModel, config: Hi3RVLAConfig) -> None:
    """Adapt the checkpoint's index embeddings and image token grid to ``config`` and record them."""

    denoiser = model.action_denoiser
    denoiser.trajectory_embedding = _resize_embedding(
        "action_denoiser.trajectory_embedding",
        denoiser.trajectory_embedding,
        config.action_chunk_size,
    )
    model.config.action_chunk_size = config.action_chunk_size
    memory = model.controller_image_memory
    if memory is not None:
        memory.token_grid = config.controller_image_token_grid
        model.config.controller_image_token_grid = config.controller_image_token_grid
    # Explicit camera lists have one slot per listed camera and are not resized.
    if memory is not None and memory.camera_indices is None:
        memory.camera_embedding = _resize_embedding(
            "controller_image_memory.camera_embedding",
            memory.camera_embedding,
            config.controller_image_max_cameras,
        )
        memory.num_slots = config.controller_image_max_cameras
        model.config.controller_image_max_cameras = config.controller_image_max_cameras


def build_model(
    args: Hi3RVLATrainingArguments,
    config: Hi3RVLAConfig,
    requested: dict[str, Any] | None,
    resume_checkpoint: str | None,
) -> Hi3RVLAModel:
    """Restore a composite model or initialize SigLIP2 and optional Utonia.

    A Trainer resume takes precedence over ``--model-name-or-path``, which only
    initializes the weights of a run without a checkpoint.
    """

    pretrained_path = resume_checkpoint or args.model_name_or_path
    dtype = compute_dtype(args)
    if pretrained_path:
        LOGGER.info(
            f"Loading composite Hi3R-VLA checkpoint from {pretrained_path}",
            main_process_only=True,
        )
        # A warm start loads the checkpoint's own architecture strictly, then resizes.
        load_config = config if resume_checkpoint else Hi3RVLAConfig.from_pretrained(pretrained_path)
        model = Hi3RVLAModel.from_pretrained(pretrained_path, config=load_config, dtype=dtype)
        if resume_checkpoint:
            if model.config.text_trainable_layers != args.text_trainable_layers:
                raise ValueError(
                    "Trainer resume requires the same text_trainable_layers as the "
                    "checkpoint; start from model_name_or_path for a new text "
                    "fine-tuning policy."
                )
        else:
            # A model-only checkpoint can be used as initialization with a new
            # text fine-tuning policy; no Trainer optimizer state is restored.
            model.config.text_trainable_layers = args.text_trainable_layers
            resize_warm_start_embeddings(model, config)
        if requested and requested.get("action_loss_weights") is not None:
            model.config.set_action_loss_weights(requested["action_loss_weights"])
    else:
        if args.ptv3_checkpoint_path and not Path(
            args.ptv3_checkpoint_path
        ).is_file():
            raise FileNotFoundError(
                "Hi3R-VLA Utonia initialization checkpoint does not exist: "
                f"--ptv3-checkpoint-path={args.ptv3_checkpoint_path}"
            )
        LOGGER.info("Initializing a fresh Hi3R-VLA model", main_process_only=True)
        model = Hi3RVLAModel(config)
        LOGGER.info(
            f"Loading SigLIP2 checkpoint from {config.vl_checkpoint_path}",
            main_process_only=True,
        )
        model.load_frozen_vl_checkpoint(config.vl_checkpoint_path)
        if args.ptv3_checkpoint_path:
            LOGGER.info(
                f"Loading Utonia checkpoint from {args.ptv3_checkpoint_path}",
                main_process_only=True,
            )
            incompatible = model.load_utonia_checkpoint(args.ptv3_checkpoint_path)
            LOGGER.info(
                "Loaded Utonia checkpoint: "
                f"missing_keys={len(incompatible.missing_keys)}, "
                f"unexpected_keys={len(incompatible.unexpected_keys)}",
                main_process_only=True,
            )
        else:
            LOGGER.info(
                "No Utonia checkpoint provided; keeping the initialized PTv3 weights",
                main_process_only=True,
            )
        model.to(dtype=dtype)
    configure_active_image_modules(model)
    # Trainer autocast keeps no float32 master weights. Store every trainable
    # parameter (e.g. the text resizer) in float32 so small AdamW updates are
    # not rounded away; frozen SigLIP2 weights stay in ``dtype``.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    LOGGER.info(
        f"Hi3R-VLA model is ready with dtype={dtype}",
        main_process_only=True,
    )
    return model


def dataset_overrides(args: Hi3RVLATrainingArguments) -> dict[str, Any]:
    """Return the per-dataset data YAML values replaced by command-line arguments."""

    overrides = {"max_npoints": args.max_npoints, "augment_pc_rot": args.augment_pc_rot}
    return {key: value for key, value in overrides.items() if value is not None}


def load_train_dataset(args: Hi3RVLATrainingArguments, config: Hi3RVLAConfig) -> Any:
    """Load calibrated RGB-D robot datasets for the packed Hi3R-VLA contract."""

    LOGGER.info(
        f"Loading Hi3R-VLA data config from {args.data_path} "
        f"with RGB backend={args.lerobot_data_video_backend}",
        main_process_only=True,
    )
    data_config = DataConfig.from_yaml(args.data_path)
    overrides = dataset_overrides(args)
    for lerobot_config in data_config.lerobot_datasets:
        for key, value in overrides.items():
            setattr(lerobot_config, key, value)
    dataset = MultiLeRobotDataset(
        data_configs=data_config.lerobot_datasets,
        image_transforms=None,
        download_videos=args.download_videos,
        video_backend=args.lerobot_data_video_backend,
        chunk_size=config.action_chunk_size,
        max_state_dim=config.max_state_dim,
    )
    num_arms = max(
        (len(robot_dataset.arm_layout.arm_ids) for robot_dataset in dataset._datasets
         if getattr(robot_dataset, "arm_layout", None) is not None),
        default=1,
    )
    if num_arms > config.max_num_arms:
        raise ValueError(
            f"The datasets have up to {num_arms} arms but max_num_arms={config.max_num_arms}."
        )
    if config.uses_xyz_normalization:
        for robot_dataset in dataset._datasets:
            robot_dataset.enable_spatial_geometry(include_state=config.use_robot_state)
    for robot_dataset in dataset._datasets:
        # Cached point_visibility uses the model's tolerances in every mode.
        robot_dataset.set_visibility_tolerances(
            visibility_abs_tolerance=config.visibility_abs_tolerance,
            visibility_rel_tolerance=config.visibility_rel_tolerance,
        )
        if config.uses_visual_trunk:
            robot_dataset.enable_camera_inputs()
    LOGGER.info(
        f"Loaded {len(data_config.lerobot_datasets)} RGB-D dataset(s) "
        f"with {len(dataset):,} total samples",
        main_process_only=True,
    )
    return dataset


def resolve_action_loss_groups(contract: RepoContract) -> dict[str, list[int | None]]:
    """Derive logging slices from the shared EEF action layout."""

    # TODO: Assume all datasets share the same action layout.
    # Support per-sample loss groups for mixed rotation or prepend-xyz layouts.
    if not contract.is_action_eef:
        return {"other_loss": [0, None]}
    offset = 3 if contract.prepend_next_state_xyz else 0
    rotation_dim = {"euler": 3, "quat": 4, "rot6d": 6}[contract.converted_rot_type]
    open_index = offset + 3 + rotation_dim
    groups = {"prepended_xyz_loss": [0, 3]} if offset else {}
    groups.update({
        "xyz_loss": [offset, offset + 3],
        "rotation_loss": [offset + 3, open_index],
        "open_loss": [open_index, open_index + 1],
        "other_loss": [open_index + 1, None],
    })
    return groups


def resolve_tracked_meta_losses(config: Hi3RVLAConfig) -> tuple[str, ...]:
    """Names of the scalar losses the trainer averages and writes to tensorboard."""

    return ("action_loss", *config.action_loss_groups)


def train() -> None:
    """Run or resume Hi3R-VLA training."""

    args = parse_args()
    set_seed(args.seed)
    effective_batch_size = (
        args.per_device_train_batch_size
        * args.gradient_accumulation_steps
        * max(args.world_size, 1)
    )
    LOGGER.info(
        f"Hi3R-VLA run: output_dir={args.output_dir}, run_name={args.run_name}",
        main_process_only=True,
    )
    LOGGER.info(
        f"Training setup: dtype={compute_dtype(args)}, world_size={args.world_size}, "
        f"per_device_batch_size={args.per_device_train_batch_size}, "
        f"gradient_accumulation_steps={args.gradient_accumulation_steps}, "
        f"effective_batch_size={effective_batch_size}",
        main_process_only=True,
    )
    resume_checkpoint = resolve_resume_checkpoint(args)
    if resume_checkpoint:
        LOGGER.info(
            f"Resuming Hi3R-VLA from {resume_checkpoint}",
            main_process_only=True,
        )
        if args.model_name_or_path:
            LOGGER.info(
                f"Ignoring --model-name-or-path {args.model_name_or_path}: "
                "the Trainer checkpoint already holds the weights",
                main_process_only=True,
            )
    else:
        LOGGER.info("No Trainer checkpoint selected", main_process_only=True)
    pretrained_path = resume_checkpoint or args.model_name_or_path
    requested = read_model_config(args)
    config = resolve_model_config(args, requested, pretrained_path, warm_start=resume_checkpoint is None)
    LOGGER.info(
        f"Model config from {pretrained_path or args.model_config}: "
        f"siglip={config.siglip_model_name}({config.vl_checkpoint_path}), "
        f"text_trainable_layers={config.text_trainable_layers}, "
        f"action_chunk_size={config.action_chunk_size}, "
        f"image_injection={config.image_injection_mode}, "
        f"controller_image_cameras={config.controller_image_cameras}"
        f"(max={config.controller_image_max_cameras}, grid={config.controller_image_token_grid}), "
        f"image_feature_dim={config.image_feature_dim}, "
        f"point_memory={config.point_memory_mode}, "
        f"point_text_conditioning={config.point_text_conditioning}, "
        f"controller_position_encoding={config.controller_position_encoding}, "
        f"controller={config.controller_num_blocks}x{config.controller_hidden_size}"
        f"/{config.controller_num_heads}, "
        f"state={config.use_robot_state}, max_num_arms={config.max_num_arms}, "
        f"RGB_backend={args.lerobot_data_video_backend}",
        main_process_only=True,
    )

    train_dataset = load_train_dataset(args, config)
    repos = train_dataset.repo_contracts
    if pretrained_path:
        _validate_checkpoint_action_layout(pretrained_path, repos, warm_start=resume_checkpoint is None)
    model = build_model(args, config, requested, resume_checkpoint)
    model.config.action_loss_groups = resolve_action_loss_groups(next(iter(repos.values())))
    log_parameter_summary(model)
    processor = Hi3RVLAProcessor(config=model.config, repos=repos)
    trainer = VLATrainer(
        model=model,
        processing_class=processor,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=None,
        data_collator=Hi3RVLADataCollator(
            max_state_dim=model.config.max_state_dim,
            max_action_dim=model.config.max_action_dim,
            max_num_arms=model.config.max_num_arms,
            include_camera_inputs=model.config.uses_visual_trunk,
            include_xyz_normalization=model.config.uses_xyz_normalization,
        ),
        tracked_meta_losses=resolve_tracked_meta_losses(model.config),
        # The model's **kwargs are the packed observation contract, not support
        # for Trainer's optional num_items_in_batch loss-scaling argument.
        force_model_accepts_loss_kwargs=False,
        latest_save_steps=args.latest_save_steps,
        callbacks=[CurrentStepIntervalsCallback()],
    )

    if trainer.accelerator.is_main_process:
        save_training_arguments(args)
        LOGGER.info(
            f"Saved training arguments to {Path(args.output_dir) / 'training_args.json'}"
        )
        saved_data_config = save_data_config(
            args.data_path, args.output_dir, dataset_overrides(args)
        )
        LOGGER.info(f"Saved data config to {saved_data_config}")
        if args.model_config:
            saved_model_config = save_model_config(args.model_config, args.output_dir)
            LOGGER.info(f"Saved model config to {saved_model_config}")
        for incomplete in remove_incomplete_checkpoints(args.output_dir):
            LOGGER.info(f"Removed incomplete checkpoint {incomplete}")
    LOGGER.info(
        f"Starting Hi3R-VLA training at global_step={trainer.state.global_step}",
        main_process_only=True,
    )
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_state()

    final_dir = Path(args.output_dir) / f"checkpoint-final-{trainer.state.global_step}"
    LOGGER.info(
        f"Training finished at global_step={trainer.state.global_step}; "
        f"saving final checkpoint to {final_dir}",
        main_process_only=True,
    )
    trainer.save_model(str(final_dir))
    if args.should_save:
        processor.save_pretrained(final_dir)
        for name in (LATEST_CHECKPOINT_DIR, f"{LATEST_CHECKPOINT_DIR}.old"):
            shutil.rmtree(Path(args.output_dir) / name, ignore_errors=True)
    LOGGER.info(
        f"Saved final Hi3R-VLA checkpoint to {final_dir}",
        main_process_only=True,
    )


if __name__ == "__main__":
    train()
