# Copyright 2025 EO-Robotics Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
import shutil
from pathlib import Path

import torch
from transformers import Trainer
from transformers.trainer import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    logger,
)
from transformers.trainer_pt_utils import nested_gather
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

BYTES_PER_GIB = 1024**3
# Rolling resume checkpoint; its name must not match ``checkpoint-*`` so that
# Trainer's ``save_total_limit`` rotation neither counts nor deletes it.
LATEST_CHECKPOINT_DIR = "latest-checkpoint"


class MetaLossesTrainerState(TrainerCallback):
    def __init__(self, meta_losses: list[str]):
        self.meta_losses = meta_losses

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        control.meta_losses = {k: torch.tensor(0.0, device=args.device) for k in self.meta_losses}
        control.meta_losses_last_logged_step = state.global_step
        return control


class VLATrainer(Trainer):
    """Trainer with configurable meta-loss logging and model loss kwargs.

    ``tracked_meta_losses`` customizes the output losses accumulated by the
    logging callback. ``force_model_accepts_loss_kwargs`` overrides Transformers'
    signature inference for models whose ``**kwargs`` represent packed inputs.
    A positive ``latest_save_steps`` (``None`` or 0 disables it) also saves a
    resumable checkpoint to ``latest-checkpoint`` every that many steps, outside
    ``save_total_limit``.
    A non-finite training loss stops training before the optimizer step (see
    ``_raise_nonfinite_loss``).
    """

    meta_losses: tuple[str, ...] = ("action_loss",)

    def __init__(
        self,
        *args,
        tracked_meta_losses: tuple[str, ...] | None = None,
        force_model_accepts_loss_kwargs: bool | None = None,
        latest_save_steps: int | None = None,
        **kwargs,
    ):
        if tracked_meta_losses is not None:
            self.meta_losses = tuple(tracked_meta_losses)
        self.latest_save_steps = latest_save_steps
        self._latest_checked_step = -1
        self._step_loss_terms: list[dict[str, torch.Tensor]] = []
        super().__init__(*args, **kwargs)
        if force_model_accepts_loss_kwargs is not None:
            self.model_accepts_loss_kwargs = force_model_accepts_loss_kwargs
        self.add_callback(MetaLossesTrainerState(list(self.meta_losses)))

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Run one micro-step and stop on a non-finite loss before the optimizer step.

        Trainer already synchronizes on the returned loss for its NaN filter, so
        the ``isfinite`` check adds no extra host-device synchronization.
        """
        self._step_loss_terms = []
        loss = super().training_step(model, inputs, num_items_in_batch)
        if not torch.isfinite(loss):
            self._raise_nonfinite_loss(loss, inputs)
        return loss

    def _raise_nonfinite_loss(self, loss, inputs):
        """Dump the offending batch and raise with its per-pass component losses."""
        step = self.state.global_step + 1
        rank = self.args.process_index
        dump_path = Path(self.args.output_dir) / f"nonfinite_batch_step{step}_rank{rank}.pt"
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(inputs, dump_path)
        passes = []
        for i, terms in enumerate(self._step_loss_terms, start=1):
            values = {k: v.float().item() for k, v in terms.items()}
            passes.append(
                f"pass {i}: "
                + ", ".join(f"{k}={v:.4g}{'' if math.isfinite(v) else ' <--'}" for k, v in values.items())
            )
        raise FloatingPointError(
            f"Non-finite training loss {loss.item()} at step {step} on rank {rank} "
            f"(learning_rate={self._get_learning_rate():.3g}).\n"
            + "\n".join(passes)
            + f"\nBatch saved to {dump_path}."
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if hasattr(self.control, "meta_losses") and model.training:
            loss, outputs = super().compute_loss(
                model,
                inputs,
                return_outputs=True,
                num_items_in_batch=num_items_in_batch,
            )

            if not isinstance(outputs, dict):
                raise ValueError(
                    "The model output should be a dictionary or ModelOutput and not a tuple or list."
                )

            # Device tensors, read only when ``training_step`` sees a non-finite loss.
            terms = {}
            for k, v in outputs.items():
                if k in self.control.meta_losses and v is not None:
                    terms[k] = v.detach().mean()
                    self.control.meta_losses[k] += terms[k] / self.args.gradient_accumulation_steps
            self._step_loss_terms.append(terms)

            return (loss, outputs) if return_outputs else loss

        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )

    def log(self, logs: dict[str, float], *args, **kwargs):
        if hasattr(self.control, "meta_losses") and "loss" in logs:
            step_delta = self.state.global_step - self.control.meta_losses_last_logged_step
            if step_delta > 0:
                for k, v in self.control.meta_losses.items():
                    gathered_loss = nested_gather(v, self.args.parallel_mode).mean().item()
                    logs[k] = round(gathered_loss / step_delta, 4)
                    v.zero_()
                self.control.meta_losses_last_logged_step = self.state.global_step

        if "loss" in logs and torch.cuda.is_available():
            logs.update(self._gpu_memory_logs())

        return super().log(logs, *args, **kwargs)

    def _maybe_log_save_evaluate(self, tr_loss, grad_norm, model, trial, *args, **kwargs):
        # Trainer clears should_save after a milestone save, so read it first.
        milestone_save = self.control.should_save
        super()._maybe_log_save_evaluate(tr_loss, grad_norm, model, trial, *args, **kwargs)
        step = self.state.global_step
        # The epoch-end call repeats the last step; handle each step once.
        if self.latest_save_steps and step % self.latest_save_steps == 0 and step != self._latest_checked_step:
            self._latest_checked_step = step
            if not milestone_save:
                self._save_latest_checkpoint(model, trial)

    def _save_latest_checkpoint(self, model, trial) -> None:
        """Save a full Trainer checkpoint and swap it into ``latest-checkpoint``.

        Trainer writes ``checkpoint-{step}`` (with rotation disabled), every rank flushes
        it to storage, then the main process keeps the previous copy as
        ``latest-checkpoint.old`` until the new one is renamed into place, so a job killed
        mid-save leaves a complete resume point. A failed flush raises before the swap.
        """
        save_total_limit, self.args.save_total_limit = self.args.save_total_limit, None
        self._save_checkpoint(model, trial)
        self.args.save_total_limit = save_total_limit
        run_dir = Path(self._get_output_dir(trial=trial))
        checkpoint_dir = run_dir / f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        # Every rank writes its own RNG state into the folder before it is moved.
        self.accelerator.wait_for_everyone()
        # fsync only flushes writes cached on the calling node, so every rank must run it.
        self._fsync_files(checkpoint_dir)
        self.accelerator.wait_for_everyone()
        if self.args.should_save:
            latest = run_dir / LATEST_CHECKPOINT_DIR
            old = run_dir / f"{LATEST_CHECKPOINT_DIR}.old"
            if latest.is_dir():
                shutil.rmtree(old, ignore_errors=True)
                latest.rename(old)
            checkpoint_dir.rename(latest)
            shutil.rmtree(old, ignore_errors=True)

    @staticmethod
    def _fsync_files(directory: Path) -> None:
        """Flush every file under ``directory`` to storage; raises ``OSError`` on failure."""
        for path in directory.rglob("*"):
            if path.is_file():
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)

    @staticmethod
    def _gpu_memory_logs() -> dict[str, float]:
        """Allocator counters of this process's GPU (host-side reads, no synchronization).

        ``gpu_mem_peak_gib`` is the peak allocation since the previous training log line, so the
        series shows how much the per-step footprint varies with the ragged point batches.
        """
        device = torch.cuda.current_device()
        memory_logs = {
            "gpu_mem_alloc_gib": round(torch.cuda.memory_allocated(device) / BYTES_PER_GIB, 2),
            "gpu_mem_peak_gib": round(torch.cuda.max_memory_allocated(device) / BYTES_PER_GIB, 2),
            "gpu_mem_reserved_gib": round(torch.cuda.memory_reserved(device) / BYTES_PER_GIB, 2),
        }
        torch.cuda.reset_peak_memory_stats(device)
        return memory_logs
