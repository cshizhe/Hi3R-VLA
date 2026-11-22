"""Serve a Hi3R-VLA checkpoint to evaluation clients over ZMQ."""

import time

_START = time.monotonic()  # process start, before the heavy imports below

import dataclasses
import os
import traceback

import numpy as np
import tyro

# torch, PIL and the model stack are imported lazily (cached after the first import) so the
# server binds its port within seconds of launch rather than after the slow imports.
from hi3r_vla.utils.server_client import PolicyServer


def log_stage(message: str) -> None:
    """Startup progress with seconds since process start, flushed so a stalled start is locatable."""
    print(f"[server +{time.monotonic() - _START:.0f}s] {message}", flush=True)


log_stage("imports done")


def resolve_load_dtype(name: str):
    """Map --args.dtype to a torch dtype for from_pretrained (None = keep the checkpoint's config dtype)."""
    import torch

    if name == "auto":
        from hi3r_vla.utils.torch_utils import flash_attn_supported

        if torch.cuda.is_available() and not flash_attn_supported():
            print(
                f"dtype=auto on {torch.cuda.get_device_name(0)} (no flash-attn): loading in float32",
                flush=True,
            )
            return torch.float32
        return None
    if name in ("config", "checkpoint"):
        return None
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unknown --args.dtype {name!r} (auto | float32 | float16 | bfloat16)")
    return dtype


@dataclasses.dataclass
class ServerArgs:
    seed: int = 7  # Random Seed (for reproducibility)

    pretrained_path: str = ""

    host: str = "127.0.0.1"
    port: int = 5555

    # diffusion
    num_denoise_steps: int = 10

    # Weight dtype passed to from_pretrained: "auto" keeps the checkpoint's own dtype on Ampere+ GPUs and
    # loads float32 where flash-attn cannot run (V100: no native bf16; or HI3R_VLA_DISABLE_FLASH_ATTN=1);
    # or force float32 / float16 / bfloat16.
    dtype: str = "auto"

    # Save every request's observation and returned actions as .npy files under save_dir.
    save_data: bool = False
    save_dir: str = "server_requests"

    # Print the mean select_action wall time every log_every requests (0 = silent).
    log_every: int = 0


class Policy:
    def __init__(self, args):
        # Imported here so the server binds its port before the slow model-stack imports.
        from hi3r_vla.model.modeling_hi3r_vla import Hi3RVLAModel
        from hi3r_vla.model.processor_hi3r_vla import Hi3RVLAProcessor

        self.seed = args.seed
        log_stage(f"loading Hi3R-VLA from {args.pretrained_path}")
        load_kwargs = {"device_map": {"": "cuda"}}
        load_dtype = resolve_load_dtype(args.dtype)
        if load_dtype is not None:
            load_kwargs["dtype"] = load_dtype
        self.model = Hi3RVLAModel.from_pretrained(args.pretrained_path, **load_kwargs).eval()
        log_stage(f"model loaded: dtype={self.model.dtype} device={self.model.device}")
        self.processor = Hi3RVLAProcessor.from_pretrained(args.pretrained_path)
        log_stage("processor loaded")

        self.model.config.num_denoise_steps = args.num_denoise_steps

        self.save_data = args.save_data
        self.num_steps = 0
        self.log_every = args.log_every
        self._time_acc = 0.0
        if args.save_data:
            self.save_dir = args.save_dir
            os.makedirs(self.save_dir, exist_ok=True)
            print(f"Save data in {self.save_dir}")

    def get_action(self, batch, options):
        from PIL import Image

        options = options or {}
        points_workspace = options.get("points_workspace", None)
        noise_mode = options.get("action_noise_mode", "stream")
        if noise_mode not in ("stream", "fixed"):
            raise ValueError(f"Unknown action_noise_mode: {noise_mode}")
        noise_kwargs = {}
        if noise_mode == "fixed":
            noise_kwargs["action_noise_seed"] = self.seed

        for k, v in batch.items():
            # RGB only: observation.images.<cam>_depth carries float32 metric depth (RGB-D contract)
            if k.startswith("observation.images.") and not k.endswith("_depth"):
                batch[k] = [Image.fromarray(img) for img in v]

        if self.save_data:
            obs_outfile = os.path.join(self.save_dir, f"{self.num_steps}_obs.npy")
            np.save(obs_outfile, batch)

        start_time = time.time()
        batch_actions = self.processor.select_action(
            self.model,
            batch,
            points_workspace=points_workspace,
            **noise_kwargs,
        )
        if self.log_every:
            self._time_acc += time.time() - start_time
            if (self.num_steps + 1) % self.log_every == 0:
                print(f"[server] {self.num_steps + 1} requests, select_action {1000 * self._time_acc / self.log_every:.1f} ms/request", flush=True)
                self._time_acc = 0.0

        if self.save_data:
            action_outfile = os.path.join(self.save_dir, f"{self.num_steps}_actions.npy")
            np.save(action_outfile, batch_actions['action'])
            print(batch_actions)

        self.num_steps += 1
        return batch_actions

    def reset(self, options=None):
        self.num_steps = 0


def main(args: ServerArgs) -> None:
    # Bind first: the launcher picks a free port, and holding it during the minutes-long
    # imports/model load keeps other processes on a shared node from taking it.
    server = PolicyServer(args.host, args.port)
    log_stage(f"bound {args.host}:{args.port}")
    policy = None
    policy_init_error = None
    try:
        from hi3r_vla.utils.torch_utils import set_seed

        set_seed(args.seed)
        policy = Policy(args)
    except Exception:
        policy_init_error = traceback.format_exc()
        print(
            f"Policy initialization failed:\n{policy_init_error}",
            flush=True,
        )

    server.set_policy(policy, policy_init_error)
    log_stage(f"serving on {args.host}:{args.port}")
    server.run()


if __name__ == "__main__":
    tyro.cli(main)
