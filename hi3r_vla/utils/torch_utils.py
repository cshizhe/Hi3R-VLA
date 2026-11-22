"""Device capability and seeding helpers."""

import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.backends.cudnn as cudnn


# --- FlashAttention availability -----------------------------------------------------------------
FLASH_ATTN_MIN_COMPUTE_CAPABILITY = (8, 0)   # flash-attn 2 kernels need Ampere (sm_80) or newer
_FLASH_ATTN_SUPPORTED: dict = {}


def flash_attn_supported(device=None) -> bool:
    """True when flash-attn 2 is importable and ``device`` (default: the current CUDA device) can run it.

    Pre-Ampere GPUs (V100 = sm_70) raise inside the kernels and only emulate bf16, so callers use this to
    take their float32 PyTorch path instead: Hi3R-VLA controller attention (SDPA) and RoPE, PTv3 dense
    patch attention and autocast, and the policy server's load dtype.
    ``HI3R_VLA_DISABLE_FLASH_ATTN=1`` forces the fallback everywhere (useful to compare the two paths).
    """
    if os.environ.get("HI3R_VLA_DISABLE_FLASH_ATTN", "") not in ("", "0"):
        return False
    if not torch.cuda.is_available():
        return False
    if device is None:
        index = torch.cuda.current_device()
    else:
        device = torch.device(device)
        if device.type != "cuda":
            return False
        index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _FLASH_ATTN_SUPPORTED:
        try:
            import flash_attn  # noqa: F401
            importable = True
        except ImportError:
            importable = False
        capability = torch.cuda.get_device_capability(index)
        supported = importable and capability >= FLASH_ATTN_MIN_COMPUTE_CAPABILITY
        if not supported:
            print(
                f"[torch_utils] flash-attn unavailable on cuda:{index} "
                f"({torch.cuda.get_device_name(index)}, sm_{capability[0]}{capability[1]}, "
                f"importable={importable}): using the PyTorch SDPA fallback",
                flush=True,
            )
        _FLASH_ATTN_SUPPORTED[index] = supported
    return _FLASH_ATTN_SUPPORTED[index]


def get_random_seed():
    seed = (
        os.getpid()
        + int(datetime.now().strftime("%S%f"))
        + int.from_bytes(os.urandom(2), "big")
    )
    return seed

def set_seed(seed=None):
    if seed is None:
        seed = get_random_seed()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)
