# Installation

The `hi3r_vla` environment is used for model training, checkpoint loading, data preprocessing and the
policy server. Simulator rollouts and evaluation clients run in simulator-specific environments.

## Hi3R-VLA environment

```bash
git clone <repository-url> Hi3R-VLA
cd Hi3R-VLA

conda create -n hi3r_vla python=3.10 -y
conda activate hi3r_vla

# Install a CUDA toolkit in the env if CUDA is not provided by the system.
conda install nvidia/label/cuda-12.8.0::cuda-toolkit -y
# export CUDA_HOME=$CONDA_PREFIX

# Install Hi3R-VLA and the Python dependencies declared in pyproject.toml (use ".[viz]" to include the dataset viewer).
pip install -e .

# Video decoding of the LeRobot datasets.
conda install -c conda-forge ffmpeg=6 -y

# Point Transformer V3 (Utonia) dependencies; pick the wheels matching your CUDA and torch.
FORCE_CUDA=1 pip install spconv-cu120
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.7.0+cu126.html

# FlashAttention 2 (Ampere or newer GPUs; older GPUs fall back to PyTorch SDPA in float32).
pip install --no-build-isolation \
  https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

`requirements.txt` pins the full environment used for the experiments.

Check the installation:

```bash
python - <<'PY'
import torch
import flash_attn
import spconv.pytorch as spconv
import torch_scatter
from hi3r_vla.model.modeling_hi3r_vla import Hi3RVLAModel

print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
print("hi3r_vla import ok")
PY
```

## Pretrained backbones

A fresh model starts from the Utonia point backbone and a SigLIP2 checkpoint. The training launchers
read `$PRETRAINED_ROOT/Pointcept-Utonia/utonia.pth` (`PRETRAINED_ROOT` defaults to
`${SCRATCH:-$HOME}/datasets/pretrained`; `PTV3_UTONIA_CKPT` overrides the file) and SigLIP2 from
`$SIGLIP_ROOT/<model name>` or, with `SIGLIP_ROOT` unset, from the Hugging Face cache. On clusters
whose compute nodes are offline, download them first:

```bash
export PRETRAINED_ROOT=${SCRATCH:-$HOME}/datasets/pretrained
hf download --repo-type model Pointcept/Utonia utonia.pth --local-dir $PRETRAINED_ROOT/Pointcept-Utonia
hf download --repo-type model google/siglip2-so400m-patch16-256 \
  --include "*.json" "*.safetensors" "tokenizer.model" \
  --local-dir $PRETRAINED_ROOT/siglip2-so400m-patch16-256
# then train with SIGLIP_ROOT=$PRETRAINED_ROOT
```

`job_scripts/jz/download_models.slurm` does the same as a Slurm job.

## Simulator environments

Do not install simulator packages into the `hi3r_vla` environment. Keep one Conda environment per
simulator and use the server-client evaluation: the policy server runs in `hi3r_vla`, and the simulator
client runs in the simulator environment.

| Simulator | Environment | Installation and experiment notes |
| --- | --- | --- |
| RLBench | `rlbench` | [experiments/rlbench/README.md](experiments/rlbench/README.md) |
| RoboCasa-24 | `robocasa24` | [experiments/robocasa24/README.md](experiments/robocasa24/README.md) |
| DexJoCo | `dexjoco` | [experiments/dexjoco/README.md](experiments/dexjoco/README.md) |
| DexSuite | `dexsuite` | [experiments/dexsuite/README.md](experiments/dexsuite/README.md) |
| RoboTwin 2.0 | `robotwin2` | [experiments/robotwin2/README.md](experiments/robotwin2/README.md) |

`hi3r_vla` is never installed into a simulator environment: the evaluation clients import it from
`PYTHONPATH=<repo>`.

The scripts activate `${CONDA_ENV:-hi3r_vla}` from `${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}`;
set these variables if your Conda installation or environment name differs.
