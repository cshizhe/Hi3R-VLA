# Hi3R-VLA: Grounding Semantics and Actions in 3D

Official implementation of **Hi3R-VLA**, a 3D-aware vision-language-action policy for robot manipulation.

<p align="center">
  <a href="https://cshizhe.github.io/projects/hi3r_vla.html"><img src="https://img.shields.io/badge/Project-Webpage-0F172A?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Webpage"></a>
  <!-- TODO: replace href with arXiv link. -->
  <a href="https://cshizhe.github.io/projects/hi3r_vla.html"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://huggingface.co/cshizhe/hi3r_vla"><img src="https://img.shields.io/badge/Checkpoints-Hugging_Face-F59E0B?style=for-the-badge&logo=huggingface&logoColor=white" alt="Checkpoints"></a>
  <a href="https://huggingface.co/datasets/cshizhe/hi3r_robot_rgbd_data"><img src="https://img.shields.io/badge/Dataset-Hugging_Face-0284C7?style=for-the-badge&logo=huggingface&logoColor=white" alt="Training Data"></a>
</p>

<p align="center">
  <img src="assets/figures/teaser.png" alt="Hi3R-VLA overview and performance across benchmarks" width="100%">
</p>

Hi3R-VLA grounds vision, language and action in explicit 3D geometry. Multi-view image features are fused
into point representations, language conditioning highlights task-relevant semantics, and 3D spatial
anchors connect action predictions with the observed points. Right: success rates of Hi3R-VLA, the prior
best method and π0.5 on RoboCasa, RLBench, RoboTwin 2.0, DexSuite, DexJoCo and a real robot.

## Repository layout

| Path | Contents |
|---|---|
| `hi3r_vla/model/` | `Hi3RVLAConfig`, `Hi3RVLAModel`, `Hi3RVLAProcessor`, the flow-matching controller, the Utonia point backbone and the SigLIP2 adapters |
| `hi3r_vla/data/` | LeRobot RGB-D datasets, point-frame transforms, the collator and the dataset contract |
| `hi3r_vla/train/` | Trainer and checkpoint helpers |
| `hi3r_vla/robot_envs/` | Simulator wrappers used by data conversion and the evaluation clients |
| `scripts/` | `train_hi3r_vla.py`, the policy server `run_server.py`, and `clean_checkpoints.py` |
| `experiments/` | Cluster-agnostic payloads per benchmark: README, `data_configs/`, `1_training/`, `2_evaluation/`; `common/` holds the shared trainer `train_hi3r_vla.sh` and the model configs |
| `data_prep/` | Converters from each benchmark's demonstrations to the LeRobot RGB-D format, and the statistics script |
| `job_scripts/jz/` | Example Slurm launchers (Jean Zay) for conversion, training and evaluation |
| `viz_scripts/` | Interactive viewer for the converted LeRobot RGB-D datasets |

## Installation

Follow [INSTALLATION.md](INSTALLATION.md): one `hi3r_vla` Conda environment for training, data
preparation and the policy server, plus one environment per simulator. Evaluation uses a server-client
design: the policy server runs in `hi3r_vla`, and the simulator client runs in the simulator environment.

## Benchmarks

| Benchmark | Simulator | Experiments |
|---|---|---|
| RoboCasa-24 | [RoboCasa v0.2](https://github.com/robocasa/robocasa/tree/v0.2) (MuJoCo) | [`experiments/robocasa24`](experiments/robocasa24/README.md) |
| RoboTwin 2.0 | [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) (SAPIEN) | [`experiments/robotwin2`](experiments/robotwin2/README.md) |
| DexSuite | [DexSuite](https://github.com/anashoussaini/Dexsuite) (Genesis) | [`experiments/dexsuite`](experiments/dexsuite/README.md) |
| DexJoCo | [DexJoCo](https://github.com/brave-eai/dexjoco) (MuJoCo) | [`experiments/dexjoco`](experiments/dexjoco/README.md) |
| RLBench | [RLBench](https://github.com/stepjam/RLBench) (CoppeliaSim) | [`experiments/rlbench`](experiments/rlbench/README.md) |
| DROID (pretraining) | real world | [`experiments/droid`](experiments/droid/README.md) |

Each benchmark README covers simulator installation, data conversion, statistics, training and evaluation.

## Preprocessed training data

The converted LeRobot RGB-D datasets and their statistics are on the Hugging Face Hub at
[cshizhe/hi3r_robot_rgbd_data](https://huggingface.co/datasets/cshizhe/hi3r_robot_rgbd_data). The data
configs read `robot_data/<benchmark>/lerobot_rgbd/` relative to the repository root, so download there
(or download elsewhere and symlink `robot_data`):

```bash
# All benchmarks.
hf download cshizhe/hi3r_robot_rgbd_data --repo-type dataset --local-dir robot_data

# A single benchmark, e.g. RoboTwin 2.0.
hf download cshizhe/hi3r_robot_rgbd_data --repo-type dataset --local-dir robot_data --include "robotwin2/*"
```

To convert the data yourself instead, follow the benchmark READMEs (`data_prep/`).

## Quick start

```bash
conda activate hi3r_vla

# Train the released configuration (experiments/common/model_configs/base.yaml) on one benchmark.
bash experiments/robocasa24/1_training/train_hi3r_vla.sh

# Initialize from a Hi3R-VLA checkpoint (e.g. DROID pretraining) instead of SigLIP2 + Utonia.
MODEL_NAME_OR_PATH=/path/to/checkpoint bash experiments/robotwin2/1_training/train_hi3r_vla.sh

# Serve a checkpoint; the benchmark evaluation scripts start the server and the clients.
python scripts/run_server.py --args.pretrained_path /path/to/checkpoint --args.port 5555
```

Architecture ablations use the same entry point with `--model-overrides KEY=VALUE ...` and a
`MODEL_TAG` that names the run; the keys are the arguments of `Hi3RVLAConfig`
(`hi3r_vla/model/configuration_hi3r_vla.py`), e.g. `point_memory_mode`, `controller_position_encoding`,
`point_text_conditioning`, `image_injection_mode` and `controller_image_cameras`.

## Checkpoints

The trained checkpoints are on the Hugging Face Hub at
[cshizhe/hi3r_vla](https://huggingface.co/cshizhe/hi3r_vla):

```bash
hf download cshizhe/hi3r_vla --local-dir checkpoints
```


A checkpoint directory holds `config.json`, `model.safetensors`, `processor_config.json` (the
per-dataset contracts, including the normalization statistics) and `siglip_tokenizer/`.

## Citation

```bibtex
@misc{chen2026hi3rvla,
  title  = {Hi3R-VLA: Grounding Semantics and Actions in 3D},
  author = {Chen, Shizhe and Pacaud, Paul and Schmid, Cordelia},
  year   = {2026}
}
```

## Acknowledgement

Here we would like to thank the following resources for their great work:
- [Utonia](https://huggingface.co/Pointcept/Utonia), [Point Transformer V3](https://github.com/Pointcept/PointTransformerV3) and [Pointcept](https://github.com/Pointcept/Pointcept) for the point cloud backbone.
- [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch16-256) for the vision and language encoders.
- [LeRobot](https://github.com/huggingface/lerobot) for the codebase and the data format.
- [DROID](https://droid-dataset.github.io) and [PointWorld](https://github.com/NVlabs/PointWorld) for the pretraining data.
- [RoboCasa](https://github.com/robocasa/robocasa), [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin), [DexSuite](https://github.com/anashoussaini/Dexsuite), [DexJoCo](https://github.com/brave-eai/dexjoco) and [RLBench](https://github.com/stepjam/RLBench) for the simulation benchmarks.
