# RLBench jobs on Jean Zay

Submit these launchers from the repository root. They are thin Slurm wrappers
around the `experiments/rlbench/{1_training,2_evaluation}` payloads, configured
through environment variables (`--export=ALL,KEY=VALUE`) and appended arguments.
Slurm resource options (including `-A <project>@<partition>`) can always be passed to `sbatch`.

```text
2_training/                Hi3R-VLA launcher (train_hi3r_vla.slurm)
3_evaluation/              Policy server and RLBench simulator jobs
```

## Preparation

Stage environments, datasets, and checkpoints before allocating compute nodes.
Use `$WORK` or `$SCRATCH` for storage. Training and evaluation run offline.
The evaluation launcher runs the policy server in the `hi3r_vla` Conda environment
and the client in an `rlbench` environment with editable PyRep/RLBench and
`COPPELIASIM_ROOT` (see [the RLBench README](../../../experiments/rlbench/README.md)).
Training activates `hi3r_vla` through `job_scripts/jz/common/run_train_hi3r_vla.sh`.
State/action statistics are generated interactively; see
[the RLBench README](../../../experiments/rlbench/README.md#statistics).

```bash
mkdir -p slurm_logs
sbatch --export=ALL,MODEL_TAG=base_ck1 job_scripts/jz/rlbench/2_training/train_hi3r_vla.slurm \
    --model-overrides action_chunk_size=1
sbatch job_scripts/jz/rlbench/3_evaluation/eval_rlbench.slurm /path/to/checkpoint-final-40000
```

## Launcher index

Paths below are relative to this directory.

| Directory | Script | Dataset / purpose |
|---|---|---|
| `2_training` | `train_hi3r_vla.slurm` | Hi3R-VLA RGB-D; `DATA_CONFIG` (default HybridVLA-10Tasks), `MODEL_TAG`, and knobs of `experiments/common/train_hi3r_vla.sh`; pass `--model-overrides action_chunk_size=1` |
| `3_evaluation` | `eval_rlbench.slurm` | H100 dev QoS (2 h) by default, `--qos=qos_gpu_h100-t3 --time=20:00:00` for a full run; checkpoint argument plus optional client flags; `SEEDS`, `TASKVAR_FILE`, `TASKVAR`, `TASKS`, `EPISODE_ALLOCATION`, `NUM_EPISODES` via the environment |
| `3_evaluation` | `launch_eval_rlbench.sh` | Login node; one dev-QoS `eval_rlbench.slurm` job per taskvar (per task with `EPISODE_ALLOCATION=task`) for one seed, skipping completed ones |

Hi3R-VLA uses data configs from `experiments/rlbench/data_configs/`
and the shared model configs in `experiments/common/model_configs/`,
adapted with `--model-overrides`.

The evaluation launcher evaluates all HybridVLA task variations when `TASKVAR`
is unset. Results go to `<checkpoint-parent>/results/<checkpoint-name>/seed<seed>`;
set a fresh `OUTPUT_DIR` when changing the evaluation protocol because the client
resumes existing results.
