# RLBench key-step RGB-D preparation

This document describes the complete conversion of the RLBench microstep layout
to the Hi3R-VLA RGB-D/LeRobot layout. The conversion deliberately has two
dependency-separated stages:

1. an RLBench environment unpickles `low_dim_obs.pkl` and writes a dependency-free
   `low_dim_obs.npz` next to it;
2. the `hi3r_vla` environment reads the NPZ and image folders, keeps only
   key-step transitions, and writes the LeRobot dataset.

RGB-D, calibrated camera data, and the source RLBench segmentation masks are
stored. Point clouds are reconstructed online rather than persisted.

## Source layout

The converter accepts one RLBench microsteps root and a list of task/variation
identifiers. For example:

```text
robot_data/rlbench/single_tasks/microsteps/seed0/
└── pick_and_lift/variation0/
    ├── variation_descriptions.pkl
    └── episodes/
        └── episode0/
            ├── low_dim_obs.pkl
            ├── front_rgb/0.png ...
            ├── front_depth/0.png ...
            ├── front_mask/0.png ...
            ├── wrist_rgb/0.png ...
            └── ...
```

The RGB, depth, and mask PNGs stay in their source episode directories; neither
stage copies the source files into the repository. Stage A only adds
`low_dim_obs.npz`.
The task/variation identifier uses the `task+variation` form, for example
`pick_and_lift+0`. The converter constructs each variation directory as
`<input-dir>/<task>/variation<variation>`. Both `variation0/episode0` and
`variation0/episodes/episode0` are accepted as the episode layout.

For discovered control frames `[0, k1, ..., kN]`, samples contain observations at
`[0, k1, ..., k(N-1)]` and absolute pose targets at `[k1, k2, ..., kN]`.
`--keep-stop-action` additionally saves the terminal `kN -> kN` transition.

## Workflow

### Three-stage launcher

Run from the repository root inside a user-managed compute allocation:

```bash
bash data_prep/rlbench_to_lerobot/prepare_microsteps.sh \
  --input-dir robot_data/rlbench/single_tasks/microsteps/seed0 \
  --output-dir robot_data/rlbench/lerobot_rgbd/my_taskvars \
  --taskvar-file /path/to/taskvars.json \
  --cameras front wrist left_shoulder right_shoulder \
  --keep-stop-action \
  --data-config /path/to/data.yaml \
  --stats-output-file robot_data/rlbench/lerobot_rgbd/my_taskvars/stats/rot6d.json
```

The launcher uses `conda run -n rlbench` for NPZ export and `conda run -n
hi3r_vla` for conversion and statistics. `--input-dir` is the microsteps root;
`--taskvar-file` selects the task/variation pairs to convert. Each taskvar gets
its own repo-id and is written to `output-dir/taskvar`, for example
`output-dir/pick_and_lift+0`. Existing NPZ files are skipped by the exporter.
The output repositories must not already exist. Keep the input YAML outside the
output repositories.

The stats YAML must select the converted dataset using
`root: robot_data/rlbench/lerobot_rgbd/my_taskvars` and
one `repo_id` entry per converted taskvar, along with the training
camera/coordinate settings (as in
`experiments/rlbench/data_configs/hybridvla_10tasks.yaml`). All entries in that YAML contribute to the one
statistics output; the launcher does not rewrite the YAML. Command-line paths are relative to the invoking directory,
while relative paths inside the YAML are relative to the repository root.
`--episode-fraction`, `--seed`, `--dataset-workers`, `--num-workers`,
`--include-quantiles`, `--use-point-cache`, and repeated
`--action-override-slice START END` are forwarded to the stats script.

The launcher enables Hugging Face offline modes, disables progress bars and
tokenizer parallelism, sets `SVT_LOG=1` and `HDF5_USE_FILE_LOCKING=FALSE`, and
uses `$SCRATCH/.cache` for caches. Each stage keeps its normal stdout/stderr,
with a short stage label printed before it. No Slurm jobs are submitted by the
launcher.

The following commands combine the example `pick_and_lift/variation0` and
`stack_blocks/variation1` trees.

### Stage A: export source episodes (RLBench environment)

Run this once in the Conda environment that can load the source RLBench pickle:

```bash
conda activate rlbench

cd data_prep/rlbench_to_lerobot
python export_low_dim_obs.py \
  --source-roots \
    $SCRATCH/datasets/robot_data/rlbench/single_tasks/microsteps/seed0/pick_and_lift/variation0 \
    $SCRATCH/datasets/robot_data/rlbench/single_tasks/microsteps/seed0/stack_blocks/variation1 \
  --overwrite
```

Each episode keeps the source pickle and gains a dependency-free file:

```text
episode0/
  low_dim_obs.pkl
  low_dim_obs.npz
```

`low_dim_obs.npz` contains only non-object NumPy arrays and loads with
`allow_pickle=False`. It stores gripper pose/openness, joint velocities,
dependency-audit keyframe ids, camera names, per-frame intrinsics,
`camera_from_world`, and near/far planes. Camera transforms already use OpenCV
x-right/y-down/z-forward axes.

The exporter records all five RLBench camera calibrations by default, even when
Stage B selects only two or three cameras. Select a subset at export time with,
for example, `--cameras front wrist`. Existing NPZ files are preserved unless
`--overwrite` is supplied.

### Stage B: combine variations into one dataset (Hi3R-VLA environment)

Run this in the repository environment:

```bash
conda activate hi3r_vla

export SVT_LOG=1
export HF_DATASETS_DISABLE_PROGRESS_BARS=TRUE
export HDF5_USE_FILE_LOCKING=FALSE

cd data_prep/rlbench_to_lerobot
python convert_microsteps_rgbd_to_lerobot_v21.py \
  --input-dir \
    $SCRATCH/datasets/robot_data/rlbench/single_tasks/microsteps/seed0 \
  --taskvars pick_and_lift+0 stack_blocks+1 \
  --output-dir $SCRATCH/datasets/robot_data/rlbench/lerobot_rgbd \
  --repo-id pick_and_stack \
  --keep-stop-action \
  --min-depth-video-frames 3 \
  --fps 20 \
  --verify-depth-roundtrip \
  --image-writer-threads 8 \
  --cameras front
```

The second stage fails with an actionable error if any selected episode lacks `low_dim_obs.npz`;
it does not import `rlbench` or `pyrep`, so this stage can run in `hi3r_vla` even
when the simulator environment is unavailable.

Segmentation masks are written by default. Pass `--no-masks` only when converting
a source tree that does not contain RLBench `{camera}_mask/` directories.

`--input-dir` is the microsteps root. Taskvars can instead be loaded from a JSON
file containing a list of strings:

```json
["pick_and_lift+0", "stack_blocks+1"]
```

Use `--taskvar-file taskvars.json` or `--taskvars pick_and_lift+0
stack_blocks+1`; the two options are mutually exclusive. Taskvar order determines
dataset episode order, and episodes within each variation directory are ordered by
numeric source episode id. `--episodes` and `--episode-limit` apply independently
to every variation directory. Duplicate task/variation pairs are rejected.

All selected episodes share one LeRobot feature schema, so every source must
provide the selected cameras at the same RGB resolution. The converter validates
this before replacing an existing output repository. Different task names and
variation ids may be combined; their episode instructions remain the LeRobot
task values for their frames.

The default cameras are `front wrist left_shoulder right_shoulder`. Camera count is selected per
dataset rather than fixed model-wide, for example:

```bash
--cameras front
```

Add `--keep-stop-action` only if the terminal keyframe-to-itself transition is
needed. `--fps` defaults to 20, and `--min-depth-video-frames` defaults to 3;
the latter repeats the final depth frame without adding a dataset row. Keep this
minimum at 3 when `--keep-stop-action` is omitted: a resulting episode can have
only one or two depth frames, and PyAV/FFmpeg's HEVC MP4 muxer can fail on such
short streams with `av.error.PatchWelcomeError`. Stage A requires `--overwrite`
to replace an existing NPZ, while Stage B requires it to replace an existing
output repository; use it deliberately because conversion is not incremental.

## Generate state/action statistics

Hi3R-VLA RGB-D datasets use
`data_prep/prepare_rgbd_state_action_stats.py`. The script loads the
`LeRobotRGBDDataset` entries from a data YAML and computes statistics after the
configured point reconstruction, workspace filtering, voxelization, point-cloud
centering, end-effector coordinate transform, and rotation conversion.

First configure the converted dataset. The checked-in config is
`experiments/rlbench/data_configs/hybridvla_10tasks.yaml`.
For the single-task example above, copy one of them and keep one entry, for example:

```yaml
mm_datasets: []

lerobot_datasets:
  - repo_id: pick_and_lift+0
    root: robot_data/rlbench/lerobot_rgbd
    unsuccessful_episodes: drop
    class_name: LeRobotRGBDDataset
    select_video_keys: [observation.images.front]
    select_state_keys: [observation.state]
    select_action_keys: [action]
    converted_rot_type: rot6d
    is_action_eef: true
    is_delta_action: false
    points_workspace:
      X_BBOX: [-0.5, 1.5]
      Y_BBOX: [-1.0, 1.0]
      Z_BBOX: [0.751, 2.0]
    max_npoints: 4096
    voxel_size: 0.01
    augment_pc_rot: 0
    state_action_norm_file: robot_data/rlbench/lerobot_rgbd/pick_and_lift+0/stats/rot6d.json
    point_cache_dir: robot_data/rlbench/lerobot_rgbd/pick_and_lift+0/point_cache
```

The dataset is read from `root/repo_id`. Dataset path fields in the YAML support
`$SCRATCH`, `$WORK`, and other defined environment variables. Relative paths are
resolved from the repository root when using the launcher.

Run the statistics pass from the repository root in the `hi3r_vla` environment.
The output path is the YAML's `state_action_norm_file`; the checked-in config
writes `stats/rot6d.json` in its dataset directory, and all of its entries share
that file. For HybridVLA-10Tasks:

```bash
conda activate hi3r_vla

python data_prep/prepare_rgbd_state_action_stats.py \
  --data-config experiments/rlbench/data_configs/hybridvla_10tasks.yaml \
  --output-file robot_data/rlbench/lerobot_rgbd/hybridvla_10tasks/stats/rot6d.json \
  --episode-fraction 1.0 \
  --seed 0 \
  --dataset-workers 4 \
  --num-workers 8 \
  --use-point-cache
```

`--use-point-cache` reads and fills the YAML's `point_cache_dir`, so the pass
also warms the training cache (for models with the default 0.02/0.02 visibility
tolerances, which are part of the cache namespace). The statistics pin `augment_pc_rot=0`
(the evaluation-time distribution) whatever the YAML sets.

For a combined dataset such as the Stage B `pick_and_stack` example, set its
`repo_id`, `root`, and a statistics path in a copied YAML, then pass that YAML and
the same path to the script:

```yaml
repo_id: pick_and_stack
root: /absolute/path/to/lerobot_rgbd
state_action_norm_file: /absolute/path/to/lerobot_rgbd/pick_and_stack/stats/rot6d.json
```

The script disables any existing dataset normalization while collecting the
statistics, so `state_action_norm_file` may point to the output file before that
file exists. Hi3R-VLA uses the generated mean/std fields; do not add
`--include-quantiles` unless another consumer explicitly needs quantiles. A quick
smoke test may use `--episode-fraction 0.01`, while final training statistics
should use `1.0`. The fraction is sampled independently for every dataset entry
in the YAML.

This pass decodes the selected RGB-D frames and reconstructs point clouds. On
Jean Zay, run a full statistics pass inside a user-managed compute or CPU
allocation (for example an interactive `srun`), not on a login
node; there is no dedicated Slurm launcher.

## Saved contract

Each training frame contains:

- `observation.images.{camera}`: RGB video;
- `observation.images.{camera}_depth`: depth video, shape `(H, W, 1)`;
- `observation.camera_intrinsics.{camera}`: OpenCV `K`, shape `(3, 3)`;
- `observation.camera_from_world.{camera}`: world-to-camera transform, shape
  `(4, 4)`;
- `observation.camera_depth_range.{camera}`: codec-safe near/far validity range in metres;
- `observation.state`: current xyz + quaternion xyzw + gripper openness;
- `action`: next-keyframe absolute xyz + quaternion xyzw + gripper openness;
- the selected natural-language description through LeRobot's task field.

Segmentation masks are sidecar data rather than Parquet/image features:

```text
segmasks/
  data.mdb
  lock.mdb
```

The LMDB key is `<converted_episode>-<converted_frame>`. Each value uses
`hi3r_vla.data.data_generation_schema.segmasks.pack_segmasks` and contains one
`uint16 [H, W]` map for every selected camera. Converted frame `t` stores the mask
of the same source `current_id` used for its RGB, depth, calibration, and state.
ID `0` means no rendered object; all other IDs preserve the RLBench/PyRep object
handle encoded in the source RGB mask. A logical task object may contain several
PyRep shapes and therefore several IDs. No semantic `instances.json` is inferred
from the images alone.

Source episode, variation, and microstep ids are not observation features and no
`source_episodes.jsonl` is written. There is intentionally no
`observation.source_episode_variation` field. All descriptions in
`variation_descriptions.pkl` are joined with the literal `<br>` separator and
stored through LeRobot's task field.

`meta/info.json` records the ordered, de-duplicated set of source identities as
`pointact_keysteps.task_variations`, whose entries have `task` and `variation`
fields. The former singular `pointact_keysteps.task` and
`pointact_keysteps.variation` fields are not written. The adjacent
`pointact_keysteps.segmentation` block records whether masks were written, their
storage/codec, selected cameras, ID semantics, and background value.

RGB and depth videos share the normal feature-key layout:

```text
videos/chunk-000/
  observation.images.front/episode_000000.mp4
  observation.images.front_depth/episode_000000.mp4
  observation.images.wrist/episode_000000.mp4
  observation.images.wrist_depth/episode_000000.mp4
```

## LeRobot v3 depth representation

Depth follows LeRobot v3 rather than an RLBench-specific codec:

- float inputs are interpreted as metres;
- logarithmic 12-bit quantization over `[0.01, 8.0]` metres with shift `3.5`;
- HEVC Main12, `gray12le`, x265 lossless mode;
- GOP/keyframe interval `2`;
- PyAV encoding and selective frame decoding;
- LeRobot `info.is_depth_map`, `depth_unit`, and `video.*` metadata fields.

The local backport is in `hi3r_vla/data/codecs/depth_video.py`; installing
LeRobot v3 is not required. Upstream references are LeRobot's
[`depth_utils.py`](https://github.com/huggingface/lerobot/blob/main/src/lerobot/datasets/depth_utils.py),
[`video_utils.py`](https://github.com/huggingface/lerobot/blob/main/src/lerobot/datasets/video_utils.py),
and [`video.py`](https://github.com/huggingface/lerobot/blob/main/src/lerobot/configs/video.py).

The HEVC stream is lossless with respect to quantized 12-bit codes; quantization
cannot recover precision discarded relative to RLBench's original 24-bit depth.
`--verify-depth-roundtrip` verifies exact code equality for every written video.
By default, depth videos are padded to at least three frames by repeating the
last depth frame. These padding frames do not add RGB-D dataset rows or training
samples; `--min-depth-video-frames N` changes the minimum or can be set to `1`
to disable padding beyond the source frame count. The minimum of three avoids
the FFmpeg/PyAV failure observed for one- or two-frame HEVC depth streams when
the terminal stop transition is omitted.

Sparse readers should decode only requested frames:

```python
from hi3r_vla.data.codecs.depth_video import decode_depth_frame

depth_m = decode_depth_frame(
    dataset_root
    / "videos/chunk-000/observation.images.front_depth/episode_000000.mp4",
    frame_index=2,
)
# float32 [H, W], metres
```

Hi3R-VLA reads the synchronized RGB-D and calibration fields through the
registered dataset class:

```python
from hi3r_vla.data.robot import LeRobotRGBDDataset

dataset = LeRobotRGBDDataset(
    repo_id="pick_and_lift+0",
    root="robot_data/rlbench/lerobot_rgbd/pick_and_lift+0",
    delta_timestamps={"action": [0.0, 0.05, 0.10]},
    select_video_keys=["observation.images.front"],
    converted_rot_type="quat",
    download_videos=False,
    video_backend="pyav",
    max_npoints=4096,
    voxel_size=0.01,
    augment_pc_rot=20,
    points_workspace={
        "X_BBOX": [-0.5, 1.5],
        "Y_BBOX": [-1.0, 1.0],
        "Z_BBOX": [0.7505, 2.0],
    },
    rgbd_augmentation={
        "output_size": [256, 256],
        "crop_scale": [0.81, 1.0],
        "brightness": 0.1,
        "contrast": 0.1,
        "saturation": 0.1,
        "depth_noise_std_m": 0.0,
    },
)
sample = dataset[0]
# rgb_images [C, 3, H, W], depth_images [C, H, W] in metres
# points [N, 6]: centered xyz metres + RGB in [-1, 1]
# camera_from_point [C, 4, 4]
```

Use `Hi3RVLADataCollator` to flatten the ragged camera and point axes and create
their counts, offsets, and batch indices. The dataset performs synchronized RGB-D
augmentation, updates intrinsics, reconstructs xyzrgb, applies 1 cm voxelization
by default, jointly transforms coordinate-framed state/action, centers the points,
and emits `camera_from_point`. SAM resize/padding and image-feature association
remain processor/model-owned. The dataset rejects the legacy RGB-only
`image_transforms`; use `rgbd_augmentation` instead.

There are three practical decode policies:

- **Full-episode decode** loads every depth frame before sampling. It is simple,
  but wastes memory for key-step training and is not used here.
- **Single-frame decode** opens the video and decodes only the requested frame;
  this is the default Hi3R-VLA path and keeps worker memory bounded.
- **Worker-local LRU** keeps recently decoded frames (or an open reader) per data
  loader worker. It can help when adjacent samples repeatedly request the same
  frames, but adds cache state and bounded memory usage. It is intentionally
  disabled until a benchmark demonstrates a loading bottleneck.

The selective PyAV path follows the LeRobot v3 depth representation; the local
Hi3R-VLA codec owns depth reads because the installed LeRobot 0.3.x reader does
not natively describe these single-channel depth features.

The converter does not perform random crop, resize, camera extrinsic, or depth
augmentation. `LeRobotRGBDDataset` applies those transformations online. Image
geometry updates the intrinsics; global point-frame transforms update
`camera_from_point`; changed depth is always used to reconstruct the points.

## Why point clouds are not saved

RGB-D plus calibrated cameras is the canonical stored geometric source. The
dataset reconstructs xyzrgb transiently after geometrically consistent
crop/resize/depth augmentation, avoiding duplicate storage and stale point-camera alignment. A
derived point-cloud cache may be added later, but is not part of this dataset
contract.

Installed LeRobot 0.3.x writes RGB/table data through its normal writer. Depth
videos are encoded into a temporary staging directory while episodes are being
saved, then moved to the final repository after all RGB episodes finish. This is
necessary because 0.3.x checks the number of `*.mp4` files during
`save_episode()` before the custom depth features are added to metadata. The
depth path is obtained from LeRobot's `dataset.meta.get_video_file_path(...)`,
so its `video_path` template and `chunks_size` determine the `chunk-XXX`
directory; the converter does not duplicate that rule. Hi3R-VLA owns depth
reads through the local v3 backport.
