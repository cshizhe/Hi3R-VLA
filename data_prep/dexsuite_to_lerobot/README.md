# DexSuite released demos to LeRobot RGB-D

The converter replays every episode of one released DexSuite dataset (`dexsuite/<task>`, LeRobot
v3.0) through `DexSuiteEnv` (`hi3r_vla/robot_envs/dexsuite_utils`). It writes one LeRobot v2.1 RGB-D
dataset per task: RGB and 12-bit depth videos, per-frame calibration, uint16 instance masks, and the
first recorded frame needed to restore each scene. Run it in the `dexsuite` environment
([installation](../../experiments/dexsuite/README.md)) from the Hi3R-VLA repository root, on a node
that can render (EGL).

## Convert

```bash
# All 14 tasks on Jean Zay (array job in the registry order of dexsuite_utils/tasks.py,
# one V100 per task, existing outputs skipped; extra arguments go to convert.py):
mkdir -p slurm_logs
sbatch job_scripts/jz/dexsuite/1_data_generation/convert.slurm

# One task (--max-episodes 2 --resolution 64 doubles as a smoke test):
bash data_prep/dexsuite_to_lerobot/convert.sh \
  --task reach_franka_robotiq \
  --output-root robot_data/dexsuite/lerobot_rgbd/reach_franka_robotiq \
  [--max-episodes 2] [--episodes 0 3 ...] [--resolution 256] [--extend-steps 20] [--replay-attempts 5]
```

- `--input-root` defaults to `robot_data/dexsuite/lerobot` (one folder per released repo). Only
  `data/` parquet columns and `meta/` are read; the source depth columns and videos are not loaded.
- The recorded `meta/env_config.json` must match the robot, controllers, workspace and cameras that
  `DexSuiteEnv` builds (`dexsuite_source.check_env_config`); a mismatch is an error.
- An existing output, `.partial` or `.depth-staging` directory is an error. After an interrupted
  run, remove it or choose a new path.
- An episode that fails to read or replay is skipped and listed in `meta/extras/failed_episodes.jsonl`;
  `provenance.json` `source_episode_indices` lists only the written episodes, by output episode ID.
- The first `ds.make` in an empty `XDG_CACHE_HOME` compiles the Genesis kernels (about 1-2 min).
  Building the scene needs more than the 5 GB a Jean Zay login node allows, so run even the smoke
  test on a compute node.

## Frames and actions

Everything is in the DexSuite world frame (`dexsuite_robot_base`): the Franka base at the origin,
z up, metres. Quaternions are **xyzw** with the largest-magnitude component positive (DexSuite's
wxyz is converted in `actions.py`), and cameras use OpenCV axes.

- `observation.state`: `[tcp xyz, tcp xyzw, gripper]`: 23-D for Allegro (16 hand joint angles in rad),
  9-D for the UMI gripper and 8-D for the Robotiq gripper (controlled finger joints normalized to
  [-1, 1] by the joint limits, the units of their DexSuite command). The TCP is DexSuite's tool
  center point of the end-effector, rigidly attached to the Franka flange (`attachment` link).
- `action.absolute`: the TCP target pose plus the gripper command. DexSuite's raw arm action
  `[dp, dq_wxyz]` is an offset from the flange pose that the controller latches at the first step;
  `raw_to_absolute` / `absolute_to_raw` convert exactly (round trip below 1e-15 on recorded rows).
- `action`: the delta goal in the state layout: goal xyz minus the pre-action TCP xyz and
  `R_goal · R_current⁻¹`; gripper values are absolute commands.
- Configs select `[action.absolute]` with `is_delta_action: false`, or `[action]` with
  `is_delta_action: true`.
- Cameras: `front` (static, pos (1.3, 0, 0.5), looking at the origin, vertical fov 75°) and `wrist`
  (DexSuite's `wrist_cam` preset for the end-effector), rendered at `--resolution` (default 256).
  Intrinsics come from `camera.intrinsics`; extrinsics from `camera.transform` (OpenGL camera to
  world) every frame, with the OpenGL→OpenCV flip. `observation.camera_from_world.<cam>` is
  world→camera and `observation.camera_to_world.<cam>` its inverse.

## Reconstruction and labels

- Each episode is restored from its first recorded frame by re-running the DexSuite reset. In every
  task, frame 0 is one physics step after `_on_episode_start` placed the entities at rest and the robot
  reset to its home pose (identical in all released episodes); objects still fall or settle in that
  step (cubes move about 7 mm by frame 1, mug and pan fall freely, the tilted drill bounces), and no
  recorded velocity covers it. The task's own `_on_episode_start` runs, then every placed entity
  (`RESTORED_ENTITIES` in `environments.py`; the drill wall from the recorded target attached to it,
  `ATTACHED_ENTITIES`) is moved to a spawn pose that is corrected by its remaining frame-0 error and
  the reset re-run, up to 10 times. `restore_error` in `episode_outcomes.jsonl` is the largest
  remaining position (m) / rotation (rad) error; the first `replay_drift.json` entries show it too.
  Then every recorded raw action is executed unchanged.
- Each frame is the pre-action observation and its action. The replay stops after the first step that
  succeeds or ends the DexSuite episode (task failure such as leaving the workspace, or the horizon),
  so a successful episode ends on its first successful step. `--extend-steps N` repeats the last action
  up to N times (default 20, 1 s). The released demos end when the success test of the recording-time
  DexSuite fired, which is not always the current one. For `pick_place_mug` the current test
  (mug ≥ 5 cm below the rack top) holds at no recorded pre-action frame, and the mug has to settle
  after the demo's last action. For `reach` the current 5 cm threshold is looser than the recordings,
  which end at about 3 cm, so replays end 16-31% of the frames earlier (`first_success_step` <
  `source_first_success_step` in `episode_outcomes.jsonl`).
- Replays drift from the recording once the hand makes contact: contact dynamics amplify numerical
  differences, even with an exact restore (`drill_to_point`: frame-0 error 1e-5, object drift below
  0.1 mm until the grasp). The Genesis GPU solver accumulates with atomics, so even two runs of the
  same replay can differ, and an exact replay may fail (31/50 for `drill_to_point`). If it fails,
  `--replay-attempts N` (default 5) replays up to N-1 variants with Gaussian noise (0.5 mm per axis
  and step) on the arm translation, each rendered, and keeps the first that succeeds with its executed
  noisy actions; `replay_attempt` (0 = exact) and `action_noise_m` in `episode_outcomes.jsonl` mark it.
  If every attempt fails, the exact replay is written with `episode.success = false`.
- `episode.success`, `observation.success` (pre-action), `next.success`, `next.sim_done` and
  `next.reward` are stored per frame, and `next.done` marks the last row. Failed replays are written
  with `episode.success = false`; data configs drop them (`unsuccessful_episodes: drop`).
- `meta/extras/episode_XXXXXX/replay_drift.json` stores the per-frame error against the recorded
  pre-action state: `tcp_pos_m`, `tcp_rot_rad`, `gripper_qpos` (max abs over the end-effector
  joints) and `object_pos_m` (max over the task's `*_pos` entries); `episode_outcomes.jsonl`
  summarizes its max/final values with the success flags and the recorded success step.
- Depth is Genesis' metric planar z, stored with the shared 12-bit log codec. Pixels with no hit
  (far plane, 20 m) encode as 8 m and are excluded by `camera_depth_range` (`[0.1, 7.9]` m).
- Masks (`segmasks/` LMDB) hold one uint16 entity instance id per pixel (0 = background: floor and
  walls): `table`, the robot entities (arm, mount, hand), and every task entity, named by its
  attribute on the DexSuite environment (`cube`, `goal`, `mug`, ...). `instances.json` describes them.
  Robot points are **not** removed from the data.

## Success statistics

```bash
python data_prep/dexsuite_to_lerobot/success_stats.py [--root robot_data/dexsuite/lerobot_rgbd] [--output path.md]
```

Writes `SUCCESS_STATS.md` in this folder from the converted tasks' `episode_outcomes.jsonl` and
`provenance.json`, per embodiment and per task. Needs no simulator.

## Output layout

```text
<output-root>/
  data/chunk-000/episode_XXXXXX.parquet
  videos/chunk-000/observation.images.<cam>{,_depth}/episode_XXXXXX.mp4
  segmasks/{data.mdb,lock.mdb}
  meta/{info.json,tasks.jsonl,episodes.jsonl,episodes_stats.jsonl}
  meta/extras/{provenance.json,source_env_config.json,episode_outcomes.jsonl,successful_episode_ids.json,failed_episodes.jsonl}
  meta/extras/episode_XXXXXX/{initial_state.json,instances.json,sim_scene.json,replay_drift.json}
  README-layout.md
```

`meta/info.json` carries `pointact_camera` (camera key templates, world frame) and `dexsuite_replay`
(the replay contract, `arm_layout` and the depth encoding).
