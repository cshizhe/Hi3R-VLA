# DexSuite replay success

Generated on 2026-11-07 by `python data_prep/dexsuite_to_lerobot/success_stats.py` from `robot_data/dexsuite/lerobot_rgbd`. An episode succeeds if any replayed step succeeds; *final* counts episodes
successful at their last step; *held* those that succeeded only while the last action was
repeated (`--extend-steps`); *retried* those kept from a noisy retry (`--replay-attempts`); *errors* are source episodes that failed to read or replay and were
skipped; steps are frames per written episode; drifts are per-episode maxima against the
recorded states (object drift: max over the task's `*_pos` entries).

| Embodiment | Tasks converted | Episodes | Written | Errors | Success | Final | Held | Retried | Success rate | Min steps | Avg steps | Max steps | Median TCP drift (mm) | Max TCP drift (mm) | Median object drift (mm) | Max object drift (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| allegro | 9/9 | 450 | 450 | 0 | 431 | 431 | 60 | 33 | 95.8% | 8 | 124 | 500 | 0.2 | 56.7 | 5.7 | 337.7 |
| franka_umi_tacticle | 4/4 | 200 | 200 | 0 | 191 | 191 | 12 | 12 | 95.5% | 50 | 117 | 216 | 0.1 | 24.3 | 0.7 | 287.7 |
| robotiq | 1/1 | 51 | 51 | 0 | 51 | 51 | 0 | 0 | 100.0% | 10 | 42 | 86 | 0.0 | 0.0 | 0.0 | 0.0 |
| all | 14/14 | 701 | 701 | 0 | 673 | 673 | 72 | 45 | 96.0% | 8 | 116 | 500 | 0.1 | 56.7 | 2.9 | 337.7 |

| Task | Episodes | Written | Errors | Success | Final | Held | Retried | Success rate | Min steps | Avg steps | Max steps | Median TCP drift (mm) | Max TCP drift (mm) | Median object drift (mm) | Max object drift (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reach_franka_robotiq | 51 | 51 | 0 | 51 | 51 | 0 | 0 | 100.0% | 10 | 42 | 86 | 0.0 | 0.0 | 0.0 | 0.0 |
| reach_franka_allegro | 50 | 50 | 0 | 50 | 50 | 0 | 0 | 100.0% | 8 | 24 | 50 | 0.0 | 0.0 | 0.0 | 0.0 |
| lift_franka_franka_umi_tacticle | 50 | 50 | 0 | 50 | 50 | 2 | 1 | 100.0% | 50 | 70 | 98 | 0.0 | 0.7 | 0.1 | 19.1 |
| lift_franka_allegro | 50 | 50 | 0 | 48 | 48 | 2 | 1 | 96.0% | 48 | 74 | 114 | 0.0 | 1.1 | 1.2 | 205.6 |
| push_franka_franka_umi_tacticle | 50 | 50 | 0 | 45 | 45 | 4 | 3 | 90.0% | 70 | 123 | 178 | 0.2 | 24.3 | 7.0 | 102.2 |
| push_franka_allegro | 50 | 50 | 0 | 48 | 48 | 3 | 1 | 96.0% | 42 | 63 | 95 | 0.0 | 7.9 | 3.1 | 68.5 |
| pick_place_franka_franka_umi_tacticle | 50 | 50 | 0 | 49 | 49 | 4 | 2 | 98.0% | 74 | 114 | 198 | 0.0 | 3.6 | 0.4 | 287.7 |
| pick_place_franka_allegro | 50 | 50 | 0 | 48 | 48 | 7 | 3 | 96.0% | 60 | 83 | 126 | 0.0 | 1.4 | 2.0 | 292.5 |
| stack_franka_franka_umi_tacticle | 50 | 50 | 0 | 47 | 47 | 2 | 6 | 94.0% | 133 | 161 | 216 | 0.1 | 1.2 | 0.8 | 34.8 |
| stack_franka_allegro | 50 | 50 | 0 | 45 | 45 | 6 | 8 | 90.0% | 197 | 334 | 500 | 0.3 | 8.0 | 3.6 | 230.2 |
| pick_place_mug_franka_allegro | 50 | 50 | 0 | 50 | 50 | 5 | 6 | 100.0% | 56 | 92 | 135 | 1.9 | 56.7 | 20.6 | 103.1 |
| pick_place_pan_franka_allegro | 50 | 50 | 0 | 50 | 50 | 5 | 1 | 100.0% | 109 | 150 | 228 | 1.2 | 39.9 | 7.4 | 48.5 |
| drill_to_point_franka_allegro | 50 | 50 | 0 | 43 | 43 | 14 | 11 | 86.0% | 87 | 132 | 212 | 1.6 | 27.1 | 30.7 | 161.2 |
| pick_place_fruit_franka_allegro | 50 | 50 | 0 | 49 | 49 | 18 | 2 | 98.0% | 137 | 162 | 196 | 0.7 | 34.4 | 42.7 | 337.7 |

In progress (0): -

Not converted (0): -
