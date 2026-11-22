# DexJoCo replay success

Generated on 2026-10-27 by `python data_prep/dexjoco_to_lerobot/success_stats.py` from `robot_data/dexjoco/lerobot_rgbd`. An episode succeeds if any replayed step succeeds; *final* counts episodes
successful at their last step; *held* those that succeeded only while the last action was
repeated (`--extend-steps`); *errors* are source demos that failed to read or replay and were
skipped; steps are frames per written episode; the TCP drift is the per-episode maximum error
against the recorded states.

| Category | Tasks converted | Episodes | Written | Errors | Success | Final | Held | Success rate | Min steps | Avg steps | Max steps | Median TCP drift (mm) | Max TCP drift (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single-arm | 6/6 | 600 | 600 | 0 | 576 | 576 | 86 | 96.0% | 148 | 365 | 1049 | 0.32 | 513.18 |
| bimanual | 5/5 | 500 | 500 | 0 | 438 | 438 | 61 | 87.6% | 213 | 616 | 1481 | 0.20 | 822.77 |
| all | 11/11 | 1100 | 1100 | 0 | 1014 | 1014 | 147 | 92.2% | 148 | 479 | 1481 | 0.28 | 822.77 |

| Task | Episodes | Written | Errors | Success | Final | Held | Success rate | Min steps | Avg steps | Max steps | Median TCP drift (mm) | Max TCP drift (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bimanual_assembly | 100 | 100 | 0 | 95 | 95 | 30 | 95.0% | 425 | 542 | 940 | 0.16 | 3.65 |
| bimanual_hanoi | 100 | 100 | 0 | 86 | 86 | 30 | 86.0% | 726 | 1081 | 1481 | 1.15 | 645.11 |
| bimanual_microwave_cook | 100 | 100 | 0 | 100 | 100 | 0 | 100.0% | 436 | 682 | 1027 | 3.19 | 822.77 |
| bimanual_photograph | 100 | 100 | 0 | 99 | 99 | 0 | 99.0% | 213 | 342 | 930 | 0.00 | 1.20 |
| bimanual_unlock_ipad | 100 | 100 | 0 | 58 | 58 | 1 | 58.0% | 303 | 431 | 597 | 0.00 | 37.21 |
| click_mouse | 100 | 100 | 0 | 100 | 100 | 25 | 100.0% | 190 | 324 | 771 | 1.14 | 513.18 |
| fold_glasses | 100 | 100 | 0 | 90 | 90 | 24 | 90.0% | 278 | 541 | 901 | 1.30 | 33.52 |
| hammer_nail | 100 | 100 | 0 | 100 | 100 | 14 | 100.0% | 148 | 213 | 520 | 0.57 | 42.39 |
| pick_bucket | 100 | 100 | 0 | 100 | 100 | 10 | 100.0% | 226 | 432 | 1049 | 0.23 | 263.02 |
| pinch_tongs | 100 | 100 | 0 | 86 | 86 | 9 | 86.0% | 285 | 409 | 659 | 0.00 | 1.47 |
| water_plant | 100 | 100 | 0 | 100 | 100 | 4 | 100.0% | 196 | 273 | 391 | 0.20 | 34.31 |

In progress (0): -

Not converted (0): -
