# RoboTwin 2.0 replay success

Generated on 2026-11-06 by `python data_prep/robotwin2_to_lerobot/success_stats.py` from `robot_data/robotwin2/lerobot_rgbd`. Episodes are the official demo_clean episodes, replayed by executing their actions
(`take_action`, qpos) in the scene rebuilt from their seed; an episode succeeds if any replayed step
succeeds. Unstable scenes and other errors were not written; frames are samples per written episode;
the EEF drift is the per-episode maximum error against the official states.

| Tasks converted | Episodes | Written | Unstable scenes | Other errors | Success | Success rate | Min frames | Avg frames | Max frames | Median EEF drift (mm) | Max EEF drift (mm) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50/50 | 2500 | 2500 | 0 | 0 | 2408 | 96.3% | 56 | 195 | 894 | 2.9 | 146.6 |

| Task | Episodes | Written | Unstable scenes | Other errors | Success | Success rate | Min frames | Avg frames | Max frames | Median EEF drift (mm) | Max EEF drift (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adjust_bottle | 50 | 50 | 0 | 0 | 49 | 98.0% | 109 | 118 | 152 | 1.7 | 19.8 |
| beat_block_hammer | 50 | 50 | 0 | 0 | 45 | 90.0% | 103 | 110 | 122 | 1.7 | 3.7 |
| blocks_ranking_rgb | 50 | 50 | 0 | 0 | 50 | 100.0% | 418 | 438 | 462 | 5.1 | 11.7 |
| blocks_ranking_size | 50 | 50 | 0 | 0 | 49 | 98.0% | 416 | 439 | 469 | 4.3 | 26.2 |
| click_alarmclock | 50 | 50 | 0 | 0 | 50 | 100.0% | 58 | 64 | 76 | 1.0 | 3.9 |
| click_bell | 50 | 50 | 0 | 0 | 50 | 100.0% | 57 | 61 | 69 | 1.1 | 2.4 |
| dump_bin_bigbin | 50 | 50 | 0 | 0 | 45 | 90.0% | 111 | 196 | 342 | 2.1 | 12.7 |
| grab_roller | 50 | 50 | 0 | 0 | 50 | 100.0% | 81 | 87 | 99 | 9.2 | 21.0 |
| handover_block | 50 | 50 | 0 | 0 | 49 | 98.0% | 263 | 272 | 292 | 33.2 | 45.1 |
| handover_mic | 50 | 50 | 0 | 0 | 50 | 100.0% | 193 | 206 | 221 | 3.3 | 5.1 |
| hanging_mug | 50 | 50 | 0 | 0 | 43 | 86.0% | 300 | 316 | 337 | 4.9 | 11.1 |
| lift_pot | 50 | 50 | 0 | 0 | 50 | 100.0% | 99 | 104 | 111 | 8.4 | 18.2 |
| move_can_pot | 50 | 50 | 0 | 0 | 50 | 100.0% | 132 | 142 | 162 | 3.8 | 5.7 |
| move_pillbottle_pad | 50 | 50 | 0 | 0 | 50 | 100.0% | 123 | 138 | 162 | 2.2 | 5.2 |
| move_playingcard_away | 50 | 50 | 0 | 0 | 50 | 100.0% | 105 | 109 | 122 | 2.6 | 4.3 |
| move_stapler_pad | 50 | 50 | 0 | 0 | 46 | 92.0% | 129 | 146 | 170 | 1.7 | 4.8 |
| open_laptop | 50 | 50 | 0 | 0 | 50 | 100.0% | 82 | 140 | 249 | 1.9 | 3.7 |
| open_microwave | 50 | 50 | 0 | 0 | 48 | 96.0% | 335 | 409 | 894 | 11.3 | 47.0 |
| pick_diverse_bottles | 50 | 50 | 0 | 0 | 47 | 94.0% | 97 | 107 | 130 | 8.9 | 22.3 |
| pick_dual_bottles | 50 | 50 | 0 | 0 | 50 | 100.0% | 98 | 107 | 117 | 9.9 | 31.1 |
| place_a2b_left | 50 | 50 | 0 | 0 | 50 | 100.0% | 129 | 140 | 156 | 2.0 | 42.1 |
| place_a2b_right | 50 | 50 | 0 | 0 | 50 | 100.0% | 129 | 138 | 159 | 2.0 | 30.5 |
| place_bread_basket | 50 | 50 | 0 | 0 | 48 | 96.0% | 130 | 222 | 309 | 24.8 | 37.2 |
| place_bread_skillet | 50 | 50 | 0 | 0 | 43 | 86.0% | 121 | 136 | 173 | 3.6 | 10.3 |
| place_burger_fries | 50 | 50 | 0 | 0 | 50 | 100.0% | 215 | 218 | 220 | 30.7 | 36.2 |
| place_can_basket | 50 | 50 | 0 | 0 | 39 | 78.0% | 234 | 247 | 265 | 3.8 | 34.0 |
| place_cans_plasticbox | 50 | 50 | 0 | 0 | 47 | 94.0% | 222 | 229 | 292 | 37.7 | 48.1 |
| place_container_plate | 50 | 50 | 0 | 0 | 49 | 98.0% | 129 | 136 | 157 | 1.9 | 2.9 |
| place_dual_shoes | 50 | 50 | 0 | 0 | 46 | 92.0% | 205 | 218 | 236 | 31.1 | 41.9 |
| place_empty_cup | 50 | 50 | 0 | 0 | 50 | 100.0% | 143 | 150 | 167 | 1.8 | 3.0 |
| place_fan | 50 | 50 | 0 | 0 | 46 | 92.0% | 121 | 139 | 164 | 2.1 | 7.5 |
| place_mouse_pad | 50 | 50 | 0 | 0 | 49 | 98.0% | 127 | 140 | 165 | 2.4 | 3.0 |
| place_object_basket | 50 | 50 | 0 | 0 | 48 | 96.0% | 138 | 239 | 286 | 6.5 | 19.3 |
| place_object_scale | 50 | 50 | 0 | 0 | 50 | 100.0% | 126 | 136 | 155 | 2.2 | 6.4 |
| place_object_stand | 50 | 50 | 0 | 0 | 50 | 100.0% | 125 | 130 | 140 | 2.3 | 5.7 |
| place_phone_stand | 50 | 50 | 0 | 0 | 48 | 96.0% | 114 | 118 | 139 | 2.5 | 19.1 |
| place_shoe | 50 | 50 | 0 | 0 | 50 | 100.0% | 130 | 146 | 172 | 1.8 | 4.4 |
| press_stapler | 50 | 50 | 0 | 0 | 50 | 100.0% | 85 | 91 | 100 | 1.5 | 4.3 |
| put_bottles_dustbin | 50 | 50 | 0 | 0 | 49 | 98.0% | 395 | 611 | 774 | 18.7 | 23.2 |
| put_object_cabinet | 50 | 50 | 0 | 0 | 48 | 96.0% | 252 | 261 | 275 | 4.6 | 146.6 |
| rotate_qrcode | 50 | 50 | 0 | 0 | 46 | 92.0% | 139 | 146 | 171 | 1.6 | 22.7 |
| scan_object | 50 | 50 | 0 | 0 | 46 | 92.0% | 146 | 157 | 181 | 4.8 | 45.6 |
| shake_bottle | 50 | 50 | 0 | 0 | 48 | 96.0% | 75 | 103 | 252 | 2.2 | 21.2 |
| shake_bottle_horizontally | 50 | 50 | 0 | 0 | 48 | 96.0% | 75 | 104 | 281 | 2.1 | 21.5 |
| stack_blocks_three | 50 | 50 | 0 | 0 | 50 | 100.0% | 430 | 448 | 468 | 5.2 | 14.0 |
| stack_blocks_two | 50 | 50 | 0 | 0 | 50 | 100.0% | 267 | 290 | 307 | 4.2 | 13.1 |
| stack_bowls_three | 50 | 50 | 0 | 0 | 41 | 82.0% | 414 | 451 | 494 | 8.1 | 17.7 |
| stack_bowls_two | 50 | 50 | 0 | 0 | 48 | 96.0% | 264 | 289 | 324 | 3.1 | 16.6 |
| stamp_seal | 50 | 50 | 0 | 0 | 50 | 100.0% | 124 | 136 | 150 | 2.2 | 5.2 |
| turn_switch | 50 | 50 | 0 | 0 | 50 | 100.0% | 56 | 66 | 80 | 1.8 | 4.9 |

In progress (0): -

Not converted (0): -
