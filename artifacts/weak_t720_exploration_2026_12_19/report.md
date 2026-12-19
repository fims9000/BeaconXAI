# Weak T=720 TRAIN exploration (RefrigerationDevices, ScreenType, LargeKitchenAppliances)

Protocol: `artifacts/weak_t720_exploration_2026_12_19/protocol.md`. Exploratory; official TRAIN only, official TEST never loaded.

## refrigeration_devices (T=720, n=375)

| Config | Model | Seeds | Val acc | Issued | L3+ | L4+ | L5+ | W=1 L3+ | Top25% L3+ | W=1 L4+ | Top25% L4+ | AP L4+ | no_working | calls/card | s/card |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|
| short7_b25 | extra_trees_current12 | 1 | 0.726 | 2/12 (16.7%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0.000 @ 0.083 | 0.000 @ 0.250 | 0.000 @ 0.083 | 0.000 @ 0.250 | n/a | 10/12 | 10663 | 0.47 |
| adaptive6_b25 | extra_trees_current12 | 1 | 0.726 | 3/12 (25.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | n/a | 0.000 @ 0.250 | n/a | 0.000 @ 0.250 | n/a | 9/12 | 8714 | 0.45 |
| mixed_b25 | extra_trees_current12 | 1 | 0.726 | 3/12 (25.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | n/a | 0.000 @ 0.250 | n/a | 0.000 @ 0.250 | n/a | 9/12 | 18921 | 0.71 |
| grid_mixed_b25 | extra_trees_current12 | 1 | 0.726 | 3/12 (25.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | n/a | 0.000 @ 0.250 | n/a | 0.000 @ 0.250 | n/a | 9/12 | 23287 | 0.81 |
| short7_b25 | logreg_flat | 1 | 0.354 | 3/12 (25.0%) | 1/12 (8.3%) | 0/12 (0.0%) | 0/12 (0.0%) | 0.000 @ 0.083 | 0.333 @ 0.250 | 0.000 @ 0.083 | 0.000 @ 0.250 | n/a | 9/12 | 10654 | 0.16 |
| adaptive6_b25 | logreg_flat | 1 | 0.354 | 11/12 (91.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/12 (0.0%) | 0.167 @ 0.500 | 0.333 @ 0.250 | 0.167 @ 0.500 | 0.333 @ 0.250 | 0.16666666666666666 | 1/12 | 10286 | 0.17 |
| mixed_b25 | logreg_flat | 1 | 0.354 | 11/12 (91.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/12 (0.0%) | 0.167 @ 0.500 | 0.333 @ 0.250 | 0.167 @ 0.500 | 0.333 @ 0.250 | 0.16666666666666666 | 1/12 | 20532 | 0.32 |
| grid_mixed_b25 | logreg_flat | 1 | 0.354 | 11/12 (91.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/12 (0.0%) | 0.167 @ 0.500 | 0.333 @ 0.250 | 0.167 @ 0.500 | 0.333 @ 0.250 | 0.16666666666666666 | 1/12 | 24935 | 0.39 |
| short7_b25 | mlp_flat | 1 | 0.363 | 8/12 (66.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%) | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.3333333333333333 | 4/12 | 12956 | 0.22 |
| adaptive6_b25 | mlp_flat | 1 | 0.363 | 12/12 (100.0%) | 5/12 (41.7%) | 5/12 (41.7%) | 1/12 (8.3%) | 0.714 @ 0.583 | 1.000 @ 0.250 | 0.714 @ 0.583 | 1.000 @ 0.250 | 0.7142857142857143 | 0/12 | 12328 | 0.22 |
| mixed_b25 | mlp_flat | 1 | 0.363 | 12/12 (100.0%) | 6/12 (50.0%) | 6/12 (50.0%) | 2/12 (16.7%) | 0.857 @ 0.583 | 1.000 @ 0.250 | 0.857 @ 0.583 | 1.000 @ 0.250 | 0.8571428571428571 | 0/12 | 23517 | 0.40 |
| grid_mixed_b25 | mlp_flat | 1 | 0.363 | 12/12 (100.0%) | 6/12 (50.0%) | 6/12 (50.0%) | 2/12 (16.7%) | 0.857 @ 0.583 | 1.000 @ 0.250 | 0.857 @ 0.583 | 1.000 @ 0.250 | 0.8571428571428571 | 0/12 | 28441 | 0.49 |
| mixed_mi2_b25 | mlp_flat | 1 | 0.363 | 12/12 (100.0%) | 6/12 (50.0%) | 5/12 (41.7%) | 2/12 (16.7%) | 0.833 @ 0.500 | 1.000 @ 0.250 | 0.833 @ 0.500 | 1.000 @ 0.250 | 0.8333333333333334 | 0/12 | 23639 | 0.42 |
| mixed_b50 | mlp_flat | 1 | 0.363 | 12/12 (100.0%) | 7/12 (58.3%) | 7/12 (58.3%) | 3/12 (25.0%) | 0.700 @ 0.833 | 0.667 @ 0.250 | 0.700 @ 0.833 | 0.667 @ 0.250 | 0.7 | 0/12 | 24693 | 0.45 |
| adaptive6_b50 | mlp_flat | 1 | 0.363 | 12/12 (100.0%) | 6/12 (50.0%) | 6/12 (50.0%) | 2/12 (16.7%) | 0.600 @ 0.833 | 0.667 @ 0.250 | 0.600 @ 0.833 | 0.667 @ 0.250 | 0.6 | 0/12 | 13369 | 0.26 |
| adaptive6_b25 | extra_trees_current12 | 5 | 0.710 | 25/60 (41.7%) | 4/60 (6.7%) | 2/60 (3.3%) | 0/60 (0.0%) | 1.000 @ 0.033 | 0.133 @ 0.250 | 1.000 @ 0.033 | 0.133 @ 0.250 | 1.0 | 35/60 | 9984 | 0.60 |
| adaptive6_b25 | logreg_flat | 5 | 0.336 | 52/60 (86.7%) | 11/60 (18.3%) | 10/60 (16.7%) | 2/60 (3.3%) | 0.444 @ 0.300 | 0.533 @ 0.250 | 0.444 @ 0.300 | 0.533 @ 0.250 | 0.394017094017094 | 8/60 | 11035 | 0.18 |
| adaptive6_b25 | mlp_flat | 5 | 0.382 | 58/60 (96.7%) | 22/60 (36.7%) | 21/60 (35.0%) | 6/60 (10.0%) | 0.618 @ 0.567 | 0.533 @ 0.250 | 0.618 @ 0.567 | 0.533 @ 0.250 | 0.6176470588235294 | 2/60 | 11613 | 0.21 |
| mixed_b25 | mlp_flat | 5 | 0.382 | 58/60 (96.7%) | 22/60 (36.7%) | 21/60 (35.0%) | 6/60 (10.0%) | 0.618 @ 0.567 | 0.600 @ 0.250 | 0.618 @ 0.567 | 0.600 @ 0.250 | 0.6176470588235294 | 2/60 | 22557 | 0.39 |
| grid_mixed_b25 | mlp_flat | 5 | 0.382 | 58/60 (96.7%) | 23/60 (38.3%) | 21/60 (35.0%) | 6/60 (10.0%) | 0.618 @ 0.567 | 0.600 @ 0.250 | 0.618 @ 0.567 | 0.600 @ 0.250 | 0.6176470588235294 | 2/60 | 27292 | 0.46 |
| mixed_mi2_b25 | mlp_flat | 5 | 0.382 | 58/60 (96.7%) | 23/60 (38.3%) | 20/60 (33.3%) | 6/60 (10.0%) | 0.625 @ 0.533 | 0.600 @ 0.250 | 0.625 @ 0.533 | 0.600 @ 0.250 | 0.625 | 2/60 | 22601 | 0.38 |
| mixed_b50 | mlp_flat | 5 | 0.382 | 58/60 (96.7%) | 25/60 (41.7%) | 24/60 (40.0%) | 7/60 (11.7%) | 0.600 @ 0.667 | 0.533 @ 0.250 | 0.600 @ 0.667 | 0.533 @ 0.250 | 0.6 | 2/60 | 23599 | 0.41 |
| adaptive6_b50 | mlp_flat | 5 | 0.382 | 58/60 (96.7%) | 24/60 (40.0%) | 23/60 (38.3%) | 7/60 (11.7%) | 0.590 @ 0.650 | 0.467 @ 0.250 | 0.590 @ 0.650 | 0.467 @ 0.250 | 0.5897435897435898 | 2/60 | 12555 | 0.23 |

- short7_b25 / extra_trees_current12 (1 seeds): no_working_interval=10, transport_failed=2
- adaptive6_b25 / extra_trees_current12 (1 seeds): no_working_interval=9, non_specific=1, transport_failed=2
- mixed_b25 / extra_trees_current12 (1 seeds): no_working_interval=9, non_specific=1, transport_failed=2
- grid_mixed_b25 / extra_trees_current12 (1 seeds): no_working_interval=9, non_specific=1, transport_failed=2
- short7_b25 / logreg_flat (1 seeds): no_working_interval=9, non_specific=1, transport_failed=1, working_only=1
- adaptive6_b25 / logreg_flat (1 seeds): delay_failed=1, no_working_interval=1, non_specific=5, transport_failed=5
- mixed_b25 / logreg_flat (1 seeds): delay_failed=1, no_working_interval=1, non_specific=5, transport_failed=5
- grid_mixed_b25 / logreg_flat (1 seeds): delay_failed=1, no_working_interval=1, non_specific=5, transport_failed=5
- short7_b25 / mlp_flat (1 seeds): full_verified=1, no_working_interval=4, non_specific=4, transport_failed=3
- adaptive6_b25 / mlp_flat (1 seeds): delay_failed=4, full_verified=1, non_specific=3, transport_failed=4
- mixed_b25 / mlp_flat (1 seeds): delay_failed=4, full_verified=2, non_specific=3, transport_failed=3
- grid_mixed_b25 / mlp_flat (1 seeds): delay_failed=4, full_verified=2, non_specific=3, transport_failed=3
- mixed_mi2_b25 / mlp_flat (1 seeds): delay_failed=3, full_verified=2, non_specific=3, not_minimal=1, transport_failed=3
- mixed_b50 / mlp_flat (1 seeds): delay_failed=4, full_verified=3, non_specific=2, transport_failed=3
- adaptive6_b50 / mlp_flat (1 seeds): delay_failed=4, full_verified=2, non_specific=2, transport_failed=4
- adaptive6_b25 / extra_trees_current12 (5 seeds): delay_failed=2, no_working_interval=35, noise_failed=2, non_specific=7, transport_failed=14
- adaptive6_b25 / logreg_flat (5 seeds): delay_failed=8, full_verified=2, no_working_interval=8, noise_failed=1, non_specific=32, transport_failed=9
- adaptive6_b25 / mlp_flat (5 seeds): delay_failed=15, full_verified=6, no_working_interval=2, noise_failed=1, non_specific=19, transport_failed=17
- mixed_b25 / mlp_flat (5 seeds): delay_failed=15, full_verified=6, no_working_interval=2, noise_failed=1, non_specific=19, transport_failed=17
- grid_mixed_b25 / mlp_flat (5 seeds): delay_failed=15, full_verified=6, no_working_interval=2, noise_failed=2, non_specific=18, transport_failed=17
- mixed_mi2_b25 / mlp_flat (5 seeds): delay_failed=14, full_verified=6, no_working_interval=2, noise_failed=1, non_specific=19, not_minimal=2, transport_failed=16
- mixed_b50 / mlp_flat (5 seeds): delay_failed=17, full_verified=7, no_working_interval=2, noise_failed=1, non_specific=17, transport_failed=16
- adaptive6_b50 / mlp_flat (5 seeds): delay_failed=16, full_verified=7, no_working_interval=2, noise_failed=1, non_specific=17, transport_failed=17

## screen_type (T=720, n=375)

| Config | Model | Seeds | Val acc | Issued | L3+ | L4+ | L5+ | W=1 L3+ | Top25% L3+ | W=1 L4+ | Top25% L4+ | AP L4+ | no_working | calls/card | s/card |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|
| short7_b25 | extra_trees_current12 | 1 | 0.487 | 7/12 (58.3%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%) | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.3333333333333333 | 5/12 | 12783 | 0.73 |
| adaptive6_b25 | extra_trees_current12 | 1 | 0.487 | 11/12 (91.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/12 (0.0%) | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.3333333333333333 | 1/12 | 10726 | 0.85 |
| mixed_b25 | extra_trees_current12 | 1 | 0.487 | 11/12 (91.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%) | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.333 @ 0.250 | 0.3333333333333333 | 1/12 | 22684 | 1.20 |
| grid_mixed_b25 | extra_trees_current12 | 1 | 0.487 | 11/12 (91.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%) | 0.250 @ 0.333 | 0.333 @ 0.250 | 0.250 @ 0.333 | 0.333 @ 0.250 | 0.25 | 1/12 | 27878 | 1.31 |
| short7_b25 | logreg_flat | 1 | 0.416 | 10/12 (83.3%) | 6/12 (50.0%) | 4/12 (33.3%) | 1/12 (8.3%) | 0.667 @ 0.500 | 0.333 @ 0.250 | 0.667 @ 0.500 | 0.333 @ 0.250 | 0.6666666666666666 | 2/12 | 12604 | 0.21 |
| adaptive6_b25 | logreg_flat | 1 | 0.416 | 12/12 (100.0%) | 9/12 (75.0%) | 9/12 (75.0%) | 4/12 (33.3%) | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.9 | 0/12 | 12453 | 0.22 |
| mixed_b25 | logreg_flat | 1 | 0.416 | 12/12 (100.0%) | 9/12 (75.0%) | 9/12 (75.0%) | 4/12 (33.3%) | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.9 | 0/12 | 23195 | 0.39 |
| grid_mixed_b25 | logreg_flat | 1 | 0.416 | 12/12 (100.0%) | 9/12 (75.0%) | 9/12 (75.0%) | 4/12 (33.3%) | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.9 | 0/12 | 27954 | 0.46 |
| short7_b25 | mlp_flat | 1 | 0.398 | 8/12 (66.7%) | 3/12 (25.0%) | 3/12 (25.0%) | 1/12 (8.3%) | 0.750 @ 0.333 | 0.667 @ 0.250 | 0.750 @ 0.333 | 0.667 @ 0.250 | 0.75 | 4/12 | 12602 | 0.22 |
| adaptive6_b25 | mlp_flat | 1 | 0.398 | 11/12 (91.7%) | 2/12 (16.7%) | 2/12 (16.7%) | 1/12 (8.3%) | 0.250 @ 0.667 | 0.333 @ 0.250 | 0.250 @ 0.667 | 0.333 @ 0.250 | 0.25 | 1/12 | 11643 | 0.22 |
| mixed_b25 | mlp_flat | 1 | 0.398 | 11/12 (91.7%) | 2/12 (16.7%) | 2/12 (16.7%) | 0/12 (0.0%) | 0.250 @ 0.667 | 0.333 @ 0.250 | 0.250 @ 0.667 | 0.333 @ 0.250 | 0.25 | 1/12 | 22855 | 0.41 |
| grid_mixed_b25 | mlp_flat | 1 | 0.398 | 11/12 (91.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/12 (0.0%) | 0.143 @ 0.583 | 0.333 @ 0.250 | 0.143 @ 0.583 | 0.333 @ 0.250 | 0.14285714285714285 | 1/12 | 27412 | 0.49 |
| mixed_mi2_b25 | logreg_flat | 1 | 0.416 | 12/12 (100.0%) | 9/12 (75.0%) | 9/12 (75.0%) | 4/12 (33.3%) | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.9 | 0/12 | 23268 | 0.37 |
| mixed_b50 | logreg_flat | 1 | 0.416 | 12/12 (100.0%) | 9/12 (75.0%) | 9/12 (75.0%) | 4/12 (33.3%) | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.9 | 0/12 | 24908 | 0.41 |
| adaptive6_b50 | logreg_flat | 1 | 0.416 | 12/12 (100.0%) | 9/12 (75.0%) | 9/12 (75.0%) | 4/12 (33.3%) | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.900 @ 0.833 | 1.000 @ 0.250 | 0.9 | 0/12 | 13784 | 0.25 |
| adaptive6_b25 | extra_trees_current12 | 5 | 0.573 | 52/60 (86.7%) | 7/60 (11.7%) | 4/60 (6.7%) | 1/60 (1.7%) | 0.250 @ 0.267 | 0.267 @ 0.250 | 0.250 @ 0.267 | 0.267 @ 0.250 | 0.25 | 8/60 | 10713 | 0.89 |
| short7_b25 | logreg_flat | 5 | 0.414 | 45/60 (75.0%) | 22/60 (36.7%) | 19/60 (31.7%) | 6/60 (10.0%) | 0.655 @ 0.483 | 0.533 @ 0.250 | 0.655 @ 0.483 | 0.533 @ 0.250 | 0.6551724137931034 | 15/60 | 12637 | 0.20 |
| adaptive6_b25 | logreg_flat | 5 | 0.414 | 57/60 (95.0%) | 29/60 (48.3%) | 28/60 (46.7%) | 11/60 (18.3%) | 0.718 @ 0.650 | 0.733 @ 0.250 | 0.718 @ 0.650 | 0.733 @ 0.250 | 0.717948717948718 | 3/60 | 11981 | 0.19 |
| mixed_b25 | logreg_flat | 5 | 0.414 | 57/60 (95.0%) | 29/60 (48.3%) | 28/60 (46.7%) | 11/60 (18.3%) | 0.718 @ 0.650 | 0.733 @ 0.250 | 0.718 @ 0.650 | 0.733 @ 0.250 | 0.717948717948718 | 3/60 | 22841 | 0.36 |
| grid_mixed_b25 | logreg_flat | 5 | 0.414 | 57/60 (95.0%) | 29/60 (48.3%) | 28/60 (46.7%) | 11/60 (18.3%) | 0.718 @ 0.650 | 0.733 @ 0.250 | 0.718 @ 0.650 | 0.733 @ 0.250 | 0.717948717948718 | 3/60 | 27526 | 0.43 |
| mixed_mi2_b25 | logreg_flat | 5 | 0.414 | 57/60 (95.0%) | 28/60 (46.7%) | 26/60 (43.3%) | 10/60 (16.7%) | 0.703 @ 0.617 | 0.733 @ 0.250 | 0.703 @ 0.617 | 0.733 @ 0.250 | 0.7027027027027027 | 3/60 | 22879 | 0.36 |
| mixed_b50 | logreg_flat | 5 | 0.414 | 57/60 (95.0%) | 29/60 (48.3%) | 28/60 (46.7%) | 11/60 (18.3%) | 0.700 @ 0.667 | 0.733 @ 0.250 | 0.700 @ 0.667 | 0.733 @ 0.250 | 0.7 | 3/60 | 24259 | 0.39 |
| adaptive6_b50 | logreg_flat | 5 | 0.414 | 57/60 (95.0%) | 29/60 (48.3%) | 28/60 (46.7%) | 11/60 (18.3%) | 0.700 @ 0.667 | 0.733 @ 0.250 | 0.700 @ 0.667 | 0.733 @ 0.250 | 0.7 | 3/60 | 13174 | 0.23 |
| short7_b25 | mlp_flat | 5 | 0.414 | 35/60 (58.3%) | 12/60 (20.0%) | 12/60 (20.0%) | 4/60 (6.7%) | 0.571 @ 0.350 | 0.600 @ 0.250 | 0.571 @ 0.350 | 0.600 @ 0.250 | 0.5714285714285714 | 25/60 | 11856 | 0.20 |
| adaptive6_b25 | mlp_flat | 5 | 0.414 | 57/60 (95.0%) | 20/60 (33.3%) | 18/60 (30.0%) | 8/60 (13.3%) | 0.514 @ 0.583 | 0.400 @ 0.250 | 0.514 @ 0.583 | 0.400 @ 0.250 | 0.5142857142857142 | 3/60 | 11634 | 0.20 |
| mixed_b25 | mlp_flat | 5 | 0.414 | 57/60 (95.0%) | 20/60 (33.3%) | 18/60 (30.0%) | 7/60 (11.7%) | 0.514 @ 0.583 | 0.400 @ 0.250 | 0.514 @ 0.583 | 0.400 @ 0.250 | 0.5142857142857142 | 3/60 | 22256 | 0.37 |

- short7_b25 / extra_trees_current12 (1 seeds): full_verified=1, no_working_interval=5, non_specific=1, transport_failed=5
- adaptive6_b25 / extra_trees_current12 (1 seeds): delay_failed=1, no_working_interval=1, non_specific=2, transport_failed=8
- mixed_b25 / extra_trees_current12 (1 seeds): full_verified=1, no_working_interval=1, non_specific=2, transport_failed=8
- grid_mixed_b25 / extra_trees_current12 (1 seeds): full_verified=1, no_working_interval=1, non_specific=2, transport_failed=8
- short7_b25 / logreg_flat (1 seeds): delay_failed=3, full_verified=1, no_working_interval=2, noise_failed=1, non_specific=3, seam_failed=1, transport_failed=1
- adaptive6_b25 / logreg_flat (1 seeds): delay_failed=5, full_verified=4, non_specific=2, transport_failed=1
- mixed_b25 / logreg_flat (1 seeds): delay_failed=5, full_verified=4, non_specific=2, transport_failed=1
- grid_mixed_b25 / logreg_flat (1 seeds): delay_failed=5, full_verified=4, non_specific=2, transport_failed=1
- short7_b25 / mlp_flat (1 seeds): delay_failed=2, full_verified=1, no_working_interval=4, non_specific=3, transport_failed=2
- adaptive6_b25 / mlp_flat (1 seeds): delay_failed=1, full_verified=1, no_working_interval=1, non_specific=3, transport_failed=6
- mixed_b25 / mlp_flat (1 seeds): delay_failed=2, no_working_interval=1, non_specific=3, transport_failed=6
- grid_mixed_b25 / mlp_flat (1 seeds): delay_failed=1, no_working_interval=1, non_specific=4, transport_failed=6
- mixed_mi2_b25 / logreg_flat (1 seeds): delay_failed=5, full_verified=4, non_specific=2, transport_failed=1
- mixed_b50 / logreg_flat (1 seeds): delay_failed=5, full_verified=4, non_specific=2, transport_failed=1
- adaptive6_b50 / logreg_flat (1 seeds): delay_failed=5, full_verified=4, non_specific=2, transport_failed=1
- adaptive6_b25 / extra_trees_current12 (5 seeds): delay_failed=3, full_verified=1, no_working_interval=8, noise_failed=3, non_specific=13, transport_failed=32
- short7_b25 / logreg_flat (5 seeds): delay_failed=13, full_verified=6, no_working_interval=15, noise_failed=2, non_specific=12, seam_failed=1, transport_failed=11
- adaptive6_b25 / logreg_flat (5 seeds): delay_failed=17, full_verified=11, no_working_interval=3, noise_failed=1, non_specific=19, transport_failed=9
- mixed_b25 / logreg_flat (5 seeds): delay_failed=17, full_verified=11, no_working_interval=3, noise_failed=1, non_specific=19, transport_failed=9
- grid_mixed_b25 / logreg_flat (5 seeds): delay_failed=17, full_verified=11, no_working_interval=3, noise_failed=1, non_specific=19, transport_failed=9
- mixed_mi2_b25 / logreg_flat (5 seeds): delay_failed=16, full_verified=10, no_working_interval=3, noise_failed=1, non_specific=20, not_minimal=1, transport_failed=9
- mixed_b50 / logreg_flat (5 seeds): delay_failed=17, full_verified=11, no_working_interval=3, noise_failed=1, non_specific=18, transport_failed=10
- adaptive6_b50 / logreg_flat (5 seeds): delay_failed=17, full_verified=11, no_working_interval=3, noise_failed=1, non_specific=18, transport_failed=10
- short7_b25 / mlp_flat (5 seeds): delay_failed=8, full_verified=4, no_working_interval=25, non_specific=7, transport_failed=16
- adaptive6_b25 / mlp_flat (5 seeds): delay_failed=10, full_verified=8, no_working_interval=3, noise_failed=2, non_specific=15, transport_failed=22
- mixed_b25 / mlp_flat (5 seeds): delay_failed=11, full_verified=7, no_working_interval=3, noise_failed=2, non_specific=15, transport_failed=22

## large_kitchen_appliances (T=720, n=375)

| Config | Model | Seeds | Val acc | Issued | L3+ | L4+ | L5+ | W=1 L3+ | Top25% L3+ | W=1 L4+ | Top25% L4+ | AP L4+ | no_working | calls/card | s/card |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|
| short7_b25 | extra_trees_current12 | 1 | 0.726 | 11/12 (91.7%) | 6/12 (50.0%) | 4/12 (33.3%) | 0/12 (0.0%) | 0.800 @ 0.417 | 0.667 @ 0.250 | 0.800 @ 0.417 | 0.667 @ 0.250 | 0.8 | 1/12 | 12700 | 0.89 |
| adaptive6_b25 | extra_trees_current12 | 1 | 0.726 | 11/12 (91.7%) | 6/12 (50.0%) | 3/12 (25.0%) | 0/12 (0.0%) | 0.750 @ 0.333 | 1.000 @ 0.250 | 0.750 @ 0.333 | 1.000 @ 0.250 | 0.75 | 1/12 | 13144 | 1.08 |
| mixed_b25 | extra_trees_current12 | 1 | 0.726 | 11/12 (91.7%) | 6/12 (50.0%) | 3/12 (25.0%) | 0/12 (0.0%) | 0.750 @ 0.333 | 1.000 @ 0.250 | 0.750 @ 0.333 | 1.000 @ 0.250 | 0.75 | 1/12 | 24198 | 1.35 |
| grid_mixed_b25 | extra_trees_current12 | 1 | 0.726 | 11/12 (91.7%) | 6/12 (50.0%) | 3/12 (25.0%) | 0/12 (0.0%) | 0.750 @ 0.333 | 1.000 @ 0.250 | 0.750 @ 0.333 | 1.000 @ 0.250 | 0.75 | 1/12 | 28749 | 1.45 |
| short7_b25 | logreg_flat | 1 | 0.425 | 9/12 (75.0%) | 5/12 (41.7%) | 4/12 (33.3%) | 0/12 (0.0%) | 1.000 @ 0.333 | 1.000 @ 0.250 | 1.000 @ 0.333 | 1.000 @ 0.250 | 1.0 | 3/12 | 12635 | 0.19 |
| adaptive6_b25 | logreg_flat | 1 | 0.425 | 12/12 (100.0%) | 4/12 (33.3%) | 4/12 (33.3%) | 1/12 (8.3%) | 0.400 @ 0.833 | 0.333 @ 0.250 | 0.400 @ 0.833 | 0.333 @ 0.250 | 0.4 | 0/12 | 12454 | 0.21 |
| mixed_b25 | logreg_flat | 1 | 0.425 | 12/12 (100.0%) | 4/12 (33.3%) | 4/12 (33.3%) | 1/12 (8.3%) | 0.400 @ 0.833 | 0.333 @ 0.250 | 0.400 @ 0.833 | 0.333 @ 0.250 | 0.4 | 0/12 | 22740 | 0.36 |
| grid_mixed_b25 | logreg_flat | 1 | 0.425 | 12/12 (100.0%) | 4/12 (33.3%) | 4/12 (33.3%) | 1/12 (8.3%) | 0.400 @ 0.833 | 0.333 @ 0.250 | 0.400 @ 0.833 | 0.333 @ 0.250 | 0.4 | 0/12 | 27331 | 0.43 |
| short7_b25 | mlp_flat | 1 | 0.398 | 7/12 (58.3%) | 5/12 (41.7%) | 3/12 (25.0%) | 0/12 (0.0%) | 1.000 @ 0.250 | 1.000 @ 0.250 | 1.000 @ 0.250 | 1.000 @ 0.250 | 1.0 | 5/12 | 11961 | 0.20 |
| adaptive6_b25 | mlp_flat | 1 | 0.398 | 12/12 (100.0%) | 5/12 (41.7%) | 3/12 (25.0%) | 0/12 (0.0%) | 0.429 @ 0.583 | 0.667 @ 0.250 | 0.429 @ 0.583 | 0.667 @ 0.250 | 0.42857142857142855 | 0/12 | 12306 | 0.22 |
| mixed_b25 | mlp_flat | 1 | 0.398 | 12/12 (100.0%) | 5/12 (41.7%) | 3/12 (25.0%) | 0/12 (0.0%) | 0.429 @ 0.583 | 0.667 @ 0.250 | 0.429 @ 0.583 | 0.667 @ 0.250 | 0.42857142857142855 | 0/12 | 22929 | 0.39 |
| grid_mixed_b25 | mlp_flat | 1 | 0.398 | 12/12 (100.0%) | 5/12 (41.7%) | 3/12 (25.0%) | 0/12 (0.0%) | 0.429 @ 0.583 | 0.667 @ 0.250 | 0.429 @ 0.583 | 0.667 @ 0.250 | 0.42857142857142855 | 0/12 | 27636 | 0.47 |
| short7_b25 | extra_trees_current12 | 5 | 0.704 | 52/60 (86.7%) | 34/60 (56.7%) | 19/60 (31.7%) | 0/60 (0.0%) | 0.760 @ 0.417 | 0.733 @ 0.250 | 0.760 @ 0.417 | 0.733 @ 0.250 | 0.76 | 8/60 | 14217 | 1.00 |
| adaptive6_b25 | extra_trees_current12 | 5 | 0.704 | 54/60 (90.0%) | 34/60 (56.7%) | 21/60 (35.0%) | 0/60 (0.0%) | 0.913 @ 0.383 | 0.933 @ 0.250 | 0.870 @ 0.383 | 0.933 @ 0.250 | 0.8481573498964803 | 6/60 | 13533 | 1.10 |
| mixed_b25 | extra_trees_current12 | 5 | 0.704 | 54/60 (90.0%) | 36/60 (60.0%) | 21/60 (35.0%) | 0/60 (0.0%) | 0.875 @ 0.400 | 0.867 @ 0.250 | 0.833 @ 0.400 | 0.867 @ 0.250 | 0.8136507936507936 | 6/60 | 25914 | 1.40 |
| grid_mixed_b25 | extra_trees_current12 | 5 | 0.704 | 54/60 (90.0%) | 36/60 (60.0%) | 21/60 (35.0%) | 0/60 (0.0%) | 0.875 @ 0.400 | 0.867 @ 0.250 | 0.833 @ 0.400 | 0.867 @ 0.250 | 0.8136507936507936 | 6/60 | 31129 | 1.50 |
| short7_b25 | logreg_flat | 5 | 0.460 | 50/60 (83.3%) | 29/60 (48.3%) | 23/60 (38.3%) | 7/60 (11.7%) | 0.800 @ 0.500 | 0.933 @ 0.250 | 0.767 @ 0.500 | 0.933 @ 0.250 | 0.7666666666666667 | 10/60 | 13019 | 0.20 |
| adaptive6_b25 | logreg_flat | 5 | 0.460 | 60/60 (100.0%) | 22/60 (36.7%) | 19/60 (31.7%) | 4/60 (6.7%) | 0.613 @ 0.517 | 0.600 @ 0.250 | 0.613 @ 0.517 | 0.600 @ 0.250 | 0.6129032258064516 | 0/60 | 13165 | 0.22 |
| mixed_b25 | logreg_flat | 5 | 0.460 | 60/60 (100.0%) | 24/60 (40.0%) | 20/60 (33.3%) | 5/60 (8.3%) | 0.625 @ 0.533 | 0.600 @ 0.250 | 0.625 @ 0.533 | 0.600 @ 0.250 | 0.625 | 0/60 | 23928 | 0.38 |
| grid_mixed_b25 | logreg_flat | 5 | 0.460 | 60/60 (100.0%) | 23/60 (38.3%) | 20/60 (33.3%) | 5/60 (8.3%) | 0.625 @ 0.533 | 0.600 @ 0.250 | 0.625 @ 0.533 | 0.600 @ 0.250 | 0.625 | 0/60 | 28588 | 0.45 |
| short7_b25 | mlp_flat | 5 | 0.435 | 44/60 (73.3%) | 25/60 (41.7%) | 12/60 (20.0%) | 2/60 (3.3%) | 0.929 @ 0.233 | 0.867 @ 0.250 | 0.857 @ 0.233 | 0.800 @ 0.250 | 0.8571428571428571 | 16/60 | 12823 | 0.22 |
| adaptive6_b25 | mlp_flat | 5 | 0.435 | 58/60 (96.7%) | 18/60 (30.0%) | 7/60 (11.7%) | 0/60 (0.0%) | 0.292 @ 0.400 | 0.333 @ 0.250 | 0.292 @ 0.400 | 0.333 @ 0.250 | 0.2916666666666667 | 2/60 | 12777 | 0.22 |
| mixed_b25 | mlp_flat | 5 | 0.435 | 58/60 (96.7%) | 21/60 (35.0%) | 7/60 (11.7%) | 0/60 (0.0%) | 0.292 @ 0.400 | 0.333 @ 0.250 | 0.292 @ 0.400 | 0.333 @ 0.250 | 0.2916666666666667 | 2/60 | 23788 | 0.40 |
| grid_mixed_b25 | mlp_flat | 5 | 0.435 | 58/60 (96.7%) | 20/60 (33.3%) | 7/60 (11.7%) | 0/60 (0.0%) | 0.292 @ 0.400 | 0.333 @ 0.250 | 0.292 @ 0.400 | 0.333 @ 0.250 | 0.2916666666666667 | 2/60 | 28599 | 0.48 |

- short7_b25 / extra_trees_current12 (1 seeds): delay_failed=4, no_working_interval=1, noise_failed=2, non_specific=1, transport_failed=4
- adaptive6_b25 / extra_trees_current12 (1 seeds): delay_failed=3, no_working_interval=1, noise_failed=3, non_specific=3, transport_failed=2
- mixed_b25 / extra_trees_current12 (1 seeds): delay_failed=3, no_working_interval=1, noise_failed=3, non_specific=3, transport_failed=2
- grid_mixed_b25 / extra_trees_current12 (1 seeds): delay_failed=3, no_working_interval=1, noise_failed=3, non_specific=3, transport_failed=2
- short7_b25 / logreg_flat (1 seeds): delay_failed=4, no_working_interval=3, noise_failed=1, non_specific=4
- adaptive6_b25 / logreg_flat (1 seeds): delay_failed=3, full_verified=1, non_specific=2, transport_failed=6
- mixed_b25 / logreg_flat (1 seeds): delay_failed=3, full_verified=1, non_specific=2, transport_failed=6
- grid_mixed_b25 / logreg_flat (1 seeds): delay_failed=3, full_verified=1, non_specific=2, transport_failed=6
- short7_b25 / mlp_flat (1 seeds): delay_failed=3, no_working_interval=5, noise_failed=2, non_specific=1, transport_failed=1
- adaptive6_b25 / mlp_flat (1 seeds): delay_failed=3, noise_failed=1, non_specific=1, seam_failed=1, transport_failed=6
- mixed_b25 / mlp_flat (1 seeds): delay_failed=3, noise_failed=1, non_specific=1, seam_failed=1, transport_failed=6
- grid_mixed_b25 / mlp_flat (1 seeds): delay_failed=3, noise_failed=1, non_specific=1, seam_failed=1, transport_failed=6
- short7_b25 / extra_trees_current12 (5 seeds): delay_failed=19, no_working_interval=8, noise_failed=8, non_specific=5, seam_failed=7, transport_failed=13
- adaptive6_b25 / extra_trees_current12 (5 seeds): delay_failed=21, no_working_interval=6, noise_failed=10, non_specific=13, seam_failed=3, transport_failed=7
- mixed_b25 / extra_trees_current12 (5 seeds): delay_failed=21, no_working_interval=6, noise_failed=10, non_specific=12, seam_failed=5, transport_failed=6
- grid_mixed_b25 / extra_trees_current12 (5 seeds): delay_failed=21, no_working_interval=6, noise_failed=10, non_specific=12, seam_failed=5, transport_failed=6
- short7_b25 / logreg_flat (5 seeds): delay_failed=16, full_verified=7, no_working_interval=10, noise_failed=2, non_specific=16, seam_failed=4, transport_failed=5
- adaptive6_b25 / logreg_flat (5 seeds): delay_failed=15, full_verified=4, noise_failed=1, non_specific=25, seam_failed=2, transport_failed=13
- mixed_b25 / logreg_flat (5 seeds): delay_failed=15, full_verified=5, noise_failed=1, non_specific=23, seam_failed=3, transport_failed=13
- grid_mixed_b25 / logreg_flat (5 seeds): delay_failed=15, full_verified=5, noise_failed=1, non_specific=24, seam_failed=2, transport_failed=13
- short7_b25 / mlp_flat (5 seeds): delay_failed=10, full_verified=2, no_working_interval=16, noise_failed=7, non_specific=11, seam_failed=6, transport_failed=8
- adaptive6_b25 / mlp_flat (5 seeds): delay_failed=7, no_working_interval=2, noise_failed=6, non_specific=19, seam_failed=5, transport_failed=21
- mixed_b25 / mlp_flat (5 seeds): delay_failed=7, no_working_interval=2, noise_failed=7, non_specific=18, seam_failed=7, transport_failed=19
- grid_mixed_b25 / mlp_flat (5 seeds): delay_failed=7, no_working_interval=2, noise_failed=6, non_specific=18, seam_failed=7, transport_failed=20

