# Model-agnostic donor-isolated benchmark (LargeKitchenAppliances TRAIN)

Protocol: `artifacts/model_agnostic_large_kitchen_2026_12_19/protocol.md`. Exploratory; official TEST never loaded.

Dataset: LargeKitchenAppliances official TRAIN only, 375 windows, 720 timepoints, 1 channel(s), classes ['1', '2', '3'] (counts {'1': 125, '2': 125, '3': 125}). Split seeds: [20261274, 20261275, 20261276, 20261277, 20261278]. 12 validation cases/seed => 60 pairs/model.

Primary config (`lengths=[5, 7, 9, 12, 16, 20, 24]`, budget=25, n_random=100, specificity_threshold=0.10, selector=ranked_cal, max_intervals=1, explain_best_target, per-case seed=split_seed+validation_position). Primary wall time: 89.8 s.

## Primary endpoints

| Model | Val acc | Donor acc | Issued | L0 | L1 | L2 | L3 | L4 | L5 | Mean L | L3+ valid portable | L4+ strong | L5+ delay | Mean calls | Mean s/card |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| extra_trees_current12 | 0.704 | 0.737 | 52/60 (86.7%) | 8 | 13 | 5 | 15 | 19 | 0 | 2.40 | 34/60 (56.7%) | 19/60 (31.7%) | 0/60 (0.0%) | 14217 | 1.02 |
| logreg_flat | 0.460 | 0.423 | 50/60 (83.3%) | 10 | 5 | 16 | 6 | 16 | 7 | 2.57 | 29/60 (48.3%) | 23/60 (38.3%) | 7/60 (11.7%) | 13019 | 0.22 |
| mlp_flat | 0.435 | 0.441 | 44/60 (73.3%) | 16 | 8 | 11 | 13 | 10 | 2 | 1.98 | 25/60 (41.7%) | 12/60 (20.0%) | 2/60 (3.3%) | 12823 | 0.23 |

L3+ valid portable = issued + transport_pass on held-out donors + specificity_calibrated. L4+ strong = strong_except_delay (minimal + seam + noise gates). L5+ delay = strong_with_delay (delay unchanged).

### Primary selective metrics

| Model | Endpoint | AP (issued) | W=1 precision [95% Wilson CI] | W=1 coverage | W=1 recall | Top25% precision [95% Wilson CI] | Top25% coverage | Top25% hits |
|---|---|---:|---|---:|---:|---|---:|---:|
| extra_trees_current12 | L3+ | 0.705 | 0.760 [0.566, 0.885] | 0.417 | 0.559 | 0.733 [0.480, 0.891] | 0.250 | 11/15 |
| extra_trees_current12 | L4+ | 0.760 | 0.760 [0.566, 0.885] | 0.417 | 1.000 | 0.733 [0.480, 0.891] | 0.250 | 11/15 |
| logreg_flat | L3+ | 0.780 | 0.800 [0.627, 0.905] | 0.500 | 0.828 | 0.933 [0.702, 0.988] | 0.250 | 14/15 |
| logreg_flat | L4+ | 0.767 | 0.767 [0.591, 0.882] | 0.500 | 1.000 | 0.933 [0.702, 0.988] | 0.250 | 14/15 |
| mlp_flat | L3+ | 0.824 | 0.929 [0.685, 0.987] | 0.233 | 0.520 | 0.867 [0.621, 0.963] | 0.250 | 13/15 |
| mlp_flat | L4+ | 0.857 | 0.857 [0.601, 0.960] | 0.233 | 1.000 | 0.800 [0.548, 0.930] | 0.250 | 12/15 |

W=1 selects issued cards with working-only confidence W>=1.0; Top25% selects k=ceil(0.25*60)=15 pairs by W descending (unissued W=-1). AP is computed among issued cards for the corresponding endpoint; Wilson CIs are marginal 95% intervals.

### Primary failure reasons

| Model | Failure reason tallies |
|---|---|
| extra_trees_current12 | delay_failed: 19, transport_failed: 13, no_working_interval: 8, noise_failed: 8, seam_failed: 7, non_specific: 5 |
| logreg_flat | delay_failed: 16, non_specific: 16, no_working_interval: 10, full_verified: 7, transport_failed: 5, seam_failed: 4, noise_failed: 2 |
| mlp_flat | no_working_interval: 16, non_specific: 11, delay_failed: 10, transport_failed: 8, noise_failed: 7, seam_failed: 6, full_verified: 2 |

### Primary per-seed summaries

| Seed | Model | Donor acc | Val acc | Issued | L3+ | L4+ | L5+ | Mean calls | Mean s/card |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261274 | extra_trees_current12 | 0.747 | 0.726 | 11/12 | 6 | 4 | 0 | 12700 | 0.91 |
| 20261275 | extra_trees_current12 | 0.772 | 0.761 | 8/12 | 3 | 2 | 0 | 13074 | 0.79 |
| 20261276 | extra_trees_current12 | 0.747 | 0.699 | 11/12 | 8 | 5 | 0 | 14729 | 1.01 |
| 20261277 | extra_trees_current12 | 0.633 | 0.673 | 12/12 | 10 | 5 | 0 | 15662 | 1.29 |
| 20261278 | extra_trees_current12 | 0.785 | 0.664 | 10/12 | 7 | 3 | 0 | 14922 | 1.09 |
| 20261274 | logreg_flat | 0.418 | 0.425 | 9/12 | 5 | 4 | 0 | 12635 | 0.21 |
| 20261275 | logreg_flat | 0.380 | 0.522 | 12/12 | 7 | 6 | 3 | 13095 | 0.22 |
| 20261276 | logreg_flat | 0.405 | 0.434 | 9/12 | 5 | 5 | 3 | 12930 | 0.22 |
| 20261277 | logreg_flat | 0.456 | 0.478 | 10/12 | 8 | 6 | 1 | 13089 | 0.22 |
| 20261278 | logreg_flat | 0.456 | 0.442 | 10/12 | 4 | 2 | 0 | 13346 | 0.22 |
| 20261274 | mlp_flat | 0.418 | 0.398 | 7/12 | 5 | 3 | 0 | 11961 | 0.22 |
| 20261275 | mlp_flat | 0.392 | 0.522 | 10/12 | 6 | 3 | 0 | 13796 | 0.26 |
| 20261276 | mlp_flat | 0.392 | 0.319 | 8/12 | 4 | 1 | 0 | 11845 | 0.22 |
| 20261277 | mlp_flat | 0.456 | 0.460 | 7/12 | 6 | 3 | 1 | 13014 | 0.24 |
| 20261278 | mlp_flat | 0.544 | 0.478 | 12/12 | 4 | 2 | 1 | 13499 | 0.24 |

## Secondary scale-adaptive length config (exploratory)

Prespecified fractions [0.05, 0.08, 0.11, 0.16, 0.22, 0.3] of T=720, rounded and capped at floor(0.35*720)=252 => `lengths=[36, 58, 79, 115, 158, 216]`. All else identical to primary. Secondary wall time: 93.5 s.

| Model | Val acc | Donor acc | Issued | L0 | L1 | L2 | L3 | L4 | L5 | Mean L | L3+ valid portable | L4+ strong | L5+ delay | Mean calls | Mean s/card |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| extra_trees_current12 | 0.704 | 0.737 | 54/60 (90.0%) | 6 | 7 | 13 | 13 | 21 | 0 | 2.60 | 34/60 (56.7%) | 21/60 (35.0%) | 0/60 (0.0%) | 13533 | 1.09 |
| logreg_flat | 0.460 | 0.423 | 60/60 (100.0%) | 0 | 13 | 25 | 3 | 15 | 4 | 2.53 | 22/60 (36.7%) | 19/60 (31.7%) | 4/60 (6.7%) | 13165 | 0.22 |
| mlp_flat | 0.435 | 0.441 | 58/60 (96.7%) | 2 | 21 | 19 | 11 | 7 | 0 | 2.00 | 18/60 (30.0%) | 7/60 (11.7%) | 0/60 (0.0%) | 12777 | 0.23 |

### Secondary selective metrics

| Model | Endpoint | AP (issued) | W=1 precision [95% Wilson CI] | W=1 coverage | W=1 recall | Top25% precision [95% Wilson CI] | Top25% coverage | Top25% hits |
|---|---|---:|---|---:|---:|---|---:|---:|
| extra_trees_current12 | L3+ | 0.816 | 0.913 [0.732, 0.976] | 0.383 | 0.618 | 0.933 [0.702, 0.988] | 0.250 | 14/15 |
| extra_trees_current12 | L4+ | 0.848 | 0.870 [0.679, 0.955] | 0.383 | 0.952 | 0.933 [0.702, 0.988] | 0.250 | 14/15 |
| logreg_flat | L3+ | 0.592 | 0.613 [0.438, 0.763] | 0.517 | 0.864 | 0.600 [0.357, 0.802] | 0.250 | 9/15 |
| logreg_flat | L4+ | 0.613 | 0.613 [0.438, 0.763] | 0.517 | 1.000 | 0.600 [0.357, 0.802] | 0.250 | 9/15 |
| mlp_flat | L3+ | 0.317 | 0.292 [0.149, 0.492] | 0.400 | 0.389 | 0.333 [0.152, 0.583] | 0.250 | 5/15 |
| mlp_flat | L4+ | 0.292 | 0.292 [0.149, 0.492] | 0.400 | 1.000 | 0.333 [0.152, 0.583] | 0.250 | 5/15 |

### Secondary failure reasons

| Model | Failure reason tallies |
|---|---|
| extra_trees_current12 | delay_failed: 21, non_specific: 13, noise_failed: 10, transport_failed: 7, no_working_interval: 6, seam_failed: 3 |
| logreg_flat | non_specific: 25, delay_failed: 15, transport_failed: 13, full_verified: 4, seam_failed: 2, noise_failed: 1 |
| mlp_flat | transport_failed: 21, non_specific: 19, delay_failed: 7, noise_failed: 6, seam_failed: 5, no_working_interval: 2 |

### Secondary per-seed summaries

| Seed | Model | Donor acc | Val acc | Issued | L3+ | L4+ | L5+ | Mean calls | Mean s/card |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261274 | extra_trees_current12 | 0.747 | 0.726 | 11/12 | 6 | 3 | 0 | 13144 | 1.08 |
| 20261275 | extra_trees_current12 | 0.772 | 0.761 | 10/12 | 7 | 7 | 0 | 12017 | 0.93 |
| 20261276 | extra_trees_current12 | 0.747 | 0.699 | 11/12 | 10 | 6 | 0 | 13997 | 1.11 |
| 20261277 | extra_trees_current12 | 0.633 | 0.673 | 12/12 | 6 | 3 | 0 | 15104 | 1.27 |
| 20261278 | extra_trees_current12 | 0.785 | 0.664 | 10/12 | 5 | 2 | 0 | 13402 | 1.07 |
| 20261274 | logreg_flat | 0.418 | 0.425 | 12/12 | 4 | 4 | 1 | 12454 | 0.21 |
| 20261275 | logreg_flat | 0.380 | 0.522 | 12/12 | 7 | 6 | 1 | 12980 | 0.21 |
| 20261276 | logreg_flat | 0.405 | 0.434 | 12/12 | 2 | 2 | 1 | 13269 | 0.22 |
| 20261277 | logreg_flat | 0.456 | 0.478 | 12/12 | 5 | 3 | 0 | 13482 | 0.22 |
| 20261278 | logreg_flat | 0.456 | 0.442 | 12/12 | 4 | 4 | 1 | 13642 | 0.24 |
| 20261274 | mlp_flat | 0.418 | 0.398 | 12/12 | 5 | 3 | 0 | 12306 | 0.22 |
| 20261275 | mlp_flat | 0.392 | 0.522 | 12/12 | 5 | 1 | 0 | 13187 | 0.24 |
| 20261276 | mlp_flat | 0.392 | 0.319 | 10/12 | 2 | 1 | 0 | 10482 | 0.18 |
| 20261277 | mlp_flat | 0.456 | 0.460 | 12/12 | 4 | 1 | 0 | 14452 | 0.26 |
| 20261278 | mlp_flat | 0.544 | 0.478 | 12/12 | 2 | 1 | 0 | 13459 | 0.25 |

## Limitations

- Official TRAIN only; official TEST never loaded. Results are exploratory, not confirmatory; 5 split seeds resample the same 375-window TRAIN pool, so pairs are correlated and Wilson CIs ignore clustering.
- `extra_trees_current12` on LargeKitchenAppliances was already reported in `artifacts/donor_isolated_benchmark_2026_12_19/large_kitchen_appliances/` (L4+ 19/60, L3+ 34/60); the rerun here reproduces its accuracies, gates, verification levels and counts exactly and is not a fresh dataset result. Only the `failure_reason` string on L3 cards differs: current code records the specific failed strict gate (`noise_failed`/`seam_failed`) where the older donor-isolated JSON used `working_only`. New primary evidence is `logreg_flat` and `mlp_flat`.
- Model classes differ substantially in accuracy and decision smoothness; card validity is conditional on the fitted model, not a pure guarantee of model-agnostic behavior. Flattened `logreg_flat` and `mlp_flat` use 720-dimensional scaled windows with frozen, untuned hyperparameters.
- Primary absolute lengths (5..24) cover only a small fraction of T=720; the secondary scale-adaptive grid is prespecified but exploratory and not multiplicity-adjusted or used to replace the primary endpoint.
- Failure-reason tallies describe terminal card status/gate and overlap with verification levels; they are not independent root causes.
- Wall-clock timings are single-threaded host measurements under the required thread env vars and are not hardware-independent.
