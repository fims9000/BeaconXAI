# Local time-series substrate exploratory study — summary (20-21 Dec 2026)

Protocol: `artifacts/local_substrate_2026_12_20/protocol.md`. Script: `artifacts/local_substrate_2026_12_20/run_local_substrate_benchmark.py`; full raw report: `report.json`. Official **TRAIN only**; official TEST never loaded or requested (`official_test_arrays_read: false`, strict loader). Existing files were not modified; no commit/push.

## Key finding (honest negative combined result)

**No tested locally-sensitive substrate simultaneously improves both classification accuracy and BEACON verified-card validity/selectivity relative to both current12 global ExtraTrees and flat LogReg/MLP.** The substrates move along the accuracy/validity trade-off:

- **Local-segment ExtraTrees** (per-bin summaries incl. local FFT bands) can match or slightly improve global ET verified/strong cards on RefrigerationDevices (`et_mix_k4_f4`: L3+ 6 vs 5, L4+ 5 vs 2, L5+ 2 vs 0; val acc 0.694 vs 0.703) and improve ET selective precision on Computers (`et_local_k12_f4`: W1 L3+ 0.59@37% vs 0.34@63%, seeded top-25% W 7/15 vs 4/15 (pooled 8/15), L5+ 5 vs 2) — but their accuracy stays below global ET on Computers (0.688 vs 0.771) and their raw L3+/L4+ counts remain far below flat logreg/MLP.
- **Local-segment linear/MLP models** raise validation accuracy strongly over flat models on Computers (0.563-0.693 vs 0.461-0.485) and Refrigeration (0.565-0.619 vs 0.352-0.386), and are locally sensitive, but lose flat-model raw L3+/L4+ validity (e.g., Computers `logreg_local_k12_f4`: L3+ 21 vs 32 flat logreg, L4+ 13 vs 31) and do not reach the flat selective gate.
- **MiniRocket/MultiRocket + linear** are the most accurate models (pre-screen 5-seed val accuracy up to 0.819 Computers / 0.720 Refrigeration / 0.559 ScreenType vs ET 0.771/0.703/0.547) but are **not locally sensitive enough**: on 1-seed BEACON screens they issue only 4-8/12 cards and almost no L4+ verified cards (e.g., Computers MultiRocket-1000: issued 4, L3+ 1, L4+ 0, L5+ 0; Refrigeration MiniRocket-2000: issued 8, L3+ 4, L4+ 1, L5+ 0).
- **Adding coarse local bin features to global ET can even degrade verified validity**: Computers `et_mix_k4_f4` reproduces global ET validation accuracy (0.771) but drops to L3+ 5, L4+ 4, L5+ 1 vs ET 15/13/2.

No substrate passed a selective >=80% precision at >=25% coverage cross-fit gate on any 5-seed block; a clean unburned TEST is **not** warranted from this line. Reusable adapter code remains in the script.

## 1. Computers (official TRAIN n=250, T=720, K=2; 5 seeds, 60 cards/block)

Reference baselines are the exact same-protocol Computers 5-seed blocks from `artifacts/replication_candidate_2026_12_19/report.json` (same seeds 20262101..05, `short7/mixed`, `selection="working"`, `candidate_selection="length_balanced"`). Local-substrate rows are from this report (`mixed_b25`). Top25 W is seed-stratified (k=3/seed=15/60); W1 = W>=1.0.

| Model | Seeds | Val acc | Donor acc | Issued | L3+ | L4+ | L5+ | W1 L3+ prec@cov | Top25 W L3+ | W1 L4+ prec@cov | Top25 W L4+ | calls/card | s/card |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| extra_trees_current12 | 5 | 0.771 | 0.740 | 50/60 | 15/60 (25.0%) | 13/60 (21.7%) | 2/60 (3.3%) | 0.342@ 0.633 | 4/15 | 0.342@ 0.633 | 4/15 | 16066 | 1.08 |
| logreg_flat | 5 | 0.461 | 0.491 | 50/60 | 32/60 (53.3%) | 31/60 (51.7%) | 11/60 (18.3%) | 0.667@ 0.800 | 10/15 | 0.646@ 0.800 | 9/15 | 13619 | 0.29 |
| mlp_flat | 5 | 0.485 | 0.472 | 51/60 | 28/60 (46.7%) | 27/60 (45.0%) | 13/60 (21.7%) | 0.600@ 0.750 | 7/15 | 0.600@ 0.750 | 7/15 | 13640 | 0.32 |
| et_mix_k4_f4 | 5 | 0.771 | 0.777 | 40/60 | 5/60 (8.3%) | 4/60 (6.7%) | 1/60 (1.7%) | 0.160@ 0.417 | 0/15 | 0.160@ 0.417 | 0/15 | 12276 | 0.91 |
| et_mix_k8_f4 | 5 | 0.733 | 0.728 | 36/60 | 11/60 (18.3%) | 9/60 (15.0%) | 3/60 (5.0%) | 0.333@ 0.450 | 6/15 | 0.333@ 0.450 | 6/15 | 11825 | 0.89 |
| et_local_k8_f4 | 5 | 0.707 | 0.709 | 34/60 | 14/60 (23.3%) | 9/60 (15.0%) | 3/60 (5.0%) | 0.391@ 0.383 | 7/15 | 0.391@ 0.383 | 7/15 | 11273 | 0.70 |
| et_mix_k12_f4 | 5 | 0.707 | 0.743 | 36/60 | 16/60 (26.7%) | 12/60 (20.0%) | 5/60 (8.3%) | 0.520@ 0.417 | 7/15 | 0.480@ 0.417 | 7/15 | 11904 | 0.87 |
| logreg_mix_k4_f4 | 5 | 0.693 | 0.638 | 58/60 | 18/60 (30.0%) | 16/60 (26.7%) | 9/60 (15.0%) | 0.500@ 0.467 | 7/15 | 0.500@ 0.467 | 5/15 | 21667 | 0.95 |
| et_local_k12_f4 | 5 | 0.688 | 0.728 | 32/60 | 15/60 (25.0%) | 13/60 (21.7%) | 5/60 (8.3%) | 0.591@ 0.367 | 7/15 | 0.591@ 0.367 | 7/15 | 11148 | 0.71 |
| logreg_local_k12_f4 | 5 | 0.563 | 0.577 | 49/60 | 21/60 (35.0%) | 13/60 (21.7%) | 5/60 (8.3%) | 0.371@ 0.583 | 3/15 | 0.371@ 0.583 | 3/15 | 12855 | 0.47 |

1-seed Computers screens (`mixed_b25`, seed 20262101) also include: `mlp_mix_k4_f4` (val 0.653, issued 12, L3+ 1, L4+ 1, L5+ 1) and MiniRocket-2000 / MultiRocket-500 / MultiRocket-1000 (val 0.72 / 0.76 / 0.773; issued 5 / 5 / 4; L3+ 1 / 1 / 1; L4+ 1 / 1 / 0; L5+ 0) — high accuracy, poor local counterfactual validity. `short7_b25` 1-seed screens for local models were much weaker than mixed (`et_local_k12_f4`: issued 1, L3+ 0; `et_mix_k4_f4`: issued 4, L3+ 0; `logreg_mix_k4_f4`: issued 11, L3+ 4, L4+ 4, L5+ 2; `logreg_local_k12_f4`: issued 6, L3+ 5, L4+ 2, L5+ 1).

## 2. RefrigerationDevices (official TRAIN n=375, T=720, K=3; 5 seeds, 60 cards/block)

All rows below were rerun in this study on identical seeds 20262101..05 with explicit leak-free `selection="working"` and `candidate_selection="length_balanced"` (`mixed_b25`), including the three baselines for apples-to-apples pairing. The existing weak-T=720 report used different seeds/flags and is only contextual.

| Model | Seeds | Val acc | Donor acc | Issued | L3+ | L4+ | L5+ | W1 L3+ prec@cov | Top25 W L3+ | W1 L4+ prec@cov | Top25 W L4+ | calls/card | s/card |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| extra_trees_current12 | 5 | 0.703 | 0.747 | 28/60 | 5/60 (8.3%) | 2/60 (3.3%) | 0/60 (0.0%) | 0.200@ 0.167 | 3/15 | 0.200@ 0.167 | 2/15 | 22499 | 1.06 |
| et_mix_k4_f4 | 5 | 0.694 | 0.701 | 28/60 | 6/60 (10.0%) | 5/60 (8.3%) | 2/60 (3.3%) | 0.417@ 0.200 | 6/15 | 0.417@ 0.200 | 5/15 | 19709 | 1.29 |
| et_local_k8_f4 | 5 | 0.664 | 0.694 | 25/60 | 6/60 (10.0%) | 3/60 (5.0%) | 1/60 (1.7%) | 0.333@ 0.150 | 4/15 | 0.333@ 0.150 | 2/15 | 19876 | 1.06 |
| et_local_k12_f4 | 5 | 0.642 | 0.696 | 23/60 | 5/60 (8.3%) | 2/60 (3.3%) | 1/60 (1.7%) | 0.250@ 0.133 | 2/15 | 0.250@ 0.133 | 2/15 | 19897 | 1.08 |
| logreg_mix_k4_f4 | 5 | 0.570 | 0.549 | 60/60 | 8/60 (13.3%) | 5/60 (8.3%) | 2/60 (3.3%) | 0.294@ 0.283 | 4/15 | 0.294@ 0.283 | 4/15 | 38277 | 1.72 |
| logreg_local_k12_f4 | 5 | 0.565 | 0.516 | 52/60 | 15/60 (25.0%) | 7/60 (11.7%) | 0/60 (0.0%) | 0.219@ 0.533 | 4/15 | 0.219@ 0.533 | 4/15 | 24602 | 0.88 |
| mlp_flat | 5 | 0.386 | 0.332 | 57/60 | 15/60 (25.0%) | 15/60 (25.0%) | 8/60 (13.3%) | 0.278@ 0.900 | 6/15 | 0.278@ 0.900 | 6/15 | 24246 | 0.48 |
| logreg_flat | 5 | 0.352 | 0.332 | 58/60 | 19/60 (31.7%) | 19/60 (31.7%) | 3/60 (5.0%) | 0.339@ 0.933 | 4/15 | 0.339@ 0.933 | 4/15 | 25298 | 0.47 |

1-seed Refrigeration `mixed_b25` screen additions: MultiRocket-500 (val 0.699, issued 8, L3+ 2, L4+ 0, L5+ 0), MiniRocket-2000 (val 0.752, issued 8, L3+ 4, L4+ 1, L5+ 0), `mlp_mix_k4_f4` (val 0.531, issued 12, L3+ 1, L4+ 0, L5+ 0), `logreg_mix_k8_f4` (val 0.558, issued 12, L3+ 1, L4+ 1, L5+ 0), `et_mix_k8_f4` / `et_mix_k12_f4` (L3+ 0, L4+ 0). `short7_b25` 1-seed screens collapsed (`et_local_k12`: issued 1, L3+ 1; `et_mix_k4`: issued 1, L3+ 0; `logreg_local_k12`: issued 5, L3+ 0; `logreg_mix_k4`: issued 12, L3+ 0, L4+ 0).

## 3. ScreenType (official TRAIN n=375, T=720, K=3; 1-seed exploratory screen only)

The initial `mixed_b25` screen was run for baselines and four local candidates; because it showed the same accuracy/validity trade-off rather than a simultaneous gain over both baselines, 5-seed blocks were not run. Numbers are 12 cards at seed 20262101 and are not confirmatory. On this single seed `et_mix_k4_f4` has a small non-confirmatory edge over ET (val 0.513 vs 0.487; L3+ 4 vs 3; L4+ 4 vs 3) but remains far below flat MLP/logreg raw validity (L3+/L4+/L5+ 6/6/4 and 6/5/0).

| Model | Seeds | Val acc | Donor acc | Issued | L3+ | L4+ | L5+ | W1 L3+ prec@cov | Top25 W L3+ | W1 L4+ prec@cov | Top25 W L4+ | calls/card | s/card |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| et_mix_k4_f4 | 1 | 0.513 | 0.658 | 10/12 | 4/12 (33.3%) | 4/12 (33.3%) | 0/12 (0.0%) | 0.500@ 0.667 | 2/3 | 0.500@ 0.667 | 2/3 | 23765 | 1.79 |
| extra_trees_current12 | 1 | 0.487 | 0.595 | 9/12 | 3/12 (25.0%) | 3/12 (25.0%) | 1/12 (8.3%) | 0.500@ 0.500 | 1/3 | 0.500@ 0.500 | 1/3 | 21816 | 1.25 |
| et_local_k12_f4 | 1 | 0.478 | 0.582 | 9/12 | 1/12 (8.3%) | 0/12 (0.0%) | 0/12 (0.0%) | 0.000@ 0.500 | 0/3 | 0.000@ 0.500 | 0/3 | 22258 | 1.32 |
| logreg_local_k12_f4 | 1 | 0.469 | 0.494 | 12/12 | 4/12 (33.3%) | 3/12 (25.0%) | 0/12 (0.0%) | 0.300@ 0.833 | 0/3 | 0.300@ 0.833 | 0/3 | 25804 | 0.94 |
| logreg_mix_k4_f4 | 1 | 0.460 | 0.557 | 12/12 | 1/12 (8.3%) | 0/12 (0.0%) | 0/12 (0.0%) | 0.000@ 0.583 | 0/3 | 0.000@ 0.583 | 0/3 | 43390 | 1.92 |
| mlp_flat | 1 | 0.416 | 0.456 | 12/12 | 6/12 (50.0%) | 6/12 (50.0%) | 4/12 (33.3%) | 0.667@ 0.750 | 3/3 | 0.667@ 0.750 | 3/3 | 24654 | 0.49 |
| logreg_flat | 1 | 0.363 | 0.380 | 12/12 | 6/12 (50.0%) | 5/12 (41.7%) | 0/12 (0.0%) | 0.455@ 0.917 | 1/3 | 0.455@ 0.917 | 1/3 | 25328 | 0.47 |

## 4. Cross-fitted working-only selective policy (secondary)

For 5-seed blocks, working-only pre-verification features (probabilities/margins before/after, target margins, working min margin, interval geometry, working candidate counts; W and all held-out gate indicators excluded) were fit with in-fold median+z-score and L2 LogisticRegression(C=0.1) on issued training rows. LOSO = leave-one-seed-out with seed-stratified top-25% (3/seed, 15 total); WG = window-grouped GroupKFold by original TRAIN window index with pooled top-15; gf_min = gate-free simple `min(working min margin, target margin after)` seed-stratified top-25%. All entries are hits/15 for L3+/L4+; none approaches the >=80% (12/15) selective gate.

| Dataset | Model | Val acc | L3+ | L4+ | W1 L3+ | Top25 W L3+ | LOSO L3+ | WG L3+ | gf_min L3+ | LOSO L4+ | WG L4+ | gf_min L4+ |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| computers | et_mix_k4_f4 | 0.771 | 5 | 4 | 0.160@0.42 | 0/15 | 4/15 | 1/15 | 1/15 | 4/15 | 1/15 | 0/15 |
| computers | et_mix_k8_f4 | 0.733 | 11 | 9 | 0.333@0.45 | 6/15 | 6/15 | 5/15 | 7/15 | 4/15 | 4/15 | 6/15 |
| computers | et_local_k8_f4 | 0.707 | 14 | 9 | 0.391@0.38 | 7/15 | 8/15 | 7/15 | 8/15 | 6/15 | 6/15 | 5/15 |
| computers | et_mix_k12_f4 | 0.707 | 16 | 12 | 0.520@0.42 | 7/15 | 5/15 | 6/15 | 6/15 | 2/15 | 2/15 | 5/15 |
| computers | logreg_mix_k4_f4 | 0.693 | 18 | 16 | 0.500@0.47 | 7/15 | 6/15 | 5/15 | 5/15 | 5/15 | 6/15 | 4/15 |
| computers | et_local_k12_f4 | 0.688 | 15 | 13 | 0.591@0.37 | 7/15 | 9/15 | 8/15 | 7/15 | 7/15 | 6/15 | 6/15 |
| computers | logreg_local_k12_f4 | 0.563 | 21 | 13 | 0.371@0.58 | 3/15 | 4/15 | 1/15 | 5/15 | 3/15 | 2/15 | 3/15 |
| refrigeration_devices | extra_trees_current12 | 0.703 | 5 | 2 | 0.200@0.17 | 3/15 | 4/15 | 4/15 | 1/15 | 2/15 | 0/15 | 1/15 |
| refrigeration_devices | et_mix_k4_f4 | 0.694 | 6 | 5 | 0.417@0.20 | 6/15 | 3/15 | 0/15 | 4/15 | 3/15 | 0/15 | 3/15 |
| refrigeration_devices | et_local_k8_f4 | 0.664 | 6 | 3 | 0.333@0.15 | 4/15 | 4/15 | 5/15 | 4/15 | 2/15 | 2/15 | 2/15 |
| refrigeration_devices | et_local_k12_f4 | 0.642 | 5 | 2 | 0.250@0.13 | 2/15 | 0/15 | 2/15 | 4/15 | 0/15 | 0/15 | 1/15 |
| refrigeration_devices | logreg_mix_k4_f4 | 0.570 | 8 | 5 | 0.294@0.28 | 4/15 | 3/15 | 1/15 | 2/15 | 4/15 | 0/15 | 2/15 |
| refrigeration_devices | logreg_local_k12_f4 | 0.565 | 15 | 7 | 0.219@0.53 | 4/15 | 1/15 | 0/15 | 3/15 | 1/15 | 0/15 | 2/15 |
| refrigeration_devices | mlp_flat | 0.386 | 15 | 15 | 0.278@0.90 | 6/15 | 5/15 | 1/15 | 3/15 | 5/15 | 1/15 | 3/15 |
| refrigeration_devices | logreg_flat | 0.352 | 19 | 19 | 0.339@0.93 | 4/15 | 3/15 | 4/15 | 4/15 | 3/15 | 4/15 | 4/15 |

For reference, the existing Computers fixed SC-core cross-fit recipe also failed the same >=80% selective gate in both schemes: logreg_flat mixed 32/48 = 66.7% @ 80.0% coverage (LOSO), 32/49 = 65.3% @ 81.7% (WG); mlp_flat 55.1%/53.1%; extra_trees_current12 33.3%/33.3% @ 25% coverage. Our local-substrate cross-fit numbers are lower still, except that `et_local_k12_f4` on Computers reaches 9/15 LOSO and 8/15 WG (60%/53%, below 80%).

## 5. Failure reasons and runtime notes (5-seed blocks)

- computers / et_local_k12_f4: val 0.688, issued 32/60, L3+ 15, L4+ 13, L5+ 5, fail={'delay_failed': 8, 'full_verified': 5, 'no_working_interval': 28, 'noise_failed': 2, 'non_specific': 2, 'transport_failed': 15}, mean calls 11148, 0.71 s/card.
- computers / logreg_local_k12_f4: val 0.563, issued 49/60, L3+ 21, L4+ 13, L5+ 5, fail={'delay_failed': 8, 'full_verified': 5, 'no_working_interval': 11, 'noise_failed': 7, 'non_specific': 3, 'seam_failed': 1, 'transport_failed': 25}, mean calls 12855, 0.47 s/card.
- computers / logreg_mix_k4_f4: val 0.693, issued 58/60, L3+ 18, L4+ 16, L5+ 9, fail={'delay_failed': 7, 'full_verified': 9, 'no_working_interval': 2, 'noise_failed': 2, 'non_specific': 15, 'transport_failed': 25}, mean calls 21667, 0.95 s/card.
- computers / et_mix_k4_f4: val 0.771, issued 40/60, L3+ 5, L4+ 4, L5+ 1, fail={'delay_failed': 3, 'full_verified': 1, 'no_working_interval': 20, 'noise_failed': 1, 'non_specific': 7, 'transport_failed': 28}, mean calls 12276, 0.91 s/card.
- refrigeration_devices / extra_trees_current12: val 0.703, issued 28/60, L3+ 5, L4+ 2, L5+ 0, fail={'delay_failed': 2, 'no_working_interval': 32, 'noise_failed': 3, 'non_specific': 4, 'transport_failed': 19}, mean calls 22499, 1.06 s/card.
- refrigeration_devices / logreg_flat: val 0.352, issued 58/60, L3+ 19, L4+ 19, L5+ 3, fail={'delay_failed': 16, 'full_verified': 3, 'no_working_interval': 2, 'non_specific': 7, 'transport_failed': 32}, mean calls 25298, 0.47 s/card.
- refrigeration_devices / mlp_flat: val 0.386, issued 57/60, L3+ 15, L4+ 15, L5+ 8, fail={'delay_failed': 7, 'full_verified': 8, 'no_working_interval': 3, 'non_specific': 3, 'transport_failed': 39}, mean calls 24246, 0.48 s/card.
- refrigeration_devices / logreg_local_k12_f4: val 0.565, issued 52/60, L3+ 15, L4+ 7, L5+ 0, fail={'delay_failed': 7, 'no_working_interval': 8, 'noise_failed': 8, 'non_specific': 5, 'transport_failed': 32}, mean calls 24602, 0.88 s/card.
- refrigeration_devices / et_mix_k4_f4: val 0.694, issued 28/60, L3+ 6, L4+ 5, L5+ 2, fail={'delay_failed': 3, 'full_verified': 2, 'no_working_interval': 32, 'noise_failed': 1, 'non_specific': 2, 'transport_failed': 20}, mean calls 19709, 1.29 s/card.

Wall time for this study was dominated by 5-seed ET/local-ET blocks (~0.7-1.7 s/card) and 1-seed Rocket screens (1.2-3.4 s/card for MultiRocket; local LogReg ~0.4-0.9 s/card). All single-thread BLAS/OMP/MKL environment variables were set; MultiRocket/MiniRocket used aeon `n_jobs=-1` (about 10x faster than `n_jobs=1` on 5000-window batches), and ET used sklearn `n_jobs=-1`.

## 6. Answers to the research question

1. **Accuracy gain?** Local LogReg/MLP clearly raises validation accuracy over flat models on T=720 (e.g., Computers 0.563-0.693 vs 0.461-0.485; Refrigeration 0.565-0.619 vs 0.352-0.386). Local ET nearly matches global ET validation accuracy on Refrigeration (0.694 vs 0.703) and equals it on Computers for `et_mix_k4_f4` (0.771 vs 0.771), but does not exceed global ET on Computers; Rocket+linear exceeds ET accuracy in pre-screen (up to 0.819 Computers) but not in BEACON card validity.
2. **Validity/selectivity gain?** Local ET improves selectivity over global ET on Computers (`et_local_k12_f4`: W1 L3+ 0.59@37%, seeded top-25% 7/15 (pooled 8/15), L5+ 5/60 vs ET 2/60) and modestly improves L3+/L4+/L5+ over ET on Refrigeration (`et_mix_k4_f4`: 6/5/2 vs 5/2/0) — but none reaches the flat LogReg/MLP raw validity counts (Computers logreg flat 32 L3+/31 L4+/11 L5+, Refrigeration logreg flat 19/19/3 and MLP 15/15/8). Cross-fit selective top-25% precision never reaches 80%.
3. **Both simultaneously?** **No.** No substrate improves both accuracy and verified-card validity/selectivity against both baseline families; improvements are trade-off/one-axis only. The closest balanced substrates are `et_local_k12_f4` on Computers (high selective precision + L5+, accuracy between ET and flat, but raw L3+/L4+ below flat) and `et_mix_k4_f4` on Refrigeration (~ET accuracy and slightly better ET validity, but far below flat validity).
4. **Recommendation:** record a negative result for the combined claim; do not freeze/open a clean TEST protocol from this substrate line. If revisited, test a substrate that preserves high-frequency local detail while gaining global-ET accuracy (e.g., multi-scale local bins with learned attention or supervised local-segment selection), and pre-specify an independent selective gate before any new TEST.

## Caveats

- Exploratory TRAIN-only study; seeds reuse overlapping official TRAIN windows; Wilson/marginal CIs in report.json treat cards as independent. Screening selected configs/model families post-hoc from TRAIN accuracy probes; 5-seed blocks are not confirmatory.
- Computers baselines are reused from the exact same-protocol replication report; Refrigeration baselines were rerun here with paired seeds. Refrigeration existing weak-T=720 report used different seeds and is only context. ScreenType is 1-seed exploratory only.
- Rocket pre-screen accuracy numbers (5-seed) are model-accuracy probes without full BEACON cards; only 1-seed BEACON screens were run for Rocket wrappers due to ~1-3 s/card runtime.
