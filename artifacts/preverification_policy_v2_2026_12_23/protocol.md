# Strictly pre-verification selective policy v2 — exploratory TRAIN-only protocol (23 Dec 2026)

Status: **pre-specified before any new cross-fit scoring.** This file was written
after reading the existing saved TRAIN-only artifacts (`preverification_selective_2026_12_22/{protocol.md,summary.md,run_preverification.py}`,
`selective_v3_2026_12_22/{analyze_v3.py,feature_diagnostics.json}`), the screen
summaries that produced the dev feature files, and `beaconxai/explainer.py` /
`run_dev.py::extract_independent_features`, but **before** running any new score on
any block or dev file. Only saved TRAIN-only feature JSON artifacts with
`official_test_arrays_read: false` are read. `aeon` is never imported, no
dataset is loaded, no TEST array/file is read, and no existing repository file is
modified or committed. All new files live under
`artifacts/preverification_policy_v2_2026_12_23/`.

Goal: exploratory search for a **stronger strictly pre-verification** selective
policy than PV4 (`rankavg(dist_work_ratio_target_pool, cand_margin_std,
donor_p_target_work_mean)`), with honest cross-fit evaluation across the 42
clean blocks and a multi-dataset dev suite, including **L4+** selectivity.
PV4 failed on the real Asphalt TEST (12/20 = 60%); this study is TRAIN-only and
does not touch TEST.

## 1. Data (fixed, saved TRAIN-only artifacts only)

### 1.1 42 clean blocks
Loaded exactly via `artifacts/selective_v3_2026_12_22/analyze_v3.py::load_clean_blocks`
(30 files in `artifacts/next_clean_candidate_2026_12_19/features/` + 24 in
`artifacts/replication_candidate_2026_12_19/features/`, 12 duplicate block keys
collapsed -> 42 unique; all `target_selection="working"`,
`candidate_selection="length_balanced"`, `official_test_arrays_read=false`,
`loader_rejects_non_train=true`). 60 cards/block, 2520 cards, 1765 issued,
782 L3+, 427 L4+; 21/42 blocks eligible (L3+ rate >= 30%).
Labels: `issued = labels.issued`; `L3+ = labels.L3`;
`L4+ = labels.L4` (strong_except_delay); `L5+ = labels.L5`.

### 1.2 Multi-dataset dev suite (24 TRAIN-only feature files, 8 datasets)
Every file is an existing saved feature JSON with
`official_test_arrays_read: false`, `target_selection: "working"` and
`candidate_selection: "length_balanced"`. Each file is evaluated **separately**
with `k = ceil(0.25 * n_rows)` (rounded up; k=30 for 120-row MTW sets, k=23 for
90-row AsphaltPavement dev-extra sets, k=15 for 60-row sets). Files:

- **middle_phalanx_tw** (3 seed sets, 120 rows each, k=30):
  `artifacts/mtw_candidate_2026_12_22/features/middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120{,_s20262106,_s20262111}.json`
- **bone_prob_age_group** (2 files, 60 rows, k=15):
  `artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/bone_prob_age_group__{extra_trees_current12,logreg_flat}__mixed_b25__length_balanced.json`
- **flood_modeling1_disc** (4 files, 60 rows, k=15):
  `artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/flood_modeling1_disc__{extra_trees_current12,logreg_flat}__mixed_b25__length_balanced.json`
  plus `artifacts/tsc_missing_metadata_screen_2026_12_22/features/flood_modeling1_disc__extra_trees_current12__mixed_b25__length_balanced_120_{s20262106,s20262111}.json`
- **flood_modeling2_disc** (3 seed sets, 60 rows, k=15):
  `artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling2_disc__extra_trees_current12__mixed_b25__length_balanced_120{,_s20262106,_s20262111}.json`
- **flood_modeling3_disc** (3 seed sets, 60 rows, k=15): same pattern in the same dir for `flood_modeling3_disc`.
- **asphalt_regularity_uni** (4 files, 60 rows, k=15):
  `artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_regularity_uni__{extra_trees_current12,logreg_flat}__mixed_b25__length_balanced.json`
  plus `artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_regularity_uni__extra_trees_current12__mixed_b25__length_balanced_120_{s20262106,s20262111}.json`
- **asphalt_pavement_type_uni** (4 files; 60, 60, 90, 90 rows; k=15,15,23,23):
  `artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_pavement_type_uni__{extra_trees_current12,logreg_flat}__mixed_b25__length_balanced.json`
  plus `artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_pavement_type_uni__extra_trees_current12__mixed_b25__length_balanced_120_{s20262106,s20262111}.json`
- **sleep** (1 file, 60 rows, k=15):
  `artifacts/sleep_subsample_screen_2026_12_22/dev/features/sleep__extra_trees_current12__mixed_b25__length_balanced.json`

All 24 files were checked for provenance/metadata only (row counts, base rates,
missingness); no candidate score was evaluated on them before this protocol.
Bone/ET (L3 rate 21.7%) and Sleep (20.0%) are kept as low-base-rate stress
tests; eligible-dev results (base L3 rate >= 30%) are also reported separately.

## 2. Feature provenance classification (unchanged from 22 Dec)

Strictly pre-verification (Group A, allowed: 36 keys) = before-edit model
probabilities (`p_target_before`, `entropy_before`, `p_max_before`,
`target_rank_before`, `target_margin_before`, ...), pre-audit candidate search
counts (`n_working_candidates`, `audited_fraction`, `frac_working_masks`,
`log1p_*`), candidate working-margin distribution (`cand_margin_std`,
`cand_margin_mean/median/min/max`), and working-donor context
(`dist_work_ratio_target_pool`, `dist_work_ratio_bank`, `donor_p_target_work_mean/min`,
`dist_work_mean/min/max`, ...).

Excluded from **all** new scores:
- `W` / `baseline_W` / `working_confidence` and any gate composite;
- all `*_after` and `delta_*` features (gate-selected mask splice);
- selected-candidate margins (`selected_min_target_margin_working`,
  `cand_margin_sel_quantile`, `cand_margin_sel_gap_max`,
  `selected_margin_is_cand_max`);
- selected-candidate geometry (`total_samples`, **`interval_len_frac`**,
  `n_intervals`, `interval_start_frac`, `interval_center_frac`,
  `interval_center_offset`, `touches_edge`);
- `g_*`, `lg_*`, `frac_cand_*`, `mean_cand_*`, `*held*`;
- dataset-level static priors (`class_prior_target`, `target_class_donor_count`,
  `target_class_pool_size`, `donor_bank_size`, `working_donors_n`,
  `donor_accuracy`, `n_classes`) are not used, to reduce cross-dataset transfer
  risk (they are Group A but dataset/class-composition proxies).

Residual target-selection circularity (unavoidable in saved rows): every stored
row came from `explain_best_target(selection="working")`, which ranks target
classes using `(issued, W, target_probability_after, target_probability_before,
-target_class)`. Group A features are strictly pre-verification at the
feature-computation level only; row provenance is working-gate-conditioned.
No "pre-verification" claim here implies independence from target selection.

## 3. Pre-specified score family (10 new scores, Group A only)

Rank-average scores use training-fold ECDF percentiles computed on **issued
training-fold rows only**, equal weights, signs below. One L2 logistic uses
training-fold medians/z-scores (issued rows only, `C=0.1, lbfgs, max_iter=2000,
random_state=0`), fitted on training-fold labels only. Orientation/feature
choices were informed by the existing saved TRAIN-only diagnostics
(`selective_v3_2026_12_22/feature_diagnostics.json`, L3 univariate AUCs) and
theory; this is not a blind or confirmatory design.

| # | Name | Kind | Features (sign) |
|---|------|------|-----------------|
| C1 | `V2_rankavg_mean` | rankavg | `dist_work_ratio_target_pool`(+), `cand_margin_std`(+), `donor_p_target_work_mean`(+), `cand_margin_mean`(+) |
| C2 | `V2_rankavg_donormin` | rankavg | `dist_work_ratio_target_pool`(+), `cand_margin_std`(+), `donor_p_target_work_mean`(+), `donor_p_target_work_min`(+) |
| C3 | `V2_rankavg_bank` | rankavg | `dist_work_ratio_target_pool`(+), `dist_work_ratio_bank`(+), `cand_margin_std`(+), `donor_p_target_work_mean`(+) |
| C4 | `V2_rankavg_prob` | rankavg | `dist_work_ratio_target_pool`(+), `cand_margin_std`(+), `donor_p_target_work_mean`(+), `p_target_before`(-), `entropy_before`(-) |
| C5 | `V2_rankavg_search` | rankavg | `dist_work_ratio_target_pool`(+), `cand_margin_std`(+), `donor_p_target_work_mean`(+), `n_working_candidates`(-), `audited_fraction`(+) |
| C6 | `V2_rankavg_margins` | rankavg | `dist_work_ratio_target_pool`(+), `cand_margin_std`(+), `cand_margin_mean`(+), `cand_margin_min`(-), `donor_p_target_work_mean`(+) |
| C7 | `V2_rankavg_distwork` | rankavg | `dist_work_max`(+), `dist_work_mean`(+), `cand_margin_std`(+), `donor_p_target_work_mean`(+), `p_target_before`(-) |
| C8 | `V2_rankavg_broad` | rankavg | `dist_work_ratio_target_pool`(+), `dist_work_ratio_bank`(+), `dist_work_max`(+), `cand_margin_std`(+), `donor_p_target_work_mean`(+), `donor_p_target_work_min`(+), `p_target_before`(-), `entropy_before`(-) |
| C9 | `V2_logistic_L3` | logistic_l3 | L2 logistic on 9 features: `dist_work_ratio_target_pool`, `dist_work_ratio_bank`, `cand_margin_std`, `donor_p_target_work_mean`, `donor_p_target_work_min`, `p_target_before`, `entropy_before`, `n_working_candidates`, `audited_fraction`; target = training-fold `L3+` |
| C10 | `V2_logistic_L4` | logistic_l4 | same 9 features; target = training-fold `L4+` |

No score uses W, `*_after`, `delta_*`, selected-candidate margins/geometry,
`interval_len_frac`, `g_*`/`lg_*`/`frac_cand_*`/`*held*`, or dataset-level
priors. C9/C10 use training-fold labels only (as any supervised policy does);
no validation/test-fold label is used at scoring time. C10 is included because
the task explicitly asks about L4+ selectivity; it is an exploratory candidate,
not a confirmatory pre-registered policy.

## 4. Comparators (recomputed with identical cross-fit harness)

- `PV4_rankavg_disttp_candstd_donor`: rankavg `dist_work_ratio_target_pool`(+),
  `cand_margin_std`(+), `donor_p_target_work_mean`(+) (22 Dec baseline).
- `H4_decomp_T_W`: in-fold L2 logistic P(transport_pass) on
  `selected_min_target_margin_working`, `margin_top1_top2_after`, `p_target_after`,
  `cand_margin_std`, `dist_work_ratio_target_pool` (training-fold target
  `gates.transport_pass`), score = `average_rank01(P(T)) + average_rank01(W)`.
- `SC6_rankavg`: rankavg `p_target_after`(+), `margin_top1_top2_after`(+),
  `interval_len_frac`(-), `dist_work_ratio_bank`(+), `donor_p_target_work_mean`(+),
  `target_pool_frac_correct`(+).
- `W_single`: rank of `baseline_W` (issued else -1).
All comparators are recomputed under the same outer cross-fit logic as the new
family, so comparisons are apples-to-apples (H4/SC6/W are NOT pre-verification
— they are reference ceilings).

## 5. Evaluation protocol (honest cross-fit)

### 42 blocks
- Outer cross-fit **LOSO** (GroupKFold 5, grouped by `seed`) and **WG**
  (GroupKFold 5, grouped by `va_index`), exactly `az.outer_splits(rows, mode)`.
- For each fold, score transforms / logistic models are fitted on outer-train
  issued rows of that block only; test-fold scores are assembled to OOF.
- Primary selection: top `k=15` issued cards per block by OOF score
  (`az.select_top_k`); secondary `top25_seed` (top 3 per seed).
- Per-block pass: L3 precision >= 0.80 (>=12/15) and coverage >= 0.25.
- Report per-mode pass counts, both-mode pass (pass in LOSO AND WG), eligible
  pass counts (eligible = block L3+ rate >= 30%, n=21), mean L3/L4 precision,
  L4+ pass counts, and per-dataset/model/config span.

### Multi-dataset dev suite (24 files)
- For **each file separately**: outer cross-fit 5-fold GroupKFold LOSO
  (grouped by `seed`) and WG (grouped by `va_index`), fitting ECDF refs /
  logistic on that fit's outer-train issued rows only. Select top
  `k = ceil(0.25*n_rows)` issued cards (k=30/23/15), compute L3/L4 precision.
- "Pass" per file/mode: L3 precision >= 0.80 (and L4 precision reported
  separately; pass_L4 >= 0.80). File "both-mode pass" = pass in LOSO and WG.
- Per-dataset aggregation over its seed-set/model files: number of files,
  both-mode pass count/rate, mean L3 precision, mean L4 precision, worst-case
  L3 precision (minimum over files of the lower of the two modes' precision),
  worst-case L4 precision (same), and eligible-dev subset (base L3 rate >=30%).
- Overall suite: total files pass in both modes, pass rate across files,
  number of datasets where all files pass, mean and worst-case precision.
- Secondary robustness: within-dataset leave-one-file-out cross-fit (fit on the
  other files of the same dataset, evaluate held-out file) for datasets with
  >=2 files; same k per file. This tests cross-seed-set generalization.
- No TEST is read; no candidate is re-tuned after seeing results (findings are
  reported as exploratory, with selection-bias caveats).

## 6. Decision/reporting
Report every pre-specified score (no cherry-picking), PV4/H4/SC6/W comparators,
42-block both-mode results, per-dataset/seed-set dev pass rate and worst-case,
and L4+ results. State clearly whether any strictly pre-verification score
beats PV4 and/or H4 on multi-dataset dev and L4+, with all caveats.
