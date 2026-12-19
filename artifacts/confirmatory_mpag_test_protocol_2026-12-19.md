# Confirmatory one-shot protocol: MiddlePhalanxOutlineAgeGroup official TEST (frozen 19 Dec 2026)

Status: **frozen before opening official MiddlePhalanxOutlineAgeGroup TEST arrays**.
Official TRAIN only used for development. Public metadata: TrainSize=400,
TestSize=154, T=80, 3 classes, C=1. Unburned check: no entry in
`artifacts/burned_tests.md`, no prior `official_test_arrays_read: true` report;
mentions only in fresh TRAIN-only search/development artifacts (disclosed family
overlap with previously used phalanx datasets, but this dataset's own TEST was
never opened). After the single opening, this TEST is burned.

## Development evidence (official TRAIN only)

5 seeds `20262101..20262105`, donor-isolated splits, 60 cards (36 unique TRAIN
windows), explicit `explain_best_target(selection="working")` and
`candidate_selection="length_balanced"`:
- Primary candidate `extra_trees_current12` + `short7_b25`:
  L3+ 32/60 = 53.3% (Wilson 40.9–65.4%); L4+ 19/60 = 31.7% (21.3–44.2%);
  L5+ 9/60 = 15.0%; issued 53/60; val accuracy 0.758, donor 0.767;
  ~3210 calls/card, ~0.82 s/card.
- Frozen calibrated selective policy: 12 independent working-only SC-core
  features -> L2 logistic (C=0.03) -> isotonic calibration -> threshold 0.50
  with top-up to ceil(0.25*n). Cross-fit: LOSO 27/31 = 87.1% precision @
  coverage 51.7%; window-grouped 28/32 = 87.5% @ 53.3%; 4/5 seeds >=80%.
- Secondary config `mixed_b25`: lengths `(4,5,6,7,9,12,13,16,18,20,24)`;
  descriptive only (dev L3+ 33/60, L4+ 20/60, L5+ 9/60).
- Legacy `margin_top` sensitivity on MPAG extra-trees was weaker (L3+ 19/60),
  confirming `length_balanced` does the work.

## Frozen TRAIN split and model

1. Official MiddlePhalanxOutlineAgeGroup TRAIN via aeon `split="train"`;
   sorted unique TRAIN labels mapped to 0..2.
2. Stratified 70/30 TRAIN split seed `20262101` -> `tr`/`va`.
3. Stratified 70/30 of `tr` seed `20262102` -> `fit_idx` (model only) and
   `donor_idx` (BeaconExplainer donor bank/calibration, disjoint, unseen by model).
4. **Primary model `extra_trees_current12`:** `FeatureExtraTrees(300,
   seed=20261219)` fitted on `fit_idx` only.
5. **Boundary config:** `lengths=(5,7,9,12,16,20,24)`, `budget=25`,
   `n_random=100`, `specificity_threshold=0.10`, `selector="ranked_cal"`,
   `max_intervals=1`, `beam_width=15`, `max_changed_fraction=0.35`,
   `taper=2`, `noise_std_fraction=0.10`, `noise_repeats=5`,
   `delay_fraction=0.10`, `candidate_selection="length_balanced"`;
   `config.seed = 20262101 + case_index`;
   explicit `explain_best_target(window, source_id=case_index,
   selection="working")` (held-out transport/seam/final never selects target).
6. Secondary config `mixed_b25` uses lengths
   `(4,5,6,7,9,12,13,16,18,20,24)` and the same model/donor/splits; descriptive only.

## Frozen selective policy (SC-core logistic + isotonic, threshold 0.50)

Model artifact: `artifacts/next_clean_candidate_2026_12_19/selective_model_short7.json`,
SHA-256 `31c869f2c449d6f6970a361bfbdfbb16b4f3f518503e612bd05dd8c6f2c7dcdc`;
training feature file `artifacts/next_clean_candidate_2026_12_19/features/middle_phalanx_outline_age_group__extra_trees_current12__short7_b25__length_balanced.json`,
SHA-256 `4915b25ac3e50a2175e3d3eed318d0b63cc9607f2bcbf64ecd11587ff2203bc3`.

- Features (12, ordered): `p_max_before`, `margin_top1_top2_before`,
  `p_target_before`, `p_target_after`, `margin_top1_top2_after`,
  `selected_min_target_margin_working`, `cand_margin_mean`,
  `log1p_n_working_candidates`, `interval_len_frac`, `dist_work_ratio_bank`,
  `donor_p_target_work_mean`, `target_pool_frac_correct`.
- Median imputation + z-scoring using frozen `median/mean/sd`; L2 logistic
  `C=0.03`, standardized coefficients/intercept from JSON; isotonic knots
  `isotonic_X/isotonic_y`; calibrated probability = isotonic(logistic prob).
- Selection on TEST: unissued cards score -1; select all issued cards with
  calibrated probability >= 0.50; **top-up safeguard:** if fewer than
  `ceil(0.25*n)` selected, add highest-calibrated-probability unselected cards
  (ties by case_index) until exactly `ceil(0.25*n)`. No post-TEST tuning.

## Frozen TEST sample and abort rule

1. Open official TEST once (`split="test"`); map labels with TRAIN mapping;
   unseen label aborts.
2. For each class c in 0..2, draw `n_c=min(20, available_c)` indices without
   replacement using `np.random.default_rng(20262101+c)`; sort within class,
   concatenate classes 0,1,2 (expected n=60).
3. **Abort without substitution** if any class has zero windows, any `n_c<8`,
   or total `n<48` (n=48 power floor for one-sided binomial H0 p=0.20 at 0.05).
   Record aborted burned report if triggered.
4. True labels only for stratified selection/diagnostics; cards receive windows only.

## Co-primary endpoints (both must succeed)

1. **L3+ valid portable rate >= 30%** (`issued & transport_pass &
   specificity_calibrated`) and one-sided exact binomial p<0.05 vs H0 p=0.20.
2. **Selective L3+ precision >= 80% at coverage >= 25%** using frozen SC-core
   policy (threshold 0.50 + top-up), coverage = selected/n, precision =
   L3+ hits among selected / selected. Wilson 95% CIs reported.

## Secondary endpoints (exploratory)

L4+/L5+ rates, L0–L5, issued, failure reasons, per-class L3+/L4+/L5+, TEST
accuracy, model calls/time; selective W thresholds and top-25% W; raw SC-core
top-25%/threshold 0.6; Brier/log-loss; secondary `mixed_b25` descriptive
metrics. No multiplicity-adjusted claims.

## Governance

Output `artifacts/confirmatory_mpag_test_2026_12_19/report.json` with protocol
SHA-256, model/feature SHA-256, selected TEST indices/class counts, UTC run
timestamps, `official_test_arrays_read: true`; burn row added to
`artifacts/burned_tests.md` after opening.
