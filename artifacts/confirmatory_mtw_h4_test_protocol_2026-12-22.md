# Frozen one-shot confirmatory protocol: MiddlePhalanxTW clean TEST for H4 selective policy (22 Dec 2026)

Status: **FROZEN before official TEST was opened** (commit recorded in git
history; protocol hash in report). Written after TRAIN-only development; not
modified after TEST is opened.

## Selection and disclosure

- Dataset `MiddlePhalanxTW` (UCR/UEA, TrainSize=399, TestSize=154, T=80, C=1,
  K=6, TRAIN class counts in class order 3..8: 16/109/58/20/17/180) has
  **zero reads of its official TEST** in this repository and is absent from
  `artifacts/burned_tests.md`. It was surfaced by the TRAIN-only fresh search
  (`artifacts/expanded_fresh_search_2026_12_22/`, zero prior repository
  mentions). Bone-age family overlap with previously burned/used phalanx
  tasks (MPAG used, PPAG aborted, DPAG burned, ProximalPhalanxTW aborted) is
  disclosed; only MiddlePhalanxTW's own TEST is unburned.
- Dataset, model (`extra_trees_current12` / `mixed_b25`) and selective policy
  were chosen post-hoc on official TRAIN only; no TEST data informed any
  choice. Earlier FreezerRegularTrain/Strawberry/FordA exploration was not
  used because a repository audit found their official TESTs were already
  opened by the old `size_control_2026_12_17` study; those are excluded here.
- Selective policy H4 (`H4_decomp_T_W`) was pre-specified as one of the five
  hypotheses in `artifacts/selective_v3_2026_12_22/`. On the 360-card
  TRAIN-only development (three independent 5-seed sets, 4 cards/class/seed,
  seeds 20262101..05 / 20262106..10 / 20262111..15):
  issued 318/360; L3+ 231/360 = 64.2%; L4+ 178/360 = 49.4%; L5+ 59/360 =
  16.4%. Honest cross-fit top-25% (k=30 per 120-card set) L3+ precision:
  30/30, 29/30, 30/30 in **both** LOSO (seed-grouped) and WG (window-grouped)
  splits = 89/90 = 98.9%. Comparators on the same dev: H1 84/90, SC6 84-86/90,
  W 73/90, shortest-interval 64/90. Optimistic dev selection is the object
  of this confirmatory test.

## Frozen primary pipeline

- Model `extra_trees_current12`, config `mixed_b25` with canonical lengths
  `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, `n_random` 100, specificity
  0.10, selector `ranked_cal`, max_intervals 1, beam_width 15,
  max_changed_fraction 0.35, taper 2, noise_std_fraction 0.10, noise_repeats
  5, delay_fraction 0.10, `candidate_selection="length_balanced"`,
  `selection="working"`.
- TRAIN split: seed 20262101 (70/30 stratified) -> 279 train / 120 val;
  donor split seed 20262102 on the 279 -> fit 195 / donor 84.
  Model fitted on `windows[fit_idx]`, explainer donor bank `windows[donor_idx]`.
- Per-case explainer seed `20262101 + case_index`.
- Metrics use frozen labels: issued; L3+ = issued and `transport_pass` and
  `specificity_calibrated`; L4+ = `strong_except_delay`; L5+ =
  `strong_with_delay`.

## Frozen H4 selective policy

- Frozen model artifact:
  `artifacts/confirmatory_mtw_h4_model_2026-12-22.json`
  (SHA-256 `cc37a7d0b77b904f19e77e7ba822dbf831168183e055114adb34a27dec288a7c`),
  fit on the 318 issued rows pooled from three TRAIN-only dev feature files
  (primary SHA-256 `cadca0d01f30909860793c7d4400bdceea51cd4c6fb6b89a4c3c760c6611f843`,
  additional SHAs `514e3f2408def42d60742dda311afee46534d95bee7b4468e9298a34e7b8c513`
  and `c6978219a769d042f7ad8d72475499d9b9c472d7a82fc4a88d2dccc90d3d4458`).
- Features in order: `selected_min_target_margin_working`,
  `margin_top1_top2_after`, `p_target_after`, `cand_margin_std`,
  `dist_work_ratio_target_pool`; median imputation; z-standardization;
  L2 logistic regression `C=0.1`, `lbfgs`, `max_iter=2000`, random_state 0,
  target = training-fold `transport_pass` gate.
- Score per issued TEST card:
  `average_rank01(P(transport_pass)) + average_rank01(W)` where ranks are
  computed across all cards of the TEST block (average ranks for ties,
  normalized by n-1) and `W = working_confidence` (issued card, else -1).
- Selection rule: among issued TEST cards, sort by H4 score descending
  (ties by case index) and select `ceil(0.25 * n)` cards; unissued excluded.
  Fixed 25% coverage.

## Official TEST sampling and abort rules

- Official TEST opened **once** via a guarded loader after this protocol,
  script, model, and feature files are committed and the working tree is
  clean.
- Per true class `c` in TRAIN order (6 classes), if the class is present in
  TEST draw `min(30, count_c)` indices with `numpy.random.default_rng(20261222 + c)`
  without replacement (empty classes contribute 0); sort selected indices.
  Because TRAIN is strongly imbalanced, no minimum per-class sample is
  required. Abort (report still burned) if fewer than 4 classes are present
  in TEST or total selected < 40. No retry, no threshold adjustment.
- Test windows are evaluated once.

## Co-primary criteria (both required)

1. **Absolute validity**: L3+ rate >= 30% of all TEST cases and one-sided
   exact binomial p < 0.05 against 0.20.
2. **Selective validity**: H4 top-25% selected count >= `ceil(0.25*n)`
   (coverage >= 25%) and L3+ precision >= 80%.

Secondary (descriptive only): L4+/L5+ rates; H4 top-25% L4+/L5+ precision;
top-25% W baseline; per-class rates; failure reasons.

## TRAIN-only preflight (already run)

`scripts/run_confirmatory_mtw_h4_test.py --mode train-preflight`:
24 validation rows of seed 20262101 replayed against the frozen primary dev
feature file, **0 mismatches**, val accuracy 0.5917, donor accuracy 0.6310;
source feature sha and H4 feature order checked. Script SHA-256:
`90c98002e4b3c990cdc2c588c171e4d0867b4c462b83328647de560cd61a1af8`.

## Post-TEST handling

Report is written under `artifacts/confirmatory_mtw_h4_test_2026_12_22/`;
`MiddlePhalanxTW` is appended to `artifacts/burned_tests.md` immediately
after opening regardless of outcome. Negative result is reported as negative;
no post-hoc tuning on this TEST.
