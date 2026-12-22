# Frozen one-shot confirmatory protocol: ProximalPhalanxTW clean TEST for H4 selective policy (22 Dec 2026)

Status: **FROZEN before official TEST was opened** (commit recorded in git
history; protocol hash in report). This protocol is written after TRAIN-only
development and is not modified after TEST is opened.

## Selection and disclosure

- Dataset `ProximalPhalanxTW` (UCR/UEA, TrainSize=400, TestSize=205, T=80,
  C=1, K=6) has **zero reads of its official TEST** in this repository and is
  absent from `artifacts/burned_tests.md`. Bone-age family overlap with
  previously burned/used datasets (MPAG used, PPAG aborted, DPAG tested and
  burned) is disclosed; only ProximalPhalanxTW's own TEST is unburned.
- Dataset was surfaced by the TRAIN-only fresh search
  (`artifacts/expanded_fresh_search2_2026_12_22/`) and its 120-card
  TRAIN-only dev was run before this protocol
  (`artifacts/proximal_candidate_2026_12_22/`). Selection of dataset and
  policy is post-hoc exploratory on TRAIN; no TEST data informed any choice.
- Selective policy H4 (`H4_decomp_T_W`) was one of the hypotheses defined on
  42 clean TRAIN blocks in `artifacts/selective_v3_2026_12_22/` (14/42 blocks
  both modes, 12/21 eligible). On the 120-card ProximalPhalanxTW dev it gave
  29/30 = 96.7% L3+ precision in both honest LOSO and within-group cross-fit
  (H1 26/27, SC6 28/30, W 23/30). This optimistic dev estimate is the object
  of the confirmatory test.

## Frozen primary pipeline

- Model `extra_trees_current12`, config `mixed_b25` with canonical lengths
  `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, `n_random` 100, specificity
  0.10, selector `ranked_cal`, max_intervals 1, beam_width 15,
  max_changed_fraction 0.35, taper 2, noise_std_fraction 0.10, noise_repeats
  5, delay_fraction 0.10, `candidate_selection="length_balanced"`,
  `selection="working"`.
- TRAIN split: seed 20262101 (70/30 stratified) -> 280 train / 120 val;
  donor split seed 20262102 on the 280 -> fit 196 / donor 84.
  Model fitted on `windows[fit_idx]`, explainer donor bank `windows[donor_idx]`.
- Per-case explainer seed `20262101 + case_index`.
- Metrics use frozen labels: issued; L3+ = issued and `transport_pass` and
  `specificity_calibrated`; L4+ = `strong_except_delay`; L5+ =
  `strong_with_delay`.

## Frozen H4 selective policy

- Frozen model artifact:
  `artifacts/confirmatory_proximal_h4_model_2026-12-22.json`
  (SHA-256 `ef3744ab2757589c98443797abe8a396f0e2f3469df77789fef49e2a45718b0a`),
  fit on the 119 issued rows of the 120-card TRAIN-only dev feature file
  `artifacts/proximal_candidate_2026_12_22/features/proximal_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120.json`
  (SHA-256 `930fc7476368d8c27f89e91882df10a18fc6727d66fde6b27e613ca1d4069406`).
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
  script, model, and feature file are committed and the working tree is clean.
- Per true class `c` in TRAIN order, draw
  `min(20, count_c)` indices with `numpy.random.default_rng(20261222 + c)`
  without replacement; sort selected indices. Abort (report still burned) if
  any class has 0 TEST windows, any class contributes <5, any class has fewer
  than 20 windows yet is forced below 5, or total selected <40.
- Test windows are evaluated once; no retry, no threshold adjustment.

## Co-primary criteria (both required)

1. **Absolute validity**: L3+ rate >= 30% of all TEST cases and one-sided
   exact binomial p < 0.05 against 0.20.
2. **Selective validity**: H4 top-25% selected count >= `ceil(0.25*n)`
   (coverage >= 25%) and L3+ precision >= 80%.

Secondary (descriptive only): L4+/L5+ rates; H4 top-25% L4+/L5+ precision;
top-25% W baseline; per-class rates; failure reasons.

## TRAIN-only preflight (already run)

`scripts/run_confirmatory_proximal_h4_test.py --mode train-preflight`:
24 validation rows of seed 20262101 replayed against the frozen dev feature
file, **0 mismatches**, val accuracy 0.800, donor accuracy 0.857; source
feature sha and H4 feature order checked. Script SHA-256:
`31c8593b46000d79251521480ef801ec28df7dceda2db5985937c593dfa2c647`.

## Post-TEST handling

Report is written under `artifacts/confirmatory_proximal_h4_test_2026_12_22/`;
`ProximalPhalanxTW` is appended to `artifacts/burned_tests.md` immediately
after opening regardless of outcome. Negative result is reported as negative;
no post-hoc tuning on this TEST.
