# Confirmatory one-shot protocol: DistalPhalanxOutlineAgeGroup official TEST, H1 selective policy (frozen 22 Dec 2026)

Status: **FROZEN before opening official DistalPhalanxOutlineAgeGroup TEST
arrays**. No DistalPhalanxOutlineAgeGroup TEST window has been requested,
loaded, or evaluated for this protocol. Official TRAIN only was used for the
saved development evidence and for the TRAIN-only preflight replay. After the
single opening, this TEST is burned for exploratory tuning.

## Unburned check / dataset / disclosure

- Dataset: **DistalPhalanxOutlineAgeGroup** (public metadata: TrainSize=400,
  TestSize=139, T=80, C=1, K=3). Checked 22 Dec 2026: absent from
  `artifacts/burned_tests.md`; no report with
  `official_test_arrays_read: true` mentions it. It appeared only in
  TRAIN-only development artifacts (`replication_candidate_2026_12_19`,
  `fresh_dataset_search_2026_12_19`, `selective_v3_2026_12_22`).
- Disclosed family overlap: bone-age phalanx outline family with previously
  burned/used `MiddlePhalanxOutlineAgeGroup` (burned positive TEST),
  `ProximalPhalanxOutlineAgeGroup` (burned aborted), and TRAIN-only
  `ProximalPhalanxOutlineCorrect` / `PhalangesOutlinesCorrect`. This dataset's
  own official TEST split has never been opened.
- **Post-hoc selection disclosure:** the H1 selective policy
  `rankavg(W, dist_work_ratio_target_pool)` was introduced in
  `artifacts/selective_v3_2026_12_22/` after feature diagnostics on the 42
  clean TRAIN blocks (hence not a fully blind hypothesis). Under honest
  LOSO/WG grouped cross-fitting, H1 `top25_pooled` passed both modes on
  **15/42 blocks (12/21 eligible blocks with L3+ rate >= 30%; 57.1%)**
  spanning 4 datasets and 3 model families, versus 8/42 for the prior best
  `SC6_rankavg`. All six DPAG blocks passed H1 in both modes; the primary
  block `DPAG / logreg_flat / mixed_b25 / length_balanced / working target`
  was selected from these TRAIN-only results. This protocol is therefore a
  clean one-shot test of one post-hoc-selected frozen block/policy, not a
  family-wise multiplicity-adjusted confirmation across all searched blocks.
- Frozen implementation: `scripts/run_confirmatory_dpag_h1_test.py` (SHA-256
  `eebc50a5c50ec50429d6d10b3cabd5517f46c91909534dff5e81a05bab4b98d7`).
  `--mode train-preflight` loads official TRAIN only and reproduced the
  archived seed-20262101 DPAG/logreg/mixed rows (12 validation cases) with
  **0 field mismatches**, and verified the frozen H1 reference arrays exactly.
  `--mode test` requires the protocol marked FROZEN, artifact hashes to
  match, DPAG absent from `artifacts/burned_tests.md`, a clean git tree, and
  records `git_head_before_test`.

## Development evidence (official TRAIN only)

Source block:
`artifacts/replication_candidate_2026_12_19/features/distal_phalanx_outline_age_group__logreg_flat__mixed_b25__length_balanced.json`
(SHA-256 `95e7dfaef512ef9556a050d8c13eb2c9fd4efaef8e38af9bd44015d55ccc532c`);
5 split seeds `20262101..20262105`, 12 cases/seed = 60 cards, donor-isolated
splits, `selection="working"`, `candidate_selection="length_balanced"`:
- issued 50/60; L3+ **29/60 = 48.3%** (Wilson [36.2%; 60.7%]),
  L4+ 13/60 = 21.7% (Wilson [13.1%; 33.6%]), L5+ 4/60 = 6.7%;
  validation accuracy 0.770, donor accuracy 0.790.
- H1 selective score cross-fitting (ECDF references fit on outer-train issued
  rows only): top-25% pooled L3+ precision **13/15 = 86.7%** in both LOSO and
  window-grouped CV (Wilson [62.1%; 96.3%]); 4/5 seeds >=80%; hits across all
  three true classes (LOSO 4/6/3, WG 3/7/3). H1 in-sample frozen-reference
  top-15 on the 60 dev cards is also 13/15.
- Clean evidence across the 42-block study (TRAIN-only): H1 top25 pooled
  15/42 both-mode passes, 12/21 eligible, 4 datasets (MPAG, DPAG, DPOC,
  ProximalPhalanxTW), 3 model families; L4+ selective precision remains a
  limitation and is secondary here.
- Reference artifact:
  `artifacts/confirmatory_dpag_h1_reference_2026-12-22.json`
  (SHA-256 `41eefed704df2ad225b76843b5cf5f169a62a9867a066451106113780e07507d`),
  built only from the 50 issued TRAIN-only rows of the source block. It
  stores sorted reference values for `W` and `dist_work_ratio_target_pool`.

## Frozen TRAIN split, model, donor bank, and config

1. Official DPAG TRAIN via strict `split="train"` loader; map sorted unique
   TRAIN labels to 0..2 (`['1','2','3']`). Expected shape `(400,80,1)`.
2. Stratified 70/30 TRAIN split seed `20262101` -> `tr` 280 / `va` 120;
   stratified 70/30 of `tr` seed `20262102` -> disjoint `fit_idx` 196 (model
   only) and `donor_idx` 84 (BeaconExplainer donor bank/calibration only,
   never seen by model).
3. Model: `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
   random_state=0), scale=True)` fitted on `fit_idx` only.
4. `BeaconConfig(lengths=(4,5,6,7,9,12,13,16,18,20,24), budget=25,
   n_random=100, specificity_threshold=0.10, selector="ranked_cal",
   max_intervals=1, beam_width=15, max_changed_fraction=0.35, taper=2,
   noise_std_fraction=0.10, noise_repeats=5, delay_fraction=0.10,
   candidate_selection="length_balanced")`; per-case
   `config.seed = 20262101 + case_index`.
5. For each TEST window call explicitly
   `explain_best_target(window, source_id=case_index, selection="working")`
   (target selection uses only working evidence).

## Frozen H1 selective score and selection rule

- Features, ordered: `W` (`card.working_confidence`) and
  `dist_work_ratio_target_pool` (from frozen `extract_independent_features`:
  mean squared distance to the two working target donors divided by mean
  squared distance to all target-class donors in the donor bank). Both are
  working-only; no held-out transport/final specificity/seam/noise/delay gate
  is read by the score.
- For each issued card: `pW = searchsorted(ref_W, W, side='right') /
  len(ref_W)`; `pD = searchsorted(ref_D, disttp, side='right') / len(ref_D)`;
  `H1_score = (pW + pD) / 2`. Values are frozen in the reference JSON above.
  Unissued cards score -1 and are never selected; missing/non-finite features
  also score -1 and are reported.
- Selection rule (label-free): rank issued cards by H1 score descending, ties
  broken by case index; select `ceil(0.25 * n)` cards (for n=60, 15);
  coverage = selected/n. If fewer than `ceil(0.25*n)` cards are issued,
  criterion 2 fails coverage.

## Frozen TEST sample and abort rule

1. Open official DPAG TEST once (`split="test"`); map labels with the frozen
   TRAIN mapping; unseen label aborts.
2. For each class c in {0,1,2}, draw `n_c=min(20, available_c)` windows without
   replacement using `np.random.default_rng(20261222 + c)`; sort within
   class; concatenate classes 0,1,2.
3. Abort without substitution if any class has zero windows, any `n_c<8`, or
   total `n<48`. Record aborted burned report if triggered.
4. True labels are used only for stratified selection and diagnostics; cards
   receive windows only.

## Co-primary endpoints (both must succeed for a positive claim)

For the frozen primary model/config on selected TEST cases (Wilson 95% CIs):
1. **Validity:** L3+ valid portable rate
   (`issued & transport_pass & specificity_calibrated`) >= 30% (>=18/60 at
   n=60) with one-sided exact binomial p<0.05 vs H0 p=0.20.
2. **Selective precision:** frozen H1 top-25% (15/60 at n=60) L3+ precision
   >= 80% (>=12/15) at coverage >= 25% (selected >= `ceil(0.25*n)` issued).
   If fewer than required cards are issued, criterion 2 fails coverage.

## Secondary endpoints (exploratory, reported regardless)

L4+ `strong_except_delay`, L5+ `strong_with_delay`, level distribution,
failure reasons, per-true-class breakdown, issued rate, TEST/validation/donor
accuracy, W=1/top-25% W and SC6 secondary metrics, model calls/seconds,
selected indices and windows hash. No multiplicity-adjusted secondary claims.

## Execution / governance

- Exact execution command:
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/run_confirmatory_dpag_h1_test.py --mode test --confirm-burn-dpag-test --out artifacts/confirmatory_dpag_h1_test_2026_12_22 --aeon-cache /tmp/opencode/aeon_cache`
- Protocol, script, and reference must be committed before execution; the
  script enforces a clean working tree and records protocol/script/artifact
  SHA-256, `git_head_before_test`, selected TEST indices/class counts, subset
  hash, UTC timestamps, `official_test_arrays_read: true`, and writes
  `artifacts/confirmatory_dpag_h1_test_2026_12_22/report.json`.
- Immediately after opening, add a DPAG row to `artifacts/burned_tests.md`.
  No post-TEST tuning of features, reference arrays, threshold, sample, or
  endpoint is permitted. If either co-primary criterion fails, record the
  negative result and burn the TEST; if both pass, report the conditional
  one-shot positive with the disclosed post-hoc block/policy selection and
  limitations (bone-age family overlap, n=60, L4+ only 21.7% dev, H1 uses W
  gate-proxy circularity, and the broader selective policy is not universal).
