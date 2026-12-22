# Confirmatory one-shot protocol: PowerCons official TEST, short-mask selective policy (frozen 22 Dec 2026)

Status: **FROZEN before opening official PowerCons TEST arrays**. No PowerCons
TEST window has been requested, loaded, or evaluated for this protocol.
Official TRAIN only was used for development and preflight. After the single
opening, this TEST is burned for exploratory tuning.

## Unburned check / dataset / disclosure

- Dataset: **PowerCons** (public metadata: TrainSize=180, TestSize=180, T=144,
  C=1, K=2, balanced TRAIN 90/90). Absent from `artifacts/burned_tests.md`;
  no report with `official_test_arrays_read: true` mentions it. It was
  discovered by the expanded TRAIN-only search
  (`artifacts/expanded_fresh_search_2026_12_22/`), where only TRAIN arrays
  were accessed.
- Disclosed family overlap: UCR DEVICE family with previously burned
  ElectricDevices / LargeKitchenAppliances / Computers and previously used
  TRAIN-only ScreenType / RefrigerationDevices. PowerCons's own official TEST
  split has never been opened.
- **Post-hoc selection disclosure:** PowerCons was one of five zero-mention
  candidates in the expanded search; it passed a 1-seed screen and a 5-seed
  60-card development gate with strong L3+/L4+ validity. A follow-up
  TRAIN-only 120-card development run (12 validation windows per true class
  per seed; seeds 20262101..20262105) was used to reduce variance and choose
  the selective policy. The policy **shortest interval top-25%** was selected
  after inspecting TRAIN features: shorter masks are a plausible sparsity
  prior, and on TRAIN dev this policy achieved 13/15 = 86.7% top-25% L3+
  precision on the original 60-card dev block and 26/30 = 86.7% on the
  120-card dev block (same for both classes? overall; selection bias from
  feature inspection is disclosed). This is a clean one-shot test of one
  post-hoc-selected dataset/policy, not a multiplicity-adjusted confirmation
  across all screened candidates.

## Development evidence (official TRAIN only)

Source preflight feature artifact:
`artifacts/powercons_candidate_2026_12_22/features/power_cons__logreg_flat__mixed_b25__length_balanced_120.json`
(SHA-256 `c5736f8c8b0ea965f74c2d5d558f5ca58a7c4fc693527aaa45033535d6334118`):
- Original 60-card dev (5 seeds ×12 cases): issued 58/60, L3+ 44/60 = 73.3%,
  L4+ 43/60 = 71.7%, L5+ 15/60 = 25.0%, val acc mean 0.956, donor acc 0.979.
- Expanded 120-card dev (5 seeds × up to 12 validation windows per class = 24
  cards/seed): issued 116/120, L3+ 79/120 = 65.8%, L4+ 78/120 = 65.0%,
  L5+ 32/120 = 26.7%; val acc mean ≈0.956, donor acc ≈0.979.
- Selective policy S1 (shortest `interval_len_frac` top-25% fixed coverage):
  original 60-card dev top-15 L3+ = **13/15 = 86.7%** (overall; top-25%
  fixed coverage), expanded 120-card dev top-30 L3+ = **26/30 = 86.7%**;
  both dev sets have 86.7% point precision at 25% coverage. L4+ among
  selected top-30 is 26/30 in the expanded dev; L5+ secondary.
- Config uses the canonical `mixed_b25` lengths for T=144:
  `(5,7,9,12,16,20,23,24,32,43)` (union of short7 and adaptive fractions
  0.05..0.30 capped at 35% of T).
- Caveats: only 180 TRAIN windows reused across 5 seeds; the expanded dev run
  reused validation windows across seeds; feature/policy selection was
  TRAIN-driven and post-hoc; the final TEST is fresh.
- Frozen implementation: `scripts/run_confirmatory_powercons_test.py`
  (SHA-256 `f417f5e9f8a3e7d8eea32c71eb81b302d13ef36e36c86181f3f67388d534a81d`);
  `--mode train-preflight` replayed the 24 archived seed-20262101 TRAIN rows
  with 0 mismatches and verified the source config/feature file.

## Frozen TRAIN split, model, donor bank, and config

1. Official PowerCons TRAIN via strict `split="train"` loader; map sorted
   TRAIN labels to 0..1 (`['1','2']`). Expected shape `(180,144,1)`.
2. Stratified 70/30 TRAIN split seed `20262101` -> `tr` 126 / `va` 54;
   stratified 70/30 of `tr` seed `20262102` -> disjoint `fit_idx` 88 (model
   only) and `donor_idx` 38 (BeaconExplainer donor bank/calibration only,
   never seen by model).
3. Model: `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
   random_state=0), scale=True)` fitted on `fit_idx` only.
4. `BeaconConfig(lengths=(5,7,9,12,16,20,23,24,32,43), budget=25,
   n_random=100, specificity_threshold=0.10, selector="ranked_cal",
   max_intervals=1, beam_width=15, max_changed_fraction=0.35, taper=2,
   noise_std_fraction=0.10, noise_repeats=5, delay_fraction=0.10,
   candidate_selection="length_balanced")`; per-case
   `config.seed = 20262101 + case_index`.
5. For each TEST window call explicitly
   `explain_best_target(window, source_id=case_index, selection="working")`.

## Frozen S1 selective score and selection rule

- Feature: `interval_len_frac` from the frozen `extract_independent_features`
  (total selected interval samples / T=144), working-only. Score for issued
  cards = `-interval_len_frac` (shorter intervals preferred). Unissued cards
  score -1 and are never selected; missing/non-finite feature scores -1 and
  is reported.
- Selection rule (label-free): rank issued cards by score descending (shortest
  interval first), ties by case index; select `ceil(0.25 * n)` cards (for
  n=120, 30); coverage = selected/n. If fewer than `ceil(0.25*n)` cards are
  issued, criterion 2 fails coverage. No fitted coefficients or ECDF
  references are needed.

## Frozen TEST sample and abort rule

1. Open official PowerCons TEST once (`split="test"`); map labels with the
   frozen TRAIN mapping; unseen label aborts.
2. For each class c in {0,1}, draw `n_c=min(60, available_c)` windows without
   replacement using `np.random.default_rng(20261222 + c)`; sort within class;
   concatenate classes 0,1.
3. Abort without substitution if any class has zero windows, any `n_c<20`, or
   total `n<80`. Record aborted burned report if triggered.
4. True labels are used only for stratified selection and diagnostics; cards
   receive windows only.

## Co-primary endpoints (both must succeed for a positive claim)

For the frozen primary model/config on selected TEST cases (Wilson 95% CIs):
1. **Validity:** L3+ valid portable rate
   (`issued & transport_pass & specificity_calibrated`) >= 30% with one-sided
   exact binomial p<0.05 vs H0 p=0.20.
2. **Selective precision:** frozen S1 shortest-interval top-25% L3+ precision
   >= 80% at coverage >= 25% (selected >= `ceil(0.25*n)` issued cards). If
   fewer than required cards are issued, criterion 2 fails coverage.

## Secondary endpoints (exploratory, reported regardless)

L4+ `strong_except_delay`, L5+ `strong_with_delay`, level distribution,
failure reasons, per-true-class breakdown, issued rate, TEST/validation/donor
accuracy, W=1/top-25% W secondary metrics, model calls/seconds, selected
indices and windows hash. No multiplicity-adjusted secondary claims.

## Execution / governance

- Exact execution command:
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/run_confirmatory_powercons_test.py --mode test --confirm-burn-powercons-test --out artifacts/confirmatory_powercons_test_2026_12_22 --aeon-cache /tmp/opencode/aeon_cache`
- Protocol and script must be committed before execution; the script enforces
  a clean working tree and records protocol/script/source SHA-256,
  `git_head_before_test`, selected TEST indices/class counts, subset hash,
  UTC timestamps, `official_test_arrays_read: true`, and writes
  `artifacts/confirmatory_powercons_test_2026_12_22/report.json`.
- Immediately after opening, add a PowerCons row to
  `artifacts/burned_tests.md`. No post-TEST tuning of feature/direction,
  threshold, sample, or endpoint is permitted. If either co-primary criterion
  fails, record the negative result and burn the TEST; if both pass, report
  the conditional one-shot positive with the disclosed post-hoc
  dataset/policy selection and limitations (family overlap, 180 TRAIN reused,
  shorter-interval policy selected on TRAIN, L4+/L5+ secondary, selective
  policy not universal).
