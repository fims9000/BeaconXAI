# Confirmatory one-shot protocol: Computers official TEST, consensus k=4 vs k=2 (frozen 21 Dec 2026)

Status: **FROZEN before opening official Computers TEST arrays**. No
Computers TEST window has been requested, loaded, or evaluated for this
protocol. Official Computers TRAIN was used only for leak-free development and
for the TRAIN-only preflight replay. After the single opening, Computers
official TEST is burned for exploratory tuning. This protocol promotes the
exploratory draft `artifacts/multidonor_consensus_2026_12_20/draft_frozen_protocol_computers_test.md`
without changing any candidate mechanism, model, split, SC6 reference,
sample rule, or co-primary endpoint.

## Unburned check / dataset / disclosure

- Dataset: **Computers** (public metadata: TrainSize=250, TestSize=250,
  T=720, C=1, K=2). Checked 21 Dec 2026: Computers is not in
  `artifacts/burned_tests.md` and no existing report has
  `official_test_arrays_read: true` for Computers. Disclosed family overlap:
  UCR DEVICE family with previously burned ScreenType /
  LargeKitchenAppliances / ElectricDevices; Computers' own TEST split remains
  unburned.
- **Post-hoc block selection disclosure:** the candidate `consensus_k=4` and
  the Computers `logreg_flat` / `mixed_b25` block were chosen after an
  exploratory official-TRAIN comparison of 5 combos × 5 split seeds × 12
  cases (300 paired cases per k; overall k=3 was negative; k=4 gave a
  conditional transport/precision gain: issued 169 vs 203, L3+ 111 vs 99,
  L4+ 73 vs 67, transport/issued 84.6% vs 63.5%). Computers logreg/mixed was
  the strongest still-unburned signal (paired k=4 vs k=2 L3+ 32→37/60,
  L4+ 31→33/60, transport/issued 33/50→39/47, SC6 cross-fit 14/15 in both
  grouped CV modes; k=3 on this block was weaker). This protocol therefore
  tests one frozen, post-hoc-selected block; it is an independent one-shot
  TEST of that frozen pipeline, not a family-wise multiplicity-adjusted
  confirmation across all 5 combos or all searched variants.
- Frozen code/check: `scripts/run_confirmatory_computers_k4_test.py`
  (SHA-256 `f96372977398d01fe9b5afed5d40b6f7f238f585af55e2bf1a7c8ec44209c811`)
  refuses `--mode test` unless the protocol is marked FROZEN, artifact hashes
  match, Computers is absent from `artifacts/burned_tests.md`, and the git
  working tree is clean; it records `git_head_before_test`. Its default
  `--mode train-preflight` loads official TRAIN only and replays the archived
  seed-20262101 Computers/logreg/mixed rows (12 validation cases × k=2,4 =
  24 rows) with 0 field mismatches and verifies the frozen SC6 reference
  arrays exactly. That preflight passed before this freeze; no TEST array was
  requested or read during it.
- Frozen algorithm implementation:
  `artifacts/multidonor_consensus_2026_12_20/run_multidonor_consensus.py`
  (SHA-256 `e4a15c6ea9b7e9245ae1699f16bd12d9ebf69047bb9902afc372d91cd22bf318`).
- Strict loaders: all development/preflight paths use `split="train"` only
  (own wrapper rejects non-TRAIN before aeon; imported aeon train-only guard
  active, self-tested). Only the single intentional TEST opening in
  `run_confirmatory_computers_k4_test.py` uses the saved pre-guard aeon
  loader, after protocol/artifact/hash/clean-tree checks and TRAIN preflight.

## Development evidence (official TRAIN only, disclosed exploratory)

Five split seeds `20262101..20262105`, 12 cases/split (60 paired cases),
fixed second-best target (binary Computers: the only alternative class),
`candidate_selection="length_balanced"`, `logreg_flat` + `mixed_b25` lengths:
- `consensus_k2` (existing): issued 50/60, L3+ 32/60 (53.3%), L4+ 31/60,
  L5+ 11/60, transport pass among issued 33/50 = 66.0%.
- `consensus_k4`: issued 47/60, L3+ 37/60 (61.7%), L4+ 33/60, L5+ 10/60,
  transport pass among issued 39/47 = 83.0%; paired transport among
  both-issued 33→39 (discordant 3/9); paired L3+ 32→37 (4/9), L4+ 31→33
  (6/8), L5+ 11→10.
- Selective `SC6_rankavg` cross-fitted top-25% pooled L3+ precision:
  14/15 = 93.3% in both LOSO and WG (reference below); W top-25% pooled L3+
  12/15 = 80.0%, L4+ 12/15 = 80.0%.
- Caveats: all-combo pooled k=4 L3+ was 111/300 vs 99/300 with issued
  169/300 vs 203/300, donor-insufficient refusals 57 vs 8, and mean calls
  +21.6%; k=3 did not improve. This protocol tests whether the Computers
  logreg k=4 signal replicates on its still-unburned official TEST.

## Frozen TRAIN split, model, donor bank, and config

1. Official Computers TRAIN via aeon `split="train"`; map sorted TRAIN labels
   to 0..1 (`['1','2']` -> 0,1). Expected TRAIN shape `(250, 720, 1)`,
   125 windows per class; unexpected metadata aborts.
2. Stratified 70/30 TRAIN split seed `20262101` -> `tr` (175) / `va` (75);
   stratified 70/30 of `tr` seed `20262102` -> disjoint `fit_idx` (122,
   model only) and `donor_idx` (53, BeaconExplainer donor bank/calibration
   only, never seen by the fitted model).
3. Model: `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
   random_state=0), scale=True)` fitted on `fit_idx` only (deterministic).
4. `BeaconConfig(lengths=(5,7,9,12,16,20,24,36,58,79,115,158,216),
   budget=25, n_random=100, specificity_threshold=0.10,
   selector="ranked_cal", max_intervals=1, beam_width=15,
   max_changed_fraction=0.35, taper=2, noise_std_fraction=0.10,
   noise_repeats=5, delay_fraction=0.10,
   candidate_selection="length_balanced")`; per-case
   `config.seed = 20262101 + case_index`.
5. For each TEST window, fixed target = second-highest probability class,
   computed from the window's pre-splice model probabilities only
   (`_second_target`; leak-free, no held-out donor used).
6. Evaluate **both** frozen mechanisms on the identical TEST cases/model/
   donor bank:
   - baseline `consensus_k=2`: working donors `pool[:2]`, held-out
     `pool[2:4]`, existing gates/controls;
   - candidate `consensus_k=4`: working donors `pool[:4]`, held-out
     `pool[4:6]`, sequential consensus search, all-working-donor margins,
     length-balanced top-25 audit, all-working controls/seam-working/noise/
     delay/equivariance, existing selector/level/W formulas; refusal
     `insufficient_target_donors` if `len(pool) < 6`.
   Held-out donors are never used for search, candidate ordering, target
   selection, working/control/seam-working checks, or W; they appear only in
   the existing transport and full-seam verification gates.
   Frozen implementation reference: `run_multidonor_consensus.py`
   (`run_k_case`, `audit_selected_k`, `audit_call_cost_k`).
7. Hard per-case budget cap: **30000 model input windows** for both k=2 and
   k=4 (including initial probability, search, margins, audit/controls,
   final `probs_after`); independent `CountingModel`/`explainer.model_calls`
   agreement required after every row; no TEST retuning.

## Frozen selective score (SC6_rankavg)

Artifact:
`artifacts/multidonor_consensus_2026_12_20/frozen_sc6_reference_computers_logreg_k4_train.json`
(SHA-256 `344f50bd4e1487f71d1ab73ed96186e9a41a853e4dcdcf331c2bec3f8326d48d`),
built only from the 47 issued TRAIN-only `consensus_k4` Computers logreg
mixed rows in the exploratory report.

- Six ordered features and oriented signs:
  `p_target_after` (+), `margin_top1_top2_after` (+),
  `interval_len_frac` (-), `dist_work_ratio_bank` (+),
  `donor_p_target_work_mean` (+), `target_pool_frac_correct` (+).
  Precisely as implemented in the frozen feature extraction:
  - `p_target_after`, `margin_top1_top2_after`: model probabilities after
    splicing the selected candidate using working donor 0 (stored
    `probs_after` behavior);
  - `interval_len_frac`: total selected interval samples / T=720;
  - `dist_work_ratio_bank`: mean squared distance to the 4 working target
    donors divided by mean squared distance to all donors in the frozen
    donor bank (denominator is a bank geometry summary);
  - `donor_p_target_work_mean`: mean baseline donor-bank model probability
    of the target class across the 4 working donors;
  - `target_pool_frac_correct`: fraction of all target-class donors in the
    frozen donor bank whose baseline model prediction equals the target
    (pool-level property).
  No held-out donor flip/transport/seam outcome is used in any feature.
- Score for each issued card = mean over the 6 features of
  `sign * searchsorted(ref_feature, value, side="right") / len(ref_feature)`
  using the frozen sorted reference arrays; unissued cards score -1 and are
  never selected. Any issued card with a missing/non-finite feature also
  scores -1 (never selected) and is counted/reported. Ties are broken by
  case index (deterministic, no random draw).
- Selection rule (label-free): rank issued cards by score descending and
  select the top `ceil(0.25 * n)` cards (n=60 -> 15); coverage = selected/n.
  If fewer than 15 cards are issued, criterion 2 fails coverage.

## Frozen TEST sample and abort rule

1. Open official Computers TEST once (`split="test"`); map labels with the
   frozen TRAIN class mapping; unseen label aborts.
2. For each class c in {0,1}, draw `n_c=min(30, available_c)` windows without
   replacement using `np.random.default_rng(20261221 + c)`; sort within
   class; concatenate classes 0,1 (expected n=60).
3. Abort without substitution if any class has zero windows, any `n_c<20`,
   or total `n<48`. Record aborted burned report if triggered.
4. True labels are used only for stratified selection and diagnostics; cards
   receive windows only.

## Co-primary endpoints (both must succeed for a positive claim)

For the frozen candidate `consensus_k=4` on the 60 TEST cases (Wilson 95%
intervals reported throughout):
1. **Validity + mechanism:** L3+ valid portable rate
   (`issued & transport_pass & specificity_calibrated`) >= 50% (>=30/60),
   one-sided exact binomial p<0.05 vs H0 p=0.30, **and** transport pass among
   issued cards >= 75%.
2. **Selective precision:** frozen `SC6_rankavg` top-25% (15/60) L3+
   precision >= 80% (>=12/15) at coverage 25% (selected 15 must be issued;
   if fewer than 15 issued, criterion fails coverage).

## Secondary endpoints (exploratory, reported regardless)

Paired k=4 vs k=2 on identical TEST cases: issued/raw rate, L3+/L4+/L5+
discordance and exact McNemar p, transport/specificity/noise/delay gates
among issued and both-issued, mean/max calls and seconds,
donor-insufficient and budget-skipped counts. Descriptive: L4+ rate, level
distribution, failure reasons, per-class breakdown, W top-25%/W>=1 precision,
frozen SC6_rankavg L4+ precision, baseline k=2 metrics, sensitivity excluding
any case with donor insufficiency, selected-test indices/hash, TEST accuracy,
TRAIN validation/donor accuracy. No multiplicity-adjusted secondary claims.

## Execution / governance

- Exact execution command:
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/run_confirmatory_computers_k4_test.py --mode test --confirm-burn-computers-test --out artifacts/confirmatory_computers_k4_test_2026_12_21`
- This protocol and script must be committed before execution; the script
  records protocol/script/artifact SHA-256, `git_head_before_test`, selected
  TEST indices/class counts, subset hash, UTC timestamps,
  `official_test_arrays_read: true`, and writes
  `artifacts/confirmatory_computers_k4_test_2026_12_21/report.json`.
- Immediately after opening, add a Computers row to
  `artifacts/burned_tests.md`. No post-TEST tuning of k, features, reference
  arrays, threshold, sample, or endpoint is permitted. If either co-primary
  criterion fails, record the negative result and burn the TEST; if both
  pass, report the conditional one-shot positive together with the disclosed
  post-hoc block selection, coverage cost, and negative results from the
  wider exploratory study.
