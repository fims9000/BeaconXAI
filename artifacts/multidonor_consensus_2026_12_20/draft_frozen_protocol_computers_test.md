# DRAFT frozen one-shot test protocol: Computers TEST, consensus k=4 vs k=2 (21 Dec 2026)

**Status: DRAFT — NOT EXECUTED. No official Computers TEST array has been
requested, loaded, or evaluated in this work.** This draft is provided only
because the TRAIN-only exploratory comparison found a conditional
precision/transport gain for `k=4` on the unburned Computers logreg/mixed
block (overall k=3 was negative; see `summary.md`). Before opening TEST, this
protocol must be reviewed/frozen (e.g. committed) and the unburned check
repeated. After one opening, Computers TEST is burned and no further
exploratory use is allowed.

## Unburned check / dataset

- Dataset: **Computers** (public metadata: TrainSize=250, TestSize=250, T=720,
  C=1, K=2). Checked 21 Dec 2026: Computers is not in
  `artifacts/burned_tests.md` and no existing report has
  `official_test_arrays_read: true` for Computers. Disclosed family overlap:
  UCR DEVICE family with previously burned ScreenType/LargeKitchenAppliances/
  ElectricDevices; Computers' own TEST split remains unburned.
- Strict loader: only `split="train"` may be used for development; TEST is
  opened once after protocol freeze via a guarded loader. No TEST array is
  used to choose features, thresholds, donor count, or target.

## Development evidence (official TRAIN only, disclosed exploratory)

Five split seeds `20262101..20262105`, 12 cases/split (60 pairs), fixed
second-best target, `candidate_selection="length_balanced"`,
`logreg_flat` + `mixed_b25` lengths:
- `consensus_k2` (existing): issued 50, L3+ 32/60 (53.3%), L4+ 31/60,
  transport pass among issued 33/50=66.0%.
- `consensus_k4`: issued 47, L3+ 37/60 (61.7%), L4+ 33/60, transport pass
  among issued 39/47=83.0%; paired transport among both-issued 33→39
  (discordant 3/9); paired L3+ 32→37 (4/9), L4+ 31→33 (6/8), L5+ 11→10.
- Selective `SC6_rankavg` cross-fitted top-25% pooled L3+ precision:
  14/15=93.3% in both LOSO and WG (frozen TRAIN-only ECDF reference below);
  W top-25% pooled L3+ 12/15=80.0%, L4+ 12/15=80.0%.
- Caveats: all-combo pooled k=4 L3+ was 111/300 vs 99/300 with issued
  169/300 vs 203/300, donor-insufficient refusals 57 vs 8, and mean calls
  +21.6%; k=3 was not an improvement. This draft tests whether the Computers
  logreg k=4 signal replicates on its still-unburned official TEST.

## Frozen TRAIN split, model, donor bank, and config

1. Official Computers TRAIN via aeon `split="train"`; map sorted TRAIN labels
   to 0..1.
2. Stratified 70/30 TRAIN split seed `20262101` -> `tr`/`va`; stratified
   70/30 of `tr` seed `20262102` -> disjoint `fit_idx` (model only) and
   `donor_idx` (BeaconExplainer donor bank/calibration only, never seen by
   fitted model).
3. Model: `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
   random_state=0), scale=True)` fitted on `fit_idx` only (deterministic;
   frozen model definition).
4. `BeaconConfig(lengths=(5,7,9,12,16,20,24,36,58,79,115,158,216),
   budget=25, n_random=100, specificity_threshold=0.10,
   selector="ranked_cal", max_intervals=1, beam_width=15,
   max_changed_fraction=0.35, taper=2, noise_std_fraction=0.10,
   noise_repeats=5, delay_fraction=0.10,
   candidate_selection="length_balanced")`; per-case
   `config.seed = 20262101 + case_index`.
5. For each TEST window, fixed target = second-highest probability class
   (binary Computers: the only alternative to `pred`), computed from the
   window's pre-splice model probabilities only (leak-free).
6. Evaluate **both** frozen mechanisms on the identical TEST cases/model/donor
   bank:
   - baseline `consensus_k=2`: working donors `pool[:2]`, held-out
     `pool[2:4]`, existing gates/controls;
   - candidate `consensus_k=4`: working donors `pool[:4]`, held-out
     `pool[4:6]`, sequential consensus search, all-working-donor margins,
     length-balanced top-25 audit, all-working controls/seam-working/noise/
     delay/equivariance, existing selector/level/W formulas; refusal
     `insufficient_target_donors` if `len(pool)<6`.
   Frozen implementation reference:
   `artifacts/multidonor_consensus_2026_12_20/run_multidonor_consensus.py`
   (`run_k_case`, `audit_selected_k`, `audit_call_cost_k`).
7. Hard per-case budget cap: **30000 model input windows** for both k=2 and
   k=4 (including initial probability, search, margins, audit/controls, final
   `probs_after`); exact independent counter agreement required; no TEST
   retuning.

## Frozen selective score (SC6_rankavg)

Artifact:
`artifacts/multidonor_consensus_2026_12_20/frozen_sc6_reference_computers_logreg_k4_train.json`
(SHA-256 `344f50bd4e1487f71d1ab73ed96186e9a41a853e4dcdcf331c2bec3f8326d48d`),
built only from the 47 issued TRAIN-only `consensus_k4` Computers logreg
mixed rows in the exploratory report.

- Six ordered working-only features and oriented signs:
  `p_target_after` (+), `margin_top1_top2_after` (+),
  `interval_len_frac` (-), `dist_work_ratio_bank` (+),
  `donor_p_target_work_mean` (+), `target_pool_frac_correct` (+).
  Working-donor distance/probability features use all k=4 working donors;
  `probs_after` uses working donor 0 as stored.
- Score for each issued card = mean over 6 features of
  `sign * searchsorted(ref_feature, value, side="right") / len(ref_feature)`
  using the frozen sorted reference arrays; unissued cards score -1 and are
  never selected. Seeded RNG/ties by case index.
- Selection rule (label-free): rank issued cards by score descending and
  select the top `ceil(0.25*n)` cards (n=60 -> 15); coverage = selected/n.

## Frozen TEST sample and abort rule

1. Open official Computers TEST once via the guarded loader; map labels using
   the TRAIN class mapping; unseen label aborts.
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
discordance and exact McNemar p, transport/specificity/noise/delay gates among
issued and both-issued, mean/max calls and seconds, donor-insufficient and
budget-skipped counts. Descriptive: L4+ rate, level distribution, failure
reasons, per-class breakdown, W top-25%/W>=1 precision, frozen SC6_rankavg
L4+ precision, baseline k=2 metrics, sensitivity excluding any case with
donor insufficiency.

## Execution/governance

If executed: freeze this protocol and artifact hashes before opening TEST;
output under `artifacts/<new_confirmatory_computers_test_dir>/report.json`
with protocol/artifact SHA-256, selected TEST indices/class counts, UTC
timestamps, `official_test_arrays_read: true`; add a Computers row to
`artifacts/burned_tests.md` immediately after opening. No post-TEST tuning of
k, features, reference arrays, threshold, sample, or endpoint is permitted.
If criteria fail, record the negative result and burn the TEST.
