# FROZEN candidate protocol: PTB-XL beat-level T=80 one-shot fold-10 TEST with NEW gate version pooled transport m=8, k=4

**Status:** **FROZEN candidate** (pre-TEST, pending human sign-off and SHA
lock/commit). **Fold 10 has NOT been read, downloaded, listed, or sampled while
preparing this protocol.** Fold 10 is the single one-shot TEST and is burned
permanently on first read (metadata row or signal).

Date: 2026-12-24 (protocol prepared); planned one-shot burn-row date:
2026-12-25. Dataset: PTB-XL v1.0.3 (DOI 10.13026/kfzx-aw45, CC BY 4.0),
`records100` 100 Hz release, Lead II.

## 0. New protocol version and honest disclosure (read first)

This document defines a **NEW gate version** and a **NEW protocol version**, not
the original BEACON `2/2 held-out donor` L3+ protocol.

- **Gate version:** `pooled_transport_m8_k4_v2`. Transport pass is evaluated on
  `m=8` held-out target-class donors from `>=2` distinct donor records, disjoint
  from the two base working donors; pass iff at least `k=4` of 8 donors flip to
  the target class (majority 4/8).
- **Disclosure of fold-9 selection:** the new gate was selected in an
  exploratory fold-9 diagnostic (`artifacts/ptbxl_pool_transport_diag_2026_12_26/`)
  under the task's proposed majority threshold 4/8. On the 200 fold-9 val beats:
  old `2/2` gate: L3+ 57/200 = 0.285, transport among issued 67/151 = 0.444,
  specificity among issued 140/151 = 0.927; new pooled `4/8` gate:
  **L3+^pool 111/200 = 0.555**, transport among issued 122/151 = **0.808**,
  specificity among issued 140/151 = **0.927**, issued 151/200 = 0.755,
  L4+ 82/200, L5+ 10/200. All thresholds `k=2..8` were reported
  (L3+ 0.640, 0.625, 0.555, 0.470, 0.340, 0.205, 0.100); no threshold was
  tuned on fold 10. This is selection on fold 9 and is **not confirmatory**;
  the fold-10 result is the first confirmatory test of this new protocol
  version.
- **Not original BEACON L3+:** the primary endpoint `L3+^pool` is defined below
  using pooled transport; it must always be labelled `L3+^pool` (or
  `L3+ pooled-transport v2`) and never reported as original BEACON L3+.
- No fold-10-derived feature, label, threshold, policy coefficient, or sample
  was used before the lock.

## 1. Question, endpoint definitions, and hypotheses

**Question.** On the single one-shot fold-10 TEST of PTB-XL beat-level windows
(T=80 samples, 0.8 s at 100 Hz, Lead II), do BEACON cards built by the frozen
`extra_trees_current12` pipeline with the NEW pooled-transport gate `m=8, k=4`
reach (1) `L3+^pool >= 30%` of TEST beats with one-sided exact binomial
`p < 0.05` vs `p0 = 0.20`, and (2) selective `L3+^pool >= 80%` at coverage
`>= 25%` using the frozen pre-edit gate-blind policy?

**Endpoint definitions (pre-registered, frozen):**

- `issued` = card issued (mask selected; same as frozen explainer).
- `pooled_transport_pass` = flip count on the frozen pooled held-out donor set
  `>= 4` of `8`.
- `specificity_calibrated` = unchanged frozen explainer specificity gate
  (`specificity_threshold=0.10`, random same-length controls on working donors,
  wrong-class controls).
- **`L3+^pool` = issued AND pooled_transport_pass AND specificity_calibrated.**
- `L4+^pool` = `L3+^pool` AND minimal AND seam_pass AND noise_stable (unchanged
  non-transport gates). `L5+^pool` = `L4+^pool` AND delay_pass_unchanged.
  These are secondary/descriptive, not criteria.
- `transport among issued` = pooled_transport_pass / issued; `specificity among
  issued` = specificity_calibrated / issued.

**Hypotheses.** H1: `L3+^pool` rate >= 0.30 with binomial p < 0.05 vs 0.20.
H2: the frozen pre-edit gate-blind policy selects at least `ceil(0.25 n)`
issued cards and its `L3+^pool` precision is >= 0.80. H1 is refuted by rate
< 0.30 or p >= 0.05; H2 is refuted by precision < 0.80 or failure to fill
`ceil(0.25 n)` issued selected cards. No alternative threshold or policy is
substituted after fold-10 outcomes.

## 2. Data, labels, folds, and preprocessing (frozen)

- **Dataset and files:** PTB-XL v1.0.3; metadata fields used are only `ecg_id`,
  `patient_id`, `scp_codes`, `strat_fold`, `filename_lr`; signals are
  `records100/{filename_lr}.hea/.dat` (format 16, 12 leads, 100 Hz, 1000
  samples). `records500` paths, traversal paths, and non-`records100` paths are
  rejected. `scp_statements.csv` diagnostic superclass map (`diagnostic == 1`)
  is loaded from the locked cache.
- **Fold roles (official PTB-XL folds):**
  - **Folds 1–8 fit/donor:** frozen record arms from
    `artifacts/external_ptbxl_2026_12_26/frozen_arms.json`: fit 6000 records
    (3000/class), donor 1000 (500/class), patient-disjoint via the frozen
    patient hash (`h(p)=int(sha256(f'2026122601:{patient_id}').hexdigest()[:8],16)%100`;
    fit if <65 else donor). No fit/donor patient overlap.
  - **Fold 9 development/validation:** frozen val arm, 200 records (100/class),
    from fold 9 only, patient-disjoint from fit/donor. Fold 9 was used for the
    model/featurization selection context, exploratory diagnostic, and the
    policy fit; fold-9 outcomes are disclosed above.
  - **Fold 10 one-shot TEST:** all eligible fold-10 records (official
    `strat_fold == 10`), sampled only at one-shot TEST time as specified below.
    Fold 10 is unread before lock.
- **Label rule (same as frozen PTB-XL protocol):** parse `scp_codes` dict;
  map keys via `diagnostic == 1` superclass; ignore non-diagnostic codes.
  `y=0` NORM iff NORM in S and no abnormal superclass; `y=1` ABNORMAL iff any
  of MI/STTC/CD/HYP in S and NORM not in S; E1 = no diagnostic superclass,
  E2 = mixed NORM+abnormal; E1/E2 excluded. Likelihood threshold is never used.
- **Beat extraction:** full-record Lead II is z-scored (population std); R-peaks
  are `scipy.signal.find_peaks(xn, distance=30, prominence=0.8)`; only interior
  peaks with `p-40 >= 0` and `p+40 <= 1000` are kept; each beat window is
  `[p-40, p+40)` (T=80 samples = 0.8 s at 100 Hz), per-beat z-score
  `(x - mean)/max(std, 1e-8)` (population std). Header must be 12 signals,
  100 Hz, format 16, leads `I, II, III, ...`; non-finite, flatline, or load
  errors are E3 exclusions (counted; no synthetic replacement).
- **Beat arms (deterministic, frozen):** from each frozen record arm, all valid
  interior beats are pooled; per class `c` sorted by `(patient_id, ecg_id,
  peak_idx)`, sample without replacement `min(cap, pool)` with
  `numpy.random.default_rng(seed_base + c)`, then order by `(patient_id,
  ecg_id, peak_idx)` and assign `case_index`. Caps/seeds: fit 3000 beats/class
  (seed 2026122601+c -> 6000 beats); donor 500 beats/class (seed 2026122602+c
  -> 1000 beats); val 100 beats/class (seed 2026122603+c -> 200 beats).
- **Fold-10 TEST beat sampling (frozen):** at one-shot TEST time only, open
  fold-10 metadata once, apply E1/E2, sort eligible records by
  `(patient_id, ecg_id)`, extract all valid interior beats (E3 counted), pool
  all beats, sort per class by `(patient_id, ecg_id, peak_idx)`, and sample
  **cap 100 beats/class** with `numpy.random.default_rng(2026122604 + c)` (same
  algorithm; `n_test <= 200`). Verify patient overlap between fold-10 rows
  (all parsed rows, including E1/E2) and folds-1-9 loaded arms is zero. **Abort
  rule:** if either class has fewer than 5 available fold-10 beats or fewer
  than 5 sampled TEST beats, abort as burned with 0 cards; no substitution of n
  or caps. Report actual n, unique records/patients, and available/sampled
  per-class counts.

## 3. Model and featurization (frozen, unchanged)

- Model: **`extra_trees_current12`** = `FeatureExtraTrees(n_estimators=300,
  seed=20261219)` from `artifacts/external_ptbxl_2026_12_26/ptbxl_models.py`,
  trained on the 12-feature `time_series_window_features(x, n_fft_bands=4)`
  representation of the 6000 sampled fit beats; fit arm only, never donor/val/
  TEST. Fold-9 val accuracy = **0.750** (200/200 cached baseline predictions
  reproduced, max probability difference 0.0). Donor bank = 1000 sampled donor
  beats (500/class). Model pickle, donor arrays, and donor metadata are saved in
  the locked artifact cache; TEST mode loads them rather than refitting.
- No featurization, model hyperparameter, class weighting, lead, window, or
  normalization change is allowed after fold 9.

## 4. Card construction and frozen baseline config

`BeaconExplainer` semantics unchanged; config exactly the beat-level baseline:

- `lengths = (4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24)`
- `budget = 25`, `n_random = 100`, `specificity_threshold = 0.10`
- `taper = 2`, `noise_std_fraction = 0.10`, `noise_repeats = 5`
- `delay_fraction = 0.10`, `max_changed_fraction = 0.35`
- `max_intervals = 1`, `beam_width = 15`, `min_mask_fraction = 0.0`
- `selector = "ranked_cal"`, `candidate_selection = "length_balanced"`
- target = `1 - pred`; per-case seed = `2026122606 + case_index`
- window T=80 samples, one channel (Lead II).

All candidate-mask generation, working-donor search, specificity calibration,
minimality, seam, noise, and delay definitions are the unchanged
`beaconxai.explainer.BeaconExplainer` semantics; only the transport gate is
replaced by the artifact-local subclass `PooledTransportExplainer` in
`pool_transport_wrapper.py` (exact file copied from the fold-9 diagnostic;
SHA locked), which overrides only `_audit_selected` to replace candidate
`transport_pass` and derived strong flags.

## 5. NEW gate version `pooled_transport_m8_k4_v2` (frozen)

- Target-class donor pool: exact `BeaconExplainer._donor_indices(target, x)`
  ordering (donor-arm indices with `y == target`; correctly predicted target
  donors if >=4 else all target; sorted by MSE to query stable).
- Working donors: `pool[:2]` (unchanged). Base held-out donors for seam/delay
  windows remain `pool[2:4]` (unchanged).
- **Pooled held-out donors:** first `m=8` target-class donor indices in the
  donor pool excluding the two working donors (`pool[:2]`), i.e. `pool[2:10]`
  in this data; **must span >=2 distinct donor records (`ecg_id`)**; if all 8
  came from one record, replace the last with the nearest following eligible
  donor from another record. No other donor, no wrong-class donor, no working
  donor included.
- For the selected candidate interval, splice each pooled donor beat into the
  query with the frozen taper; `flip = (argmax model proba == target)`;
  `pooled_transport_pass = (sum(flips) >= 4)` (k=4 of m=8). `specificity_
  calibrated` is unchanged and independent.
- `L3+^pool = issued & pooled_transport_pass & specificity_calibrated`. The
  fold-9 diagnostic validated this wrapper end-to-end (`all_match=True`,
  111/200, transport 0.808, spec 0.927).

## 6. Selective policy for criterion 2 (fold-9 fit; frozen)

- **Training rows:** all 200 fold-9 val beats from the frozen pooled-transport
  card pipeline; label `L3+^pool`; rows with any missing feature dropped
  (expected 151 finite issued rows: 111 positive / 40 negative). Features are
  strictly pre-edit or frozen-card geometry/search features; no post-edit
  probabilities, no final gate booleans, no W.
- **Features (7):** `p_target_before`, `margin_top1_top2_before`,
  `log1p_n_working_candidates`, `interval_len_frac`, `dist_work_ratio_bank`,
  `donor_p_target_work_mean`, `target_pool_frac_correct`. Definitions:
  `p_target_before` = target probability before edit; `margin_top1_top2_before`
  = top1-top2 probability margin before edit; `log1p_n_working_candidates` =
  log1p count of working-donor-success candidate masks; `interval_len_frac` =
  selected mask total length / T; `dist_work_ratio_bank` = mean MSE of working
  donor beats to query / mean MSE of all donor beats to query;
  `donor_p_target_work_mean` = mean model donor probability of target on
  working donors; `target_pool_frac_correct` = fraction of target-class donor
  pool with model pred == target. (Binary collinearity of first two features is
  disclosed; L2 regularisation.)
- **Estimator:** `StandardScaler` + `LogisticRegression(C=0.03, max_iter=1000,
  solver="lbfgs", class_weight="balanced", random_state=0)` fit on fold-9 val
  rows only. **Pre-specified fallback:** if fewer than 40 finite rows, fewer
  than 10 positives, or fewer than 10 negatives, use fixed rank-average over
  the first three features (`p_target_before`, `margin_top1_top2_before`,
  `log1p_n_working_candidates`) with signs `(1,1,1)` and reference = sorted
  fold-9 val values; missing/refused score `-1.0`.
- **Policy artifact:** `policy_pool_transport_val.json` in this directory;
  coefficients, scaler, feature order, row counts, and SHA are locked before
  fold 10. Fold-9 in-sample top-25% evaluation is descriptive/optimistic only,
  not a gate.
- **TEST scoring/selection:** refused/unissued cases score `-1.0`; sort all
  TEST cases by score descending, ties by `case_index`; select top
  `k = ceil(0.25 * n_test)`. Criterion 2 passes iff all `k` selected cases are
  issued (coverage `k/n >= 0.25`) and `L3+^pool` hits / k >= 0.80. Report
  random top-25% control (seed 2026122607) descriptively.

## 7. Pre-registered fold-10 criteria, decision, and analysis

- **Criterion 1 (absolute validity, primary):** `L3+^pool` count / n >= **0.30**
  AND one-sided exact binomial `p < 0.05` vs `p0 = 0.20`
  (`scipy.stats.binomtest(k, n, 0.20, alternative="greater")`), using the actual
  sampled n; report Wilson 95% CI.
- **Criterion 2 (selective validity, co-primary):** frozen gate-blind policy
  top `ceil(0.25 n)` selects at least `ceil(0.25 n)` issued TEST cards
  (coverage >= 0.25) and its `L3+^pool` precision >= **0.80**.
- **Decision:** `PASS` = criterion 1 AND criterion 2; `PARTIAL` = criterion 1
  only; `FAIL` = otherwise; `ABORT` (burned, 0 cards) = any class `<5` available
  or sampled TEST beats, patient overlap between fold 10 and folds 1-9, any
  guard/SHA/lock/fold-10 contract violation, or execution failure before all
  TEST cases are scored. No retry with altered settings.
- **Clustered uncertainty (pre-specified descriptive):** patient-clustered
  bootstrap over `patient_id` clusters, 10,000 resamples, seed `2026122610`
  (point estimate, percentile 95% CI, patient breakdown); exact binomial treats
  cases as independent and is anti-conservative under patient clustering; also
  report per-class and prediction-correctness breakdowns, record/patient counts,
  and failure reasons/levels.
- **No-tuning rule:** after the first fold-10 read, no change to label rule,
  exclusions, lead, T, normalization, beat caps, seeds, model, features, config,
  pooled gate m/k, policy, threshold/coverage, or criteria. Any post-TEST
  analysis is exploratory on burned data and cannot support the confirmatory
  claim.

## 8. Fold-10 one-shot burn rule and execution sequence

1. Freeze this protocol and all runner/wrapper/policy/cache/explainer hashes in
   `LOCK_MANIFEST.json`; commit and confirm git-clean; confirm human sign-off.
2. `run_protocol.py test` re-checks guards: protocol contains FROZEN, lock SHAs
   match, `BURN_MANIFEST.json` authorized with matching protocol SHA, burn log
   `artifacts/burned_tests.md` lacks `| PTB-XL |`, runner source SHA locked,
   explainer unchanged, git tree clean.
3. Only if all guards pass, append the exact one-shot burn row to
   `artifacts/burned_tests.md` **before** loading fold-10 metadata/signals:
   `| PTB-XL | 2026-12-25 | One-shot external TEST opened under frozen protocol + authorized BURN_MANIFEST (run in progress; do not reuse for tuning) | protocol.md | test_report.json | **BURNED** — TEST opened |`.
4. Load fold-10 metadata/sampled records/beats once, run cards, apply frozen
   policy, write `test_report.json` with `official_test_arrays_read: true`,
   `official_test_burned: true`, and `decision` PASS/PARTIAL/FAIL/ABORT.
5. **Any** open of fold-10 metadata/signals (including aborted runs) burns fold
   10 permanently; never reuse it for tuning, never rerun test mode, never
   substitute thresholds or policy.

## 9. Frozen fold-9 evidence summary (not a test result)

| quantity | old 2/2 gate | new pooled 4/8 gate |
|---|---:|---:|
| fold-9 val accuracy | 0.750 | 0.750 |
| issued | 151/200 = 0.755 | 151/200 = 0.755 |
| L3+ (old) / L3+^pool (new) | 57/200 = 0.285 | **111/200 = 0.555** |
| L4+ / L5+ | 44 / 5 | 82 / 10 |
| transport among issued | 67/151 = 0.444 | **122/151 = 0.808** |
| specificity among issued | 140/151 = 0.927 | 140/151 = 0.927 |

Fold-9 policy fit and wrapper validation are locked artifacts in this
directory; fold 10 was not touched during preparation.
