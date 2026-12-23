# FROZEN CANDIDATE protocol: one-shot external TEST on UCI 287 (T=80 config A, val-selected)

**Status:** **FROZEN candidate** (pre-TEST, one-shot TEST protocol; SHA-256 will be
locked in `LOCK_MANIFEST.json` and `BURN_MANIFEST.json`). **No TEST subject has
been read while preparing this protocol.** TEST subjects `{11, 14, 15}` remain
unopened until the runner guards pass and the authorized burn row is appended.

Date: 2026-12-24 (protocol prepared); planned one-shot burn row date: 2026-12-25.
Dataset: UCI 287 *Activity Recognition from Single Chest-Mounted Accelerometer*
(DOI `10.24432/C56P5J`, CC BY 4.0, 15 participants, 52 Hz, uncalibrated
tri-axial CSV `seq,x,y,z,label`).

## 0. Pre-TEST amendment and honest disclosure (supersedes the T=104 draft)

This protocol supersedes `artifacts/external_uci287_protocol_2026_12_26/PROTOCOL_DRAFT.md`
**before any TEST subject was read**. The original draft specified `T=104`,
`lengths=(5,7,9,12,16,20,24)`, `max_changed_fraction=0.35`, `budget=25`; its
TRAIN-val preflight gave val acc `0.830`, issued `90/200=0.450`, L3+ `30/200=0.150`,
transport among issued `41/90=0.456`, specificity among issued `77/90=0.856`
(no-burn gate FAILED; TEST was not read).

After that preflight, **on TRAIN val subjects `{7,13}` only**, additional
T=80 window configurations were explored in
`artifacts/uci287_window_diag_2026_12_26/` and
`artifacts/uci287_t80_tweaks_2026_12_26/` (variants T=80/160/208, then tweaks
A and B). The selected final configuration is **config A** described below.
This is post-hoc **val-selected configuration** and is disclosed honestly:

- Config selection used val subjects `{7,13}` only; TEST subjects `{11,14,15}`
  were never opened in any diagnostic or preflight run.
- The selected config A does **not** clear the old draft's val stage-gate
  (`L3+ 0.320 < 0.35`; `transport/issued 0.527 < 0.65`). That gate was a
  pre-TEST stage gate from the superseded draft and is recorded here, not
  hidden. Selection on val can inflate val metrics (winner's curse), so the
  honest prior for TEST is explicitly reduced (§8).
- The val-selected config A is now frozen before TEST; **no further tuning,
  config switching, threshold selection, or re-splitting is permitted after
  the first TEST read**.

## 1. Data, labels, subject split (frozen)

- **Activity labels:** class 0 = `3 Standing`, class 1 = `4 Walking`, taken from
  CSV `label` per row (README/metadata verified). Labels `1,2,5,6,7` are E2
  exclusions; label `0` / any not in `{3,4}` is an E1 exclusion.
- **Subject split (explicit, label-blind, salt `2026122701`):** rank all 15
  stems by `sha256("2026122701:"+stem)`; ranks 1-6 fit, 7-10 donor, 11-12 val,
  13-15 TEST. Actual zip stems are exactly `1..15` (verified from central
  directory only):
  - fit: `{12,4,1,10,8,2}` (6 subjects)
  - donor: `{3,9,6,5}` (4 subjects)
  - val: `{7,13}` (2 subjects; used only for model/val monitoring and fitting
    the gate-blind policy)
  - **TEST: `{11,15,14}` (3 subjects; never opened before lock; one-shot read
    only by `run_protocol.py test` after guards + burn append)**
- **Hard isolation:** fit, donor, val, and TEST subjects are pairwise disjoint;
  donors are never fit; val is never fit/donor; no re-split.
- **Files:** single UCI 287 zip SHA-256
  `0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed`
  (legacy archive URL
  `https://archive.ics.uci.edu/ml/machine-learning-databases/00287/Activity%20Recognition%20from%20Single%20Chest-Mounted%20Accelerometer.zip`;
  the dataset page's `static/public/287/...zip` URL returned HTTP 404).

## 2. Preprocessing and windows (T=80, frozen)

- **Windowing:** per contiguous same-label run, non-overlapping windows of
  length **`T=80`** samples (`~1.54 s` at 52 Hz), stride `80`; remainder dropped.
  Channels: x, y, z (`C=3`). No resampling, no filtering, no augmentation.
- **Normalisation:** per-window, per-channel population z-score
  `x_{i,c,t} -> (x - mean_c) / max(std_c, 1e-8)` (std with `ddof=0`).
  Windows with `std_c <= 1e-12` on **all** channels are excluded as degenerate.
- **E1 exclusions:** non-finite rows, length `< 80` runs, all-channel degenerate
  windows, labels not in `{3,4}`. **E2:** labels `1,2,5,6,7` excluded.
- **TRAIN arms at T=80 (verified in train-preflight, consistency exact):**
  - fit: `800` class 0 + `800` class 1 (`1600` windows; pool `1441/1830`, 6 subjects)
  - donor: `300` class 0 + `300` class 1 (`600` windows; pool `651/1266`, 4 subjects)
  - val: `100` class 0 + `100` class 1 (`200` windows; pool `231/554`, 2 subjects)
- **Caps / sampling (rng, sorted by `(subject, window_index)`):**
  - fit ≤ 800/class, seed base `2026122701 + c`
  - donor ≤ 300/class, seed base `2026122702 + c`
  - val ≤ 100/class, seed base `2026122703 + c`
  - **TEST ≤ 100/class, seed base `2026122704 + c`** -> `n_test ≤ 200`.
    Pre-TEST cap amendment disclosed: the superseded T=104 draft had TEST ≤30/class;
    the final cap is 100/class (matching val) for adequate n. If fewer than 100
    windows/class are available in TEST, sample all available up to the cap.
  - Case seed `2026122706 + ci`; random top-25% control seed `2026122707`;
    label-permutation seed `2026122705`; subject-clustered bootstrap seed `2026122710`.
- **TEST abort rule:** if either class has `< 5` available TEST windows or `< 5`
  sampled TEST windows, abort as burned with 0 cards evaluated. No substitution
  of n, no retry, no threshold change.

## 3. Model (frozen)

- Primary (and only TEST model): **`extra_trees_current12`** =
  `FeatureExtraTrees(n_estimators=300, seed=20261219)` on
  `time_series_window_features(x, n_fft_bands=4)` (36 features), fit on **fit
  arm only** (`1600` T=80 windows). Donor bank for BEACON = donor arm only
  (`600` T=80 windows). Val is never used to fit the model.
- Val monitoring (frozen T=80 config A, verified bit-for-bit against the
  diagnostic): val accuracy **0.795** (class 0 `0.78`, class 1 `0.81`), donor
  bank accuracy `0.8683`.
- Model cache artifact: `/tmp/opencode/uci287/t80_protocol/model_extra_trees_current12_t80.pkl`
  (SHA-256 in `LOCK_MANIFEST.json` and `t80_data_manifest.json`).

## 4. BEACON card configuration (config A, frozen)

`BeaconConfig` (standard `beaconxai/explainer.py`, unchanged):

```text
lengths=(4,5,6,7,9,12,13,16,20,24,30,40,52)
max_changed_fraction=0.65      # effective max_len = int(0.65*80) = 52
budget=40
n_random=100
specificity_threshold=0.10
taper=2
noise_std_fraction=0.10
noise_repeats=5
delay_fraction=0.10
max_intervals=1
beam_width=15
selector="ranked_cal"
candidate_selection="length_balanced"
min_mask_fraction=0.0
```

- Explicit call: `explain(x, target=1-pred, source_id=ci)` where `pred` is the
  model argmax; `explain_best_target` is forbidden. Per-case seed `2026122706+ci`.
- Card levels: `L3+` = issued AND `transport_pass` AND `specificity_calibrated`;
  `L4+` = `strong_except_delay`; `L5+` = `strong_with_delay`.
- Gate-conditioning disclosure: `ranked_cal` and `length_balanced` use
  verification-gate information during candidate selection/ranking; criterion 1
  is unaffected by this disclosure, and these fields are **not** used as policy
  features for criterion 2 (policy uses only pre-edit features below).

## 5. Val-selected config A evidence (TRAIN val only; TEST unread)

Exact reproduction of `artifacts/uci287_t80_tweaks_2026_12_26` config A in
`train_preflight_t80.json`:

| metric | value |
|---|---|
| val accuracy (200) | **0.795** (0.78/0.81) |
| donor-bank accuracy | 0.8683 |
| issued | **148/200 = 0.740** |
| L3+ | **64/200 = 0.320** |
| L4+ / L5+ | 35 / 5 |
| transport among issued | **78/148 = 0.527** |
| specificity among issued | **129/148 = 0.872** |
| failure reasons (all 200) | nwi 52, transport_failed 70, delay_failed 30, noise_failed 29, non_specific 14, full_verified 5 |
| mask lengths (issued intervals) | 4:6, 5:2, 6:2, 7:12, 9:11, 12:4, 13:4, 16:10, 20:17, 24:15, 30:14, 40:23, 52:28 |
| subject breakdown (issued/L3+/transport/spec) | s7: 82/35/41/71 (n=109); s13: 66/29/37/58 (n=91) |
| subject-cluster bootstrap L3+ (10k, seed 2026122710) | point 0.320, CI [0.3187, 0.3211] (2 clusters only; descriptive) |

Val evidence is **post-hoc selected** and both subjects have similar L3+
(`35/109=0.321`, `29/91=0.319`); no claim is made that this clears the old
draft gate.

## 6. Gate-blind selective policy (criterion 2; fitted on TRAIN val only)

- **Training set:** all TRAIN-val cards from val subjects `{7,13}` (200 cards;
  148 issued with finite features; label `L3+`: 64 positive / 84 negative).
  Missing features dropped; refused cards score `-1.0`.
- **Features (pre-edit, 7):**
  `p_target_before`, `margin_top1_top2_before`,
  `log1p_n_working_candidates`, `interval_len_frac`,
  `dist_work_ratio_bank`, `donor_p_target_work_mean`,
  `target_pool_frac_correct`. (For binary tasks `p_target_before` and
  `margin_top1_top2_before` are collinear; disclosed. These are pre-edit/
  working-search features, not final verification gates.)
- **Estimator:** `StandardScaler` + `LogisticRegression(C=0.03, max_iter=1000,
  solver="lbfgs", class_weight="balanced", random_state=0)`, fit on val only.
  **Fallback:** if `<40` finite rows or `<10` positives or `<10` negatives,
  rank-average over the first three features with signs `(1,1,1)` (protocol
  omits fallback signs; disclosed).
- **Artifact:** `artifacts/external_uci287_2026_12_26/policy_t80_val.json`
  (SHA-256 `67bc223c95261c40280da0ffa437ab7bcca7debf60b41fe2dd9b5add815e020f`);
  logistic coefficients/scaler/intercept saved in the JSON. Expected fallback
  not triggered.
- **Scoring/selection:** score TEST cards (refused = `-1.0`); sort by
  descending score, tie-break `case_index`; select top `ceil(0.25 n)` cards.
  Coverage is defined as `ceil(0.25 n)/n`.
- **Val in-sample diagnostic (descriptive only, optimistic/overfit):**
  top-25% `k=50` precision `0.62` (`31/50`; Wilson 95% CI `[0.482, 0.741]`),
  coverage `0.25`; random top-25% control precision `0.30` (`15/50`). This is
  fitted and scored on the same val cards and is **not** a gate.
- Gate-conditioned `W` top-25% arm is descriptive only; no substitution if the
  gate-blind policy fails criterion 2.

## 7. Official one-shot TEST criteria and decision (frozen)

On the frozen TEST sample (n ≤ 200; sampled `ceil(0.25n)` top policy cards):

1. **Criterion 1 (cards):** `L3+ count / n ≥ 0.30` **and** one-sided exact
   binomial p<0.05 vs `p0=0.20` (scipy `binomtest(k, n, 0.20, alternative="greater")`).
   At n=200, rate ≥0.30 means k≥60 (rate threshold dominates p<0.05; at n=60
   k≥18 gives p=0.0427). Thresholds are computed from actual n; no n tuning.
2. **Criterion 2 (gate-blind selective policy):** top `ceil(0.25 n)` cards by
   frozen policy score must contain at least `ceil(0.25 n)` issued cards (i.e.
   policy selects ≥25% issued) **and** precision `≥ 0.80` (≥40/50 at n=200).
- **Decision:** `PASS` = both criteria; `PARTIAL` = criterion 1 only; `FAIL` =
  otherwise; `ABORT` (burned, 0 cards) = `<5` TEST windows/class, subject
  overlap, SHA/guard violation, or execution failure. One-sided binomial
  assumes independent cases; within-subject dependence can make it
  anti-conservative. **Reported descriptive sensitivity:** subject-clustered
  bootstrap (10,000 resamples, seed `2026122710`), ICC, leave-one-subject-out;
  the decision remains on the pre-registered criteria above.

**No tuning / one-shot:** after the first TEST read, no config, feature,
threshold, cap, or split may change; no retry. Burned TEST cannot be reused.

## 8. Honest prior, risks, and non-novelty

Given val-selected config A (val L3+ `0.320`, transport/issued `0.527`), both
val subjects show similar L3+ (`0.321`, `0.319`), but selection on val and only
2 val subjects inflate uncertainty; clustering makes the exact binomial
anti-conservative. Honest prior: criterion 1 positive ~`0.40-0.55`;
criterion 2 positive ~`0.10-0.20` (val in-sample policy precision `0.62 < 0.80`);
both positive ~`0.05-0.10`; overall modest/low prior expected. Risks: low
transport despite high specificity; winner's curse from val config selection;
only 2 val subjects; 1.54 s windows hold ~2-4 steps; z-scoring removes
orientation/gravity; hits in ≤2 TEST subjects would falsify subject
generalisation. Not novelty: UCI 287, windowing/split engineering, IMU activity
recognition, BEACON card/gate protocol, ET current12, short config, selective
calibration; at most an honestly disclosed val-selected external one-shot.

## 9. Guarded lock / burn / one-shot TEST execution (not executed in this prep)

Runner: `artifacts/external_uci287_2026_12_26/run_protocol.py`

- `train-preflight` mode: TRAIN/val only; produces model/arrays cache, val
  evidence, and policy artifact. **Already run; TEST subjects never read.**
- `check-guards` mode: static non-mutating guard report.
- `test` mode (one-shot; **NOT executed in this preparation**):
  1. Guards: `protocol.md` frozen marker + SHA matches `LOCK_MANIFEST.json` and
     `BURN_MANIFEST.json`; `BURN_MANIFEST.json` authorized; explainer SHA
     matches lock and git HEAD (`beaconxai/explainer.py` unchanged); all
     `LOCK_MANIFEST.json` SHAs match (protocol/runner/code/data/cache/policy);
     burn log `artifacts/burned_tests.md` lacks `| UCI 287 |`; git tree clean.
  2. Only if all guards pass: append exactly once the burn row
     `| UCI 287 | 2026-12-25 | One-shot external TEST opened under frozen protocol + authorized BURN_MANIFEST (run in progress; do not reuse for tuning) | protocol.md | test_report.json | **BURNED** — TEST opened |`
     to `artifacts/burned_tests.md`, then load TEST subjects `{11,14,15}` once
     from the zip (read-once helper), window at T=80, cap 100/class, score
     cards, apply frozen policy, and write `test_report.json` with
     `official_test_arrays_read: true`, `official_test_burned: true`, metrics,
     criteria, decision.
  3. Any guard failure or abort before load writes no burn row and reads no
     TEST subject.

Invocation (to be run only after commit/lock/freeze completion by authorized
person; **do not execute now**):

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  artifacts/external_uci287_2026_12_26/run_protocol.py test --workers 8
```

Current preparation blockers (see `TEST_READY_REPORT.md`): no commit — git tree
not clean (untracked new artifact dirs), protocol is frozen-candidate pending
commit/lock; human sign-off and Reviewer audit pending; test mode deliberately
not executed; TEST subjects `{11,14,15}` unread.
