# Apnea-ECG external protocol — TRAIN-only freeze preparation report (pre-TEST, not a result)

Date: 2026-12-23 UTC
Scope: the 20 frozen TRAIN records only (a01–a12, b01–b03, c01–c05).
**No TEST record (a13–a20, b04–b05, c06–c10) and no hidden record (x01–x35)
was downloaded, read, or touched.** No aeon loader was used. No commit was
made. Frozen artifacts/docs/confirmatory directories were not modified.

## 1. Protocol, guard, and data verification

- Protocol draft: `artifacts/external_apnea_protocol_2026_12_25/PROTOCOL_DRAFT.md`,
  SHA-256 `8e51e01683f93849ef3378c5b842c49f12835d42ac72865cc85100a7102afaa1`
  (still **DRAFT**, not frozen).
- Guard self-test ran before any download/file access (80 passed, 1 skipped):
  every TEST id, every hidden x01–x35 id, and unknown ids are rejected;
  downloader/file-list is 20 TRAIN records × 3 files only; cache scan rejects
  any non-TRAIN record-looking file.
- Cache: `/tmp/opencode/apnea_train`, 60 files, 114 MB, downloaded/verified
  using `wfdb==6.3.0` in 17.4 s wall. Raw per-file SHA-256 values are in
  `/tmp/opencode/apnea_train/apnea_train_files_manifest.json` (SHA-256
  `a1fc8c0563b40f97ec3b5b0f22ea1740a45e02cb70f11e6e3d795756523d8b07`).
  Only `.hea/.dat/.apn` of the 20 TRAIN records exist in the cache.
- Format verification: each record is 100 Hz, single physical lead channel 0
  (`ECG`, mV), format 16, header lengths 2.64M–3.46M samples (440–577 full
  minutes). `.apn` files are WFDB annotations with one sample per minute at
  `sample = 6000*m` (m = minute index); on TRAIN every symbol is `A` or `N`
  (no other symbols observed). `A -> y=1`, `N -> y=0` at minute start.

### Preprocessing clarifications resolved in the pre-registered direction

No protocol preprocessing step was infeasible or contradicted by TRAIN data;
three edge cases were resolved minimally and are recorded for the frozen copy:

1. `.apn` has annotations at minute `L` (start of the partial tail minute, when
   `sig_len` is not a multiple of 6000) — these lie outside the `L` full
   windows and are ignored (`annotations_out_of_minute_range = 1` on many
   records); annotations missing at a minute start (e.g. a01 last 3 minutes,
   b02 11 minutes) are dropped as missing labels (the protocol's "any other
   symbol dropped" rule).
2. Full-record `scipy.signal.resample_poly(x, up=1, down=4)` is applied before
   windowing exactly as written; boundary transients affect record-edge
   minutes and are accepted (protocol risk 9, fixed). Windows are taken as
   `[1500*m, 1500*(m+1))` after decimation.
3. "Zero variance dropped" is evaluated numerically (`std <= 1e-12`), because
   a constant segment after polyphase resampling carries ~1e-16 roundoff.
   On TRAIN this changes no data: all near-constant windows are exact zeros
   (c01: 2, c02: 4, c04: 3 flatline minutes dropped); every other eligible
   window has std > 1e-6.

Eligible TRAIN minutes: **9,871** (N=5,865; A=4,006). Per-record minute count,
lengths, eligible N/A, and drop reasons are in
`apnea_train_dataset_meta.json` and in `train_preflight_result.json`
(`per_record_summary`). Note c01/c03/c04 are normal-only records, but all
three arms contain both classes through the other records: fit A=2,694/N=4,218,
donor A=483/N=993, val A=829/N=654 available.

## 2. Extraction, sampling, and record-disjoint splits (§2.3–§2.5)

- Preprocessing: channel 0 physical units; 100→25 Hz `resample_poly(1,4)` per
  record; T=1500; per-window z-score `(x-mean)/max(std,1e-8)` population std;
  no clipping/filtering/augmentation; non-finite/zero-variance windows dropped.
- Caps/seeds as frozen: fit ≤300/class rng `2026122601+class`; donor
  ≤100/class rng `2026122603+class`; val ≤100/class rng `2026122605+class`.
  Sampling is uniform without replacement over eligible minutes sorted by
  `(record_id, minute)`; selected rows are stored sorted by class 0 then 1 and
  `(record_id, minute)`.
- Selected dataset: n=1000, shape (1000, 1500, 1); fit=600 (300N/300A),
  donor=200 (100N/100A), val=200 (100N/100A).
- Record roles asserted disjoint: fit a01–a08,b01–b02,c01–c04 (14); donor
  a09,a10,c05 (3); val a11,a12,b03 (3); union = the 20 TRAIN records.
  Index roles and record roles are both asserted disjoint; donor windows equal
  `windows[donor_idx]` exactly (donor isolation assertion).
- Dataset SHAs: `apnea_train_dataset.npz`
  `e0ef08ec504ae18ff38fd74815d58e4e820ea93b691614547adee9fd6ad56b6a`;
  `apnea_train_split.json`
  `8c2ba7f8aa8e7b7fa360b2c20de147b6d1457f4972146b69cffeacc585421c1d`;
  `apnea_train_dataset_meta.json`
  `fd9a00a07d60d077e1cb5906e2ba63df0f2b7e784c06e7af197bb6a3cb255cfa`;
  `split_config_hash` in split JSON and meta.

## 3. Explainer §4.4 patch and blocking tests

Patched `beaconxai/explainer.py` (SHA-256
`e7bb5d0ec0cc5f051de9909ed1af8881a01ff6bec664ab201a1f452e8a399cd3`):

- `BeaconConfig.min_mask_fraction: float = 0.0`, validated in `[0, 0.5)`;
  `selector` accepts `pre_edit_saliency` (defaults preserve old behaviour).
- `min_mask_fraction` filter is placed after beam expansion and before
  candidate ordering; it filters `working_success` and keeps `min_margin`
  index-aligned; empty result returns refusal
  `no_working_interval_min_length`.
- `pre_edit_saliency` computes 12 contiguous-segment pre-edit occlusion drops
  (`x` only; per-channel mean replacement; predicted-class probability drop)
  after pre-edit probabilities and adds 12 model calls (counted in
  `counts.model_calls`); `_select_candidate` chooses among audited candidates
  with minimal `total_samples` the highest mean-saliency interval, ties by
  lexicographically smallest intervals. Gate fields are never read.
- `_config_dict` records `min_mask_fraction`; all old selector paths unchanged.

Blocking tests: `tests/test_beacon_pre_edit_saliency.py` (SHA-256
`8e97e464ef1558f0eef6c42a832149607fe8ee8948f9ae1e77fe6c8b331e4008`) covers
(a) default/min_mask_fraction=0 cards and formula equivalence for
`first_fit`/`ranked_cal`; (b) every issued interval ≥ ceil(0.10*T); (c) gate
and post-edit permutation invariance of target/intervals/target_*; (d)
saliency batches never receive donor windows (model spy); (e)
`no_working_interval_min_length` refusal handled by runner; (f) explainer and
test SHAs locked in manifest draft. Additional guard/preprocessing/artifact
tests are in `artifacts/external_apnea_2026_12_25/test_apnea_guard_extract.py`.

## 4. TRAIN-only preflight results (diagnostic; not a result)

Command (after download and extraction):
`time .venv/bin/python artifacts/external_apnea_2026_12_25/run_apnea_protocol.py
--mode train-preflight --sample-n 8 --sample-stratified --fit-policy`

- Preflight conditions: **passed**, no violations (20×3 files present, parse
  and `.apn` decode OK, all records have full minutes, both classes in every
  arm, donor isolation asserted).
- `logreg_flat` = `SklearnWindowAdapter(LogisticRegression(C=1.0,max_iter=500,
  random_state=0), scale=True)` fit on 600 fit windows only; classes `[0,1]`.
  Accuracy: fit 1.000, donor 0.560, **val 0.530** (near chance; disclosed risk
  3 / A6 — not tuned, no setting changed).
- Small stratified val diagnostic sample (8 rows): all 8 happened to be from
  a11 (val indices 800–803 class 0, 900–903 class 1); issued 7/8, L3+ 1/8,
  L4+ 0, L5+ 0; failures `no_working_interval` 1, `noise_failed` 1,
  `non_specific` 3, `transport_failed` 3. Full val policy run below covers all
  3 val records (a11 70 rows, a12 70, b03 60).
- Positive control on TRAIN val: mean random same-length interval flip rate
  **0.120** over the 171 issued full-val cards (median 0.07; threshold 0.10);
  small-sample mean 0.137 over 7 cards. Reported only; frozen `n_random=100`
  unchanged.

### Full val (§5 policy rows) diagnostics — 200 rows, deterministic seeds

- `issued 171/200` (refused 29, all `no_working_interval`); L3+ **24/171 =
  14.0%** (24/200 = 12.0% of sampled rows), L4+ 11, L5+ 7.
- Failure reasons: `transport_failed` 116, `non_specific` 31,
  `no_working_interval` 29, `noise_failed` 13, `delay_failed` 4,
  `full_verified` 7.
- Gate passes among 171 issued: transport 55, specificity_calibrated 104,
  minimal 171, seam 169, noise 98, delay_unchanged 74.
- Mask length distribution (all issued intervals): min **150**, max 450;
  150:123, 225:19, 330:15, 450:14 (zero intervals below 150).
- By class (sampled rows): N=100 issued 84 L3+16; A=100 issued 87 L3+8.
  By val record: a11 n=70 issued 59 L3+8; a12 n=70 issued 59 L3+5;
  b03 n=60 issued 53 L3+11.

## 5. §5 primary selective policy fit on TRAIN val

Command as above (includes `--fit-policy`). The val arm was sampled
≤100/class with rng `2026122605+class` during extraction, then scored in the
frozen case order (class 0 then class 1, `(record, minute)`), per-case seed
`2026122606+ci`.

- Sampled 200 rows; finite 4-feature rows **171** (29 refused cards missing
  donor features dropped per §5); positives (L3+) **24**, negatives **147**.
- Fallback not triggered (171 ≥ 40, 24 ≥ 10, 147 ≥ 10): **logistic mode**.
  `StandardScaler` + `LogisticRegression(C=0.03, max_iter=1000, solver="lbfgs",
  class_weight="balanced", random_state=0)`.
- Coefficients (order `p_target_before`, `margin_top1_top2_before`,
  `dist_work_ratio_target_pool`, `donor_p_target_work_mean`):
  `[-0.24923186120858826, 0.24923186120858828, 0.2106716311568381,
  -0.3771358536643652]`, intercept `-0.2242885849599712`; scaler mean
  `[0.1456235682667597, 0.7087528634664801, 0.9381608588406526,
  0.877798209180831]`, scale `[0.14775009616132304, 0.29550019232264607,
  0.023803228820506863, 0.10116734231508415]`.
  Binary note: `f1`/`f2` are perfectly anti-correlated (`f2=1-2*f1`), so the
  near-equal opposite coefficients cancel in standardized space; kept per
  pre-specified feature set.
- Fallback reference sorted val values are also stored in the artifact for
  all four features, with fallback signs `(+,+,+)` on f1,f3,f4.
- Policy artifact: `policy_artifact.json` SHA-256
  `a67915f4c097f41b6654e37aba08a4b23d6636478c99dc70cb39939c1d44f78f`
  (`policy_artifact.sha256` written); full per-row fit record
  `policy_fit_result.json` SHA-256
  `c4311c345a03baa50c6a69dc3bf3e10f9affe49ff30b71abf13c7aa56f6bad43`.

## 6. Timings and test evidence

- Download/verify cache: 17.4 s wall (60 files, 114 MB).
- Extraction + sampling: **2.36 s wall** (internal 1.37 s).
- Preflight + full val policy fit: **47.38 s wall** (internal 46.49 s,
  policy fit 44.35 s); well within the 6 h budget; ~10–13k predictions/card.
- Targeted tests run: `.venv/bin/python -m pytest
  artifacts/external_apnea_2026_12_25/test_apnea_guard_extract.py
  tests/test_beacon_pre_edit_saliency.py tests/test_beacon_explainer.py
  tests/test_beacon_gate_blind_length.py -q` — **102 passed** (includes
  tests (a)–(f), guard/preprocessing/artifact checks, and old explainer/
  gate-blind-length tests).

### Post-rename full-suite compatibility note

The shared helper module is named `apnea_common.py` (not `common.py`) so full
`pytest` collection cannot collide with the frozen MIT-BIH artifact test's
`common` module; no frozen file was changed.

## 7. Lock manifest draft and readiness to freeze

`LOCK_MANIFEST.json` (status
`TRAIN_ONLY_LOCK_DRAFT_PENDING_PROTOCOL_FREEZE_AND_COMMIT`) locks protocol
draft, patched explainer, `apnea_common.py`/runner/extractor/downloader/
manifest-builder/tests, dataset/meta/split, policy artifact, preflight result,
this report, reference `run_dev.py`/`adapters.py` source hashes,
wfdb/Python/package versions, and the 60 TRAIN raw-file hashes. Pre-committed burn-log row text is recorded in it;
the burn log was NOT edited.

Blockers / disclosures before TEST open:

1. Protocol is still DRAFT; the coordinator must fold the three preprocessing
   clarifications above into the frozen final copy (or confirm them), then
   commit a clean tree and create an authorized `BURN_MANIFEST.json`.
2. Per R2/R3, TEST raw files were never downloaded, so their SHA-256 values
   cannot be pre-locked under this TRAIN-only run; the manifest locks the
   fixed TEST record list and guards and notes TEST raw hashing must occur at
   TEST open before scoring (or coordinator decides the exact rule).
3. Weak model (`val_accuracy=0.530`), positive-control flip rate 0.120, and
   collinear f1/f2 are disclosed per protocol risks 3, 9.1, and 9.3; no
   post-preflight tuning was done.
4. All §2.5 TRAIN preflight checks are healthy (files/parse/counts/arms/card
   issuance on val); protocol §4.4 tests (a)–(f) pass (102 targeted tests
   passed). Ready for coordinator freeze review; TEST mode remains guarded
   and unexecuted.
