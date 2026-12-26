# RUN_LOG — Q1 validation baselines vs BEACON pooled-v2 (2026-12-26)

**Scope:** VALIDATION ONLY (PTB-XL fold-9 beat, CinC 2017 val beats). NOT TEST
confirmatory. Fold 10 and CinC TEST split 80-99 were never read/listed/
extracted. Writes only into `artifacts/q1_baselines_2026_12_26/`; no edits to
frozen artifacts or `.research`; no commit; no aeon.

## Inputs (read-only)

- PTB-XL: cached folds-1-9 Lead II records100 under `/tmp/opencode/ptbxl`
  hash-verified against
  `artifacts/external_ptbxl_2026_12_26/download_manifest.json`
  SHA-256 `66f562cd00474c45e11376c68424f76dc7507c5170a3c06b6d97d362ea895caf`;
  frozen arms
  `artifacts/external_ptbxl_2026_12_26/frozen_arms.json`
  SHA-256 `00321510b8e3d6624e4a5348e2f678ad0233b6c1e583f6309c4fe608b6eab262`;
  beat extraction/sampling code
  `artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py`
  SHA-256 `97f868786eb780acee443cdd6577e528b2586ca672f18b1e5947584c2d1dab49`.
- CinC 2017: cached fit/donor/val `.mat/.hea` under
  `/tmp/opencode/cinc2017/records`; metadata reconstructed ONLY from
  `artifacts/external_cinc2017_2026_12_26/preflight_manifest.json`
  (fit/donor/val 4,727 records, no TEST rows; 9,454 files); preflight runner
  `artifacts/external_cinc2017_2026_12_26/run_preflight.py`
  SHA-256 `3351a719a5ceb3f7e794603a808f4ee10f495d390c4afecffc507f09da0bc884`.
  `REFERENCE-v3.csv` and TEST records were not read by this run.
- Shared code: `beaconxai/explainer.py` SHA-256
  `bd6b936ea7923e9a85403ce62f965b42cc23acac27c79a6ef3fb30c6aad23faa`;
  `pool_transport_wrapper.py` SHA-256
  `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`
  (`pooled_transport_m8_k4_v2`, m=8, k=4, >=2 donor records);
  `ptbxl_models.py` SHA-256
  `02c794018061b1cf2ba2d17e24da52031afebb7f10bbfb079f21141c6dbbff9c`;
  `run_baselines.py` SHA-256
  `f6a10ceb972b927b637042890b4596722bf8f4985a22e4e9306a6f1b5509e19d`.

## Exact commands

```bash
# smoke test (4 cases, /tmp only)
.venv/bin/python artifacts/q1_baselines_2026_12_26/run_baselines.py \
  --max-cases 4 --workers 2 --out-dir /tmp/opencode/q1_baselines_smoke

# full validation run (200 PTB-XL fold-9 + 200 CinC val beats, 4 workers)
.venv/bin/python artifacts/q1_baselines_2026_12_26/run_baselines.py \
  --workers 4 --out-dir artifacts/q1_baselines_2026_12_26 \
  2>&1 | tee artifacts/q1_baselines_2026_12_26/run_stdout.log
```

## Runtime

- Total 196.15 s (PTB-XL load/data/model 3.45 s + cases 90.22 s; CinC load 7.31 s
  + cases 94.92 s; 4 workers; bounded ~3.3 min).

## Cross-check: BEACON pooled-v2 reproduces frozen validation counts

- PTB-XL fold-9: val acc 0.750; issued 151/200 = 0.755; L3+^pool 111/200 =
  0.555 (matches `ptbxl_pool_transport_diag_2026_12_26` k=4); L4+ 82, L5+ 10;
  transport/issued 122/151 = 0.808; specificity/issued 140/151 = 0.927.
- CinC val: val acc 0.595; issued 160/200 = 0.800; L3+^pool 96/200 = 0.480;
  L4+ 57, L5+ 9; transport/issued 117/160 = 0.731; specificity/issued
  136/160 = 0.850 (matches `external_cinc2017_2026_12_26/report.json` val).
- Assertions in report/summary: all 200 cases per dataset, case_index aligned;
  all CinC case records are val-arm (`record_hash < 80`); no fold10/TEST read.

## Baseline definitions (all validation-only, no model search)

- Random interval distribution for (a)/(b)/(c): length uniform over
  `[4,5,6,7,9,12,13,16,18,20,24]`, start uniform over valid positions; seeds
  `2026122631+ci` (a), `2026122632+ci` (b), `2026122633+ci` (c).
- (a) random same-length interval replacement: splice same working donor
  `pool[:2][0]` with `taper=2`; issued = both working donors flip to target
  (same working criterion as BEACON search); single donor0/1 flips reported.
- (b) random donor-fragment replacement + random interval: donor uniformly
  sampled from the target-class donor pool; issued = splice edit flips query.
- (c) occlusion/zero-fill: interval samples set to zeros; issued = zero-filled
  edit flips query; shared gate audit evaluates the proposed interval mask
  under donor-splice semantics (raw zero-fill flip reported separately).
- Gate audit for every proposed mask uses
  `PooledTransportExplainer._audit_selected` with the same working donors,
  held-out donors, wrong-class groups, config seed `2026122606+ci`, pooled
  m=8/k=4 transport, specificity calibration, seam/noise/delay gates.
- (d) random top-25% selective precision: K=50 uniform random subset of the
  200 BEACON cases, L3+^pool precision; hypergeometric exact reference and
  B=10,000 simulation (seed 2026122640), compared to fixed margin policy
  (issued margin descending, unissued -inf).

## Results (counts)

- PTB-XL fold-9 (200 cases): BEACON L3+^pool 111/200 (0.555), issued 151;
  (a) issued 23, transport 19/23, spec 7/23, L3+ 6/200 (0.030), mask-gate L3+
  all 15/200 (0.075), `no_working_interval` 177; (b) issued 46, transport
  19/46, spec 16/46, L3+ 2/200 (0.010), mask-gate 10/200, `no_working_interval`
  154; (c) issued 55, transport 30/55, spec 26/55, L3+ 11/200 (0.055),
  mask-gate 14/200, `no_working_interval` 145. Random top-25% mean precision
  0.554 (95% draw interval 0.44–0.68, P>=0.80 ~0); fixed-margin policy 40/50
  (0.800), all 50 issued.
- CinC val (200 cases): BEACON L3+^pool 96/200 (0.480), issued 160; (a) issued
  25, transport 21/25, spec 4/25, L3+ 3/200 (0.015), mask-gate 12/200,
  `no_working_interval` 175; (b) issued 53, transport 27/53, spec 25/53, L3+
  9/200 (0.045), mask-gate 16/200, `no_working_interval` 147; (c) issued 50,
  transport 22/50, spec 21/50, L3+ 9/200 (0.045), mask-gate 18/200,
  `no_working_interval` 150. Random top-25% mean precision 0.480 (95% draw
  interval 0.36–0.60, P>=0.80 ~0); fixed-margin policy 35/50 (0.700), all 50
  issued.

## Negative notes / limitations

- Baseline raw-flip rates are low (11.5–27.5%) because no model search is
  performed (one random proposal per case); BEACON searches a 25-candidate
  grid, so search/model-call budgets differ by design.
- Random baselines often pass pooled transport conditionally among their few
  issued cases (e.g. 19/23 PTB-XL a) but fail specificity calibration
  (7/23; 4/25 CinC) and overall L3+^pool remains far below BEACON.
- Zero-fill mask gates use shared donor-splice gate semantics; the actual
  zero-fill flip rate (0.275/0.250) is reported separately and is not a donor
  transport claim.
- Validation-only baselines; not TEST confirmatory; no TEST/fold10 artifact
  was read or written.
