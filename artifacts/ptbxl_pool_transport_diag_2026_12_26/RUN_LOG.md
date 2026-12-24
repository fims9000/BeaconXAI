# RUN_LOG — PTB-XL beat-level pooled-transport diagnostic (folds 1-9 ONLY)

Date: 2026-12-24. Status: **exploratory fold-9 diagnostic; NOT confirmatory;
fold 10 untouched/unburned; folds 1-9 only**. Writes only into
`artifacts/ptbxl_pool_transport_diag_2026_12_26/`. No frozen artifact,
`.research` file, or `beaconxai/explainer.py` edited; no commit; no aeon.

## Inputs / provenance (read-only)

- Cached data: `/tmp/opencode/ptbxl` `records100` Lead II; 7200 cached records
  hash-verified against
  `artifacts/external_ptbxl_2026_12_26/download_manifest.json`
  (`66f562cd00474c45e11376c68424f76dc7507c5170a3c06b6d97d362ea895caf`);
  all arms guarded with folds-1-9 guards (`ptbxl_io`) and patient overlap 0.
- Frozen arms: `artifacts/external_ptbxl_2026_12_26/frozen_arms.json`
  (`00321510b8e3d6624e4a5348e2f678ad0233b6c1e583f6309c4fe608b6eab262`)
  (fit 6000 beats, donor 1000, val 200 fold-9 beats, 100/class).
- Baseline script/cases (read-only):
  `artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py`
  (`97f868786eb780acee443cdd6577e528b2586ca672f18b1e5947584c2d1dab49`),
  `cases_beat_diag.json.gz`
  (`8bb71bc44a66db759f0bad5b96f5d50f1aea73c2c776cf12524758eeb6fea76d`).
- `beaconxai/explainer.py` unchanged:
  `bd6b936ea7923e9a85403ce62f965b42cc23acac27c79a6ef3fb30c6aad23faa`;
  `ptbxl_models.py`:
  `02c794018061b1cf2ba2d17e24da52031afebb7f10bbfb079f21141c6dbbff9c`.
- Model/featurization fixed check: val acc 0.750; 200/200 predictions match
  cached baseline; max probability diff 0.0; old 2/2 held-out transport
  recomputation mismatch 0/151.

## Exact commands

```bash
# 1) main threshold diagnostic (all 200 fold-9 cases; 151 issued)
.venv/bin/python artifacts/ptbxl_pool_transport_diag_2026_12_26/run_pool_transport_diag.py \
  --out-dir artifacts/ptbxl_pool_transport_diag_2026_12_26 \
  2>&1 | tee artifacts/ptbxl_pool_transport_diag_2026_12_26/run_stdout.log

# 2) end-to-end wrapper validation (full card path, 4 workers)
.venv/bin/python artifacts/ptbxl_pool_transport_diag_2026_12_26/verify_wrapper_m8k4.py \
  --workers 4 --out-dir artifacts/ptbxl_pool_transport_diag_2026_12_26 \
  2>&1 | tee artifacts/ptbxl_pool_transport_diag_2026_12_26/wrapper_stdout.log
```

## Results

- Main diagnostic wall 10.33 s (data rebuild+hash 2.79 s, model fit 0.22 s,
  donor-pool + 1208 splice/flip evaluations 7.23 s; per-case flip eval mean
  0.024 s, median 0.023 s, max 0.064 s). Wrapper validation wall 27.73 s
  (4 workers), total 30.67 s.
- Baseline 2/2: issued 151/200 = 0.755; L3+ 57/200 = 0.285; L4+ 44; L5+ 5;
  transport 67/151 = 0.444; specificity 140/151 = 0.927.
- Pooled m=8 thresholds (L3+ count/rate, L4+, L5+, transport/issued,
  specificity/issued=140/151=0.927 all k):
  - 2/8: 128 (0.640), 96, 13, 139/151 (0.921)
  - 3/8: 125 (0.625), 93, 13, 136/151 (0.901)
  - 4/8: 111 (0.555), 82, 10, 122/151 (0.808)  [majority gate]
  - 5/8: 94 (0.470), 72, 7, 105/151 (0.695)
  - 6/8: 68 (0.340), 51, 6, 78/151 (0.517)
  - 7/8: 41 (0.205), 32, 2, 51/151 (0.338)
  - 8/8: 20 (0.100), 17, 1, 26/151 (0.172)
- Donor flip count distribution issued (n=151): `{0:5,1:7,2:3,3:14,4:17,
  5:27,6:27,7:25,8:26}`; rate mean 0.665, median 0.750, std 0.266; donor
  record counts `{4:1,5:1,6:15,7:62,8:72}`; m=8 all issued, 49 unissued
  (`no_working_interval`).
- Screening criteria 4/8: L3+ 0.555 >= 0.35, spec 0.927 >= 0.85, issued
  0.755 >= 0.50 -> **all pass** -> recommendation written for NEW frozen
  protocol fold-10 one-shot with pooled transport m=8 k=4, disclosed as new
  gate version v2 (`RECOMMENDATION_NEW_PROTOCOL_POOL_M8K4.md`).
- Wrapper `PooledTransportExplainer` validated on fold 9: all counts and
  per-case flip counts / pooled donor indices match diagnostic exactly
  (`all_match=True` in `wrapper_check.json`).
- Note: first wrapper verification extracted `candidates[0]` rather than the
  selected candidate by matching card intervals; fixed in
  `verify_wrapper_m8k4.py` and rerun, all_match=True (aggregate counts had
  matched; per-case extraction bug only in check script).

## Verdict

Directionally positive exploratory mechanic change on fold 9 (majority 4/8
passes all screening criteria). Not confirmatory; fold-9 selection disclosed;
new frozen protocol required before one-shot fold-10 test; fold 10 unburned.
