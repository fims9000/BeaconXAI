# RUN_LOG — PTB-XL min-margin diagnostic (EXPLORATORY fold-9 only)

## Scope and guards
- PTB-XL folds 1–9 only; fold 10 never read/downloaded/listed.
- Reused `/tmp/opencode/ptbxl` cache and frozen arms/model/loader from
  `artifacts/external_ptbxl_2026_12_26/` read-only. No edits to frozen
  artifacts or `.research`; no commit; no aeon.
- All writes confined to `artifacts/ptbxl_minmargin_diag_2026_12_26/`.
- Exploratory fold-9 diagnostic (selection on fold 9), NOT confirmatory and
  NOT a new protocol freeze.

## Versions / hashes
- `beaconxai/explainer.py` sha256: `bd6b936ea7923e9a85403ce62f965b42cc23acac27c79a6ef3fb30c6aad23faa` (unmodified)
- `minmargin_explainer.py` sha256: `456f092fd2ee3d7b3c5f1d8170a6c1d5af9ad8e89f9f178607ff2b075470a966`
- `run_minmargin_diag.py` sha256: `0aad4ae6bcdbbc85da27dcdc2fc44981e948b86795969275827582b94bc43912`
- Model: `extra_trees_current12` sha256 `b44cf1fcf5fb3ac9be0f5e7f3bd28ba8e1a42851e2ee01aa1c04cc4489a2b847`
- val: 200 fold-9 windows; donor: 1000 records (977 patients); fit: 6000 records
- Case seed `2026122606 + ci`; target `1 - pred`; accuracy 0.71.

## Command
```
.venv/bin/python artifacts/ptbxl_minmargin_diag_2026_12_26/run_minmargin_diag.py --workers 6 --time-cap-s 1800
```
Status: exit 0, complete 200/200 for both configs, no time-cap truncation.

## Wrapper rule (artifact-local, standalone)
- Mask band 5–20% of T=1000: lengths `(50, 75, 100, 125, 150, 175, 200)`,
  single interval, `max_changed_fraction=0.35`, `max_intervals=1`.
- Consensus working set W = nearest-first target-class donors excluding
  held-out transport donors `pool[2:4]` until ≥4 donors (≥2 distinct
  patient_ids). All 200 cases satisfied this on issued cards (checked: min 4
  donors, min 4 distinct patient_ids, zero overlap with held-out).
- Candidate pool = band masks flipping W[0] and W[1].
- Gate-blind scoring over all W donors; no held-out donor info, specificity,
  noise, seam/delay outcomes, or post-edit verification in selection:
  - `minmargin_band5_20`: max min target-class margin over W.
  - `meanstd_band5_20`: max (mean − std) target-class margin over W.
- Geometry tie-break: shorter total mask length, then lexicographic intervals.
- Selected mask alone audited through unchanged `_audit_selected` with standard
  `work_ids=pool[:2]`, `held_ids=pool[2:4]`, so issued/gate semantics match
  stock config A.
- Other config fields same as config A: budget 25, n_random 100,
  specificity_threshold 0.10, noise_repeats 5, taper 2, etc.

## Results (fold-9 val, n=200)
| config | issued | L3+ | L4+ | L5+ | transport/issued | specificity/issued | wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| config A (`standard_ranked_cal`, ref) | 145 (0.725) | 30 (0.150) | 24 | 6 | 39/145 = 0.269 | 126/145 = 0.869 | 58.2 s |
| `minmargin_band5_20` | 129 (0.645) | 12 (0.060) | 4 | 1 | 45/129 = 0.349 | 64/129 = 0.496 | 40.3 s |
| `meanstd_band5_20` | 129 (0.645) | 12 (0.060) | 5 | 1 | 47/129 = 0.364 | 62/129 = 0.481 | 35.4 s |

### Failure reasons
- `minmargin_band5_20`: `{'no_working_interval': 71, 'transport_failed': 84, 'non_specific': 33, 'noise_failed': 8, 'delay_failed': 3, 'full_verified': 1}`
  (unissued: 71 × `no_working_interval`).
- `meanstd_band5_20`: `{'no_working_interval': 71, 'transport_failed': 82, 'non_specific': 35, 'noise_failed': 7, 'delay_failed': 4, 'full_verified': 1}`.

### Mask lengths among issued
- `minmargin_band5_20`: `{50: 8, 75: 9, 100: 9, 125: 17, 150: 23, 175: 26, 200: 37}`; mean 151.2, median 150.
- `meanstd_band5_20`: `{50: 8, 75: 6, 100: 9, 125: 15, 150: 21, 175: 24, 200: 46}`; mean 156.4, median 175.

### Gates on issued
- `minmargin_band5_20`: transport 45, specificity 64, minimal 129, seam 122, noise 85, delay-unchanged 44.
- `meanstd_band5_20`: transport 47, specificity 62, minimal 129, seam 124, noise 83, delay-unchanged 42.

## Stage-gate verdict
Required: transport/issued ≥ 0.50 AND issued ≥ 0.50 AND specificity/issued ≥ 0.85.
- `minmargin_band5_20`: FAIL — transport 0.349 (<0.50), specificity 0.496 (<0.85); issued 0.645 passes.
- `meanstd_band5_20`: FAIL — transport 0.364 (<0.50), specificity 0.481 (<0.85); issued 0.645 passes.

Honest negative result: restricting masks to 50–200 and selecting by
cross-donor min margin modestly revived transport vs config A (0.269→0.349/0.364)
but collapsed calibrated specificity (0.869→0.48–0.50; `non_specific` 9→33/35)
and cut L3+ (30→12) and issued (145→129). Not a candidate for a new frozen
protocol under the stated gate.

## Artifacts
- `minmargin_explainer.py` (standalone wrapper)
- `run_minmargin_diag.py` (runner)
- `report_minmargin_diag.json`, `REPORT_MINMARGIN_DIAG.md`
- `cases_minmargin_diag.json.gz` (per-case cards/metrics for both configs)
- `RUN_META.json`, `run_stdout.log`, this `RUN_LOG.md`
