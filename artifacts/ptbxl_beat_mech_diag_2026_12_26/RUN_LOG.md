# RUN_LOG — PTB-XL beat-level mechanical selection diagnostic (EXPLORATORY)

**Scope:** folds 1–9 ONLY; fold 10 metadata/signals never read, downloaded or
listed. Exploratory fold-9 diagnostic (selection on fold 9), NOT confirmatory.
No edits to frozen artifacts, `.research`, or `beaconxai/explainer.py`; no
commit; no `aeon`. Only new repo writes:
`artifacts/ptbxl_beat_mech_diag_2026_12_26/`.

## Code / data versions

- Wrapper module: `artifacts/ptbxl_beat_mech_diag_2026_12_26/mech_wrappers.py`
  SHA-256 `5669a8199df5324eb8e110ffb0dc43fd8c35017083ab40e28446964c547a39bc`
- Runner: `artifacts/ptbxl_beat_mech_diag_2026_12_26/run_mech_diag.py`
  SHA-256 `cfab15f87ee91e22b4df65612f844f5e9fe1d45fc76e5c3ea85cda49ed7d8c34`
- Baseline beat diagnostic (read-only): `artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py`
  SHA-256 `97f868786eb780acee443cdd6577e528b2586ca672f18b1e5947584c2d1dab49`;
  baseline cases `cases_beat_diag.json.gz`.
- `beaconxai/explainer.py` SHA-256
  `bd6b936ea7923e9a85403ce62f965b42cc23acac27c79a6ef3fb30c6aad23faa`
  (matches LOCK_MANIFEST; untouched).
- Frozen arms (read-only): `artifacts/external_ptbxl_2026_12_26/frozen_arms.json`
  SHA-256 `00321510b8e3d6624e4a5348e2f678ad0233b6c1e583f6309c4fe608b6eab262`.
- Cached records: `/tmp/opencode/ptbxl` (Lead II, 100 Hz, folds 1–9 only;
  all 7200 record files hash-verified against download_manifest.json by the
  reused beat-extraction path).

## Setup (same as baseline beat diagnostic)

- Same 200 fold-9 val beats (100/class), same `extra_trees_current12` model
  rebuilt from the same sampled fit beats (val acc 0.75), same donor bank
  (1000 donor beats, 500/class), same base working donors (2 nearest correct
  target donors) and held-out donors (next 2 correct target donors).
- Same `BeaconConfig`: lengths `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25,
  n_random 100, specificity_threshold 0.10, taper 2, noise_std_fraction 0.10,
  noise_repeats 5, delay_fraction 0.10, max_changed_fraction 0.35,
  max_intervals 1, beam_width 15, min_mask_fraction 0.0, selector
  `ranked_cal`, candidate_selection `length_balanced`; target `1-pred`;
  seed `2026122606+ci`.
- Candidate pool for both wrappers: ALL working-success masks (masks flipping
  both base working donors to target; lengths 4..24; single interval). The
  selected mask is audited once with the unmodified parent `_audit_selected`
  gate definitions.
- Fixed consensus donors: first ≥4 correct target-class donors in nearest-first
  donor pool, disjoint from held-out donor indices, extended until ≥2 distinct
  `ecg_id`s. Observed: 4 donors from 3–4 distinct records for all cases.
- A `consensus_A`: select max consensus flip count; tie shorter, then
  lexicographic interval; no verification gates/post-edit terms.
- B `consensus_specificity_B`: score = consensus flip count − 8.0 ×
  random-proxy flip rate; 20 random same-length intervals on the query
  (own interval excluded; per-case/per-length RNG seed offset 50000, disjoint
  from gate seeds 1000/7000/20000), splicing base 2 working donors and
  counting intervals where both flip to target; model calls only, no gate
  outcomes; tie shorter, then lexicographic interval.

## Reproducibility validation before wrappers

- Rebuilt data/model matches baseline on all 200 val beats: pred match true,
  y match true, probabilities allclose 1e-8 true, records match true,
  val acc 0.750; base working/held-out donor indices match baseline on all
  151 issued cases; audit gate equivalence on baseline-selected masks for
  cases 0 and 2 all gates match. (Complete JSON in
  `report_mech_diag.json` → `reproducibility_validation`.)

## Exact commands

```
cd /home/lebedeffson/Code/BeaconXAI
.venv/bin/python -m py_compile \
  artifacts/ptbxl_beat_mech_diag_2026_12_26/mech_wrappers.py \
  artifacts/ptbxl_beat_mech_diag_2026_12_26/run_mech_diag.py
.venv/bin/python artifacts/ptbxl_beat_mech_diag_2026_12_26/run_mech_diag.py \
  --workers 4 --out-dir artifacts/ptbxl_beat_mech_diag_2026_12_26 \
  2>&1 | tee artifacts/ptbxl_beat_mech_diag_2026_12_26/run_stdout.log
```

Wall time: A 22.05 s (per-case mean 0.439 s); B 29.83 s (mean 0.591 s);
total run 55.42 s including extraction/model fit/validation. All 200/200
cases completed for both modes (no partial).

## Results (fold-9 val, 200 beats, 100/class)

| metric | baseline | A consensus | B robust |
|---|---|---|---|
| val acc | 0.750 | 0.750 | 0.750 |
| issued | 151/200 = 0.755 | 151/200 = 0.755 | 151/200 = 0.755 |
| L3+ | 57/200 = 0.285 | 53/200 = 0.265 | 51/200 = 0.255 |
| L4+ | 44 (0.220) | 19 (0.095) | 17 (0.085) |
| L5+ | 5 (0.025) | 3 (0.015) | 4 (0.020) |
| transport among issued | 67/151 = 0.444 | 64/151 = 0.424 | 64/151 = 0.424 |
| specificity among issued | 140/151 = 0.927 | 119/151 = 0.788 | 122/151 = 0.808 |

### Failure reasons (all 200)

- baseline: `no_working_interval` 49, `transport_failed` 84,
  `delay_failed` 39, `noise_failed` 11, `non_specific` 10, `seam_failed` 2,
  `full_verified` 5.
- A: `no_working_interval` 49, `transport_failed` 87, `delay_failed` 16,
  `noise_failed` 25, `non_specific` 11, `seam_failed` 9,
  `full_verified` 3.
- B: `no_working_interval` 49, `transport_failed` 87, `delay_failed` 13,
  `noise_failed` 24, `non_specific` 13, `seam_failed` 10,
  `full_verified` 4.

### Gates on issued (67/140 baseline, 64/119 A, 64/122 B)

- A: transport 64, specificity 119, minimal 151, seam 134, noise 56,
  delay 33.
- B: transport 64, specificity 122, minimal 151, seam 133, noise 63,
  delay 27.
- Baseline: transport 67, specificity 140, minimal 151, seam 146, noise 114,
  delay 31.

### Mask lengths (issued)

- baseline: `{4:10, 5:6, 6:9, 7:8, 9:28, 12:12, 13:12, 16:10, 18:12, 20:17, 24:27}`
- A: `{4:40, 5:21, 6:9, 7:5, 9:14, 12:16, 13:8, 16:8, 18:5, 20:11, 24:14}`
- B: `{4:29, 5:25, 6:13, 7:7, 9:15, 12:10, 13:13, 16:8, 18:5, 20:14, 24:12}`

### Selection diagnostics

- A: consensus flip count among issued `{2:5, 3:24, 4:122}`, mean 3.775;
  4 donors from 3–4 records; changed interval vs baseline in 134/151 issued
  cases; L3+ gained 15, lost 19; transport gained 18, lost 21; specificity
  gained 0, lost 21.
- B: consensus flip count `{2:5, 3:34, 4:112}`, mean 3.709; random proxy
  flip rate mean 0.028 (median 0, zero fraction 0.675); changed interval in
  135/151; L3+ gained 12, lost 18; transport gained 14, lost 17; specificity
  gained 0, lost 18.

## Stage-gate check (exploratory fold 9 only)

- issued ≥ 0.50: both pass (0.755 unchanged).
- L3+ ≥ 0.35 (≥ 0.30 minimum): both FAIL (A 0.265, B 0.255; baseline 0.285).
- transport ≥ 0.50–0.65: both FAIL (0.424; baseline 0.444).
- specificity ≥ 0.85: both FAIL (A 0.788, B 0.808; baseline 0.927).

## Verdict / interpretation (negative result preserved)

Neither A nor B raises transport or L3+; both lower specificity and destroy
L4+ by favoring short masks (length 4–5) that flip the 4 fixed consensus
donors but fail noise/seam/specificity gates. The 4-donor consensus is
saturated (count 4 in ~75–80% of issued cases), so tie-breaking by shorter
masks dominates; the 20-sample random proxy in B is too sparse to recover
specificity. Stage-gate: **STOP** for both wraps as frozen-protocol candidates;
do not promote; fold-10 test not justified. Fold 10 untouched.

Artifacts:
- `report_mech_diag.json` (full metrics + reproducibility validation)
- `REPORT_MECH_DIAG.md` (rendered report)
- `cases_consensus_A.json.gz`, `cases_consensus_specificity_B.json.gz`
- `run_stdout.log`
