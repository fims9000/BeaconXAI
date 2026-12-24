# RUN_LOG — PTB-XL beat-level mechanical variants A/B/C (EXPLORATORY)

**Scope:** folds 1–9 ONLY; fold 10 metadata/signals never read, downloaded or
listed. Exploratory fold-9 diagnostic (selection on fold 9), NOT confirmatory.
No edits to frozen artifacts, `.research`, or `beaconxai/explainer.py`; no
commit; no `aeon`. Only new repo writes:
`artifacts/ptbxl_beat_mech2_diag_2026_12_26/` (smoke test in `/tmp`).

## Pre-specification

`PROTOCOL.md` (written before the full run): single mechanical change per
variant from the T=80 ET current12 baseline — A) lengths extended to 28
(`+26,+28`) and budget 40, max_intervals 1; B) max_intervals 2 (same lengths
4..24, budget 25, frac 0.35); C) T=120 re-extracted beats around the same
detector R-peaks, ET current12 refit, scaled lengths
`(6,8,9,11,14,18,20,24,27,30,36)`, budget 25, frac 0.35. Stage gate: issued
>= 0.50, L3+ >= 0.35 (or >= 0.30), transport >= 0.50–0.65, specificity >= 0.85.

## Code / data versions

- Runner: `run_mech2.py` SHA-256
  `5d8c14302837a8fd546bcf5b855831c95b17ef6d94f92f29b5ccf906ee1c6390`.
- Reused read-only baseline script: `artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py`
  SHA-256 `97f868786eb780acee443cdd6577e528b2586ca672f18b1e5947584c2d1dab49`;
  baseline cases `cases_beat_diag.json.gz` (reproducibility check).
- `beaconxai/explainer.py` SHA-256
  `bd6b936ea7923e9a85403ce62f965b42cc23acac27c79a6ef3fb30c6aad23faa`
  (matches LOCK_MANIFEST; untouched).
- Frozen arms (read-only): `artifacts/external_ptbxl_2026_12_26/frozen_arms.json`
  SHA-256 `00321510b8e3d6624e4a5348e2f678ad0233b6c1e583f6309c4fe608b6eab262`.
- Data: cached `records100` `/tmp/opencode/ptbxl`; Lead II, 100 Hz, all 7200
  record files SHA-256 verified against `download_manifest.json` before use;
  E3 exclusions 0.
- Model: `ptbxl_models.make_model("extra_trees_current12")`; fit on sampled
  fit beats for the corresponding window; val fold 9, caps 3000/500/100 per
  class, seeds 2026122601/02/03; case seed `2026122606+ci`; target `1-pred`.

## Exact commands

```
cd /home/lebedeffson/Code/BeaconXAI
.venv/bin/python -m py_compile artifacts/ptbxl_beat_mech2_diag_2026_12_26/run_mech2.py
# smoke test (2 cases each, /tmp only)
.venv/bin/python artifacts/ptbxl_beat_mech2_diag_2026_12_26/run_mech2.py \
  --max-cases 2 --workers 2 --out-dir /tmp/opencode/ptbxl_beat_mech2_smoke
# full run
.venv/bin/python artifacts/ptbxl_beat_mech2_diag_2026_12_26/run_mech2.py \
  --workers 4 --out-dir artifacts/ptbxl_beat_mech2_diag_2026_12_26 \
  2>&1 | tee artifacts/ptbxl_beat_mech2_diag_2026_12_26/run_stdout.log
```

Wall time full run 88.51 s: T=80 extraction/model 2.8 s, T=120
extraction/model 2.7 s; A 27.85 s (mean 0.553 s/case), B 28.45 s (mean
0.556 s/case), C 26.63 s (mean 0.528 s/case); all 200/200 cases complete, no
partial, no time cap. Note: `run_stdout.log` filtered to runner lines;
sklearn `parallel.delayed` UserWarnings from ExtraTrees under fork preserved
in `run_stdout_full.log.gz`.

## Reproducibility validation (T=80)

Rebuilt T=80 data/model matches baseline on all 200 val beats: pred match
true, y match true, record/peak match true, probabilities max abs diff 0.0,
val acc 0.750; extraction pools 78,075 / 12,962 / 2,646 identical to
baseline. T=120 re-extraction: fit pool 74,751 -> 6,000 (3,605 patients),
donor 12,391 -> 1,000 (635 patients), val 2,547 -> 200 (123 patients,
124 records); patient overlap across arms 0; val acc 0.785 (confusion
`[[84,16],[27,73]]`).

## Results (fold-9 val, 200 beats, 100/class)

| metric | baseline | A lengths28/b40 | B max_intervals2 | C T=120 |
|---|---|---|---|---|
| val acc | 0.750 | 0.750 | 0.750 | **0.785** |
| issued | 151/200=0.755 | 155/200=0.775 | 151/200=0.755 | 154/200=0.770 |
| L3+ | 57/200=0.285 | 59/200=0.295 | 58/200=0.290 | 59/200=0.295 |
| L4+ | 44 (0.220) | 46 (0.230) | 44 (0.220) | 45 (0.225) |
| L5+ | 5 (0.025) | 5 (0.025) | 6 (0.030) | 10 (0.050) |
| transport / issued | 67/151=0.444 | 69/155=0.445 | 68/151=0.450 | 72/154=0.468 |
| specificity / issued | 140/151=0.927 | 144/155=0.929 | 140/151=0.927 | 131/154=0.851 |

### Failure reasons (all 200)

- baseline: `no_working_interval` 49, `transport_failed` 84, `delay_failed`
  39, `noise_failed` 11, `non_specific` 10, `seam_failed` 2, `full_verified` 5.
- A: `no_working_interval` 45, `transport_failed` 86, `delay_failed` 41,
  `noise_failed` 11, `non_specific` 10, `full_verified` 5, `seam_failed` 2.
- B: `no_working_interval` 49, `transport_failed` 83, `delay_failed` 38,
  `noise_failed` 12, `non_specific` 10, `full_verified` 6, `seam_failed` 2.
- C: `no_working_interval` 46, `transport_failed` 82, `delay_failed` 35,
  `noise_failed` 14, `non_specific` 13, `full_verified` 10.

### Gates on issued

- baseline: transport 67, specificity 140, minimal 151, seam 146, noise 114,
  delay 31.
- A: transport 69, specificity 144, minimal 155, seam 150, noise 120, delay 33.
- B: transport 68, specificity 140, minimal 151, seam 146, noise 113, delay 31.
- C: transport 72, specificity 131, minimal 154, seam 150, noise 116, delay 42.

### Mask lengths / intervals (issued)

- A: total-length counts `{4:9,5:6,6:9,7:8,9:27,12:11,13:11,16:8,18:11,20:14,
  24:12,26:11,28:18}`; mean 15.34, median 13; all 1 interval.
- B: total-length counts `{4:12,5:5,6:9,7:10,9:27,12:12,13:12,16:10,18:12,
  20:17,24:25}`; mean 13.62, median 13; all 1 interval (`n_intervals=1` for
  151/151 issued). Instrumented check on case 0: of 25 audited candidates,
  13 were two-interval pairs, 0/13 minimal (each pair is built from two
  working-success singles, so removing one interval leaves a single working
  flip) vs 12/12 minimal singles; `_select_candidate` keys
  `specificity_calibrated_ranking`, `seam_working_pass`, then `minimal`, so
  no pair was selected on any case. `max_intervals=2` is accepted by
  BeaconConfig and ran (model calls 7,333 vs 4,130 on case 0) but produces
  no selected two-interval masks in this setup.
- C: total-length counts `{6:11,8:10,9:12,11:14,14:18,18:15,20:10,24:14,
  27:13,30:12,36:25}`; mean 19.98, median 18; all 1 interval (scaled 1.5×).

## Stage-gate verdict (fold 9 only) — HONEST NEGATIVE

- A: issued 0.775 pass; L3+ 0.295 < 0.30 fail; transport 0.445 < 0.50 fail;
  specificity 0.929 pass.
- B: issued 0.755 pass; L3+ 0.290 < 0.30 fail; transport 0.450 < 0.50 fail;
  specificity 0.927 pass. Structurally produced only single-interval masks
  (non-minimal pairs never selected).
- C: issued 0.770 pass; val acc 0.785; L3+ 0.295 < 0.30 fail; transport
  0.468 < 0.50 fail; specificity 0.851 pass (marginal; 131/154, missed 3 of
  the L3+ cases relative to baseline specificity). L5+ doubles 5 -> 10 and
  L4+ 44 -> 45, but gains are 1–5 cases on 200 and do not clear the gate.

None of A/B/C reaches L3+ >= 0.30 or transport >= 0.50; all are within
1–3 L3+ cases and <= 0.024 transport of baseline on a single fold-9 sample
(no CIs; exploratory selection on fold 9). No candidate for a new frozen
protocol; fold 10 remains untouched and must not be used for tuning.

## Artifacts

`run_mech2.py`, `PROTOCOL.md`, `report_mech2.json`, `REPORT_MECH2.md`,
`cases_A.json.gz`, `cases_B.json.gz`, `cases_C.json.gz`, `RUN_LOG.md`,
`RUN_META.json`, `run_stdout.log`, `run_stdout_full.log.gz`.
