# RUN_LOG — PTB-XL folds-1-9 TRAIN/validation preflight (2026-12-26 protocol draft)

Environment (venv `.venv`): Python 3.11.15, numpy 2.3.5, scipy 1.17.1,
scikit-learn 1.8.0, pytest 9.2.0. No `aeon`, no `wfdb` used.
Code state: `beaconxai/explainer.py` restored byte-identical to git HEAD
(SHA-256 `bd6b936e...`; `git diff beaconxai/explainer.py` empty), so frozen
Apnea lock stays valid. CC-CARD proposal mask restriction lives in new
artifact-local `artifacts/external_ptbxl_2026_12_26/proposal_explainer.py`
(`ProposalBeaconExplainer`, protocol §4.3 semantics). New tests:
`tests/test_explainer_proposal_intervals.py`, `tests/test_ptbxl_fold_guard.py`.
No commit made; frozen artifacts/docs/.research untouched.

## Data acquisition and fold-10 guard (exact commands)

1. Download metadata to cache outside git:
   ```
   mkdir -p /tmp/opencode/ptbxl/raw
   curl -sSL -o /tmp/opencode/ptbxl/raw/ptbxl_database.csv \
     https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv
   curl -sSL -o /tmp/opencode/ptbxl/raw/scp_statements.csv \
     https://physionet.org/files/ptb-xl/1.0.3/scp_statements.csv
   ```
   Raw metadata size 6.3 MB. Immediately streamed through
   `ptbxl_io.filter_folds_csv`, which inspects only the `strat_fold` column,
   writes `/tmp/opencode/ptbxl/ptbxl_database_folds1_9.csv`
   (kept_rows=19601, dropped_fold10_rows=2198, 0.11 s), then raw CSV deleted.
   No fold-10 row content was parsed, printed or stored; no fold-10
   `.hea`/`.dat` was requested.

2. Sample arms per protocol §2.5 caps/seeds and download sampled folds-1-9
   records (`.hea` + `.dat`, 100 Hz, format 16) from PhysioNet S3:
   ```
   .venv/bin/python artifacts/external_ptbxl_2026_12_26/download_folds1_9.py \
     --cache /tmp/opencode/ptbxl \
     --out-dir artifacts/external_ptbxl_2026_12_26 --workers 64
   ```
   Result: 7200 records (fit 6000 = 3000/class; donor 1000 = 500/class;
   val 200 = 100/class), 14400 files, 106.03 s, cache ~203 MB.
   Per-file SHA-256 manifest: `download_manifest.json`.

3. Preflight pipeline (folds 1-9 only; rerun after moving proposal mechanism
   to wrapper, cached data):
   ```
   .venv/bin/python artifacts/external_ptbxl_2026_12_26/run_preflight.py \
     --max-cases 0 --workers 6
   ```
   Result: total ~16-17 s wall. Model fits: logreg_flat 4.1 s,
   extra_trees_current12 0.6 s; proposals 0.2 s; 200 val cards ~7 s
   (~0.035 s/case wall with 6 workers). See `report.json` for timings.
   E3 exclusions 0; lead order verified `I, II, III, ...` (Lead II index 1);
   folds-1-9 official patient overlaps: none; fit/donor/val patient sets
   pairwise disjoint.

## Fold-9 results (TRAIN/validation only; fold 10 unread) — unchanged after wrapper move

- Selected model by fold-9 accuracy: `extra_trees_current12`
  (val acc 0.7100 vs `logreg_flat` 0.4700; donor-bank acc 0.6950 / 0.4990).
  Label-permutation control val acc 0.5650.
- CC-CARD proposals (fit-only): `[(799,849), (896,946), (206,256),
  (116,166), (299,449), (749,799), (586,636), (521,571)]`.
- Val cards (n=200): L3+ 4/200 = 0.02; issued 54/200 = 0.27;
  transport among issued 20/54 = 0.3704; specificity among issued 22/54;
  failure reasons: no_working_interval 146, transport_failed 34,
  non_specific 16, noise_failed 3, delay_failed 1.
- No-burn gate: **FAIL** (G1 0.71 < 0.75; G2 0.02 < 0.35;
  G3 transport 0.370 < 0.65; G3 issued fraction 0.27 < 0.50;
  issued count 54 >= 20 passes). Per protocol §6.2/§6.1 step 5: STOP,
  report exploratory folds-1-9-only NEGATIVE/underpowered, do not read
  fold 10, no policy fit (policy artifact not created).

## Tests

```
.venv/bin/python -m pytest tests/test_explainer_proposal_intervals.py \
  tests/test_ptbxl_fold_guard.py tests/test_beacon_gate_blind_length.py \
  tests/test_beacon_explainer.py tests/test_beacon_core.py -q
# 20 passed
.venv/bin/python -m pytest tests/test_explainer_proposal_intervals.py \
  tests/test_ptbxl_fold_guard.py tests/test_beacon_pre_edit_saliency.py -q
# 19 passed (frozen Apnea lock test passes with restored explainer.py)
.venv/bin/python -m pytest tests -q
# 664 passed, 21 warnings in 15.81s
```

## Pre-patch fixture

Generated with `git show HEAD:beaconxai/explainer.py` under
`/tmp/prepatch_pkg` and the deterministic toy window/model fixture
(`prepatch_card_fixture.json`); test
`test_default_explainer_reproduces_prepatch_fixture` passes bit-for-bit on
the restored `BeaconExplainer` (no explainer.py modification).
