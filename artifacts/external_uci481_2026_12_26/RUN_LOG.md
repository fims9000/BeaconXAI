# RUN_LOG — UCI 481 TRAIN-only preflight (2026-12-25)

Output dir: `artifacts/external_uci481_2026_12_26/` (only repo writes; zip/API/
page cache in `/tmp/opencode/uci481/`). No edits to `frozen/`, `.research/`,
`beaconxai/explainer.py`, or the protocol dir; no `aeon`; no commit.
TEST subjects `{04,10,11,26,30,33}` were never opened/decompressed/parsed.

## Environment / inputs
- Python: `/home/lebedeffson/Code/venv/bin/python` (numpy/scipy/sklearn; no
  pytest, no pandas; tests run manually via `_main`).
- Repo: `/home/lebedeffson/Code/BeaconXAI`.
- Protocol: `artifacts/external_uci481_protocol_2026_12_26/PROTOCOL_DRAFT.md`
  SHA-256 `a421be94…386dca1`; manifest SHA-256 `89df8708…7d5e84d`.
- Wrapper copy: `pool_transport_wrapper.py` SHA-256
  `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`
  (matches PTB-XL locked copy / expected).
- Zip: `/tmp/opencode/uci481/uci481.zip`, 17,699,840 bytes, SHA-256
  `e82247b6478e5a1c5ad621c1f2cc1bb878547c51f01f4e6226abb2a4819ce4ee`.
- Metadata: UCI API `id=481` (`/tmp/opencode/uci481/metadata_api.json`), page
  (`/tmp/opencode/uci481/page.html`) checked: DOI `10.24432/C5ZP5C`, CC BY 4.0
  on page, API license null, creators Krilova/Kastalskiy/Kazantsev/Makarov/
  Lobov, 36 subjects, 2 series each.

## Commands and results
1. Download + SHA (2026-12-25):
   `curl -L --retry 5 ... https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip`
   → 17,699,840 bytes; sha256 `e82247b6…19ce4ee`. Central directory names
   only: 110 entries = 37 dirs + 73 files (72 txt + README), structure PASS.
2. Guard/unit tests:
   `PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python artifacts/external_uci481_2026_12_26/test_uci481_guards.py`
   → **13/13 PASS** (`/tmp/opencode/uci481/guard_tests.log`). Includes
   real-preflight STOP regression.
3. Preflight:
   `PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python artifacts/external_uci481_2026_12_26/run_protocol.py`
   → `status=STOP_PREFLIGHT_STRUCTURAL`, `decision=STOP (pre-TEST, TEST
   unread, dataset unburned, no retry/re-split)`, `test_read=False`,
   `n_blockers=3`, 6.21 s (`/tmp/opencode/uci481/preflight.log`).

## Preflight observations (fit/donor/val only, 60 files)
- Loaded 60/60 allowed files; all have 10-token header; SHA-256 each in
  `preflight_report.json`.
- **B1 fs guard FAIL:** median Δt = 1.0 ms in 60/60 files (implied ~1000 Hz);
  `|Δt−median|<=1 ms` fraction 0.9859–0.9987 (required median [4.9,5.1] ms).
- **B2 parse FAIL:** `34/1_raw_data_10-51_07.04.16.txt` line 79766 has 9
  columns (missing class); all other 59 files parse cleanly (classes 0..6,
  finite, integer, non-decreasing time).
- **B3 run lengths:** label 1 118 runs median 1721.5 ms (1135–4082); label 2
  118 runs median 1738.5 ms (1118–2431); ~2 runs/class/file (A4 assumed ~3 s).
  Diagnostic 100 Hz availability projection: fit ≈125/122, donor ≈40/43,
  val ≈43/46 (class 1/2) vs caps 108/36/36; not frozen.
- Steps 6–9 not run: no window build, no model fit, no val cards, no policy
  diagnostic, no TEST read. Gate recorded FAIL/STOP (structural preflight);
  val metrics N/A.

## Artifacts
`pool_transport_wrapper.py`, `run_protocol.py`, `test_uci481_guards.py`,
`config.json`, `preflight_report.json`, `REPORT.md`, `BLOCKERS.md`,
`LOCK_DRAFT.json`, `RUN_LOG.md`. Lock is DRAFT only
(`test_burn_authorized=false`).

---

## Follow-up: pre-freeze Amendments 1–3 + amended TRAIN-only preflight (2026-12-25)

Input protocol updated: `artifacts/external_uci481_protocol_2026_12_26/PROTOCOL_DRAFT.md`
now includes §9 Amendments 1–3 (pre-freeze; prior STOP retained in
`prior_stop_report.json` / `REPORT_prior_stop.md` / `BLOCKERS_prior_stop.md`).
SHA-256 now `794f929e…82a4aa`. Split manifest unchanged. TEST never read.

- Amended guard/unit tests: `PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python
  artifacts/external_uci481_2026_12_26/test_uci481_guards.py` → **13/13 PASS**
  (`/tmp/opencode/uci481/guard_tests_amended.log`).
- Amended preflight: `PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python
  artifacts/external_uci481_2026_12_26/run_protocol.py` → **53.12 s**,
  `status=TRAIN_PREFLIGHT_GATE_FAIL`,
  `decision=STOP (pre-TEST, TEST unread, dataset unburned, no retry/re-split)`,
  `test_read=False`, `fs_guard=True` (60/60; median Δt 1.0 ms), `parse_guard=True`
  (0 hard violations; 1 dropped row: `34/1_raw_data_10-51_07.04.16.txt` line
  79766, 9 cols), 0 structural blockers.
- Arms (100 Hz T=80, caps 108/36/36/36 per class): fit n=216 (avail 131/127 →
  sampled 108/108), donor n=72 (avail 40/43 → 36/36), val n=72 (avail 43/46 →
  36/36).
- Model val: ET current12 acc **0.5417** (39/72; rest 0.5556, fist 0.5278);
  logreg_flat 0.5556; permutation 0.4583; donor-bank 0.5694; donor correct
  pools 21/36 rest, 20/36 fist (6 distinct subjects each) → no donor-pool STOP.
- Val cards (m=8,k=4): issued **67/72 (0.9306)**; L3+^pool **35/72 = 0.4861**;
  L4+ 30; L5+ 8; transport/issued **48/67 = 0.7164**; spec/issued
  **54/67 = 0.8060**. Failure reasons: `transport_failed` 19, `delay_failed`
  22, `non_specific` 13, `full_verified` 8, `no_working_interval` 5,
  `noise_failed` 5. Pooled distinct donor subjects 3–6 (mean 4.97), 0 cards
  <=2; flip histogram 1:8,2:5,3:6,4:3,5:13,6:12,7:9,8:11.
- Fixed policy top-25% (val diagnostic, not gate): K=18, selected issued
  18/18 (coverage 0.25), 11/18 L3+^pool → precision **0.6111**; random mean
  0.4836, p95 0.6667, max 0.8333.
- No-burn gate: brief **PASS=False** (G1 val acc FAIL, G4 spec 0.8060<0.85
  FAIL; G2/G3/G5 pass); draft **PASS=False** (G1 FAIL; G4>=0.80 passes).
  **STOP; TEST unread/unburned.** No retry/tuning. `LOCK_DRAFT.json`
  updated (still DRAFT, `test_burn_authorized=false`).
- New artifacts: `val_cards.json`, updated `preflight_report.json`,
  `config.json`, `REPORT.md`, `BLOCKERS.md`, `LOCK_DRAFT.json`; retained
  prior-stop files.
