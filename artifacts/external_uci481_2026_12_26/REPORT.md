# TRAIN-only preflight report — UCI 481 EMG Data for Gestures (rest vs fist)

**Status: preflight completed after pre-freeze Amendments 1–3; no-burn gate
FAIL → STOP (pre-TEST). TEST subjects `{04,10,11,26,30,33}` never opened;
dataset remains unburned; no commit; no `aeon`; no edits to frozen/,
.research/, or `beaconxai/explainer.py`.**

Protocol: `artifacts/external_uci481_protocol_2026_12_26/PROTOCOL_DRAFT.md`
(DRAFT; §9 Amendments 1–3 appended pre-freeze). Prior structural STOP is
retained verbatim in `prior_stop_report.json`, `REPORT_prior_stop.md`,
`BLOCKERS_prior_stop.md` (and referenced in `preflight_report.json`).
Output dir (only repo writes besides the authorized protocol-draft amendment):
`artifacts/external_uci481_2026_12_26/`. Cache: `/tmp/opencode/uci481/`.

## 1. Bottom line

**No-burn gate FAIL** (pre-TEST STOP; val metrics below):

| gate | threshold (brief) | val | brief | draft threshold | draft |
|---|---:|---:|---|---:|---|
| G1 val acc | >=0.75 | **0.5417** (39/72) | **FAIL** | >=0.75 | **FAIL** |
| G2 L3+^pool | >=0.35 | **0.4861** (35/72) | PASS | >=0.35 | PASS |
| G3 transport/issued | >=0.50 | **0.7164** (48/67) | PASS | >=0.65 | PASS |
| G4 spec/issued | >=0.85 | **0.8060** (54/67) | **FAIL** | >=0.80 | PASS |
| G5 issued | >=20 and >=0.50 | 67 (0.9306) | PASS | same | PASS |

**Gate brief PASS=False; draft-protocol PASS=False (G1 fails both; brief G4
also fails).** STOP: TEST never read; no TEST burn; no retry/re-split.

## 2. Pre-freeze Amendments 1–3 (documented in protocol §9)

- **Amendment 1 (fs 1000→100 Hz):** all 60 allowed files have median Δt =
  1.0 ms (~1000 Hz; fraction within 1 ms 0.9859–0.9987). fs guard amended to
  median Δt in [0.9, 1.1] ms and >=95% within 1 ms; resampling is linear
  interpolation onto uniform 1000 Hz grid (`t0+1ms*k`) then
  `resample_poly(up=1, down=10)` → 100 Hz; labels forward-filled on the
  100 Hz grid; T=80 (0.8 s). All 60/60 pass amended fs guard.
- **Amendment 2 (run/window rule):** runs of class 1/2 with `L>=80` at 100 Hz
  accept `floor(L/80)` non-overlapping T=80 windows from run start (multiple
  windows/run allowed; tail dropped). Subject split and caps max values
  unchanged (fit 108, donor 36, val 36, TEST 36 per class). Explicit
  `seed_arm` recorded: fit 2026122603, donor 2026122604, val 2026122605,
  TEST 2026122606 (clarifies omitted numeric values in §1.4).
- **Amendment 3 (malformed line):** drop lines not parseable as exactly 10
  numeric columns, count/disclose per file, do not drop subject; retain hard
  checks (finite channels, class 0..7, monotonic time); identical at TEST.
  Observed: 1 dropped line — `34/1_raw_data_10-51_07.04.16.txt` line 79766
  (9 columns, missing class); 0 hard parse violations in 60 files.

## 3. Dataset / layout / split (unchanged)

- UCI id 481, DOI `10.24432/C5ZP5C`, page license CC BY 4.0 (API null);
  creators Krilova et al. (2018). Zip 17,699,840 bytes, SHA-256
  `e82247b6…19ce4ee`.
- Central directory: 110 entries = 37 dirs + 73 files: `01..36` × 2
  `{1,2}_raw_data_*.txt` + README. 60 fit/donor/val files loaded; TEST names
  listed only by central-directory metadata (never opened/parsed).
- Split re-verified from salt `2026122602` and matches manifest: fit 18
  (`02,03,07,08,12,13,14,15,18,19,25,27,28,29,31,34,35,36`), donor 6
  (`05,09,21,22,24,32`), val 6 (`01,06,16,17,20,23`), TEST 6
  (`04,10,11,26,30,33`, unread).

## 4. Windows / arms (100 Hz, T=80)

Amended run rule gives actual availability (rest/fist) and sampled counts:
- fit: available 131/127 per class → sampled **108/108 = 216**
- donor: available 40/43 → sampled **36/36 = 72**
- val: available 43/46 → sampled **36/36 = 72**
All class combinations >=5; donor per class >=10 and >=2 donor subjects.
Excluded flatline windows: 0. Donor bank 72 windows across 6 donor subjects;
donor records = subject ID.

## 5. Model (fit arm only) and controls (val only)

- `extra_trees_current12` = `FeatureExtraTrees(300, seed=20261219)` on
  `time_series_window_features(x, n_fft_bands=4)` (12 features; 3 constant
  after z-score).
- **val accuracy 0.5417** (39/72); per class rest 0.5556, fist 0.5278; model
  predicted fist on 35/72 val windows.
- `logreg_flat` (standardized, C=1.0) val acc 0.5556; label-permutation val
  acc 0.4583; donor-bank acc 0.5694. Donor correct target windows: rest
  21/36, fist 20/36 (both 6 distinct donor subjects) — pooled m=8/k=4
  eligible (no donor-pool STOP).

## 6. Val cards (PooledTransportExplainer m=8, k=4; standard T=80 config)

- n=72; **issued 67/72 (0.9306)**; no_working_interval 5.
- **L3+^pool 35/72 = 0.4861**; L4+^pool 30; L5+^pool 8.
- Transport among issued **48/67 = 0.7164**; specificity among issued
  **54/67 = 0.8060**.
- Failure reasons: `transport_failed` 19, `delay_failed` 22, `non_specific`
  13, `full_verified` 8, `no_working_interval` 5, `noise_failed` 5.
- Per class L3+^pool: rest 19/36 (issued 34), fist 16/36 (issued 33).
- Donor-bank spread (issued): distinct pooled donor subjects min 3, max 6,
  mean 4.97; 0 issued cards with <=2 distinct subjects; flip-count histogram
  1:8, 2:5, 3:6, 4:3, 5:13, 6:12, 7:9, 8:11.

## 7. FIXED gate-blind policy diagnostic on val (not a gate)

Score = pre-edit `margin_top1_top2_before` if issued else `-inf`; ties by
case_index asc; K=ceil(0.25·72)=18. Selected **18/18 issued** (coverage
0.25), **11/18 L3+^pool → precision 0.6111** (criterion-2 style diagnostic
false). Random top-25% control (seed 2026122608, 10,000 draws): mean 0.4836,
p95 0.6667, max 0.8333.

## 8. Decision and next step

Decision: **STOP (pre-TEST, TEST unread, dataset unburned)** because the
frozen no-burn gate fails (G1 val acc 0.5417 < 0.75; brief G4 0.8060 < 0.85;
draft G4>=0.80 passes but G1 fails). Consistent with the draft's low EMG-
family prior; no tuning/retry/re-split attempted. `LOCK_DRAFT.json` remains
DRAFT (`test_burn_authorized=false`). A human decision is required on whether
to accept STOP as the pre-registered outcome (TEST never opened) or to
supersede the protocol with a new pre-registered design/amendment before any
TEST read; nothing in this report authorizes opening TEST.

## 9. Verification / files / reproduction

- Guard/unit tests: `PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python
  artifacts/external_uci481_2026_12_26/test_uci481_guards.py` → **13/13 PASS**.
- Preflight: `PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python
  artifacts/external_uci481_2026_12_26/run_protocol.py` → status
  `TRAIN_PREFLIGHT_GATE_FAIL`, 53.12 s, no blockers at structural stage,
  TEST unread.
- Files: `pool_transport_wrapper.py`, `run_protocol.py`,
  `test_uci481_guards.py`, `config.json`, `preflight_report.json`,
  `val_cards.json`, `REPORT.md`, `BLOCKERS.md`, `LOCK_DRAFT.json`,
  `RUN_LOG.md`, plus retained prior-stop records `prior_stop_report.json`,
  `prior_stop_config.json`, `REPORT_prior_stop.md`, `BLOCKERS_prior_stop.md`.
