# TRAIN-only preflight report — UCI 481 EMG Data for Gestures (rest vs fist)

**Status: STOP at preflight (structural blockers). TEST never opened; dataset
remains unburned. No model fit; no val cards; no-burn gate FAIL/STOP
(evaluated as structural STOP, not a val metric failure).**

Protocol: `artifacts/external_uci481_protocol_2026_12_26/PROTOCOL_DRAFT.md`
(DRAFT, not frozen). Output directory (only repo writes):
`artifacts/external_uci481_2026_12_26/`. No edits to `frozen/`, `.research/`,
`beaconxai/explainer.py`, or the protocol directory; no `aeon`; no commit.
Zip/API/page cache is outside the repo in `/tmp/opencode/uci481/`.

## 1. Bottom line

Preflight step 1–5 ran on metadata + README + the 60 allowed fit/donor/val
files (no TEST member decompressed/opened/parsed). Two hard §2 STOP rules
failed, plus a run-length assumption mismatch:

| id | finding | protocol rule | result |
|---|---|---|---|
| B1 | **median Δt = 1.0 ms (~1000 Hz) in all 60/60 allowed files**, not ~5 ms (~200 Hz) | §2 step 5 / A2 (`median Δt in [4.9,5.1] ms`, >=99% within 1 ms, else STOP; no fs guessing) | **STOP** |
| B2 | **subject `34` series `1` line 79766 has 9 columns** (missing class) instead of 10 | §2 step 4 (`require 10 numeric columns … any violation -> STOP`) | **STOP** |
| B3 | label 1/2 runs are ~1.7 s median (range ~1.1–4.1 s / 1.1–2.4 s), ~2 runs/file, not ~3 s / 3 windows per run | A4 (unverified assumption; not an independent STOP) | amend before lock |

Consequently steps 6–9 (100 Hz window build, availability, fit, val cards,
G1–G5, val policy diagnostic) were **not executed** under the draft protocol.
No alternate resampling factor or malformed-row repair was applied: both would
be protocol changes requiring a human-approved amendment/refreeze before any
lock. Val accuracy, L3+^pool, transport/spec, issued fraction, failure reasons,
and fixed-policy top-25% are **not computed** (N/A).

## 2. Dataset identity and layout (metadata + names only for TEST)

- UCI id 481 “EMG Data for Gestures”, DOI `10.24432/C5ZP5C`, creators
  N. Krilova, I. Kastalskiy, V. Kazantsev, V.A. Makarov, S. Lobov (2018;
  last updated 2024-04-13). API `license` is `null`; dataset page carries
  **CC BY 4.0** (`creativecommons.org/licenses/by/4.0`) and DOI. Attribution
  required.
- Zip URL: `https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip`
  downloaded to `/tmp/opencode/uci481/uci481.zip`; **17,699,840 bytes**,
  SHA-256 `e82247b6478e5a1c5ad621c1f2cc1bb878547c51f01f4e6226abb2a4819ce4ee`.
  No URL switch/mirror.
- Central directory (names only): **110 entries** = 37 directory entries
  (root + `01/`..`36/`) + **73 file members** = 36 subject folders × 2 files
  (`1_raw_data_*.txt`, `2_raw_data_*.txt`) + `README.txt`. No `__MACOSX` /
  `.DS_Store`; no unexpected files. Structure check PASS.
- README confirms 10 headers: `time`, `channel1..8`, `class`; ms time; classes
  0 unmarked, 1 rest, 2 fist, 3 flexion, 4 extension, 5 radial, 6 ulnar,
  7 extended palm. Every loaded file has a header line (10 tokens); 10 columns
  required per row.
- TEST subjects `{04,10,11,26,30,33}` appear only as central-directory names
  (2 files each); their contents were never read.

## 3. Split (recomputed from IDs only; verified)

Salt `2026122602`; sorted `sha256("2026122602|"+id)` ranks 0–17 fit, 18–23
donor, 24–29 val, 30–35 TEST. Recomputed arms exactly match
`subject_split_manifest.json`; disjoint, union = `01..36`:

- fit (18): 02, 03, 07, 08, 12, 13, 14, 15, 18, 19, 25, 27, 28, 29, 31, 34, 35, 36
- donor (6): 05, 09, 21, 22, 24, 32
- val (6): 01, 06, 16, 17, 20, 23
- **TEST (6, unread)**: 04, 10, 11, 26, 30, 33

## 4. Preflight findings detail

### B1 — sampling rate mismatch (hard STOP)
All 60 allowed files (fit/donor/val × 2 series) have median Δt **1.0 ms**
(implied ~1000 Hz), with `dt` values mostly 1 ms and 2–4 ms gaps; fraction
`|Δt − median| <= 1.0 ms` ranges 0.9859–0.9987 (>=0.99 only in some files,
irrelevant because median is outside [4.9,5.1] ms). The protocol's frozen
preprocessing assumes 200 Hz raw (`linear interp to 200 Hz grid → resample_poly
up=1/down=2 → 100 Hz`); with ~1000 Hz raw that path is invalid and forbidden
(`no fs guessing, no alternate resampling factor`). A protocol amendment must
fix the sampling/resampling rule (e.g., measured ~1000 Hz uniform resampling
with `resample_poly(up=1, down=10)` to 100 Hz, anti-alias 50 Hz) and re-sign
before lock. No such resampling was run here.

### B2 — malformed row (hard STOP)
`EMG_data_for_gestures-master/34/1_raw_data_10-51_07.04.16.txt` (fit arm,
subject 34 series 1) at file line 79766 has **9 columns**:
`97144  -2e-05 -3e-05 -3e-05 -2e-05 -2e-05 0 0 -1e-05` (class missing).
This is the only parse violation among all 60 loaded files (other 59 parse
cleanly: 10 numeric columns, finite channels, integer class 0..6, monotonic
time). Protocol §2 step 4 requires STOP on any parse violation. An amendment
must decide explicitly: permanent STOP on subject 34/1, or a pre-declared,
signal-blind handling rule (e.g., drop exactly that row and record the file
SHA) before any further processing.

### B3 — run length / availability projection (assumption mismatch)
Raw time-column label runs among clean files: class 1 (rest) 118 runs, median
~1721.5 ms (range 1135–4082 ms); class 2 (fist) 118 runs, median ~1738.5 ms
(range 1118–2431 ms); ~2 runs per class per file. This contradicts A4 (~3 s
runs → 3 T=80 windows/run at 100 Hz). Projection only (not frozen/sampled
windows, no alternate resampling executed): if an amendment resampled to
100 Hz, floor(duration/800 ms) windows/run gives available counts
fit ≈ 125/122, donor ≈ 40/43, val ≈ 43/46 (class 1/2) vs caps 108/36/36.
Caps still appear reachable (donor/val margin is thin: 40/43 vs 36), but
exact availability/donor eligibility must be recomputed and frozen after the
amendment; expected n=216/72/72 is not confirmed under the draft protocol.

### Omitted numeric seed_arm in draft
§1.4 specifies `rng = default_rng(seed_arm + g)` but does not print
`seed_arm` values. Runner records assumed `fit=2026122603, donor=2026122604,
val=2026122605, TEST=2026122606` (sequence between split salt 2026122602 and
case base 2026122607) in `config.json`; amend explicitly before lock.

## 5. No-burn gate (val) — not evaluated

Not reached because of structural STOP. Under the coordinator-brief thresholds
(acc>=0.75, L3+^pool>=0.35, transport/issued>=0.50, spec/issued>=0.85,
issued>=20 and frac>=0.50) and the stricter draft thresholds (transport>=0.65,
spec>=0.80) the gate result is **FAIL/STOP** by preflight rule: no val metrics
computed; no model fit; no TEST read and no TEST burn.

| quantity | value |
|---|---|
| val acc | N/A (preflight STOP) |
| issued / issued fraction | N/A |
| L3+^pool | N/A |
| L4+^pool / L5+^pool | N/A |
| transport among issued | N/A |
| specificity among issued | N/A |
| failure reasons | N/A |
| fixed-policy top-25% (precision/coverage/random control) | N/A |
| gate PASS/FAIL | **FAIL/STOP** (structural preflight STOP) |

## 6. Model / wrapper / config readiness

`extra_trees_current12`, F4 standard T=80 `BeaconConfig`, fixed policy
(`margin_top1_top2_before` desc, unissued `-inf`, K=ceil(0.25n)), and pooled
wrapper (`m=8`, `k=4`, SHA `adf0d511…21f61`) are implemented and unit-tested
synthetically in `run_protocol.py`; the real pipeline was not fit or scored
because preflight stopped. The wrapper copy matches the PTB-XL locked SHA
exactly. `pool_transport_wrapper.py`, `run_protocol.py`,
`test_uci481_guards.py` hashes are in `LOCK_DRAFT.json`.

## 7. Verification and reproduction

- Guard/unit tests: `PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python
  artifacts/external_uci481_2026_12_26/test_uci481_guards.py` →
  **13/13 PASS** (includes real-preflight STOP regression, TEST guard raises
  before any read, split hash, central-directory name-only structure,
  parser/fs guard, windows inside labels, sampling caps/determinism,
  unissued=`-inf` policy tests, config/feature/wrapper checks).
- Preflight: `PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python
  artifacts/external_uci481_2026_12_26/run_protocol.py` → `status=
  STOP_PREFLIGHT_STRUCTURAL`, `test_read=False`, 6.21 s, 3 blockers.
- Files: `pool_transport_wrapper.py`, `run_protocol.py`,
  `test_uci481_guards.py`, `config.json`, `preflight_report.json` (full
  per-file diagnostics), `REPORT.md`, `BLOCKERS.md`, `LOCK_DRAFT.json`,
  `RUN_LOG.md`.

## 8. Required next step before any lock/TEST

Human decision on a protocol amendment (and new manifest/lock): (1) correct
sampling-rate guard + resampling for ~1000 Hz raw to 100 Hz, (2) malformed-row
policy for subject 34/1, (3) corrected run-length/window availability and
explicit `seed_arm` numbers, (4) then rerun preflight; gate PASS -> freeze
config/SHA + human sign-off + one-shot TEST burn row before any TEST read.
TEST remains unread/unburned.
