# BLOCKERS — UCI 481 TRAIN-only preflight

Status: **STOP (pre-TEST, TEST unread, dataset unburned, no retry/re-split)**.
No TEST member (`04,10,11,26,30,33`) was decompressed/opened/parsed. Only
central-directory names, README.txt, and the 60 fit/donor/val files + API/page
metadata were read. No `aeon`; no edits outside
`artifacts/external_uci481_2026_12_26/` (plus `/tmp/opencode/uci481/` cache);
no commit.

## B1 — sampling rate mismatch (hard STOP, §2 step 5 / A2)

- Expected by draft: median Δt in `[4.9, 5.1] ms` (~200 Hz).
- Observed in all **60/60** allowed files: median Δt = **1.0 ms** (implied
  ~1000 Hz); `|Δt − median| <= 1.0 ms` fraction 0.9859–0.9987 (1 ms ticks with
  2–4 ms gaps); time span ~49–81 s per file at ~47–79k rows.
- Draft forbids fs guessing / alternate resampling factor. The frozen
  200→200Hz-grid→100Hz path is therefore not valid.
- Required: human-approved protocol amendment fixing the fs guard and
  resampling for ~1000 Hz raw → 100 Hz (e.g., uniform grid at measured
  1000 Hz then `resample_poly(up=1, down=10)`), plus re-freeze/re-sign.
  No alternate resampling was executed in this preflight.

## B2 — malformed row (hard STOP, §2 step 4)

- File: `EMG_data_for_gestures-master/34/1_raw_data_10-51_07.04.16.txt`
  (fit arm, subject 34, series 1), file line **79766**, **9 columns**
  (missing `class`): `97144 -2e-05 -3e-05 -3e-05 -2e-05 -2e-05 0 0 -1e-05`.
- All other 59 allowed files parse with 10 numeric columns, finite channels,
  integer class 0..6, non-decreasing ms time.
- Required: human decision — either STOP subject 34 permanently, or a
  pre-declared signal-blind row-handling rule recorded with file SHA before
  any window build. Cannot silently repair/guess the label.

## B3 — run-length / window-availability mismatch (A4; amend before lock)

- Raw label runs (clean files): class 1 (rest) 118 runs, median 1721.5 ms
  (range 1135–4082); class 2 (fist) 118 runs, median 1738.5 ms (range
  1118–2431); ~2 runs per class per file.
- Draft A4 assumes ~3 s runs → 3 T=80 windows/run at 100 Hz; observed is
  closer to ~1.7 s median (~2 windows/run after proper 100 Hz resampling).
- Diagnostic projection only (not frozen/sampled): estimated 100 Hz available
  windows fit ≈125/122, donor ≈40/43, val ≈43/46 (class 1/2) vs caps
  108/36/36 — caps appear reachable but donor/val margin is thin and must be
  recomputed exactly after the fs amendment. Expected n=216/72/72 is not
  confirmed under the draft.
- Also: draft §1.4 omits numeric `seed_arm` values (runner assumed
  2026122603–2026122606); state them explicitly in the amendment.

## Current decision

No-burn gate (val) **not evaluated**; recorded as **FAIL/STOP** by structural
preflight rule. Val acc, issued, L3+^pool, transport/spec, failure reasons,
fixed-policy top-25% = N/A. TEST remains unread/unburned; any amendment needs
human sign-off and a fresh SHA lock before TEST.
