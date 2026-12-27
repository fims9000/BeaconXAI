# External data scout 9 — new UCI candidates, non-HAR domains (2026-12-27)

Read-only metadata/API scout; no arrays/TEST loaded; only this file written. Checked 2026-12-27: UCI search API, pages/API for ids 755,578,730,362,846,1202,1081,1134,348,344,273,301,507; DOI resolver; repo grep excl. `.git/.venv/EXTERNAL_DATA_SCOUT*`. **VERIFIED** = API+page+license+DOI resolve; **PARTIAL** = arrays, fs, counts, purity, signal separation not recomputed.

## (1) Source matrix

| Candidate (UCI id) | DOI; license; size; grep | Records/subjects; derived; fs; T | Classes; signal | Status |
|---|---|---|---|---|
| **Cooler-fan accelerometer (846)** | 10.24432/C5Q61V; CC BY 4.0; 3.6 MB CSV (zip 0.77 MB); 0 hits | 51 records = 3 configs ×17 speeds (20–100% step 5); 3000 rows/record; 3-axis→1; 50 Hz (20 ms); **T=80–300**=1.6–6 s | 3 configs (red/blue/green), 17 records/class; local vibration amplitude/pattern; no subject IDs | **VERIFIED metadata / PARTIAL** |
| **Home-activity gas sensors (362)** | 10.24432/C5BS4F; CC BY 4.0; 27.8 MB; 0 hits | 100 snippets (ids 1–100; 36 wine/33 banana/31 background), 919,438 points (~9.2k/snippet; 7 min–2 h, mean 42 min; ~3–5 Hz inferred, page omits fs); 8 MOX+T/H→1; **T=80–300**≈20–75 s | 3 (background/wine/banana); stimulus-specific resistance; no subject ID, record ID+date | **VERIFIED metadata / PARTIAL fs** |
| **Physical Therapy Exercises (730)** | 10.24432/C5JK60; CC BY 4.0; 441 files, 45.7 MB; 0 hits | 5 subjects (`s1–s5`), 8 exercises×3 execution types×reps; 5 IMU units (9 axes)→1; 25 Hz; T≈300 segmentable | 8 exercises or 3 execution types; strong for exercise type; 5 subjects thin | **VERIFIED metadata / PARTIAL** |
| Gas array low-concentration (1081) | 10.24432/C5CK6F; CC BY 4.0; 5 MB; 0 hits | 90 samples = 6 gases×3 concentrations×5 reps; 10 sensors×900 points; 1 Hz; T=900 | 6 gases; below detection limit → weak signal; 15/gas | **VERIFIED / weak** |
| HLS-CMDS heart/lung (1202) | 10.1109/IEEEDATA.2025.3566012; CC BY 4.0; 35.9 MB; 0 hits | 535 manikin WAVs, 15 s @22,050 Hz; 50 heart/50 lung/145 mixed; audio; T=80–300 needs extreme resampling | heart/lung/mixed; no human subjects | **VERIFIED / T mismatch** |
| Accelerometer Gyro Mobile Phone (755) | 10.3390/s22176513; CC BY 4.0; 2 MB; 0 hits | 31,991 rows, IMU cols; standing vs walking; **no subject/record ID column** | 2 classes; subject split impossible | **VERIFIED / reject** |

Rejected/blocked: **578 IM-AccGyro** (page/DOI exist, data file 404 “Download 0 Bytes”, subject IDs unstated); **507 WISDM** already used in repo (`DATA_PREPARATION.md`); **301** precomputed 26 features; **273** 6 subjects + HAR overlap; **348** 314 tiny RSS sequences (58 KB); **344** 43.9M rows/741 MB, HAR overlap; **1134 BEED** 16-ch EEG family; **282/392** feature tables.

## (2) Already known

All are established UCI benchmarks; finding them extends the external-test pool, not a benchmark contribution. None has an official subject/record-disjoint split; ours must be frozen pre-TEST. 846 and 362 are fresh domains (vibration, chemical sensing), 0 repo/burned hits.

## (3) Honest gap / NOT novelty

No candidate is raw univariate with many human subjects and official clean split: 846 is record-level (3 configs×17 speeds); 362 record-level (100 inductions, day/drift confounding); 730 has 5 subjects; 1081 low-signal. Not novelty: dataset choice, axis derivation, windowing, record-disjoint split, ET/logreg, gate/policy, BEACON protocol

## (4) Top 0–3 (estimates; no model run)

1. **UCI 846 vibration — best fit.** 51 records, 3 balanced classes, 3000 points/record @50 Hz, T=300 (6 s), 0.77 MB, strong local vibration contrast. Freeze one axis; split by **speed** (11/3/3 speeds → 33/9/9 records) to avoid leakage; check speed confound. Blockers: no subject IDs, 3 classes, signal unmeasured.
2. **UCI 362 gas — conditional.** 100 record IDs, 3 classes (36/33/31), T=80–300, fresh chemical domain, 27.8 MB. Freeze one MOX sensor; split by record/date block to avoid same-day leakage. Blockers: fs unstated (~3–5 Hz inferred), drift/date confound, labels span transitions, contrast unmeasured.
3. **UCI 730 physical therapy — weak.** 5 subject IDs, 441 trial files, 25 Hz, 8 exercises×3 execution types, T≈300. Blockers: 5 subjects thin, HAR overlap, signal unmeasured.

## (5) Limits / next step

Metadata-only: 362 fs, per-class window counts, drift/separation not recomputed; no TEST read. Scope: targeted UCI search/pages/DOI; OpenML/HF/TSML/Zenodo/OSF/Kaggle covered in scouts 1–2, not re-crawled (no “first/never” claim). Next: coordinator picks at most one (prefer 846), freezes channel/window/speed-block split and TRAIN accuracy gate before download, preflights TRAIN only, records any TEST opening in `artifacts/burned_tests.md`.
