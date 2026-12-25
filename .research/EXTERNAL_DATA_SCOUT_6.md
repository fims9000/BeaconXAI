# External data scout 6 — new UCI time-series candidates (2026-12-25)

Read-only metadata/API scout. No zip/arrays loaded, no TEST opened, only this file created. Sources checked 2026-12-25: UCI search API (`/api/datasets/list?search=` for emg/eeg/vibration/sound/audio/gesture/motion/sensor/wearable/gait/posture/walking/activity/ecg/heart/stress/power/radar/ultrasonic/seismic/bearing/fault), UCI dataset API + pages for ids 283, 286, 245, 427, 552, 561, 604, 760, 1128, 213, 278, 264, 457, 465, 405, 402; DOI resolver. **VERIFIED** = API+page+DOI resolve+license read; **PARTIAL** = fs/counts/arrays not reconfirmed from data. Repo grep (excl. `.git/.venv`) for names/DOIs/ids: 0 hits; not in burned/audit/108-key screens. New vs scouts 1–4 (prior checks: UCI 481/256/196/250/302/506/287/313/388/240, PhysioNet/MONSTER).

## (1) Source matrix

| Candidate (UCI id) | DOI; license | Subjects/records; channels→derived; fs; T; size | Classes | Status |
|---|---|---|---|---|
| **ADL Wrist Accelerometer (283)** | 10.24432/C5PC99; CC BY 4.0 | 16 volunteers (`f1–f5,m1–m11`); 14 ADLs; 3-axis wrist accel → 1 axis/magnitude; 983 files, 1.3 MB zip; fs only in MANUAL.TXT (secondary: 32 Hz; unverified) | 14 → frozen subset 2–6 | **VERIFIED metadata / PARTIAL** |
| **Multivariate Gait Data (760)** | 10.24432/C5861T; CC BY 4.0 | 10 subjects ×3 conditions ×10 reps ×2 legs ×3 joints; 6 angle channels → pick one; **T=101 exact**; 181,800 long-format rows, CSV | 3 (unbraced/knee brace/ankle brace) | **VERIFIED metadata / PARTIAL** |
| **Daphnet Freezing of Gait (245)** | 10.24432/C56K78; CC BY 4.0 | 10 PD subjects (`S01–S10`), ≈17–20 record files, 20.5 MB; 9 accel channels + annotation → 1 axis; 64 Hz (literature, not on page); T=128=2 s segmentable | 3 codes → 0 excluded, binary freeze 1 vs 2 | **VERIFIED metadata / PARTIAL** |
| EMG Lower Limb (278) | 10.24432/C5ZW3P; CC BY 4.0 | 22 subjects, 3 exercises, 4 sEMG+goniometer → 1 EMG; 1000 Hz; 13.8 MB `.rar`; 132 instances (file structure unclear) | 3 (sit/stand/walk) | **VERIFIED metadata / PARTIAL; format blocker** |
| RecGym (1128) | 10.24432/C5PW4K; CC BY 4.0 | 10 volunteers, 12 workouts, 20 Hz, 453 MB CSV, 4.4M rows; no subject-ID column in variables table | 12 | **VERIFIED / subject-split BLOCKED** |
| EEG SSVEP (457) | 10.24432/C5DW3Q; CC BY 4.0 | 30 subjects, 14 EEG channels, 9200 rows, ~2 MB/file; derived O1/O2; T/file unclear | tests, not clean class labels | **PARTIAL / weak labels + EEG family** |

Rejected: 213 (4 subjects <5); 286 (22-class identity, not activity); 427 (sparse/noisy); 264 (no subject IDs); 465 (63M rows); 552/561/604 (precomputed features/tabular); 405/402/538/391 (non-series/tiny).

## (2) Already known

All are established CC BY 4.0 UCI benchmarks; finding them extends our external test pool, not a benchmark contribution. UCI HAR/HAPT, PAMAP2, 287, 313, 481 and UCR/UEA sets are used/burned/excluded. None has an official subject-disjoint split.

## (3) Honest gap / NOT novelty

No candidate is raw univariate with an official clean split: 283/760/245/278 need declared single-channel derivation; 760/245 need our frozen subset; 283/245 need windowing. Not novelty: dataset choice, channel derivation, windowing, split, ET/logreg, gate, BEACON protocol. Residual gap: no exhaustive OpenML/UCI census; fs/counts unverified.

## (4) Top 0–3 (estimates only; no model run)

1. **UCI 283 ADL wrist — best fit.** 16 subjects, 983 short files, strong gross-activity contrast (walk/stairs vs sit/eat/brush teeth), 1.3 MB. Freeze 2–6 activities (e.g., walk, climb_stairs, descend_stairs, sitdown_chair, standup_chair, eat_meat), one axis, T≈100–128; subject-disjoint split. Blockers: fs/T and label boundaries unverified; uneven per-subject/activity files; activity-family overlap with HAR/287/256 (disclose).
2. **UCI 245 Daphnet — strong signal, thinner pool.** 10 subjects, binary FoG vs walking, clear local high-frequency leg bursts; 20.5 MB. Freeze 1 axis, T=128; cap 30/class (n=60). Blockers: per-subject file counts 1–3; rare/uneven FoG; annotation-code handling must be fixed pre-load; 64 Hz unconfirmed on page; within-record correlation.
3. **UCI 760 Multivariate Gait — cleanest T, weaker contrast.** T=101 exact, 10 subjects, 300 cycles per joint/leg channel (3 classes×100), trivial CSV. Subject-disjoint 6/2/2. Blockers: brace-vs-unbraced joint-angle difference likely moderate (unmeasured); 10 reps/subject correlated; only 3 classes.
Conditional alternate: 278 (22 subjects, strong EMG, but `.rar` and unreadable structure). 1128 excluded pending subject IDs.

## (5) Limits / next step

Metadata-only: fs, class counts, label purity, separation not recomputed; no TEST read. Next: coordinator picks one (prefer 283), freezes subset/channel/window/split and a TRAIN accuracy gate before download, preflights TRAIN only, adds any opened TEST to `burned_tests.md`.
