# UCI 283 ADL wrist accelerometer TRAIN-only preflight report

**Outcome:** `TRAIN-only preflight STOPPED: protocol §2.5 abort rules triggered (val class1 0 windows; donor class0 2 files/5 windows/1 subject; strict filename/layout deviation); TEST unread; no lock; no re-split`
**Gate:** FAIL/STOP (aborted before model/cards/policy); TEST volunteers `['f1', 'm3', 'm5']` never opened/read.

## Verification

- Zip: 1346107 bytes, SHA-256 `5d020e0d1e1011d634f3b79db81e095915c9aee18f8fe116fe3ae203bb46dceb`
- Sampling rate: MANUAL states 'Output data rate: 32 Hz' (verified=True; all Hz tokens=[32.0]); data files are 3 coded integer columns, no header/time column.
- Split hash rule matches protocol: True
- fit=`['f2', 'f3', 'f4', 'm1', 'm2', 'm7', 'm10', 'm11']`
- donor=`['f5', 'm4', 'm6']`
- val=`['m8', 'm9']`
- TEST (never read)=`['f1', 'm3', 'm5']`
- TEST never read: True; read files=218 (canonical non-MODEL selected fit/donor/val only).

## Layout deviations (structural STOP)

- Archive non-dir members: 983 = 968 parsed data + 11 unparseable data + 2 docs/scripts.
- `*_MODEL` folders: ['Climb_stairs_MODEL', 'Drink_glass_MODEL', 'Getup_bed_MODEL', 'Pour_water_MODEL', 'Sitdown_chair_MODEL', 'Standup_chair_MODEL', 'Walk_MODEL'] (129 files).
- Noncanonical volunteer tokens outside 16 known IDs in Walk_MODEL: 11 files (e.g. `['Accelerometer-2011-05-30-08-29-07-walk-f1_1.txt', 'Accelerometer-2011-05-30-08-29-07-walk-f1_2.txt', 'Accelerometer-2011-05-30-08-29-07-walk-f1_3.txt', 'Accelerometer-2011-05-30-08-29-07-walk-f1_4.txt', 'Accelerometer-2011-05-30-08-29-07-walk-f1_5.txt']`).
- Strict filename parsing STOP; no fuzzy remap; MODEL files not read.

## Counts after T=80 windows, magnitude, per-file z-score (diagnostic)

| arm | files c0 | files c1 | win c0 | win c1 | subj c0 | subj c1 |
|---|---|---|---|---|---|---|
| fit | 97 | 79 | 252 | 605 | 5 | 5 |
| donor | 2 | 32 | 5 | 231 | 1 | 2 |
| val | 8 | 0 | 18 | 0 | 2 | 0 |

## Abort reasons

- `ARM_LT5_WINDOWS_CLASS1_VAL`: value=0 threshold=5
- `DONOR_LT10_WINDOWS_CLASS0`: value=5 threshold=10
- `DONOR_LT2_SUBJECTS_CLASS0`: value=1 threshold=2
- `DONOR_LT3_FILES_CLASS0`: value=2 threshold=3
- `DONOR_POOL_CANNOT_SUPPLY_M8_GE2SUBJ_CLASS0`: value={'windows': 5, 'subjects': 1} threshold={'m': 8, 'min_subjects': 2}

## Structural issues

- `STRICT_FILENAME_LAYOUT_DEVIATION`: {"n_model_files": 129, "model_folders": ["Climb_stairs_MODEL", "Drink_glass_MODEL", "Getup_bed_MODEL", "Pour_water_MODEL", "Sitdown_chair_MODEL", "Standup_chair_MODEL", "Walk_MODEL"], "n_unparseable_members": 11, "unparseable_reason_counts": {"unparseable filename 'Accelerometer-2011-05-30-08-29-07-walk-f1_1.txt'": 1, "unparseable filename 'Accelerometer-2011-05-30-08-29-07-walk-f1_2.txt'": 1, "unparseable filename 'Accelerometer-2011-05-30-08-29-07-walk-f1_3.txt'": 1, "unparseable filename 'Accelerometer-2011-05-30-08-29-07-walk-f1_4.txt'": 1, "unparseable filename 'Accelerometer-2011-05-30-08-29-07-walk-f1_5.txt'": 1, "unparseable filename 'Accelerometer-2011-05-30-10-29-28-walk-m1_1.txt'": 1, "unparseable filename 'Accelerometer-2011-05-30-10-29-28-walk-m1_2.txt'": 1, "unparseable filename 'Accelerometer-2011-05-30-21-44-35-walk-m2_1.txt'": 1, "unparseable filename 'Accelerometer-2011-05-30-21-44-35-walk-m2_2.txt'": 1, "unparseable filename 'Accelerometer-2012-05-30-18-30-08-walk-f3_1.txt'": 1, "unparseable filename 'Accelerometer-2012-05-30-18-30-08-walk-f3_2.txt'": 1}, "n_unparseable_selected_activity": 11, "examples_noncanonical_tokens": ["Accelerometer-2011-05-30-08-29-07-walk-f1_1.txt", "Accelerometer-2011-05-30-08-29-07-walk-f1_2.txt", "Accelerometer-2011-05-30-08-29-07-walk-f1_3.txt", "Accelerometer-2011-05-30-08-29-07-walk-f1_4.txt"], "note": "Walk_MODEL contains volunteer tokens with non-documented _N suffix (e.g. f1_1), outside the 16 known IDs; strict filename parsing STOP.  *_MODEL folders (140 files) are not accounted for in protocol metadata assumptions."}

## Downstream metrics

- Model/cards/policy NOT RUN (protocol §2.5 STOP): val accuracy, L3+^pool, issued, transport, specificity, fixed top-25 policy = N/A.
- TEST subjects were never read; no lock, no burn-log append, no commit.

## Guard tests

- Command: `.venv/bin/python -m pytest artifacts/external_uci283_2026_12_26/test_uci283_guard.py -q`
- Result: 6 passed in 0.08s

## Blockers

- STRUCTURAL/ABORT STOP at preflight data stage; protocol §2.5 abort rules triggered before model/cards/policy; no TEST read; no lock.
- Candidate split {fit f2,f3,f4,m1,m10,m11,m2,m7; donor f5,m4,m6; val m8,m9; TEST f1,m3,m5} verified by hash; no re-split allowed.
- val subjects m8,m9 have ZERO ambulation files/windows -> val class 1 <5 windows (protocol abort).
- donor class 0 (sedentary) has only m4 sitdown_chair+standup_chair: 2 files, 5 windows, 1 donor subject -> fails >=10 windows, >=2 subjects, >=3 files and pooled m=8 >=2-subject donor pool.
- Archive layout differs from protocol metadata assumptions: 140 *_MODEL files in 7 *_MODEL folders; 11 Walk_MODEL filenames carry non-documented volunteer tokens (e.g. f1_1) outside the 16 known IDs -> strict filename parsing STOP; no silent remap.
- Downstream metrics val_acc/L3+^pool/transport/specificity/issued/policy top-25 are N/A: protocol STOP occurs before model/cards.
- Protocol §2.4 omits explicit coded->real acceleration decoding; MANUAL §4.2 requires mapping coded 0..63 -> -1.5g..+1.5g before magnitude. Implemented per MANUAL for diagnostic window counts; if a re-attempt is authorized, protocol wording should state the mapping (raw coded magnitude is NOT equivalent due to additive offset).
- No final frozen protocol copy, no human lock approval, no commit, no TEST-open runner; TEST members never opened/read.
