# RUN_LOG — UCI 283 TRAIN-only preflight (2026-12-26 protocol draft)

## Environment
- Repo: `/home/lebedeffson/Code/BeaconXAI`; venv `.venv`; numpy 2.3.5; scikit-learn 1.8.0; pytest 9.2.0.
- No `aeon` import. No GPU. No commit.
- Files written ONLY under `artifacts/external_uci283_2026_12_26/`.
  `frozen/`, `.research/`, `beaconxai/explainer.py` untouched.

## Data acquisition (exact command / URL)
- Coordinator instructed downloading the ~1.3MB zip (it contains TEST members).
  Command:
  `mkdir -p /tmp/opencode/uci283 && cd /tmp/opencode/uci283 && curl -sSL -o uci283.zip 'https://archive.ics.uci.edu/static/public/283/dataset+for+adl+recognition+with+wrist+worn+accelerometer.zip'`
- File: `/tmp/opencode/uci283/uci283.zip`, 1,346,107 bytes,
  SHA-256 `5d020e0d1e1011d634f3b79db81e095915c9aee18f8fe116fe3ae203bb46dceb`.
- 1,004 zip entries (983 non-directory: 979 data `.txt`, README.txt, MANUAL.txt,
  2 `.m` scripts).
- HARD RULE handling: the full zip was saved to `/tmp/opencode` as instructed,
  but **no TEST member was extracted, opened, read, hashed or parsed**. Only
  central-directory names/sizes, `README.txt`/`MANUAL.txt` documentation, and
  canonical non-MODEL selected-activity files for fit/donor/val volunteers were
  read in memory via `zipfile.ZipFile.read` after guard checks. No member files
  were extracted to disk. Guard tests assert rejection before `read`.

## FS verification (STOP check)
- `MANUAL.txt` §3: "Output data rate:  32 Hz" (also "Location: right wrist",
  tri-axial accelerometer). `README.txt` has no Hz statements. All Hz tokens in
  MANUAL = [32.0]. Signal files are 3 coded numeric columns (tab-separated,
  integers 0..63), no header/time column. => fs=32 Hz verified.

## Layout inspection (names/metadata only; no TEST content)
- Folder layout: `HMP_Dataset/<Folder>/Accelerometer-<START_TIME>-<activity>-<volunteer>.txt`.
- 21 activity folders = 14 canonical + 7 `*_MODEL` folders (140 MODEL files).
- Selected activities actually present:
  ambulation `{walk, climb_stairs, descend_stairs}` vs sedentary
  `{sitdown_chair, standup_chair, eat_meat}`.
- **Structural deviation:** `Walk_MODEL` has 11 files with non-documented
  volunteer tokens carrying `_N` suffix (`f1_1..f1_5, f3_1, f3_2, m1_1, m1_2,
  m2_1, m2_2`), outside the 16 known IDs; strict filename parsing STOP.
  MODEL folders/files are also not accounted for in protocol metadata assumptions
  (protocol says 16 volunteers x 14 activities, 983 files/instances; actual
  983 non-dir members include 140 MODEL files and 4 docs/scripts).
- Because of the strict STOP, MODEL files and unknown-token files were never read.

## Split verification (hash rule re-applied to 16 known volunteer IDs)
- Salt `2026122604:uci283:`; ranked by sha256(salt+id) ascending.
- fit = `['f2','f3','f4','m1','m10','m11','m2','m7']`
- donor = `['f5','m4','m6']`
- val = `['m8','m9']`
- TEST (never read) = `['f1','m3','m5']`
- Arm subject hashes match protocol table exactly (`matches_protocol_expected=True`);
  pairwise disjoint; partition covers all 16 IDs.

## Guard evidence
- Loaded volunteers = fit/donor/val only (12); TEST volunteers never read = True.
- Read members = 218 canonical non-MODEL selected-activity files of fit/donor/val
  (fits counts below); zero unknown-token/MODEL/TEST members read.
- Guard tests: `.venv/bin/python -m pytest artifacts/external_uci283_2026_12_26/test_uci283_guard.py -q`
  => `6 passed in 0.08s`.

## Preflight command
`.venv/bin/python artifacts/external_uci283_2026_12_26/run_preflight.py --guard-tests-result "6 passed in 0.08s"`

## Counts (magnitude via MANUAL §4.2 coded->real g; per-file z-score; T=80 non-overlap)
All 218 read files had >=80 samples (min 125), 3 finite numeric columns,
coded integers in 0..63; no file <80 samples, no degenerate std files.
Windows computed as floor(N/80) per file with per-file z-score over full file
(z-score computed on full file magnitude, then non-overlapping windows, remainder dropped).

| arm | files c0 | files c1 | windows c0 | windows c1 | subj c0 | subj c1 |
|---|---|---|---|---|---|---|
| fit | 97 | 79 | 252 | 605 | 5 | 5 |
| donor | 2 | 32 | 5 | 231 | 1 | 2 |
| val | 8 | 0 | 18 | 0 | 2 | 0 |

- Sampled caps would be fit min(300, avail)/class, donor min(60,avail)/class
  (class0=5, class1=60), val min(60,avail)/class (class0=18, class1=0);
  sampling not used because abort triggered first.

## Abort reasons (protocol §2.5) — STOP before model/cards/policy
- `ARM_LT5_WINDOWS_CLASS1_VAL`: val class 1 (ambulation) has 0 files/windows (<5).
  Both val subjects m8,m9 have only sitdown_chair/standup_chair files.
- `DONOR_LT10_WINDOWS_CLASS0`: donor class 0 has 5 windows (<10).
- `DONOR_LT2_SUBJECTS_CLASS0`: only m4 contributes class 0 (1 subject <2).
- `DONOR_LT3_FILES_CLASS0`: only 2 files (<3) (m4 sitdown_chair + standup_chair).
- `DONOR_POOL_CANNOT_SUPPLY_M8_GE2SUBJ_CLASS0`: 5 windows from 1 subject cannot
  supply m=8 held-out donors from >=2 donor subjects.
- Structural: `STRICT_FILENAME_LAYOUT_DEVIATION` (see layout above).
- Robustness: including `*_MODEL` files does not fix any abort (val class1 still 0;
  donor class0 still 5 windows / 1 subject / 2 files).

## Gate and downstream metrics
- No-burn gate: **FAIL / STOP (aborted pre-model)**.
- val accuracy = N/A (not evaluated); L3+^pool = N/A; issued = N/A;
  transport = N/A; specificity = N/A; fixed margin top-25 policy = N/A.
- Model `extra_trees_current12`, BEACON cards, pooled transport v2, policy, and
  TEST were NOT run due protocol STOP. No lock, no config_locked.json, no burn
  manifest / burn-log append, no TEST fetch.

## Artifacts (all in artifacts/external_uci283_2026_12_26/)
- `uci283_io.py`, `run_preflight.py`, `test_uci283_guard.py`
- `report.json` (alias `preflight_report.json`), `counts.json`, `data_manifest.json`
  (read-file SHA-256 list + fingerprints; TEST members metadata only, read=false)
- `LOCK_MANIFEST.json` (DRAFT_PRE_LOCK_BLOCKED_STOP; lock_authorized=false)
- `TRAIN_PREFLIGHT_REPORT.md`, `BLOCKERS.md`, `RUN_LOG.md`

## Status
- TRAIN-only preflight STOPPED honestly at structural/data abort stage.
- TEST subjects `{f1,m3,m5}` unread. No commit. No re-split rescue.
