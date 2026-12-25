# RUN_LOG — wearable-device-dataset STRESS TRAIN-only preflight

- Date: 2026-12-26 (UTC)
- Scope: DISCOVERY/preflight only; TRAIN arms fit/donor/val; **TEST unread**.
- Protocol: `artifacts/external_wearable_stress_protocol_2026_12_26/PROTOCOL_DRAFT.md`
  (read-only; not modified, not locked).
- Dataset: PhysioNet `wearable-device-dataset`, STRESS session, EDA only,
  DOI `10.13026/he0v-tf17`. URL base used:
  `https://physionet.org/files/wearable-device-dataset/1.0.0/`
  (SHA256SUMS.txt SHA-256 `9f9b292b0d2827592c328706e16c8ec1855482cb23946ca57218453247579d8c`,
  identical to 1.0.1).
- Environment: `/home/lebedeffson/Code/BeaconXAI/.venv/bin/python`
  (sklearn 1.8.0, numpy/scipy present; no aeon imported).
- Writes confined to `artifacts/external_wearable_stress_2026_12_26/`.
  No edits to `frozen/`, `.research/`, `beaconxai/explainer.py`; no commit.

## Data acquisition (TRAIN only)

Top-level metadata downloaded and SHA-256 verified against SHA256SUMS:
`README.txt`, `Data_Dictionary.csv`, `LICENSE.txt`, `Stress_Level_v1.csv`,
`Stress_Level_v2.csv`, `data_constraints.txt`, `subject-info.csv`,
`SHA256SUMS.txt`, plus `Wearable_Dataset.ipynb` (top-level metadata; used to
resolve tag convention). Stored in `data/meta/`.

Per-subject download (only 29 fit/donor/val subjects, only `EDA.csv` and
`tags.csv`; 58 files, 2,954,800 bytes; all 58 SHA-256 matched published
`SHA256SUMS.txt`):
- fit 19: S02,S03,S07,S09,S10,S11,S13,S14,S15,S16, f01,f02,f04,f08,f10,f11,f13,f15,f16
- donor 6: S05,S12,S18, f05,f09,f17
- val 4: S08,S17, f03,f07
- TEST files downloaded/listed/opened: **0** (`S01,S04,S06,f06,f12,f18` never touched)
- excluded f14 never downloaded.

## Key data/format findings

1. **Split** reproduces protocol subject sets and SHA-256 fingerprints exactly
   (`deterministic_split()` salt `2026122601:wearable_stress:`); 35 subjects,
   pairwise disjoint; f14 excluded.
2. **EDA format**: row 1 UTC datetime (`%Y-%m-%d %H:%M:%S`), row 2 fs=4.0 Hz
   for all 29; one-column microsiemens thereafter; all values finite.
3. **S02 truncation verified**: kept lines 1–6194 → 6192 data samples; line
   6195 = 0.0 equals record start, dropped head repeats record start (first 10
   values exact match). No windows lost.
4. **Tags convention deviation (blocks frozen §2.3 parser)**:
   - tags are UTC datetime strings, not numeric timestamps;
   - V1 files have 13 lines, V2 have 9 lines (protocol §2.3 expected K+1 =
     9/8 or 2K = 16/14).
   - Published top-level `Wearable_Dataset.ipynb` documents V1 12 marks /
     V2 9 tags and exact task pair indices; resolved mapping:
     - V1 pairs (0-based tag lines): Baseline (0,1), Stroop (2,3),
       First Rest (3,4), TMCT (4,5), Second Rest (5,6), Real Opinion (6,7),
       Opposite Opinion (8,9), Subtract (10,11); gaps excluded.
     - V2 pairs: Baseline (0,1), TMCT (1,2), First Rest (2,3),
       Real Opinion (3,4), Opposite Opinion (5,6), Second Rest (6,7),
       Subtract (7,8); gap (4,5) excluded.
   - Verified on all 29 TRAIN subjects: positive, non-overlapping segments
     inside EDA record. Requires pre-lock protocol amendment (human).
5. Baseline duration: V1 ~163–210 s (8–10 T=80 windows); V2 ~77–164 s
   (3–8 windows) — below A4's ~9 windows/subject expectation for V2.
   All arms/classes had >=5 available and sampled windows; donor had >=10
   available per class and >=2 donor subjects per class.

## Commands run

```bash
cd artifacts/external_wearable_stress_2026_12_26
/home/lebedeffson/Code/BeaconXAI/.venv/bin/python test_wearable_guards.py | tee guard_tests.log
/home/lebedeffson/Code/BeaconXAI/.venv/bin/python run_preflight.py \
  --guard-tests-result "ALL GUARD TESTS PASSED (7 tests; guard_tests.log)" 2>&1 | tee run.log
```

Failed intermediate runs (preserved):
- First run: `RuntimeError: unexpected pooled gate version` at an unissued
  refusal card with no selected candidate (run_cases incorrectly required
  pooled gate metadata on empty candidate). Fixed to require candidate only
  for issued cards.
- Second run: `KeyError: '0'` in per-subject summary (initialized `y0/y1`
  but indexed `str(y)`). Fixed. Cards were deterministic; final run executed
  end-to-end.

## Val results (final run)

- Val arm: 62 cards (27 baseline class 0, 35 stress class 1), 4 subjects
  S08,S17,f03,f07; sampled caps 35/class not binding for baseline (27).
- `extra_trees_current12` fit on 282 fit windows (132/150).
- Val accuracy: **0.5323** (class 0 0.7407, class 1 0.3714).
- Donor-bank accuracy: 0.4945 (class 0 0.3659, class 1 0.6000).
- Label-permutation fit control val accuracy: 0.3548 (seed 2026122631;
  no >0.75 leakage warning).
- Issued: 34/62 = 0.5484.
- `L3+^pool`: 9/62 = **0.1452** (Wilson 95% CI 0.0783–0.2534).
- Transport among issued: 16/34 = **0.4706**.
- Specificity among issued: 24/34 = **0.7059**.
- `L4+^pool`: 1; `L5+^pool`: 0 (secondary).
- Failure reasons: `no_working_interval` 28, `transport_failed` 18,
  `seam_failed` 8, `non_specific` 7, `delay_failed` 1.
- Pooled donor distinct subjects per issued card: {2:4, 3:2, 4:25, 5:3};
  min 2; all issued cards satisfy >=2 subject codes.
- Fixed top-25% policy (descriptive on val): K=ceil(0.25*62)=16,
  selected issued=16 (coverage 16/62=0.2581), hits=4,
  precision=**0.2500**, all_K_issued=True, criterion2 pass=False.
- Random top-25% control (10000 draws, seed 2026122627): mean precision
  0.1454, median 0.125, q95 0.250.
- Per-subject:
  - S08: n=17, issued=15, L3+=2, correct=10
  - S17: n=15, issued=3, L3+=1, correct=9
  - f03: n=17, issued=10, L3+=4, correct=4
  - f07: n=13, issued=6, L3+=2, correct=10

## No-burn gate

- G1 val acc >=0.75: 0.5323 → **FAIL**
- G2 val L3+^pool >=0.35: 0.1452 (9/62; also fails descriptive 0.30) → **FAIL**
- G3 transport among issued >=0.50: 0.4706 (16/34) → **FAIL**
- G4 specificity among issued >=0.85: 0.7059 (24/34) → **FAIL**
- G5 issued count >=20 AND fraction >=0.50: 34 and 0.5484 → **PASS**
- **Gate overall: FAIL → TEST remains unread/unburned.**

## Guard tests

`guard_tests.log`: 7/7 PASS (split hash/disjoint; TEST/f14 guard;
tag mapping; S02 truncation; flatline/policy -inf+coverage failure;
pooled donor >=2-subject rule; deterministic 4/8 vs 3/8 pooled gate fixture).
No real TEST data used in fixtures.

## Code/data hashes (final)

- run_preflight.py: captured in `LOCK_MANIFEST_DRAFT.json` (and
  `/tmp/ws_hashes.txt` during run; final hashes in lock draft)
- pool_transport_wrapper.py: `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`
  (byte-identical to frozen `external_cinc2017_2026_12_26` copy)
- wearable_models.py (copied FeatureExtraTrees; no aeon)
- beaconxai/explainer.py: unmodified
- Artifacts: `report.json`, `TRAIN_PREFLIGHT_REPORT.md`,
  `preflight_results.json`, `frozen_arms.json`, `data_manifest.json`,
  `config_locked_draft.json` + `.sha256`, `LOCK_MANIFEST_DRAFT.json`,
  `frozen/model_extra_trees_current12_wearable.pkl`,
  `frozen/donor_windows_wearable.npz`, `run.log`, `guard_tests.log`.

## Status / next step

`TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN`. **Do not lock, do not open TEST.**
Blockers requiring human decision: (1) pre-lock amendment to tag parser
(actual 13/9 UTC datetime lines + notebook pair mapping); (2) gate failed
on val — no external claim, no burn. Negative/no-burn backstop recorded.
