# RUN_LOG — tremordb TRAIN-only preflight (2026-12-25)

## Scope and hard rule
- Repo: `/home/lebedeffson/Code/BeaconXAI`.
- Wrote ONLY `artifacts/external_tremordb_2026_12_26/`. No edits to `frozen/`, `.research/`, `beaconxai/explainer.py`; no commit; no `aeon`.
- TEST subjects `{g2, g13, s15}` were never requested, downloaded, parsed, or scored. Only public metadata (`RECORDS`, `SHA256SUMS.txt`, `file_description.txt`, `README`, `subject_description.txt`) plus the 77 fit/donor/val record bodies were fetched. TEST record hashes are the public hashes from `SHA256SUMS.txt` only.

## Environment / versions
- Python: `/home/lebedeffson/Code/venv/bin/python`; numpy 2.5.5, scikit-learn 1.10.0, scipy 1.18.1.
- No `aeon` imported (local `FeatureExtraTrees` copy uses sklearn `ExtraTreesClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=1, random_state=20261219, n_jobs=-1)` on `time_series_window_features(..., n_fft_bands=4)`).
- Frozen components SHA-256: `beaconxai/explainer.py` = `bd6b936ea7923e9a85403ce62f965b42cc23acac27c79a6ef3fb30c6aad23faa`; artifact-local `pool_transport_wrapper.py` = `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61` (unchanged copy).
- Notebook/script list: `download_train.py`, `run_preflight.py`, `test_tremordb_guards.py`, `pool_transport_wrapper.py`.

## Exact commands
```
cd artifacts/external_tremordb_2026_12_26
python3 download_train.py                 # metadata + 77 fit/donor/val records, SHA + split verify
/home/lebedeffson/Code/venv/bin/python run_preflight.py   # full val 100 cards
/home/lebedeffson/Code/venv/bin/python test_tremordb_guards.py
```

## Data / decoder verification
- Metadata SHA-256 all match protocol F3 (README, RECORDS, file_description.txt, subject_description.txt, SHA256SUMS.txt).
- `RECORDS` 101 records from 15 usable subjects (v3 absent); split salt `2026122602:tremordb:` with subject/record SHA-256 all match protocol §2.2; subjects/records pairwise disjoint.
- Downloaded 77 records (fit 48, donor 13, val 16), 2,696,003 bytes total; every file SHA-256 matched public `SHA256SUMS.txt`.
- Decoder: ASCII text, one decimal float per line, no header; for all 77 records decoded length == `SAMPLES` in `file_description.txt`, finite values, RATE=100, no flatline exclusions. Condition `.hea` inspected on `renh/renh.hea` (SHA cf2d81…) is free-text with literal `format? gain? ...`, not WFDB; not used as WFDB.
- Window availability matches protocol F4 exactly: fit ON 389/OFF 1180; donor ON 125/OFF 305; val ON 129/OFF 416.
- Sampled caps: fit 389 ON + 400 OFF = 789; donor 40+40 = 80; val 50+50 = 100. No arm/class <5.
- Donor bank by class: ON 40 windows / 4 distinct records (subjects g1,g10); OFF 40 / 9 distinct records (g1,g10,v4) — ≥2 record rule satisfied.

## Frozen config / seeds
- T=200 non-overlapping windows, 100 Hz; per-record z-score `(x-mean(x))/max(std_pop(x),1e-8)` (no per-window z-score).
- Labels: y=0 DBS ON (`ren`,`ref`); y=1 DBS OFF (`ron`,`rof`,`r15of`,`r30of`,`r45of`,`r60of`).
- Model seed 20261219, n_estimators=300; lengths `(10,13,15,18,23,30,33,40,45,50,60)`, budget=25, n_random=100, specificity_threshold=0.10, taper=2, noise_std_fraction=0.10, noise_repeats=5, delay_fraction=0.10, max_changed_fraction=0.35, max_intervals=1, beam_width=15, min_mask_fraction=0.0, selector=`ranked_cal`, candidate_selection=`length_balanced`.
- Gate `pooled_transport_m8_k4_v2` m=8 k=4 ≥2 distinct donor records; per-case card seed 2026122906+case_index.
- Seeds: fit 2026122901+c, donor 2026122902+c, val 2026122903+c; random policy 2026122907; permutation 2026122911; bootstrap 2026122910 (not run on val; TEST only).

## Results (val n=100, 50 ON / 50 OFF)
- Val accuracy: **0.68** (ON 0.66, OFF 0.70) — G1 (≥0.75) **FAIL**.
- Issued: **76/100 = 0.76** — G5 (≥20 and ≥0.50) PASS.
- L3+^pool: **44/100 = 0.44** — G2 (≥0.35) PASS; boundary 0.30 descriptive PASS.
- Transport among issued: **58/76 = 0.7632** — G3 (≥0.50) PASS.
- Specificity calibrated among issued: **61/76 = 0.8026** — G4 (≥0.85) **FAIL**.
- L4+^pool 41; L5+^pool 4 (secondary only).
- Failure reasons: `delay_failed` 37, `no_working_interval` 24, `transport_failed` 18, `non_specific` 14, `full_verified` 4, `noise_failed` 3.
- Fixed gate-blind policy (descriptive, no tuning): K=25; selected issued=25; hits=16; precision=0.64; coverage=0.25; all_K_issued=True; descriptive criterion2 PASS=False.
- Controls: permutation fit val acc=0.60; donor-bank acc=0.675; old 2/2 transport among issued=0.5526; old L3+ 2/2 rate=0.30; random-policy top-25 mean precision=0.4399, q975=0.60, max=0.76.
- NO-BURN GATE: **FAIL** → STOP; TEST remains unread and unburned.

## Artifacts
- `TRAIN_PREFLIGHT_REPORT.md`, `report.json`, `preflight_results.json`, `policy_val.json`, `LOCK_MANIFEST.json` (DRAFT, not locked), `download_manifest.json`, `model_extra_trees_current12_tremordb.pkl`, `donor_windows_tremordb.npz`, `data/` (77 records), metadata files, logs (`run_preflight.log`, `guard_tests.log`).
- Guard tests `test_tremordb_guards.py`: **7/7 PASSED** (split hash/disjointness, TEST path rejection + absence, decoder count/token/finite checks, -inf unissued ordering incl. issued 0.0, coverage<K forcing criterion-2 fail even at precision 0.96, multi-record donor requirement, frozen hashes).

## Negative result / blockers
- Preflight is a negative/no-burn result: G1 val accuracy 0.68 < 0.75 and G4 specificity 0.8026 < 0.85. Per protocol, STOP without TEST; no threshold/policy/model change allowed to rescue.
- Protocol remains DRAFT; needs human sign-off on §7 items, Data Steward lock, independent Reviewer/Hookkeeper sign-off, git commit, and burn-log row only if gate ever passes. No commit made.
- Disclosure: per-record z-scoring discards absolute amplitude; acquisition RANGE/LASER are condition-confounded and remain a dominant alternative explanation. Val per-range diagnostics in `report.json`.
