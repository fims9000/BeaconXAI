# CinC 2017 TRAIN-only preflight report

**Outcome:** `TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN`
**No-burn gate:** FAIL (fit/donor/val only; TEST split 80-99 never extracted or read).

- Model: `extra_trees_current12`; gate `pooled_transport_m8_k4_v2` (m=8, k=4, >=2 donor records)
- Source zip: 99226822 bytes, SHA-256 `25fdbab36bb6724b66a4d2c26ff89f6b9d6ff87e6aed714d24cf5bf071cd1255` (S3 multipart ETag verified)
- REFERENCE-v3.csv SHA-256 `ae517e474b0bc89a7517ad876b5b4dadc6c94f680d0665c04746db9432df855b`
- Extracted files: 9454 (4727 fit/donor/val N/A records); TEST members extracted/read: 0

## Gate conditions (pre-registered, default G2=0.35)

| condition | value | threshold | pass |
|---|---|---|---|
| G1_val_acc_ge_0.75 | 0.595 | 0.75 | False |
| G2_val_L3plus_ge_0.35 | 0.48 | 0.35 | True |
| G3_transport_issued_ge_0.50 | 0.73125 | 0.5 | True |
| G4_specificity_issued_ge_0.85 | 0.85 | 0.85 | True |
| G5_issued_count_and_fraction | 160 (0.8) | >=20 and >=0.5 | True |

## Beat pools

- fit: n=6000 by_class={'0': 3000, '1': 3000} records=2329 avail={'0': 127987, '1': 24960} load_errors=0 flatline_E1=0 E2=0
- donor: n=400 by_class={'0': 200, '1': 200} records=243 records_by_class={'0': 172, '1': 71} avail={'0': 28253, '1': 4664} load_errors=0 flatline_E1=0 E2=0
- val: n=200 by_class={'0': 100, '1': 100} records=137 avail={'0': 22080, '1': 3190} load_errors=0 flatline_E1=0 E2=0

## Val metrics (T=80, standard config)

- val accuracy: 0.5950 ({'0': 0.61, '1': 0.58})
- issued: 160/200 = 0.8000
- L3+^pool: 96/200 = 0.4800
- transport among issued: 117/160 = 0.7312
- specificity among issued: 136/160 = 0.8500
- L4+^pool: 57; L5+^pool: 9 (secondary only)
- failure reasons: {'delay_failed': 48, 'full_verified': 9, 'no_working_interval': 40, 'noise_failed': 37, 'non_specific': 21, 'seam_failed': 2, 'transport_failed': 43}
- mask lengths issued: {'4': 16, '5': 13, '6': 16, '7': 11, '9': 19, '12': 10, '13': 12, '16': 8, '18': 17, '20': 18, '24': 20}
- pooled donor distinct records: {'4': 4, '5': 8, '6': 31, '7': 45, '8': 72}; min=4
- per-class: {'0': {'n': 100, 'L3plus': 50, 'issued': 87, 'accuracy': 0.61}, '1': {'n': 100, 'L3plus': 46, 'issued': 73, 'accuracy': 0.58}}
- pred==true strat: {'pred_eq_true': {'n': 119, 'L3plus': 55, 'issued': 85}, 'pred_ne_true': {'n': 81, 'L3plus': 41, 'issued': 75}}
- val distinct records: 137

## Fixed gate-blind policy (descriptive on val; no tuning)

- K=ceil(0.25 n)=50; selected issued=50; hits=35; precision=0.7000; coverage=0.2500; all_K_issued=True; descriptive criterion2 pass=False

## Timings (seconds)

- {'verify_extract_s': 1.4, 'beat_pools_s': 6.83, 'model_fit_s': 0.27, 'val_cards_s': 112.31, 'total_s': 120.92}

## Blockers / not done / disclosure

- Protocol remains DRAFT; no human approval / FROZEN status yet.
- Disclosure: coordinator instructed downloading training2017.zip (contains TEST bytes) to cache outside git; zip was downloaded and ETag/SHA verified, ONLY fit/donor/val members were extracted and read; no TEST member was extracted or opened and guard rejects TEST ids. PROTOCOL_DRAFT section 2.1/7 originally proposed confirming no zip pre-lock; this discrepancy needs human sign-off.
- No patient IDs in CinC 2017: split is record-disjoint only; patient-level claims unsupported.
- TEST runner not implemented/executed; split 80-99 unburned; no burn-log row created.
- LOCK_MANIFEST.json is a draft; independent Reviewer and Hookkeeper guard-test sign-off not yet recorded; no git commit made.
- Public labels are visible in REFERENCE-v3.csv; confirmatory integrity rests on signal blindness before lock and frozen code.

## Notes

- `.mat` loaded with `scipy.io.loadmat` key `val`; `.hea` verified 1 signal, 300 Hz, length match. Scaling/gain cancels in z-scoring.
- No aeon; `beaconxai/explainer.py` untouched; wrapper copy SHA `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`.
- This is TRAIN-only preflight; no TEST card was produced.
