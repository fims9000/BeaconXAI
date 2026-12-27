# Sleep-EDF Expanded subset TRAIN/val preflight (arch4) — 2026-12-27

**Decision: PREFLIGHT_GATE_PASS (TRAIN/val only; TEST unread/unburned).**

## Data and guard

- Source: PhysioNet Sleep-EDF Expanded v1.0.0 (ODC-BY 1.0), 40 SC records/40 subjects, fit 23 / donor 6 / val 5 / TEST 6; manifest `SELECTED_RECORDS.tsv` SHA-256 `947680556b8fc53d95d3974ebd43d88b468a283c5d0ee8eb4145c89bbf73e22f`.
- Pre-lock cache verification: 34 pairs / 68 files / 1,695,916,618 bytes, all SHA-256 matched; TEST files read = 0; TEST bytes read = 0. Guard self-test rejected arm/record-code/subject/filename/SHA/URL paths (all true).
- Preprocessing: single channel EEG Fpz-Cz, 100 Hz, 30 s epochs, resample_poly(1,4) -> 25 Hz T=750, per-epoch z-score ddof=0; Wake(0) vs Sleep(1). Fit 1600 (800/800), donor 400 (200/200), val 200 (100/100).

## Val metrics (n=200; 5 subjects)

- Balanced accuracy **0.750** (micro 0.750; Wake 0.760, Sleep 0.740).
- Issued **173/200 = 0.865**.
- **L3+^pool = 134/200 = 0.670**; L4+ 94, L5+ 20.
- Transport among issued 154/173 = 0.890; specificity among issued 153/173 = 0.884.
- Failure reasons: {'delay_failed': 74, 'full_verified': 20, 'no_working_interval': 27, 'noise_failed': 38, 'non_specific': 20, 'seam_failed': 2, 'transport_failed': 19}; fallback used 0; pooled donor distinct subjects (issued): {'3': 16, '4': 67, '5': 74, '6': 16} (min 3).
- Per-subject L3+ hits: SC400=28/40, SC436=29/40, SC441=24/40, SC453=30/40, SC480=23/40; top-subject share 0.224.

## Fixed margin policy (val descriptive only)

- K=50, selected issued 50/50, hits 36/50 = 0.720 (needs >=0.80); criterion2 descriptive pass: **False**.
- Random policy control (10,000 draws): all-val precision mean 0.670 (p95 0.760); issued-only mean 0.775 (p95 0.860).

## Controls

- Label-permutation refit (seed 2026122811): val accuracy **0.520** (stop if >0.65: False).
- Spectral fit-arm medians: delta Sleep 0.834 vs Wake 0.875; theta Sleep 0.113 vs Wake 0.094; alpha Sleep 0.046 vs Wake 0.030; both delta/theta reversed: False (no STOP; note delta/alpha directions are not the expected sleep-staging pattern, so interpretation of the 25 Hz view is cautious).
- Determinism: two val cases identical = [True, True].

## Pre-registered gate G1-G5

- G1_acc: **True**
- G2_L3plus: **True**
- G3_transport_issued: **True**
- G4_specificity_issued: **True**
- G5_issued: **True**
- **all_pass = True** -> `PREFLIGHT_GATE_PASS`.

## Honest limits / audit caveats

- Val is only 5 subjects / 200 epochs; G1 is exactly at threshold 0.75. Fixed-policy val precision 0.72 is below 0.80 and below issued-only random mean 0.775; criterion 2 (if TEST is burned) remains the main risk.
- Spectral direction at 25 Hz does not match the textbook Wake/Sleep delta-alpha pattern; no stop rule was triggered, but this is a caution about preprocessing/label interpretation, not a reason to tune.
- **Process deviation:** `PREFLIGHT_LOCK.json` was not sealed before the preflight bytes (reviewer P0 asked for it); code hashes are recorded in `report.json`. This affects the preflight audit trail only; no TEST labels were accessed. Lock for TEST must be sealed before any TEST fetch.
- TEST 6 records remain unread; no burn row added; opening TEST requires Sponsor authorization per protocol.
