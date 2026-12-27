# Sleep-EDF Expanded subset TRAIN/val preflight (arch4) — 2026-12-27

**Decision: PREFLIGHT_GATE_PASS (TRAIN/val only; TEST unread/unburned).**

## Data, guard, parsing, sampling

- Manifest `SELECTED_RECORDS.tsv` SHA-256 `947680556b8fc53d95d3974ebd43d88b468a283c5d0ee8eb4145c89bbf73e22f`; amended PROTOCOL_DRAFT SHA-256 `d6a99d4575bf8b8e6553e50df46011cbcda69bcd3241ca2424b453b299c3efdc`; amendments `PROTOCOL_AMENDMENTS.md` SHA-256 `2b9582b18cecaad5dc3dbd3c845fd1da6907e608671a0946330bcd9ab6b01744`.
- Cache verify: 34 pairs / 68 files / 1695916618 bytes; all_34_files_sha_verified=True; TEST files/bytes read = 0.
- Guard self-test four paths: {'arm_TEST': True, 'TEST_record_code_or_subject': True, 'TEST_filename': True, 'TEST_sha256': True, 'TEST_url': True}; all_rejected=True.
- Wrapper safety guard: all_passed=True (fallback extension True, caught {'shortage_runtime': True, 'generic_exception': True}).
- Sampling locked algorithm used: per-class counts fit {'0': 800, '1': 800}, donor {'0': 200, '1': 200}, val {'0': 100, '1': 100}; per-record caps {'fit': 100, 'donor': 50, 'val': 25}; seeds {'fit': 2026122801, 'donor': 2026122802, 'val': 2026122803}.
- Preprocessing: single channel EEG Fpz-Cz 100 Hz -> resample_poly(1,4) 25 Hz T=750, per-epoch z-score ddof=0, Wake=0/Sleep=1; Decimal TAL onsets, start alignment max 0.0 s; expanded run-length TALs (fit 2078, donor 547, val 518); exclusions logged in report.json.

## Val metrics (n=200; 100 Wake / 100 Sleep; 5 subjects)

- Balanced accuracy **0.750** (macro mean per-class; Wake 0.760, Sleep 0.740).
- Issued **173/200 = 0.865**.
- **L3+^pool = 134/200 = 0.670**; L4+ 94; L5+ 20.
- Transport among issued 154/173 = 0.890; specificity among issued 153/173 = 0.884.
- Failure reasons: {'delay_failed': 74, 'full_verified': 20, 'no_working_interval': 27, 'noise_failed': 38, 'non_specific': 20, 'seam_failed': 2, 'transport_failed': 19}; fallback used 0; shortage 0; wrapper exceptions 0.
- Per-subject L3+ hits: {'SC400': 28, 'SC436': 29, 'SC441': 24, 'SC453': 30, 'SC480': 23}; top-1 share 0.224, top-2 share 0.440.
- Pooled donor distinct subjects (issued): {'3': 16, '4': 67, '5': 74, '6': 16}; min 3.

## Fixed margin policy (val descriptive only)

- K=50, selected issued 50/K, hits 36/K = 0.720; required hits >= ceil(0.8K) = 40; all K issued True; criterion2 descriptive pass **False**.
- Issued margin nonnegative violations: 0.
- Random control: all-val mean 0.670 (p95 0.760, p99 0.800); issued-only mean 0.775 (p95 0.860, p99 0.880).

## Controls

- Label-permutation refit seed 2026122811: val accuracy **0.520** (stop if >0.65: False).
- Spectral fit-arm medians: delta Sleep 0.834 vs Wake 0.875; theta Sleep 0.113 vs Wake 0.094; alpha Sleep 0.046 vs Wake 0.030; both delta/theta reversed: False (STOP condition).
- Determinism (2 val cases, all non-seconds fields): [(0, True, 40), (1, True, 40)].

## Pre-registered gate G1-G5

- G1_acc: **True**
- G2_L3plus: **True**
- G3_transport_issued: **True**
- G4_specificity_issued: **True**
- G5_issued: **True**
- all_pass: **True**

## Caveats

- TRAIN/val only; TEST 6 records never fetched/listed/parsed/read; no burn row; no commit.
- Val n=200 (100 Wake / 100 Sleep) from 5 subjects; G1 balanced accuracy 0.75 is exactly at threshold; fixed-policy val precision 0.72 < 0.80 and below issued-only random mean; criterion 2 risk.
- Hypnogram TAL run-length annotations expanded to 30 s epochs (PROTOCOL_AMENDMENTS.md A1); all stage TAL durations multiples of 30 s; val out-of-range epochs excluded (start+3000 beyond channel).
- Spectral control at 25 Hz: delta Sleep median 0.834 < Wake 0.875 (reversed) while theta Sleep 0.113 > Wake 0.094 (expected), so both-reversed STOP rule not triggered; alpha Sleep 0.046 > Wake 0.030; caution about 25 Hz low-frequency view, no tuning.
- LOCK_MANIFEST.json was sealed after the first preflight report run (process deviation; no TEST access); code hashes recorded here and updated lock must be sealed before any TEST fetch.
