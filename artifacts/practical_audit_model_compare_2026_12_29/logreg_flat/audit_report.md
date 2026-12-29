# BEACON audit report (batch, TRAIN/validation only)

- Model: `logreg_flat`; split seed: `20261219`
- Windows requested/evaluated/errors: **20/20/0**
- Issued cards: **13/20 = 0.650**
- Strong except delay: **4**; strong with delay: **2**
- Level counts L0..L5: `{'0': 7, '1': 5, '2': 3, '3': 1, '4': 2, '5': 2}`
- Failure reasons: `{'delay_failed': 2, 'full_verified': 2, 'no_working_interval': 7, 'noise_failed': 1, 'non_specific': 3, 'transport_failed': 5}`
- Gate true counts: `{'delay_pass_unchanged': 7, 'minimal': 13, 'noise_stable': 9, 'seam_pass': 13, 'specificity_calibrated': 10, 'transport_pass': 8}`
- Mean model calls (issued): `7123.538461538462`; mean seconds/window: `0.14180000000000004`

**Scope warning.** Audit-only baseline v1 card pipeline (2 working donors, 2/2 gate); not pooled gate v2 / arch4 and not a calibrated selective policy. Use cards to inspect model-relative sensitivity and refusal; do not claim causality, human validity or deployment safety.

| source_id | true | pred | target | issued | L | L4+ | L5+ | failure | intervals | calls |
|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|
| 12 | 0 | 0 | 1 | True | 2 | False | False | `non_specific` | `[[209, 233]]` | 8854 |
| 13 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 14 | 0 | 0 | 1 | True | 4 | True | False | `delay_failed` | `[[680, 696]]` | 6555 |
| 15 | 0 | 1 | 0 | True | 1 | False | False | `transport_failed` | `[[240, 264]]` | 5635 |
| 16 | 0 | 1 | 0 | True | 5 | True | True | `full_verified` | `[[726, 735]]` | 7228 |
| 17 | 0 | 0 | 1 | True | 5 | True | True | `full_verified` | `[[191, 198]]` | 6803 |
| 18 | 0 | 1 | 0 | True | 1 | False | False | `transport_failed` | `[[8, 32]]` | 5752 |
| 19 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 20 | 0 | 1 | 0 | True | 2 | False | False | `non_specific` | `[[717, 737]]` | 13235 |
| 21 | 0 | 0 | 1 | True | 2 | False | False | `non_specific` | `[[690, 714]]` | 7513 |
| 22 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 23 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5165 |
| 24 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 25 | 1 | 1 | 0 | True | 3 | False | False | `noise_failed` | `[[151, 175]]` | 5613 |
| 26 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 27 | 1 | 0 | 1 | True | 4 | True | False | `delay_failed` | `[[421, 433]]` | 7389 |
| 28 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5175 |
| 29 | 1 | 1 | 0 | True | 1 | False | False | `transport_failed` | `[[38, 58]]` | 5290 |
| 30 | 1 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[201, 225]]` | 6229 |
| 31 | 1 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[391, 411]]` | 6510 |
