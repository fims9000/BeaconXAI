# BEACON audit report (batch, TRAIN/validation only)

- Model: `extra_trees_current12`; split seed: `20261219`
- Windows requested/evaluated/errors: **40/40/0**
- Issued cards: **9/40 = 0.225**
- Strong except delay: **1**; strong with delay: **0**
- Level counts L0..L5: `{'0': 31, '1': 6, '2': 0, '3': 2, '4': 1, '5': 0}`
- Failure reasons: `{'delay_failed': 1, 'no_working_interval': 31, 'noise_failed': 2, 'transport_failed': 6}`
- Gate true counts: `{'delay_pass_unchanged': 2, 'minimal': 9, 'noise_stable': 4, 'seam_pass': 9, 'specificity_calibrated': 9, 'transport_pass': 3}`
- Mean model calls (issued): `8568.111111111111`; mean seconds/window: `0.42297499999999993`

**Scope warning.** Audit-only baseline v1 card pipeline (2 working donors, 2/2 gate); not pooled gate v2 / arch4 and not a calibrated selective policy. Use cards to inspect model-relative sensitivity and refusal; do not claim causality, human validity or deployment safety.

| source_id | true | pred | target | issued | L | L4+ | L5+ | failure | intervals | calls |
|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|
| 12 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5197 |
| 13 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 14 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 15 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 16 | 0 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[486, 506]]` | 6306 |
| 17 | 0 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[702, 722]]` | 9342 |
| 18 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5361 |
| 19 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 20 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 21 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 22 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5168 |
| 23 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 24 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 25 | 1 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[721, 728]]` | 11539 |
| 26 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 27 | 1 | 1 | 0 | True | 1 | False | False | `transport_failed` | `[[412, 436]]` | 6312 |
| 28 | 1 | 0 | 1 | True | 4 | True | False | `delay_failed` | `[[394, 418]]` | 8871 |
| 29 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 30 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 31 | 1 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[294, 299]]` | 12207 |
| 32 | 1 | 0 | 1 | True | 3 | False | False | `noise_failed` | `[[609, 629]]` | 6025 |
| 33 | 1 | 1 | 0 | True | 3 | False | False | `noise_failed` | `[[419, 443]]` | 5682 |
| 34 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 35 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 36 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 37 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 38 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5290 |
| 39 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5165 |
| 40 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5169 |
| 41 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 42 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 43 | 1 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 44 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 45 | 1 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[127, 139]]` | 10829 |
| 46 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 47 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 48 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 49 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5170 |
| 50 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5170 |
| 51 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5377 |
