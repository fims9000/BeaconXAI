# BEACON audit report (batch, TRAIN/validation only)

- Model: `extra_trees_current12`; split seed: `20261219`
- Windows requested/evaluated/errors: **20/20/0**
- Issued cards: **6/20 = 0.300**
- Strong except delay: **1**; strong with delay: **0**
- Level counts L0..L5: `{'0': 14, '1': 5, '2': 0, '3': 0, '4': 1, '5': 0}`
- Failure reasons: `{'delay_failed': 1, 'no_working_interval': 14, 'transport_failed': 5}`
- Gate true counts: `{'delay_pass_unchanged': 1, 'minimal': 6, 'noise_stable': 3, 'seam_pass': 6, 'specificity_calibrated': 4, 'transport_pass': 1}`
- Mean model calls (issued): `7228.166666666667`; mean seconds/window: `0.42355`

**Scope warning.** Audit-only baseline v1 card pipeline (2 working donors, 2/2 gate); not pooled gate v2 / arch4 and not a calibrated selective policy. Use cards to inspect model-relative sensitivity and refusal; do not claim causality, human validity or deployment safety.

| source_id | true | pred | target | issued | L | L4+ | L5+ | failure | intervals | calls |
|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|
| 12 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5197 |
| 13 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 14 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 15 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 16 | 0 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[486, 506]]` | 5604 |
| 17 | 0 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[700, 724]]` | 6816 |
| 18 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5361 |
| 19 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 20 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 21 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 22 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5168 |
| 23 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 24 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 25 | 1 | 0 | 1 | True | 4 | True | False | `delay_failed` | `[[740, 745]]` | 9017 |
| 26 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 27 | 1 | 1 | 0 | True | 1 | False | False | `transport_failed` | `[[412, 436]]` | 5580 |
| 28 | 1 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[274, 298]]` | 6671 |
| 29 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 30 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 31 | 1 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[101, 110]]` | 9681 |
