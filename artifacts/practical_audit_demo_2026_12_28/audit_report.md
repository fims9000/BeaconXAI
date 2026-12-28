# BEACON audit report (batch, TRAIN/validation only)

- Model: `extra_trees_current12`; split seed: `20261219`
- Windows requested/evaluated/errors: **12/12/0**
- Issued cards: **3/12 = 0.250**
- Strong except delay: **2**; strong with delay: **1**
- Level counts L0..L5: `{'0': 9, '1': 0, '2': 0, '3': 1, '4': 1, '5': 1}`
- Failure reasons: `{'delay_failed': 1, 'full_verified': 1, 'no_working_interval': 9, 'noise_failed': 1}`
- Gate true counts: `{'delay_pass_unchanged': 2, 'minimal': 3, 'noise_stable': 2, 'seam_pass': 3, 'specificity_calibrated': 3, 'transport_pass': 3}`
- Mean model calls (issued): `10185.0`; mean seconds/window: `0.4135833333333334`

**Scope warning.** Audit-only baseline v1 card pipeline (2 working donors, 2/2 gate); not pooled gate v2 / arch4 and not a calibrated selective policy. Use cards to inspect model-relative sensitivity and refusal; do not claim causality, human validity or deployment safety.

| source_id | true | pred | target | issued | L | L4+ | L5+ | failure | intervals | calls |
|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|
| 0 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 1 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 2 | 0 | 1 | 0 | True | 3 | False | False | `noise_failed` | `[[654, 659]]` | 11239 |
| 3 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 4 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 5 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 6 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5172 |
| 7 | 1 | 1 | 0 | True | 4 | True | False | `delay_failed` | `[[437, 457]]` | 9150 |
| 8 | 1 | 1 | 0 | True | 5 | True | True | `full_verified` | `[[155, 171]]` | 10166 |
| 9 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 10 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 11 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
