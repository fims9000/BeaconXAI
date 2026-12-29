# BEACON audit report (batch, TRAIN/validation only)

- Model: `mlp_flat`; split seed: `20261219`
- Windows requested/evaluated/errors: **20/20/0**
- Issued cards: **8/20 = 0.400**
- Strong except delay: **0**; strong with delay: **0**
- Level counts L0..L5: `{'0': 12, '1': 6, '2': 1, '3': 1, '4': 0, '5': 0}`
- Failure reasons: `{'no_working_interval': 12, 'non_specific': 1, 'seam_failed': 1, 'transport_failed': 6}`
- Gate true counts: `{'delay_pass_unchanged': 2, 'minimal': 8, 'noise_stable': 6, 'seam_pass': 6, 'specificity_calibrated': 7, 'transport_pass': 2}`
- Mean model calls (issued): `6633.125`; mean seconds/window: `0.13095`

**Scope warning.** Audit-only baseline v1 card pipeline (2 working donors, 2/2 gate); not pooled gate v2 / arch4 and not a calibrated selective policy. Use cards to inspect model-relative sensitivity and refusal; do not claim causality, human validity or deployment safety.

| source_id | true | pred | target | issued | L | L4+ | L5+ | failure | intervals | calls |
|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|
| 12 | 0 | 1 | 0 | True | 1 | False | False | `transport_failed` | `[[413, 437]]` | 6813 |
| 13 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 14 | 0 | 1 | 0 | True | 1 | False | False | `transport_failed` | `[[235, 259]]` | 6613 |
| 15 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 16 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 17 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 18 | 0 | 1 | 0 | True | 3 | False | False | `seam_failed` | `[[314, 338]]` | 6427 |
| 19 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 20 | 0 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5194 |
| 21 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 22 | 0 | 0 | 1 | True | 2 | False | False | `non_specific` | `[[163, 183]]` | 10661 |
| 23 | 0 | 1 | 0 | True | 1 | False | False | `transport_failed` | `[[19, 31]]` | 6253 |
| 24 | 0 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 25 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 26 | 1 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 27 | 1 | 0 | 1 | False | 0 | False | False | `no_working_interval` | `[]` | 5164 |
| 28 | 1 | 1 | 0 | False | 0 | False | False | `no_working_interval` | `[]` | 5167 |
| 29 | 1 | 0 | 1 | True | 1 | False | False | `transport_failed` | `[[457, 481]]` | 5573 |
| 30 | 1 | 1 | 0 | True | 1 | False | False | `transport_failed` | `[[689, 713]]` | 5453 |
| 31 | 1 | 1 | 0 | True | 1 | False | False | `transport_failed` | `[[211, 235]]` | 5272 |
