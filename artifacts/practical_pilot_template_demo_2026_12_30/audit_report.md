# BEACON audit report (batch, TRAIN/validation only)

- Model: `extra_trees_current12`; split seed: `20261219`
- Windows requested/evaluated/errors: **8/8/0**
- Issued cards: **2/8 = 0.250**
- Strong except delay: **0**; strong with delay: **0**
- Level counts L0..L5: `{'0': 6, '1': 2, '2': 0, '3': 0, '4': 0, '5': 0}`
- Failure reasons: `{'no_working_interval': 6, 'transport_failed': 2}`
- Gate true counts: `{'minimal': 2, 'noise_stable': 1, 'seam_pass': 2, 'specificity_calibrated': 1}`
- Mean model calls (issued): `6210.0`; mean seconds/window: `0.8340000000000001`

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
