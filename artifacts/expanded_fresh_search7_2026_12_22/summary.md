# Fresh search 7 summary (22 Dec 2026)

TRAIN-only screening of remaining unburned candidates. Strict guard rejected
any split != "train" before the loader (`loader_guard_self_test.json`:
`zero_underlying_calls_for_test: true`, `official_test_arrays_read: false` in
every feature file). No official TEST array was requested or read; no existing
file was modified; no commit. `mixed_b25`, seed 20262101, 1 seed x 12 cases.

| Dataset | Model | Screen (L3 / L4 / issued of 12) | Status | Merits clean TEST? |
|---|---|---|---|---|
| PhalangesOutlinesCorrect | extra_trees_current12 | 3 / 0 / 7 | completed | No — weak |
| SemgHandMovementCh2 | extra_trees_current12 | 1 / 0 / 12 | completed | No — weak |
| Colposcopy | extra_trees_current12 | 0 / 0 / 5 | completed | No — weak |
| GunPointOldVersusYoung | logreg_flat | 1 / 0 / 11 | download succeeded on retry (~55 s; Zenodo OK) | No — weak |
| GunPointOldVersusYoung | extra_trees_current12 | 4 / 0 / 11 | completed | No — weak (L4=0) |
| GunPointAgeSpan | logreg_flat | 4 / 0 / 12 | completed (confirms prior 4/12) | No — weak (L4=0) |
| GunPointAgeSpan | extra_trees_current12 | 1 / 0 / 3 | completed | No — weak |
| MelbournePedestrian | (loader check only) | not evaluated | loader rejected: 82 NaN values across 56/1194 official TRAIN windows (dataset uses `?` missing markers); no imputation performed | No — not evaluated |

Strong-signal dev criterion (L3+ >=5/12 and L4+ >=3/12, or L3+ >=8/12) was not
met by any dataset+model (best: 4/12 L3, 0/12 L4). Therefore no 5-seed dev was
run and no fixed selective policy (H1/H4/H5/SC6/W/shortest-interval) evaluation
was triggered. No candidate merits a clean TEST; all remain unburned.
