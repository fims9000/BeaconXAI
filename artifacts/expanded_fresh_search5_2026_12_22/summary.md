# Fresh search 5 summary (22 Dec 2026)

Confirmed TRAIN-only / unburned datasets (per `artifacts/test_usage_audit_2026_12_22.md`),
screened with `extra_trees_current12` and `logreg_flat` / `mixed_b25`, 1 seed x 12 cases, TRAIN only:

| Dataset | Screen result |
|---|---|
| PhalangesOutlinesCorrect | logreg 1/12 L3, 0 L4; download recovered after earlier timeout |
| SemgHandMovementCh2 | logreg 3/12 L3, 1 L4 |
| OSULeaf | ET 4/12 L3, 0 L4; earlier logreg 3/12 L3, 0 L4 |
| ProximalPhalanxOutlineCorrect | ET 3/12 L3, 1 L4; 120-card logreg dev H4 22/30 = 73.3% |
| SmallKitchenAppliances | ET 2/12 L3, 0 L4; earlier logreg 1/12 |

All weak (no stable selective >=80% / validity bar). No TEST opened.
