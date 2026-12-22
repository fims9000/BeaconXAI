# Fresh search 4 summary (22 Dec 2026)

TRAIN-only screen of remaining zero-mention unburned datasets; strict guard,
no TEST read. `logreg_flat` / `mixed_b25`, 1 seed x 12 cases.

| Dataset | Result | Notes |
|---|---|---|
| ACSF1 | 0/12 L3, 0 L4, issued 0 | weak |
| GunPointMaleVersusFemale | 6/12 L3, 0 L4, issued 6 | weak L4 |
| MixedShapesSmallTrain | 3/12 L3, 0 L4 | weak |
| Worms | 0/12 L3, 0 L4 | weak |
| ECG200 | screen 8/12 L3, 8/12 L4; 5-seed dev: logreg L3 17/60 (28.3%), L4 15/60, top-25 best 12/15 = 80% (H5/short); mlp L3 20/60 (33.3%), L4 19/60, H4 top-25 11-12/15; ET L3 9/60 | borderline; TRAIN L3+ <30% for logreg, selective ~73-80%; not advanced to TEST |
| Colposcopy | 3/12 L3, 0 L4 | weak |
| GunPointAgeSpan | 4/12 L3, 0 L4 | weak |
| GunPointOldVersusYoung | download timeout (Zenodo) | not evaluated |
| MelbournePedestrian | loader error (non-finite TRAIN values) | not evaluated |
| Epilepsy2, NerveDamage | not in aeon tsc classification download list | not evaluated |

No candidate met the strong-dev bar (stable L3+ >=30% and selective top-25%
>=80% in both LOSF/WG with margin). ECG200 dev artifact:
`artifacts/expanded_fresh_search4_2026_12_22/dev/features/`. No TEST opened.
