# Candidate dataset table (aeon official TRAIN screen)

TRAIN-only screen; no official TEST arrays loaded. TEST status is from
repository audit (`artifacts/test_usage_audit_2026_12_22.md`,
`artifacts/burned_tests.md`, and TRAIN-only search summaries), not from
reading TEST here. Metadata (N, T, K, min class) observed from guarded
official-TRAIN loads on 2026-12-26. All candidates are univariate
(C=1), T<=500, 2<=K<=6.

| Dataset | Type/family | T | K | N TRAIN | min class TRAIN | Decision | Reason | Prior TEST status |
|---|---|---:|---:|---:|---:|---|---|---|
| PhalangesOutlinesCorrect | IMAGE | 80 | 2 | 1800 | 628 | selected | easy image-outline binary; ample TRAIN | TRAIN-only in prior artifacts; TEST not burned |
| DistalPhalanxOutlineCorrect | IMAGE | 80 | 2 | 600 | 222 | selected | easy image-outline binary; sibling family disclosed | TRAIN-only in fresh search 19; TEST not burned |
| MiddlePhalanxOutlineCorrect | IMAGE | 80 | 2 | 600 | 212 | selected | image-outline binary; sibling family disclosed | TRAIN-only in fresh search 19; TEST not burned |
| ProximalPhalanxOutlineCorrect | IMAGE | 80 | 2 | 600 | 194 | not_selected | near-duplicate IMAGE sibling; bench already has two | TRAIN-only in prior artifacts; TEST not burned |
| DistalPhalanxTW | IMAGE | 80 | 6 | 400 | 18 | excluded | min class 18 -> donor/support too small for m=8 + working donors | TRAIN-only in expanded search 4; TEST not burned |
| TwoPatterns | SIMULATED | 128 | 4 | 1000 | 237 | selected | multi-class simulated; ample support | TEST previously burned/accessed |
| ECG5000 | ECG | 140 | 5 | 500 | 2 | excluded | rare classes 2/10/19 TRAIN windows -> donor support impossible | TEST previously burned/accessed |
| ChlorineConcentration | SIMULATED | 166 | 3 | 467 | 91 | selected | 3-class simulated; moderate T | TRAIN-only in fresh search 19; TEST not burned |
| Strawberry | SPECTRO | 235 | 2 | 613 | 219 | selected | spectro binary; T=235 | TEST previously burned/accessed |
| FordA | SENSOR | 500 | 2 | 3601 | 1755 | selected | long-T=500 sensor binary; stress for mask length/T | TEST previously burned/accessed |
| ElectricDeviceDetection | SENSOR | 256 | 2 | 624 | 81 | selected | sensor binary; T=256 | TRAIN-only in fresh search 19; TEST not burned |
| SharePriceIncrease | FINANCIAL | 60 | 2 | 965 | 302 | selected | financial binary; short T=60; other family | TRAIN-only in fresh search 19; TEST not burned |
| Yoga | IMAGE | 426 | 2 | 300 | 137 | selected | long-T=426 image-outline binary | TRAIN-only in fresh search 19; TEST not burned |
| SyntheticControl | SIMULATED | 60 | 6 | 300 | 50 | selected | 6-class simulated; donor per class ~12-13 (borderline, disclosed) | TEST previously burned/accessed |
| GunPointAgeSpan | HAR | 150 | 2 | 135 | 67 | selected | HAR binary; small official TRAIN -> val n < 100 disclosed | TRAIN-only in expanded search 4/7; TEST not burned |
| GunPointMaleVersusFemale | HAR | 150 | 2 | 135 | 64 | not_selected | near-duplicate GunPoint variant; one HAR set selected | TRAIN-only in expanded search 4; TEST not burned |
| SmoothSubspace | SIMULATED | 15 | 3 | 150 | 50 | excluded | short T=15 and small TRAIN -> tiny val; not in target T range | No prior TEST use found; TEST not touched |
| ECG200 | ECG | 96 | 2 | 100 | 31 | excluded | min class 31 -> too few donor windows per class | TRAIN-only in expanded search 4; TEST not burned |
| Ham | SPECTRO | 431 | 2 | 109 | 52 | excluded | small official TRAIN -> val split ~27 windows; donor support thin | No prior TEST use found; TEST not burned |
| Trace | SENSOR | 275 | 4 | 100 | 21 | excluded | min class 21 -> donor support < required 10/class | Script-only prior split=test call in audit; treat as prior TEST access |
| OSULeaf | IMAGE | 427 | 6 | 200 | 15 | excluded | min class 15 -> donor support impossible | TRAIN-only in prior artifacts; TEST not burned |
| FreezerRegularTrain | SENSOR | 301 | 2 | 150 | 75 | not_selected | small TRAIN (~38 val windows); SENSOR family already covered | TEST previously burned/accessed |
| PowerCons | DEVICE | 144 | 2 | 180 | 90 | selected | DEVICE binary; balanced; small TRAIN -> val n < 100 disclosed | TEST previously burned/accessed |

Selected for this bench (13): PhalangesOutlinesCorrect, DistalPhalanxOutlineCorrect, MiddlePhalanxOutlineCorrect, TwoPatterns, ChlorineConcentration, Strawberry, FordA, ElectricDeviceDetection, SharePriceIncrease, Yoga, SyntheticControl, GunPointAgeSpan, PowerCons

Difficulty hints are qualitative pre-run heuristics, not an endpoint.
