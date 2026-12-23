# Final consistency review (23 Dec 2026)

Scope: read-only cross-check of central docs/registries/reports after the
latest additions (FloodModeling1/2/3_disc, AsphaltRegularityUni, screen4–6,
pre-verification v2). No aeon data or TEST arrays were loaded; no frozen
protocol/report was modified. Reviewer subagent's findings were applied by the
parent session; this file records the audit and resolution.

## Verified

- All 10 completed clean reports + 1 aborted report match their JSON: n,
  L3+/L4+/L5+, selective hits/coverage, criterion booleans, per-class sums.
- `burned_tests.md` has 15 unique rows with report paths; all 10 protocols'
  protocol/report SHA bindings resolve.
- `audit_benchmark_2026_12_19/report.json`: 82 rows; 15 clean TEST rows;
  42 clean dev; correlations n=57 (all clean) / n=52 (primary only).
- `harness_squared_2026_12_22/ledger.json`: validate OK; 4
  verified_confirmatory, 4 negative, 1 aborted, 1 exploratory, 3 assumptions.
- Docs links: 1029+ checked, 0 broken; meta test file added by tester (24
  tests); full pytest run after fixes recorded in git commit.

## Findings fixed in this pass

- `docs/beacon_2026/manuscript_reliability_audit_ru.md`: abstract "На семи…
  три" → "На десяти… четыре"; date 22→23 Dec; "75 строк"→"82 строки";
  PDF rebuilt.
- `docs/beacon_2026/practitioner_guide_ru.md`: §8.4 correlation table updated
  to n=57/52 values (Spearman −0.137/p=.309, Pearson −0.226/p=.091;
  primary-only n=52 −0.085/−0.185); benchmark summary line "75 строк/8 clean
  TEST" → "82 строки/15 clean TEST"; sources include Flood3/Asphalt/Flood2.
- `docs/beacon_2026/README.md`: audit-benchmark bullet updated from 75/8/
  n=50/45 to 82/15/n=57/52 and 4 positive/6 negative/1 aborted.
- `docs/beacon_2026/OVERVIEW_ru.md`: test count updated to 642.
- `docs/beacon_2026/clean_positive_results_en.md`: "both datasets" → "all
  these datasets"; "Both positive runs had accuracy 0.500" → four positives
  (0.500/0.500/0.925/0.9125); added Flood family/class caveat and
  Asphalt/Flood2 failure summary.
- `artifacts/harness_squared_2026_12_22/ledger.json`: updated_utc → 2026-12-23.
- Historical "Все три формально прошли..." in practitioner guide refers to the
  three legacy ED/Wafer/LargeKitchen policy-level tests — correct as-is.

## Residual limitations (unchanged, disclosed)

- Post-hoc TRAIN selection, small n, bone-age/Flood sibling overlap, class
  imbalance, gate-conditioned composite selection for H4/SC6, incomplete
  L4+ selectivity, no human eval/TS-CF baselines at equal budget.
- Feasible unburned aeon datasets are exhausted (screens 1–8 and the 108
  unlisted `tsc_zenodo` keys); remaining keys are multivariate C>12, huge, or
  weak on TRAIN.
