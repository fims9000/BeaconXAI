# Q1 package independent verification (2026-12-26)

Read-only audit of `docs/beacon_2026/paper_q1_v2_en.md` against frozen reports, `CLAIMS.md`, ledger, burn registry, and figures. No TEST arrays opened; no other files changed.

## Commands and results

- `.venv/bin/python -m pytest -q` -> `899 passed, 21 warnings in 23.73s` (exit 0). Bare `pytest`/`python3` are not on PATH; repo Makefile uses `.venv`.
- `.venv/bin/python scripts/harness_squared.py validate --ledger artifacts/harness_squared_2026_12_22/ledger.json` -> `{"ok": true, "issues": []}` (exit 0). `--ledger` is required.
- Ran `scripts/make_q1_figures.py` with `OUT` redirected to `/tmp/opencode/q1figs` (repo untouched): all three PNG SHA-256 hashes are identical to `docs/beacon_2026/figures/q1_fig*.png`.
- Recomputed PTB-XL/CinC criterion-2 rankings directly from saved `test_report.json` rows and policy coefficients.

## PASS checklist

- **PTB-XL fold 10** (`artifacts/external_ptbxl_fold10_pool_2026_12_26/test_report.json`): n=200 (100/100), 191 records/189 patients, L3+^pool 105/200=52.5% (62 NORM/43 abnormal, 103 patients), exact p=2.2907e-24; issued 153 (76.5%), transport 120/153=78.4%, specificity 138/153=90.2%; policy n=151 (111 pos/40 neg). All match paper.
- **CinC 2017** (`artifacts/external_cinc2017_2026_12_26/test_report.json`): 200 beats (100/100), 158 records (90/68), accuracy 0.635, L3+^pool 103/200=51.5%, exact p=4.3484e-23; issued 173 (86.5%), transport 132/173=76.3%, specificity 144/173=83.2%; L4+^pool 67, L5+^pool 9; bootstrap L3+ 44.7–58.3%, precision 51.8–77.6%, P(C2 met)=0.009. All match paper. Criterion-2 margin ranking reproduces the 50 reported selected indices and 33/50=66.0%. Validation 35/50=70.0%, val acc 0.595, amendment A1 all match protocol/preflight.
- **Table 1 and v1 series**: all 13 completed rows plus aborted ProximalPhalanxTW match the corresponding `confirmatory_*`/`external_*` reports, including accuracies, L3+ counts, selective precision/coverage, p-values, Wilson bounds, and failure details (Flood2 class0 0/40; ProximalPhalanxTW class0=2 windows). 4 positives/9 negatives/1 aborted is correct.
- **Audits §4.1–4.4**: all quoted numbers match `prospective_triage_audit_2026_12_24`, `confidence_tier_audit_2026_12_24`, and `presearch_triage_audit_2026_12_24` (L4+ dev CI [0.148,0.229], CRC ranges, CP bounds, 15 empty dev files/1,008 missing rows, 678->154, pre-search 0.522/0.549 vs 0.681/0.667, 0.9–18.0% call cut); all have `official_test_arrays_read: false`.
- **Gate v2 lineage §5.1–5.2**: fold-9 diagnostic/preflight match `report_pool_transport_diag_2026_12_26` and `external_ptbxl_2026_12_26` (2/2 L3+ 57/200, 67/151, 140/151; k=2..8 sweep; 4/8 111/200, 122/151, 140/151; preflight 0.710, 4/200, 20/54).
- **Audit benchmark §3.1/3.2**: competitor proxy totals (180/176/148 raw; L4+ 16/18/1 vs 63; 35.0%) and correlations (42-block rho=-0.270, p=0.084; r=-0.573, p=7.4e-5; n=57 rho=-0.137, p=0.309; r=-0.226, p=0.091) match `audit_benchmark_2026_12_19/report.json`.
- **Burn registry**: `burned_tests.md` has 20 rows: 16 clean-lineage (13 v1 completed + 2 gate v2 + 1 aborted) plus 4 earlier non-clean rows (ElectricDevices, PPAG aborted, Wafer, LargeKitchenAppliances). All 16 clean reports have `official_test_burned: true`; no reuse found. Protocol/runner/policy/wrapper hashes match LOCK manifests; burn manifests match protocol SHA.
- **Figures**: script outputs reproduce existing PNGs byte-identically; all hard-coded values match reports/Table 1; Fig.1 reads audit report.

## FAIL / required fixes

1. **HIGH — §5.3 policy-bug mechanism is factually wrong (line 107).** Paper says unissued cases "were assigned -1.0, which outranked issued cases with negative logits." Actually `run_protocol.py::_score_policy` logistic branch never checks `issued`; it imputes all-null features as raw `-1.0` and scores every row. All 47 unissued rows have all features `None`, produce the identical score **+5.4574**, and outrank every issued logit (range -1.5006 to +0.8361). That yields 47 unissued + 3 issued in top-50 (3/50 hits), matching the report. If the intended `-1.0` sentinel had been applied, top-50 would be 50 issued with 42 hits (84%), not 3 issued. Fix text to state the actual mechanism and add: "the runner ignored the issued flag and imputed missing features as raw -1.0; a unit test must assert no unissued card can enter the top K."
2. **MEDIUM — §6 overstatement (line 126):** "the second rules out the interpretation that v2 makes a simple pre-edit margin policy selective at 80%." From saved PTB-XL fold-10 rows, ranking issued cards by `margin_top1_top2_before` gives **40/50 = 80.0%** (all 50 issued; Wilson 67.0–88.8%); corrected issued-only logistic gives 42/50=84.0% (Wilson 71.5–91.7%). This is post hoc on a burned split and cannot be confirmatory, but CinC's 33/50=66.0% only fails to replicate, it does not rule out the PTB-XL post-hoc 80%. Reword: "CinC does not replicate 80% (33/50=66%); on burned PTB-XL rows the same margin ranking is exactly 40/50 post hoc (lower bound 67.0%), so neither establishes selective issuance."
3. **LOW — §3.1 line 58 attribution:** "PowerCons reached 73.3% and AsphaltRegularityUni 60.0% after 88.9%/84.4% in development" reads as both; 88.9/84.4 is Asphalt PV4 LOSO/WG. PowerCons dev was 86.7% (13/15 and 26/30 dev). Split the clauses.
4. **LOW — §3.1 "Table 1 lists them":** Table 1 has the 13 v1 completed + aborted rows, not the two gate v2 tests. Say explicitly "Table 1 lists the v1 series; gate v2 tests are in Section 5." Optionally note total burn registry = 20 (16 clean + 4 earlier non-clean).
5. **LOW — figures script maintainability:** Fig.2/Fig.3 values are hard-coded rather than read from frozen reports; currently correct, but add loading from reports or assertions in tests to prevent drift. No test currently guards Q1 figure/paper numbers.

## Not verified

Raw PTB-XL/CinC signals/models were not re-executed; verification uses frozen reports and saved rows. References were not bibliographically audited.
