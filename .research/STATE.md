# STATE (23 Dec 2026)

Current phase: clean TEST series complete; feasible unburned aeon datasets exhausted.

## Summary

- Clean leak-free one-shot TEST protocols opened/burned: 11 (10 completed + 1 aborted).
- Positive under both frozen co-primary criteria (4): MPAG, MiddlePhalanxTW/H4, FloodModeling1_disc/SC6, FloodModeling3_disc/SC6.
- Negative (6): SyntheticControl, Computers k=4, DPAG, PowerCons, AsphaltRegularityUni/PV4, FloodModeling2_disc/SC6.
- Aborted (1): ProximalPhalanxTW (class0=2 TEST windows <5).
- Audit benchmark: 82 rows; 15 clean TEST rows; 42 clean dev blocks; 10 policy-level TEST; 15 historical all-target.
- Harness ledger: 4 verified_confirmatory, 4 negative, 1 aborted, 1 exploratory, 3 assumptions.
- Tests: `pytest -q` — 642 passed; docs links — 1029 checked, 0 broken.

## Gate status

- Director: current priority = preserve honest evidence, decide between new external idea vs finalization; human Sponsor owns submission.
- Scientist plan: `.research/CLAIMS.md` and protocols frozen; no new TEST candidates currently.
- Data Steward lock: `.research/config_locked.json` + `.research/config_locked.sha256`.
- Engineer run: all confirmatory runners committed; no active run.
- Evaluator verify: `artifacts/audit_benchmark_2026_12_19/report.json` rebuilt (82 rows).
- Reviewer: `.research/reviews/` (index); verdicts PASS/CONDITIONAL documented.
- Librarian: this STATE/CLAIMS/SOURCES set; `artifacts/burned_tests.md` complete.
- Hookkeeper: `scripts/harness_squared.py validate` OK; full pytest OK.

## Blocked / exhausted

- Available unburned aeon datasets exhausted: screens 1–8, 108 unlisted `tsc_zenodo` keys → only weak, multivariate C>12, huge, or already used sets.
- Pre-verification policy v2 did not beat H4/SC6; PV4 failed Asphalt TEST (60%).
- L4+ selectivity, human evaluation, equal-budget official TS-CF baselines remain open.

## Next decision (Director/Sponsor)

Either (a) new external dataset/idea outside the current aeon pool, or (b) finalize the package (paper/EN versions, final audit, handoff). No submission/external communication by agents.
