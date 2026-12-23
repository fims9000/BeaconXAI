# STATE (24 Dec 2026)

Current phase: clean TEST series complete; feasible unburned aeon datasets exhausted.

## Summary

- Clean leak-free one-shot TEST protocols opened/burned: 11 (10 completed + 1 aborted).
- Positive under both frozen co-primary criteria (4): MPAG, MiddlePhalanxTW/H4, FloodModeling1_disc/SC6, FloodModeling3_disc/SC6.
- Negative (6): SyntheticControl, Computers k=4, DPAG, PowerCons, AsphaltRegularityUni/PV4, FloodModeling2_disc/SC6.
- Aborted (1): ProximalPhalanxTW (class0=2 TEST windows <5).
- Audit benchmark: 82 rows; 15 clean TEST rows; 42 clean dev blocks; 10 policy-level TEST; 15 historical all-target.
- Harness ledger: 4 verified_confirmatory, 4 negative, 1 aborted, 4 exploratory (PV4_exploratory, gate_blind_audit, confidence_tier_audit, presearch_triage_audit; CLAIMS.md also lists preverification_v2 and empirical_negative_v2), 3 assumptions (16 claims total).
- Tests: `pytest -q` — 643 passed; docs refs/links rechecked after audit integration.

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

## Gate-blind prospective triage audit (24 Dec 2026)

TRAIN-only audit on saved artifacts (`artifacts/prospective_triage_audit_2026_12_24/`, protocol written before scoring): H1a primary circularity Δ H4−PV4 on 42 blocks LOSO = −0.003 (95% CI crosses 0; L4+ secondary Δ = +0.089 positive); H1b LODO no viable gate-blind prospect (PV4 1/7 datasets, best V2_logistic_L4 3/7, mean L3 0.745, threshold ≥6/8 not met; H4/SC6 also fail); H1c split-CRC α=.20 fails exchangeability/vacuity (non-empty violation 0.31–0.72; empty folds 63–94% blocks); H1d class-conditional gaps large and Mondrian vacuous (class deselection). Status: EXPLORATORY/negative audit — no new TEST opened, no VERIFIED claim.

## Confidence-qualified gate certification audit (24 Dec 2026)

TRAIN-only study (`artifacts/confidence_tier_audit_2026_12_24/`): finite-sample CP95 tiers on stored gate evidence (transport 2/2 lower 0.158, specificity 90/100 lower 0.824, noise 4/5 lower 0.284). Calibration on dev is 100% but tautological (labels are deterministic functions of the same gate booleans); LODO L3+ delta 0.000, L4+ cp_level -0.079 matched@25% / AP -0.210, cp_strength 0.000; tiers heavily demote/vacuous (dev L4+ 678->154; 15/24 files zero tier 4). Verdict: MEASUREMENT_CAUTION_NOT_A_METHOD (cosmetic relabelling risk). No TEST, no VERIFIED claim.

## Idea Analyst triage (24 Dec 2026)

`.research/IDEA_ANALYSIS` (`IDEAS_ANALYSIS.md`): after Gate-Blind audit the project should finalize as evaluation-protocol/audit paper; no new experiments on saved TRAIN artifacts (Rank 2/3 have since completed and are integrated as negative/measurement-caution results). Rank 1 keep as exploratory negative (L4+ secondary only); conformal keep as measured failure of exchangeability (no guarantee language); Rank 2 was conditional on the pre-specified LODO/call rule and failed (REJECT); Rank 3 measurement caution; fuzzy/KAN and SOTA/causal/human claims reject; protocol v3 blocked (needs new external data). Citation hygiene fixed 24 Dec after Reviewer P0: EN refs rebuilt as 17 cited entries (removed wrong/uncited arXiv 11–14 and duplicate Geifman; kept Hendrickx/Pugnana/Traub/Angelopoulos/Barber/Stradiotti); "60–360 / ≥6/8" wording corrected; Rank 2/3 completed and integrated as negatives/caution.

## Pre-search triage audit (24 Dec 2026)

TRAIN-only study (`artifacts/presearch_triage_audit_2026_12_24/`, protocol fixed before scoring): all six G0 pre-search scores fail the pre-registered rule. LODO 0/8 datasets (0/7 eligible) reach L3>=0.80@cov>=0.25; best dev mean L3 0.522/0.549 (PS_logistic_G0_L3) vs PV4 0.681/0.667 (paired G0−PV4 −0.159 to −0.287, CIs exclude 0); selected-subset model-call cut vs PV4 only 0.9–18.0% (<40%) with 15.9–28.7 pp precision loss; class-conditional thresholds fail 42-block LOSO worst-class test. Verdict: REJECT pre-search G0 triage on saved TRAIN artifacts (honest exploratory negative); no TEST, no VERIFIED claim.

## Next decision (Director/Sponsor)

Either (a) new external dataset/idea outside the current aeon pool, or (b) finalize the package (paper/EN versions, final audit, handoff). Gate-blind protocol v3 requires future external data and must first clear LODO ≥6/8; currently no viable prospective gate-blind policy. No submission/external communication by agents.
