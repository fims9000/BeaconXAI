# IDEAS_ANALYSIS — Idea Analyst triage of Dreamer proposals (23–24 Dec 2026)

Status: independent read-only analysis. No existing file modified; no commit; no TEST read; no `aeon`/dataset loading; no submission/external communication (Sponsor only). Inputs: `.research/IDEAS.md`, `.research/STATE.md`, `.research/CLAIMS.md`, `docs/beacon_2026/paper_draft_en.md`, `docs/beacon_2026/audit_benchmark_ru.md`, `artifacts/prospective_triage_audit_2026_12_24/summary.md`, `artifacts/preverification_policy_v2_2026_12_23/summary.md`, `artifacts/preverification_selective_2026_12_22/summary.md`; pending dirs `artifacts/presearch_triage_audit_2026_12_24/` and `artifacts/confidence_tier_audit_2026_12_24/` were inspected only for status, not re-run. arXiv metadata for four cited items was checked on 23 Dec 2026.

## 1. Scoring rubric

Scores 1–5 (5 = best). Dimensions: **Align** = stays on the BEACON-XAI last line (counterfactual cards / verification / selective issuance / time-series XAI); **Ground** = evidence grounding in current artifacts; **Nov** = novelty vs existing repo results and cited literature; **Feas** = feasibility on saved TRAIN-only artifacts (5 = already done; 1 = needs raw regeneration/new data); **Fals** = falsifiability / pre-specifiable decision rule; **Q1** = realistic Q1 contribution as a paper unit; **Drift** = gimmick/drift risk (1 = low, 5 = high; higher is worse). "Now" reflects post-Rank-1-audit status.

## 2. Structured analysis per idea

### Rank 1 — Gate-Blind Prospective Triage Audit (H1a–H1d), incl. split-CRC
- **Core claim.** Gate-conditioned policies (H4/SC6/MPAG) owe their selective precision to gate proxies; restricting to pre-verification features opens a circularity gap Δ≥0.10 (H1a); no gate-blind score is viable under LODO (H1b); split-CRC fails exchangeability/vacuity at this n (H1c); marginal guarantees hide class disparities, Mondrian is vacuous (H1d).
- **Status.** Already executed 24 Dec 2026, pre-registered protocol before scoring, 42 blocks + 24 dev files, TRAIN-only. Results: H1a **not confirmed** on primary endpoint (Δ H4−PV4 on 42 blocks LOSO = −0.003, 95% CI crosses 0; dev-only L3 Δ≈+0.11; L4+ secondary Δ = +0.089 blocks / +0.184 dev, CIs exclude 0); H1b **no viable gate-blind prospect** (V2_logistic_L4 15/24 files but 3/7 datasets, mean L3 0.745; PV4 1/7; H4/SC6 also fail); H1c **exchangeability + vacuity failure** (fold risk≤α 0.03–0.21 blocks / 0.03–0.43 dev at α=.20; empty folds 63–94% blocks; non-empty violation 0.31–0.72); H1d **mechanical rule fires in 2/6 dev cells but substantively infeasible** (Mondrian zero-selected class cells 0.52–0.56).
- **Alignment.** Fully on the last line; directly explains PV4's 60% TEST failure and the gate-conditioned positives. **Novelty.** Evaluation-protocol/negative audit for counterfactual-card issuance; hedged as "within this evidence pack" — acceptable, not a field-first claim. **Feasibility.** Done; ~17 s CPU; zero new calls. **Falsifiability.** Best in the set (four pre-specified rules). **Q1 value.** Moderate: rigor/negative-result contribution; not a method, and the primary circularity hypothesis failed. **Drift/gimmick.** Low.
- **Verdict.** KEEP as the paper's evaluation-protocol section (already integrated into `paper_draft_en.md` §5/abstract); DO NOT re-run or re-slice on the same data. Report L4+ gap strictly as secondary/exploratory, never as confirmed H1a. Note the denominator: "≥6/8 datasets" but only 7 eligible (sleep 0 files); threshold not met either way.

### Conformal / selective risk control (component of Rank 1)
- **Core claim.** Split-CRC/LTT can turn criterion 2 into a distribution-free statement; the likely result is an assumption audit rather than a rescue.
- **Evidence.** Executed inside H1c and negative: marginal-CRC reference preserves some coverage but violates conditional risk on 60–78% of non-empty folds (pooled risk 0.30–0.43 vs α=0.20). Dreamer's own warning ("would be false advertising under non-exchangeability") is now supported by numbers.
- **Feasibility/novelty.** Fully feasible on saved artifacts (done); literature refs 21–23 are real (arXiv:2208.02814 verified: Angelopoulos, Bates, Fisch, Lei, Schuster, Conformal Risk Control; ICLR 2024). Novelty is in the application/audit, not the method. **Verdict.** KEEP as measured negative result; reject any wording implying a guarantee was obtained.

### Rank 2 — Pre-search explainability triage ("Refuse Before You Search")
- **Core claim.** Pre-search features (uncertainty, target rank/margin, class balance) can abstain before donor search and cut `model_calls` at matched precision/coverage.
- **Evidence/grounding.** Pre-edit features and `model_calls` are indeed stored; row provenance is `explain_best_target(selection="working")`, so any saved-artifact result is feature-level only, not true pre-search. The "saves calls" claim is **unproven and currently pending**; the 497/915/599 vs 2,654 comparison is an unequal-budget proxy and cannot support cost claims.
- **Novelty.** Closest work is Stradiotti et al., arXiv:2507.12900 (verified 23 Dec 2026: "Knowing What You Cannot Explain: Learning to Reject Low-Quality Explanations", REX/LtX — a post-hoc rejector of explanation quality trained on machine + human labels for attribution explanations). It is neither pre-search nor counterfactual interval cards, so a narrow scope survives, but the general "learn to reject low-quality explanations" idea is occupied and must be cited. No unverified "first" language allowed.
- **Feasibility/falsifiability.** First-pass feasible on saved artifacts; true prospective test needs regeneration. Decision rule (LODO ≥0.80@25% on ≥6/8, or PV4 within 5 pp and ≥40% call cut) is clear but very likely to fail given H1b and 7 eligible datasets. **Pending run** under `artifacts/presearch_triage_audit_2026_12_24/` (protocol only at inspection).
- **Verdict.** CONDITIONAL: wait for the pending run; if pre-specified rules fail, report as final negative and do not iterate; if they pass, treat as EXPLORATORY and design — not run — a future gate-blind protocol. Not a paper headline.

### Rank 3 — Confidence-qualified gate certification (finite-sample tiers)
- **Core claim.** Clopper–Pearson lower-bound tiers ("certified L3") reduce overstatement of binary gates (2/2 donors, 100 masks, ≥4/5 noise).
- **Evidence.** Raw counts are mostly not stored (only booleans); specificity is reconstructed from the 90/100 contract and transport assumes 2 held-out donors, so tiers are partly assumptions, not observations. The audit directory now contains a draft `summary.md` (brief treated it as pending; I did not re-run it). Its reported verdict is "measurement caution, not a method": L3+ certified = official (ceiling/tautology), L4+ demotes cards, LODO delta 0.000 (L3+) / negative (L4+ cp_level), 15/24 dev files lack noise counts.
- **Verdict.** KEEP only as a cautionary measurement note if confirmed by Evaluator/Reviewer; do not present as method. Ceiling/tautology risk is decisive.

### Rank 4 — Mondrian (class-conditional) risk control
- **Core claim.** Class-conditional thresholds expose/reduce class-asymmetric validity (Flood 18/20, 20/20 class 1; Flood2 class0 0/40; MTW class5 7/30).
- **Evidence.** Disparity is real and now quantified (H1d: large gaps; e.g., PV4 dev Flood1 class0 0.30 vs class1 0.82). Mondrian thresholds at per-class n≈2–15 deselect whole classes (0.52–0.56 zero-selected cells), so no substantive coverage-preserving fix. Novelty low-to-moderate; it is a fairness/audit endpoint, not a standalone result. **Verdict.** KEEP as a reported endpoint of the audit; REJECT as a separate run or headline.

### Rank 5 — Gate-blind protocol v3 (regenerate TRAIN cards without gate-derived target selection)
- **Core claim.** Only a clean fix is regenerating TRAIN cards whose target/selector never uses W, `*_after`, or gate tuple.
- **Evidence.** Correct diagnosis of residual target-selection circularity (documented in both v2 and selective summaries). But: requires raw TRAIN regeneration and compute; no unburned clean TEST remains; the prerequisite (a viable gate-blind signal under LODO) failed H1b (best 3/7 datasets).
- **Falsifiability.** Decision rule is reasonable, but cannot be confirmed without fresh external data. **Verdict.** BLOCKED / REJECT for now; keep only as future-work condition ("only after independent data and LODO ≥6/7–8/8").

### Fuzzy / soft interval membership
- **Core claim.** Graded gate memberships could smooth brittle binary gates and improve selective ranking.
- **Evidence.** Mathematically close to rank-average/ECDF reparameterisations already tested (PV4, V2_rankavg_*); repo already has historical `fuzzy_policy*`; raw soft counts mostly unavailable; would weaken the crisp L0–L5 contract; no literature in pack shows transfer gain under shift. Softened fields available only partially (`g_noise_rank_count`). **Verdict.** REJECT as headline; optional one-line discarded-alternative only.

### KAN / spline-KAN scoring
- **Core claim.** Interpretable additive spline functions (KAN) as validity/gate surrogate.
- **Evidence.** n≈40–180 per fold; equivalent to spline GAM; no transfer mechanism; dependency/reproducibility cost; "KAN for card validity" not new vs existing logistic surrogates. Citation verified: Liu et al., arXiv:2404.19756, "KAN: Kolmogorov–Arnold Networks", ICLR 2025 — real paper, but irrelevant novelty here. **Verdict.** REJECT (bandwagon/drift).

## 3. Score table

| Idea | Align | Ground | Nov | Feas | Fals | Q1 | Drift(1=low) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Rank 1 Gate-Blind audit (done) | 5 | 5 | 3 | 5 | 5 | 3 | 1 | Keep (completed) |
| Conformal/CRC component | 4 | 5 | 3 | 5 | 5 | 3 | 2 | Keep as negative result |
| Rank 2 Pre-search triage | 5 | 4 | 3 | 4 | 4 | 3 | 1 | Conditional (pending) |
| Rank 3 Confidence tiers | 3 | 4 | 2 | 5 | 4 | 2 | 2 | Conditional / caution only |
| Rank 4 Mondrian | 4 | 4 | 2 | 4 | 4 | 2 | 2 | Keep as endpoint |
| Rank 5 Protocol v3 | 5 | 3 | 4 | 1 | 3 | 3 | 2 | Blocked / future |
| Fuzzy membership | 2 | 2 | 1 | 3 | 2 | 1 | 5 | Reject |
| KAN scoring | 1 | 1 | 1 | 2 | 2 | 1 | 5 | Reject |

## 4. Citation and evidence hygiene

1. **Refs 21–24 are not in the paper draft reference list.** `paper_draft_en.md` lists refs 1–10 only; refs 17–29 live in `manuscript_reliability_audit_ru.md`. They are real local entries (CRC: arXiv:2208.02814, verified; Traub et al.: arXiv:2407.01032, verified; Stradiotti et al.: arXiv:2507.12900, verified with authors Stradiotti, Pesenti, Teso, Davis and v3 17 Mar 2026), but Librarian must import and format them before any manuscript citation. Dreamer's phrase "refs 17–24 exist in the pack" is accurate; "paper/audit reference lists" was imprecise.
2. **Unverified candidate readings:** Vovk et al. 2005 (Mondrian), Lee et al. 2016 / Benjamini–Hochberg (post-selection), Zadeh 1965 / fuzzy-rule XAI, and "beyond Barber et al." methods remain unverified; not used as load-bearing claims. KAN citation is verified real but idea rejected.
3. **Claims altered by new evidence.** "Circularity Δ primary ≥0.10" is now falsified on the pre-specified endpoint (not merely unconfirmed); "exchangeability fails" is now supported as an exploratory TRAIN-only stress-test result, not a theorem; "pre-search saves calls" remains unproven/pending. No artifact shows saved ARTIFACTS for a pre-search call-reduction result.
4. **Minor imprecision.** "n per block is 60–360 (≈40–120 issued)" does not match the inspected artifacts (42 blocks = 60 cards each; dev files 60–120 rows); correct before reuse. H1b threshold "6/8" vs 7 eligible datasets should be stated.
5. **No invented refs found**; Dreamer's "first within this evidence pack" hedge is acceptable, but must not be upgraded to field-level priority language.

## 5. Priority question and filter

Rank 1's outcome **does change the priority**. The hoped-for headline (quantified circularity gap ≥0.10) failed on its primary endpoint; what remains is (a) an exploratory evaluation-protocol audit showing no viable gate-blind policy under LODO and split-CRC exchangeability/vacuity failure, (b) a secondary L4+ circularity signal (post-hoc, cannot carry the paper), and (c) large class-conditional disparities with vacuous Mondrian. With all 11 clean TESTs burned, n tiny (60–128), sibling/family overlap, and 0/24 external replication, any further subgroup search on the same saved TRAIN artifacts would compound post-hoc selection rather than add confirmatory evidence. **No new experiment on existing data is worth running beyond the already-launched pending Rank 2/3 audits.** If Rank 2 fails its pre-specified rule (likely) and Rank 3 stays "measurement caution", the project should finalize the evaluation-protocol/audit paper rather than hunt for a method claim.

Keep: Rank 1 audit (as §5/abstract material), conformal as measured negative, Mondrian as endpoint. Conditional: Rank 2 (only if its pre-registered LODO/call rule passes; then exploratory only), Rank 3 (only as caution). Reject: fuzzy, KAN, any new TEST, any "SOTA/first/causal/human-validity" framing. Blocked: Rank 5 until genuinely new external data and a viable gate-blind signal exist.

## 6. Recommendation to Scientist/Director

**One concrete next step: run the finalization gate (stop new TRAIN experiments after Rank 2/3 report).** Concretely: Director asks Scientist/Librarian to freeze the paper as an evaluation-protocol/audit benchmark; merge Rank 1 audit results into §5 (already present) and Limitations with the exploratory wording, the L4+ secondary caveat, the 7-eligible-dataset denominator, and a correct reference list including refs 17–24; incorporate Rank 2/3 outcomes only as pre-registered negatives or exploratory notes; Reviewer runs a read-only consistency/leakage pass; Hookkeeper runs `scripts/harness_squared.py validate`, lock-hash test, `pytest -q`. **Acceptance criteria:** (i) every number traceable to a saved report; (ii) no audit claim upgraded above EXPLORATORY/NEGATIVE in `CLAIMS.md`; (iii) no "first/nobody/first in field", no guarantee/SOTA/causal/human claim; (iv) no new TEST opened, all TESTs remain burned; (v) references 17–24 present with verified metadata; (vi) `pytest` and hash checks pass; (vii) submission/external communication left solely to the human Sponsor. If Rank 2 unexpectedly passes, do not open TEST — record it as exploratory and propose a future frozen protocol contingent on new external data.

## 7. Limits of this review

Local artifacts and four arXiv pages only; no systematic literature search, no DOI resolution for all refs, no access to primary datasets; pending Rank 2/3 were not re-run and Rank 3's draft summary was not independently audited. Novelty statements are "within the inspected evidence pack". Checked 23–24 Dec 2026.

## Addendum 24 Dec 2026 (post-completion status)

Rank 2 (pre-search triage) and Rank 3 (confidence tiers) completed after this analysis was written. Rank 2: REJECT — all six G0 scores fail; LODO 0/8 datasets; call cut vs PV4 0.9–18.0%; `artifacts/presearch_triage_audit_2026_12_24/`. Rank 3: MEASUREMENT_CAUTION_NOT_A_METHOD — tautological 100% realized precision, LODO L3+ Δ 0, L4+ cp_level −0.079; `artifacts/confidence_tier_audit_2026_12_24/`. Citation notes above were superseded by the Reviewer P0 fix: EN draft now has 17 cited refs (no wrong arXiv IDs, no duplicate Geifman, REX included). The finalization recommendation stands: evaluation-protocol/audit paper; no new experiments on saved TRAIN artifacts.
