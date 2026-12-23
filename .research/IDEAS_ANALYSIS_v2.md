# IDEAS_ANALYSIS_v2 — Idea Analyst triage of Dreamer v2 (checked 23 Dec 2026)

Status: independent read-only triage. This new file is the only file written; no existing file was edited; no commit; no TEST array, `aeon`, or dataset was opened; no experiment was run. Inputs: `.research/IDEAS_v2.md`, `ROLES.md`, `IDEA_ANALYZER_BRIEF.md`, `STATE.md`, `CLAIMS.md`, `IDEAS_ANALYSIS.md`, the three 24 Dec audit `summary.md` files, `docs/beacon_2026/paper_draft_en.md`, and read-only inspection of `beaconxai/explainer.py` plus the H4/SC6/PV4 confirmatory scripts. Artifacts are dated 24–25 Dec in the repo; this check is dated 23 Dec 2026.

## 1. Verdict

**STOP research experiments and finalize the current evaluation-protocol/audit paper.** GT-BEACON is the strongest v2 idea in principle, but it is **not implementation-ready**, its novelty is narrower than claimed, and its synthetic PASS branch cannot validate real-world BEACON claims. The current paper already has a defensible contribution: donor-isolated counterfactual cards, a clean one-shot TEST series with four positives and six negatives, and a TRAIN-only audit showing gate-conditioned circularity, no viable gate-blind LODO policy, and exchangeability/vacuity failure. Adding a lower-tier synthetic bench now is optional scope, not a prerequisite.

## 2. Literature / closest-source matrix

Status: `VERIFIED` = primary metadata checked today or in the frozen repo; `PARTIAL` = metadata from the frozen draft/search only, DOI not independently resolved. No systematic review; absence of an exact match is not evidence of priority.

| Source | Identifier | Task / mechanism | Relation to v2 | Status / check |
|---|---|---|---|---|
| Delaney, Greene, Keane 2021, Native Guide | DOI https://doi.org/10.1007/978-3-030-86957-1_3 | Instance-based interval/subsequence counterfactuals for time series | Establishes interval/donor CF; not verification gates | PARTIAL — frozen paper ref; Crossref returned 429 |
| Bahri et al. 2024, DiscoX | https://doi.org/10.1007/s10618-024-01028-9 | Discord-based CF for time-series classification | Interval CF family; not gate calibration | VERIFIED — Crossref title/authors/year |
| Li et al. 2026, CF Bake-Off | https://doi.org/10.1007/s10994-026-07056-4 | Review/evaluation of 16 CF methods on 20 UCR datasets | Validity/proximity/sparsity/plausibility; no donor-transport gate calibration | VERIFIED — Crossref |
| Höllig et al. 2023, XTSC-Bench | https://arxiv.org/abs/2310.14957 | Benchmark for time-series explainers, incl. synthetic data with ground truth | Closest generic synthetic-GT benchmark; attribution-oriented, not BEACON card/gates | VERIFIED — arXiv metadata |
| Baer 2026, xaitimesynth | https://arxiv.org/abs/2603.06781 | Additive background + localized class-discriminating feature; known GT mask | Very close to GT-BEACON's generator/interval-recovery idea; attribution, not CF gates | VERIFIED — arXiv metadata |
| Ma et al. 2026, TimePNS | https://arxiv.org/abs/2607.21573 | Counterfactual necessity for time-series explanation; synthetic GT + UCR | Very close to Rank 2 occlusion/necessity endpoint; preprint | VERIFIED metadata; PARTIAL — preprint, not peer-reviewed |
| Stradiotti et al. 2025/2026, REX | https://arxiv.org/abs/2507.12900 | Learning to reject low-quality attribution explanations | Closest selective-explanation work; post-hoc, not pre-search or CF cards | VERIFIED — arXiv title/authors/v3 |
| CEI 2024 | https://doi.org/10.1145/3627673.3679952 | Learning counterfactual explanations with intervals for TS classification | Confirms interval-CF mechanism is occupied | PARTIAL — search metadata only |
| XAI-Bench 2021; XAI-Units 2025; TimeClaimBench 2026 | NeurIPS D&B / FAccT / EMNLP URLs | Synthetic ground-truth XAI benchmarks and unit-test benchmarks | General precedent for controlled synthetic bench-validity claims | PARTIAL — search results; not all DOI-resolved |

## 3. What is already known

- Counterfactual **interval** explanations and donor/subsequence replacement for time series are established (Native Guide, DiscoX, CEI, FastPACE, CoMTE; Li et al. 2026). BEACON's novelty is the verification protocol, not interval CF itself.
- **Synthetic ground-truth time-series XAI benchmarks already exist**: XTSC-Bench, xaitimesynth, XAI-Bench, TimeClaimBench. Known localized class-discriminating features/masks are a standard way to test localization. Therefore "controlled synthetic interval-injection bench" is **not novel in general**; at most the application to BEACON's donor-isolated card gates and selective issuance is new.
- **Occlusion/deletion necessity** is a standard faithfulness proxy; TimePNS explicitly frames counterfactual necessity for time series. It is model-relative, not class ground truth.
- **Selective prediction / reject option / conformal risk control** are established and already audited here: saved-artifact LODO has no viable gate-blind policy; split-CRC fails exchangeability/vacuity; CP tiers are tautological and demote cards; pre-search G0 triage fails.
- BEACON's clean TEST series gives four positives (MPAG, MTW/H4, Flood1/SC6, Flood3/SC6) and six negatives; gate-conditioned criterion 2 is partly circular; the L4+ secondary contrast is positive (+0.089 blocks, +0.184 dev), but the pre-specified L3+ primary contrast failed (Δ = −0.003).

## 4. Challenge to Rank 1 (GT-BEACON)

### 4.1 Is a synthetic bench legitimate?
Yes, **as a complementary controlled bench-validity/calibration test, not as a substitute for real data**. The lab rule "do not substitute synthetic data for real data" is violated only if the synthetic PASS is presented as real-world validity or used to replace the real audit. P06 explicitly separates evidence levels: synthetic/control-fixture success does not establish universal or real-world effectiveness. The real-data audit remains primary. Toy/scope-creep risk is nevertheless **high**: reviewers may ask why an audit paper needs a synthetic toy, and the paper's existing evidence is already self-contained. A PASS branch is publishable honestly only with the wording: *"In this controlled generator, gate levels did/did not track recovery of the known class-defining interval; this is a bench-validity result, not confirmation of real-data validity."* "PASS-CIRCULAR" is a constructive confirmation of the audit story, not a new positive. "PASS-REAL" is still synthetic and cannot rescue external validity.

### 4.2 Is "fresh gate-blind card construction" implementable with existing code?
**No, not as stated.** `BeaconExplainer.__init__(model, X_train, y_train, classes=None, config=None)` accepts finite synthetic `[N,T,C]` numpy and a callable/`predict_proba` model, so the explainer can consume synthetic windows. But:

- `explain_best_target(window, source_id=None, selection="working"|"verified")` has **no gate-blind target selector**. `"working"` ranks targets by `issued`, `working_confidence`, `target_probability_after`, `target_probability_before`, `-target_class`; `"verified"` ranks by `verification_level` (held-out gates). Both use gate-derived or post-edit information.
- `BeaconConfig.candidate_selection` (`"length_balanced"` or `"margin_top"`) only orders **working-success masks**; it is not target selection. The proposal conflates the two.
- `explain()` selects the final mask with `_select_candidate`, whose default `ranked_cal` key uses `specificity_calibrated_ranking`, `seam_working_pass`, `minimal`, `noise_ranking_both_flip`, and margin. Thus **mask selection is working-gate-conditioned** even if the target is fixed. `selector="first_fit"` exists, but it is a different policy, not the official card pipeline.
- H4/SC6/PV4 are not in `explainer.py`. H4 uses a frozen real-data logistic model and five features (including `p_target_after`, `margin_top1_top2_after`); SC6 uses frozen real-data reference quantiles and six features (including post-edit features); PV4 is a rank-average of three pre-verification features. Applying frozen real-data references to synthetic data is out-of-distribution; refitting them on synthetic changes the policy. The proposal must pre-specify frozen-vs-refit and cannot claim "H4/SC6 recomputed" without new coupling code.

Consequently, a project run now would have to add new selector code and new policy-feature code, or accept a **working-gate-conditioned** card pipeline and stop calling it gate-blind. That is a new variant, not the existing BEACON pipeline.

### 4.3 Are H1/H2 thresholds pre-specifiable and not tuned?
They can be written down before scoring, but they are **arbitrary, not power-justified**, and the success rule is too broad. H1 (ρ ≥ 0.30 with cluster-bootstrap CI excluding 0 in ≥2/3 families AND L4+ recovery ≥ 0.60) is a conjunction of effect-size and absolute-level bars; with n≈120/stratum, a true ρ=0.30 has low power to exclude 0, while L4+ ≥0.60 is a high bar for a gate designed for flip robustness. H2 (Δ ≥ 0.10 → PASS-REAL; Δ ≤ 0.05 with CI upper < 0.10 → PASS-CIRCULAR) has **two PASS branches plus INCONCLUSIVE**; "either PASS branch is reportable" plus H1 means the overall success event is broad and multi-directional. The "≥2/3 families" rule multiplies endpoints. The bench-valid gate (L1 recovery in [0.20,0.70], issued ≥30%) conditions on observed L1 recovery, so using only the passing stratum for H1 would select on the outcome; using all strata may be dominated by floor/ceiling. "Three SNR levels" in the hypothesis vs "two difficulty strata" in the minimal implementation is inconsistent. Pre-specification yes; "not tuned" only procedurally; treat as exploratory.

### 4.4 Compute and wall-clock
Existing confirmatory runs show ≈3.5 s/card and ≈13k model calls/card (e.g., ~32M calls for 42 blocks × 60 rows). 720 cards ≈ 0.7 CPU-h; 1,080 cards ≈ 1.1 CPU-h. With synthetic model fits, H4/SC6/PV4 feature code, cluster bootstrap, and reruns, **1–4 CPU-h** is realistic; the 6 CPU-h cap is plausible. **Two working days is tight** because the selector/policy code and protocol review are the real cost, not the cards.

### 4.5 Protocol holes
1. **Generator leakage / donor contamination**: class-B donor fragments may themselves contain the class-defining pattern; replacing a wrong interval can flip the model because of the donor's pattern, making a "spurious" flip not spurious. Pre-register donor region construction.
2. **Class-defining interval triviality**: if the class is defined by one interval, any mask overlapping it may flip; IoU≥0.5 can be easy, and the easy stratum may be trivial. If the model uses a global statistic and ignores location, recovery is meaningless. Pre-register model family and identifiability checks; report all strata.
3. **Ceiling/floor and selection**: the bench-valid gate can select the one non-ceiling stratum. Pre-register whether H1/H2 use all strata or a fixed stratum, and report ceiling/floor rates.
4. **No TEST confirmation**: synthetic PASS cannot confirm real behavior; no external validity.

## 5. Rank 2 (occlusion-necessity) — not gate-free enough

The endpoint `N(x)` is not gate-derived, so it breaks the **label tautology**. It is not independent of the model or selection: `N(x)` is the interval whose deletion most reduces the **same fitted model's** true-class probability, and the card is also selected to flip that model over the same length grid. This is a model-relative faithfulness proxy, not class truth; correlation with gates can reflect shared model sensitivity. Saved rows also retain `explain_best_target(selection="working")` provenance; regenerating cards needs the missing gate-blind selector. Likely another negative; TimePNS/occlusion literature already occupies the endpoint. **Reject/blocked.**

## 6. Rank 3 (m-of-k donor certification) — cosmetic transport repair

Using actual m/k held-out donors is better than assuming 2/2, but it **repairs one gate's measurement**; labels remain gate-derived, official L3+ is deterministic from gates, and the gain can only appear on L4+/L5+ or coverage. With k=8, a 95% lower bound >0.50 is strict (likely requires 8/8 or near-perfect transport), risking heavy demotion/vacuity; donor availability for small classes is uncertain. The confidence-tier audit already found CP tiers tautological/demoting. At best a measurement-caution appendix, not a headline. **Reject/caution.**

## 7. Rejected ideas

Adaptive gate ordering/cost-normalized yield: final accepted set is an order-independent conjunction; accounting only. Cluster/hierarchical CP, weighted CP, LTT: exchangeability failure already measured; n=8 datasets; rehash. Mondrian/tiers v2: already negative/vacuous and tautological. New external real dataset: no viable gate-blind policy exists; circular if H4/SC6; future conditional only. Equal-budget NG/SHAP/LIME or human study: out of scope/compute, not a mechanism. KAN/fuzzy/neural surrogate/foundation scorer: drift, no new label, tiny n. Another subgroup/threshold search: compounds post-hoc selection.

## 8. Score table

Scores 1–5 (5 best); Drift 1=low, 5=high. Prior = subjective honest probability of a publishable positive result.

| # | Idea | Align | Ground | Novelty | Feas | Falsif | Q1 | Drift | Prior | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | GT-BEACON synthetic bench | 4 | 3 | 2 | 3 | 3 | 3 | 3 | 0.25–0.35 | STOP / park as separate future protocol |
| 2 | Occlusion-necessity (TRAIN) | 4 | 3 | 2 | 3 | 3 | 2 | 2 | 0.20 | Reject / blocked |
| 3 | m-of-k donor certification | 4 | 4 | 2 | 3 | 3 | 2 | 2 | 0.20 | Reject / measurement caution |
| 4 | Adaptive gate order | 3 | 4 | 1 | 5 | 3 | 1 | 2 | — | Reject |
| 5 | Cluster/hierarchical CP, LTT | 3 | 4 | 1 | 4 | 3 | 1 | 2 | <0.10 | Reject |
| 6 | Mondrian / tiers v2 | 2 | 5 | 1 | 5 | 2 | 1 | 3 | — | Reject |
| 7 | New external real data | 4 | 2 | 2 | 1 | 3 | 3 | 2 | low | Future conditional |
| 8 | Equal-budget SOTA / human | 2 | 1 | 2 | 2 | 3 | 2 | 4 | — | Reject now |
| 9 | KAN / fuzzy / neural | 1 | 1 | 1 | 2 | 1 | 1 | 5 | — | Reject |
| 10 | Another subgroup/threshold | 3 | 4 | 1 | 5 | 2 | 1 | 4 | — | Reject |
| 0 | **STOP / finalize current audit paper** | 5 | 5 | 3 | 5 | 5 | 3.5 | 1 | high | **Recommended** |

## 9. Honest gap and what is NOT novelty

**Gap:** there is still no independent, gate-untouched criterion for whether BEACON's verification gates certify recovery of class-defining evidence rather than only flip robustness; no real external replication; no formal selective guarantee. GT-BEACON addresses only a **synthetic calibration** of this gap, not real-world validity.

**NOT novelty:** synthetic ground-truth XAI benchmarks in general (XTSC-Bench, xaitimesynth, XAI-Bench, TimeClaimBench); interval counterfactual explanations; occlusion/deletion necessity; conformal/CP tiers; m-of-k donor resampling; ensemble/TTA/SHAP/occlusion as components; KAN/fuzzy/neural surrogates; adaptive gate ordering; Mondrian; another subgroup search; "first" or "nobody studied" claims.

## 10. Limits of this review

Read-only; no experiments; no TEST/aeon/dataset loading; signatures and confirmatory scripts inspected only. Literature search was limited; Crossref returned 429 for several DOIs, so some entries are PARTIAL; arXiv metadata was verified for XTSC-Bench, xaitimesynth, TimePNS, and REX. Compute estimates come from existing per-card runtimes, not a synthetic pilot. H1/H2 power was not simulated. All novelty statements are scoped to the inspected pack and targeted search; they are not field-wide priority claims.

## 11. Next step

1. **Freeze and finalize** the current paper as an evaluation-protocol/audit benchmark; do not add GT-BEACON to this submission.
2. Keep all audit claims at EXPLORATORY/NEGATIVE; no "first", no real-world/causal/SOTA/human-validity claim; correct the 7-eligible-dataset denominator; keep references verified.
3. Reviewer runs read-only consistency/leakage pass; Hookkeeper runs `scripts/harness_squared.py validate`, lock-hash check, and `pytest -q`; no TEST opened.
4. Park GT-BEACON as a **separate future protocol** only after: a truly gate-blind selector (target and mask) is implemented and code-audited; H4/SC6 frozen-vs-refit is pre-specified; H1/H2 are power-justified with a single directional success rule; generator leakage/identifiability and ceiling/floor are pre-registered; and the paper explicitly labels results bench-validity only.

**If the Director overrides and insists on a bounded pilot:** use binary synthetic data with a fixed known target, call `explain` directly with explicit target, use a pre-registered gate-blind/first-fit mask selector and declare it a new variant, do not recompute H4/SC6 from frozen real-data references, cap at 1.5 CPU-h and 2 days, and kill on bench-invalid, ceiling/floor, or any pipeline-gate conditioning. Do not present the pilot as the proposed GT-BEACON or as real-data evidence.
