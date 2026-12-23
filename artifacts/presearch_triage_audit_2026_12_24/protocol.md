# Pre-search explainability triage ("Refuse Before You Search") — pre-specified TRAIN-only protocol (24 Dec 2026)

Status: **written before any G0 score was computed in this study.** Only data
schemas, row counts, metadata, feature names, stored `model_calls`, provenance
flags, and the existing saved TRAIN-only univariate diagnostics
(`artifacts/selective_v3_2026_12_22/feature_diagnostics.json`) and summaries of
prior studies (`preverification_policy_v2_2026_12_23`, `prospective_triage_audit_2026_12_24`)
were read. This is an **exploratory, post-hoc-choice** audit (score family
informed by those diagnostics), not a confirmatory trial. No `aeon` import, no
dataset loading, no TEST array/file read, no existing file modified, no commit.

Executes **Dreamer Rank 2** of `.research/IDEAS.md`: pre-search refusal using only
features observable *before* candidate interval search/donor search begins.
Scope guard: read only saved feature JSONs with `official_test_arrays_read: false`,
`target_selection: "working"`, `candidate_selection: "length_balanced"`; write
only under `artifacts/presearch_triage_audit_2026_12_24/`; no TEST; no VERIFIED
claim; no submission/authorship decision.

## 1. Data (fixed, saved TRAIN-only artifacts only)

### 1.1 42 clean blocks
Loaded exactly via `artifacts/selective_v3_2026_12_22/analyze_v3.py::load_clean_blocks`
(30 files `artifacts/next_clean_candidate_2026_12_19/features/` + 24 files
`artifacts/replication_candidate_2026_12_19/features/`, 12 duplicate block keys
collapsed -> 42 unique; 60 cards/block = 2520 cards; 1765 issued; 782 L3+;
427 L4+; 21/42 blocks eligible with base L3 rate >= 0.30). 7 datasets (6 blocks
each): computers, distal_phalanx_outline_age_group,
distal_phalanx_outline_correct, middle_phalanx_outline_age_group,
middle_phalanx_outline_correct, proximal_phalanx_tw, semg_hand_subject_ch2.
Labels: `issued = labels.issued`, `L3+ = labels.L3`, `L4+ = labels.L4`.

### 1.2 Multi-dataset dev suite (24 files, 8 datasets)
Exactly the 24 existing TRAIN-only feature JSONs listed in
`artifacts/preverification_policy_v2_2026_12_23/run_policy_v2.py::DEV_FILES`
(MTW 3x120; Bone 2x60; Flood1 4x60; Flood2 3x60; Flood3 3x60;
AsphaltRegularity 4x60; AsphaltPavement 2x60 + 2x90; Sleep 1x60).
1680 rows; 1499 issued; 803 L3+; 678 L4+. Each file is scored separately with
`k = ceil(0.25 * n_rows)` (k=30 for 120, k=23 for 90, k=15 for 60); file
eligible if base L3 rate >= 0.30 (22/24 files; Bone ET and Sleep not eligible;
datasets with at least one eligible file: 7/8, Sleep has none). Every file
asserted `official_test_arrays_read is False`.

### 1.3 model_calls
Every row stores `model_calls` (int, >0; verified present on sampled blocks/dev
rows) = forward-pass/model-call cost attributed to that card's candidate/donor
search in the saved artifact. It is used **only** for cost accounting in Section 5,
never as a score feature.

Row provenance caveat (unavoidable): every saved row came from
`explain_best_target(selection="working")`, which ranks targets using
`(issued, W, target_probability_after, target_probability_before, -target_class)`.
Thus "pre-search" below means **feature-level** before-edit / before-search
observability only; it never implies independence from target-selection
provenance. Residual target-selection circularity applies to every score.

## 2. Feature group G0 (fixed; the ONLY allowed score features)

G0 = six pre-edit classifier-output features, observable before any edit or
candidate search:
`p_target_before`, `entropy_before`, `p_max_before`,
`margin_top1_top2_before`, `target_rank_before`, `target_margin_before`.

Excluded from every G0 score: all G0b working-pool/search features (`n_working_candidates`,
`audited_fraction`, `cand_margin_*`, `dist_work_*`, `donor_p_target_work_*`, ...),
all `*_after` / `delta_*` features, selected-candidate margins/geometry,
`interval_len_frac`, `gates`, `W`/`baseline_W`, `target_probability_*`, static
dataset/class priors, and dataset identity. Comparators below may use their own
features (PV4 uses G0b; H4/SC6/W use gate-conditioned features) and are reference
ceilings, not pre-search methods.

## 3. Pre-specified pre-search score family (6 scores; no additions/re-tuning)

Signs were set from theory and the saved TRAIN-only univariate L3 diagnostics
(`feature_diagnostics.json` orientation: p_target_before -, entropy_before -,
p_max_before +, margin_top1_top2_before +, target_rank_before +,
target_margin_before -). Rank-average scores use training-fold ECDF percentiles
computed on **issued training-fold rows only**, equal weights, signs below.
The logistic uses training-fold medians/z-scores on issued rows only,
`C=0.1, lbfgs, max_iter=2000, random_state=0`, fitted on training-fold `L3+`
labels only.

| # | Name | Kind | Features (sign) |
|---|------|------|-----------------|
| S1 | `PS_rankavg_core` | rankavg | `p_target_before`(-), `entropy_before`(-), `p_max_before`(+), `margin_top1_top2_before`(+) |
| S2 | `PS_rankavg_target` | rankavg | `p_target_before`(-), `target_rank_before`(+), `target_margin_before`(-) |
| S3 | `PS_rankavg_all6` | rankavg | all six G0 features with signs `-,-,+,+,+,-` in the order `p_target_before`, `entropy_before`, `p_max_before`, `margin_top1_top2_before`, `target_rank_before`, `target_margin_before` |
| S4 | `PS_rankavg_confidence` | rankavg | `p_max_before`(+), `margin_top1_top2_before`(+), `entropy_before`(-) |
| S5 | `PS_single_p_target_before` | formula | `p_target_before`(-) (best single G0 univariate L3 diagnostic) |
| S6 | `PS_logistic_G0_L3` | logistic_l3 | L2 logistic on all six G0 features; training-fold target `L3+` |

No score uses W, any `_after`/`delta_*`, any G0b search feature, selected geometry,
gates, or dataset priors. All six are reported regardless of outcome.

## 4. Comparators (recomputed with identical harness)

- `PV4_rankavg_disttp_candstd_donor`: rankavg `dist_work_ratio_target_pool`(+), `cand_margin_std`(+), `donor_p_target_work_mean`(+) (post-search pre-verification baseline).
- `H4_decomp_T_W`: in-fold L2 logistic P(transport_pass) on `selected_min_target_margin_working`, `margin_top1_top2_after`, `p_target_after`, `cand_margin_std`, `dist_work_ratio_target_pool` + rank(W) (gate-conditioned reference ceiling).
- `SC6_rankavg`: rankavg `p_target_after`(+), `margin_top1_top2_after`(+), `interval_len_frac`(-), `dist_work_ratio_bank`(+), `donor_p_target_work_mean`(+), `target_pool_frac_correct`(+).
- `W_single`: `baseline_W` (issued else -inf).
- `Random_geometry_matched`: uniform random ranking over issued rows at matched k, expected over 200 deterministic draws (seed 20261224, NumPy PCG64).
Cost note: PV4/H4/SC6/W are computed after candidate search, so their real search
cost is the full sum of `model_calls`; their selected-subset call totals are shown
only as hypothetical ranking-triage cost for apples-to-apples comparison.

## 5. Evaluation protocol

### 5.1 Cross-fit harness and metrics (both domains)
- Outer cross-fit **LOSO** (GroupKFold 5 grouped by `seed`) and **WG** (GroupKFold 5 grouped by `va_index`), exactly `az.outer_splits(rows, mode)`. Transform/logistic fitted on outer-train issued rows only; outer-test scores assembled OOF.
- Primary selection: top `k` issued cards by OOF score (`az.select_top_k`): k=15 per 60-card block and k=ceil(0.25 n) per dev file; coverage = k/n >= 0.25.
- Metrics per unit: L3 precision, L4 precision, Wilson 95% CIs (aggregate pooled and per unit), coverage, pass = precision >= 0.80 and coverage >= 0.25 (`az.selection_metrics`). Report both-mode pass (pass in LOSO and WG), eligible pass, mean/worst precision, per-dataset/model/config span.
- Paired 95% CIs for differences vs PV4 and vs Random on unit L3 precision: (i) paired bootstrap resampling units B=2000, (ii) dataset-cluster bootstrap resampling datasets B=2000 (all units of resampled datasets), percentile intervals, seed 20261224.
- Secondary coverage sweep q in {0.10, 0.25, 0.35}: L3/L4 precision, for L3+L4 risk-coverage.

### 5.2 Cost accounting (pre-search refusal)
For each unit/score/mode with selection `sel` (top k): `total_calls = sum(model_calls all rows)`, `selected_calls = sum(model_calls sel)`, `avoided_frac = 1 - selected_calls/total_calls`, `mean_calls_per_selected = selected_calls/k`, `calls_per_L3 = selected_calls/L3_hits`, `calls_per_L4 = selected_calls/L4_hits` (None if no hit). Aggregate means over units. A pre-search score's real cost if only selected cards are searched is `selected_calls`; for post-search comparators the real cost is `total_calls` (all cards must be searched to compute the score), while `selected_calls` is the hypothetical matched-triage cost. Primary cost contrast: mean calls per selected card vs PV4's selected-subset cost (same k); secondary: vs PV4 full-search cost and calls per L3 card.

### 5.3 Leave-one-dataset-out (LODO)
- 42 blocks: 7 folds (one per dataset); fit transforms/logistic on all issued rows of the other 6 datasets pooled; apply to each held-out block; rank within block for rank terms; top k=15.
- Dev: 8 folds (one per dataset); fit on issued rows of the other 7 datasets pooled (all their files); apply to each held-out file; top k=ceil(0.25n).
- Score fitting under LODO is mode-independent; LODO pass reported once per unit. Dataset-level LODO pass: a dev dataset passes iff **all its eligible files** pass L3 (>=0.80 at coverage >=0.25). Also report majority (>=50% eligible files), files pass /24 and /22 eligible, per-dataset table, 42-block LODO pass.
- For "both LOSO and WG" under LODO we report: (a) strict combined dataset pass = LODO all-eligible pass AND within-dataset LOSO all-eligible pass AND within-dataset WG all-eligible pass; (b) separate counts (LODO datasets pass, within both-mode datasets pass).

### 5.4 Class-conditional risks and thresholds
- Primary class variable: `true_class`; secondary: `predicted_class`, `target_class` (labels never pooled across datasets; per-dataset reporting).
- At matched top-25% coverage: per dataset and class selected count, L3/L4 precision with Wilson 95% CI, per-class coverage (selected / class rows). Class precision gap = max-minus-min L3 precision over classes with >=10 selected cards in that dataset (blocks pooled over its blocks; dev pooled over its files), per score/mode. Report per-unit gaps where available with >=5 selected.
- Class-conditional threshold check: within each unit/mode, select top `ceil(0.25 * n_class)` issued rows separately per `true_class` (equal per-class quota, overall coverage ~25%; in-fold OOF scores). Report overall coverage, per-class precision, worst-class precision among classes with >=5 selected, and compare with marginal top-k worst-class precision. Rule: support class-conditional thresholds only if they improve worst-class precision without reducing overall coverage below 0.25 or by >=25% relative; otherwise mark not feasible at this n.

## 6. Falsifiable decision rule (from IDEAS Rank 2, fixed)

For any G0 pre-search score, **support** only if either:
- **(A) LODO precision branch:** under LODO on **>=6/8 dev datasets**, pre-search triage reaches L3 precision >= 0.80 at coverage >= 0.25 **in both LOSO and WG** (strict combined dataset pass defined in 5.3; also report the looser separate LODO and within both-mode counts), **or**
- **(B) cost branch:** matches PV4 L3 precision within 5 pp (mean L3 precision >= PV4 - 0.05 in both LOSO and WG on dev, and checked on blocks) while cutting mean model calls per selected card by >= 40% vs PV4's selected-subset cost;
**and** class-conditional thresholds do not fail the check in 5.4 (reject if they fail to improve worst-class precision without losing >=25% coverage).
Otherwise **reject** the pre-search triage hypothesis. All scores are reported; no cherry-picking. Even support means only exploratory TRAIN-artifact evidence, never TEST/submission authorization.

## 7. Determinism, outputs, caveats
- Deterministic: seed 20261224 for bootstraps/random draws; sklearn `random_state=0`; `np.argsort(kind="stable")`.
- Outputs in this directory only: `protocol.md`, read-only script `analyze_presearch_triage.py`, `report.json`, `summary.md`.
- Pre-acknowledged limitations: post-hoc score/sign choice informed by TRAIN diagnostics; residual target-selection provenance; weak expected G0 signal; small n (60 cards/block, 40-50 issued; tiny per-class n); discrete pass at k=15; dev overlaps with 42-block origins for some datasets; `model_calls` are saved-artifact estimates, not a prospective rerun; no exchangeability guarantee; no TEST.
