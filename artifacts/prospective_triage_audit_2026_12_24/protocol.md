# Gate-blind prospective triage audit — pre-specified TRAIN-only protocol (24 Dec 2026)

Status: **written before any new score was computed in this study.** Only schemas,
row counts, metadata, feature names and provenance of existing saved TRAIN-only
artifacts were inspected; the existing summary of `preverification_policy_v2_2026_12_23`
was read for context, so this is an **exploratory, post-hoc-choice** audit and not
a confirmatory trial. No `aeon` import, no dataset loading, no TEST array read.

Scope guard: read only saved feature JSONs with `official_test_arrays_read: false`,
`target_selection: "working"`, `candidate_selection: "length_balanced"`; write only
under `artifacts/prospective_triage_audit_2026_12_24/`; modify no existing file;
no commit; no VERIFIED claim; no submission decision.

This protocol executes Rank 1 of `.research/IDEAS.md` (Gate-Blind Prospective
Triage Audit) with the four primary endpoints and the four falsifiable decision
rules from IDEAS.md §3. It reuses the cross-fit harness of
`artifacts/selective_v3_2026_12_22/analyze_v3.py` (`load_clean_blocks`,
`outer_splits`, `inner_local_splits`, `ecdf_percentile`, `average_rank01`,
`select_top_k`, `selection_metrics`, `score_block`) and the dev file list of
`artifacts/preverification_policy_v2_2026_12_23/run_policy_v2.py`.

## 1. Data (fixed)

### 1.1 42 clean blocks
Loaded only via `analyze_v3.load_clean_blocks()` (30 files
`artifacts/next_clean_candidate_2026_12_19/features/` + 24 files
`artifacts/replication_candidate_2026_12_19/features/`, 12 duplicate block keys
collapsed → 42 unique blocks; 60 cards/block = 2520 cards; 1765 issued; 782 L3+;
427 L4+; 21/42 blocks eligible with base L3 rate ≥ 0.30). 7 datasets
(6 blocks each): computers, distal_phalanx_outline_age_group,
distal_phalanx_outline_correct, middle_phalanx_outline_age_group,
middle_phalanx_outline_correct, proximal_phalanx_tw, semg_hand_subject_ch2.
Labels: `issued = labels.issued`, `L3+ = labels.L3`, `L4+ = labels.L4`.

### 1.2 Multi-dataset dev suite (24 files, 8 datasets)
Exactly the 24 existing TRAIN-only feature JSONs listed in
`preverification_policy_v2_2026_12_23/run_policy_v2.py::DEV_FILES`
(MTW 3×120; Bone 2×60; Flood1 4×60; Flood2 3×60; Flood3 3×60;
AsphaltRegularity 4×60; AsphaltPavement 2×60 + 2×90; Sleep 1×60).
1680 rows; 1499 issued; 803 L3+; 678 L4+. Each file is scored separately with
`k = ceil(0.25 * n_rows)` (k=30 for 120, k=23 for 90, k=15 for 60); all
eligibility/pass definitions identical to v2: file eligible if base L3 rate ≥ 0.30
(22/24 files; Bone ET and Sleep not eligible). Every file asserted
`official_test_arrays_read is False`.

Row provenance caveat (unavoidable): every saved row came from
`explain_best_target(selection="working")`, which ranks targets using
`(issued, W, target_probability_after, target_probability_before, -target_class)`.
Thus "gate-blind" below means **feature-level** strictly pre-verification, never
independence from target-selection provenance. Residual target-selection
circularity applies to every score equally.

## 2. Feature partition (fixed before scoring; 56 feature keys)

- **G0a — pre-edit prediction state (7)**: `p_target_before`, `entropy_before`,
  `p_max_before`, `p_second_before`, `margin_top1_top2_before`,
  `target_rank_before`, `target_margin_before`.
- **G0b — working-pool/search context before audit gates (22)**: `n_candidate_masks`,
  `n_working_candidates`, `n_audited_candidates`, `frac_working_masks`,
  `audited_fraction`, `log1p_n_working_candidates`, `log1p_n_audited_candidates`,
  `cand_margin_std`, `cand_margin_mean`, `cand_margin_median`, `cand_margin_min`,
  `cand_margin_max`, `dist_bank_mean`, `dist_work_mean`, `dist_work_min`,
  `dist_work_max`, `dist_target_pool_mean`, `dist_work_ratio_bank`,
  `dist_work_ratio_target_pool`, `donor_p_target_work_mean`,
  `donor_p_target_work_min`, `target_pool_frac_correct`.
  (`target_pool_frac_correct` is a donor-pool/train-class statistic; it is **not
  used by any gate-blind score** below; it enters only SC6.)
- **G0 = G0a ∪ G0b** is the only feature pool allowed in gate-blind scores.
- **G2 — gate-conditioned: post-edit / deltas / selected margin / selected geometry (20)**:
  `p_max_after`, `p_second_after`, `margin_top1_top2_after`, `entropy_after`,
  `p_target_after`, `target_margin_after`, `delta_p_target`, `delta_target_margin`,
  `delta_entropy`, `selected_min_target_margin_working`, `cand_margin_sel_quantile`,
  `cand_margin_sel_gap_max`, `selected_margin_is_cand_max`, `total_samples`,
  `interval_len_frac`, `n_intervals`, `interval_start_frac`,
  `interval_center_frac`, `interval_center_offset`, `touches_edge`.
- **G3 — W (gate composite)**: row field `baseline_W` (= `working_confidence`,
  issued else −1); row field `target_probability_after` is also gate-conditioned.
  Gate outcomes `gates{transport_pass,specificity_calibrated,minimal,seam_pass,
  noise_stable,delay_pass_unchanged}` are verification outputs, used only as
  training labels (H4) or for diagnostics, never as gate-blind score features.
- **G4 — composite score definitions**: H4 and SC6 (below), each using G2 and/or
  G3 (and G0b context).
- **P — static dataset/class priors (7), excluded from every score**: `class_prior_target`,
  `donor_accuracy`, `n_classes`, `donor_bank_size`, `target_class_donor_count`,
  `target_class_pool_size`, `working_donors_n`.

Count check: 7 + 22 + 20 + 7 = 56 feature keys. G0-only scores never reference G2,
G3, gate outcomes, or P.

## 3. Pre-specified scores (7, all recomputed under the identical harness)

All rank-average scores use ECDF percentiles fitted on issued training-fold rows
only (per outer fold; inner-OOF for calibration), equal feature weights, signs as
shown. Logistic scores use L2 logistic (`C=0.1`, `lbfgs`, `max_iter=2000`,
`random_state=0`) on training-fold issued rows only, median-imputed and
z-scored from training-fold issued rows, fitted on training-fold labels only
(constant probability if a label is single-class or all features constant).

| Score | Type | Provenance | Definition |
|---|---|---|---|
| `H4_decomp_T_W` | logistic+rank | **gate-conditioned** (G2+G0b+G3) | `average_rank01(P(transport_pass)) + average_rank01(W)`; logistic on `selected_min_target_margin_working`, `margin_top1_top2_after`, `p_target_after`, `cand_margin_std`, `dist_work_ratio_target_pool`; target `gates.transport_pass`. As v2/audit. |
| `SC6_rankavg` | rankavg | **gate-conditioned** (G2+G0b) | `p_target_after`(+), `margin_top1_top2_after`(+), `interval_len_frac`(−), `dist_work_ratio_bank`(+), `donor_p_target_work_mean`(+), `target_pool_frac_correct`(+). As v2/audit. |
| `W_single` | formula | **gate-conditioned** (G3) | `baseline_W` (descending; issued rows only). |
| `PV4_rankavg` | rankavg | **gate-blind** (G0b) | `dist_work_ratio_target_pool`(+), `cand_margin_std`(+), `donor_p_target_work_mean`(+). As 22 Dec baseline. |
| `V2_rankavg_mean` | rankavg | **gate-blind** (G0b) | PV4 + `cand_margin_mean`(+). Best balanced v2 score. |
| `V2_logistic_L4` | logistic | **gate-blind** (G0b+G0a) | L2 logistic on 9 G0 features (`dist_work_ratio_target_pool`, `dist_work_ratio_bank`, `cand_margin_std`, `donor_p_target_work_mean`, `donor_p_target_work_min`, `p_target_before`, `entropy_before`, `n_working_candidates`, `audited_fraction`); target training-fold `L4+`. |
| `Random_geometry_matched` | baseline | none | uniform random ranking over issued rows at matched coverage (k=15 or ceil(0.25n)); expected over 200 independent deterministic draws (seed 20261224, NumPy PCG64), because the saved candidate pool is already `length_balanced`. |

No score is added, dropped or re-tuned after seeing results. All 7 are reported.

## 4. Cross-fit harness and basic metrics

For each block and dev file, and for each score:
- Outer cross-fit **LOSO**: `az.outer_splits(rows, "loso")` (GroupKFold 5, group
  `seed`) and **WG**: `az.outer_splits(rows, "wg")` (GroupKFold 5, group
  `va_index`). In each outer fold, score transforms/logistic are fitted on outer-train
  issued rows; outer-test scores are assembled out-of-fold (OOF).
- Primary selection: top `k` issued cards by OOF score (`az.select_top_k`):
  k=15 for a 60-card block (coverage 15/60=0.25) and k=ceil(0.25·n) per dev file
  (k=15 for 60, 23 for 90, 30 for 120 → coverage 0.25–0.2556). Matched coverage
  means both scores select the same k on the same unit.
- `L3_precision = L3_hits/selected`, `L4_precision = L4_hits/selected`; `pass_L3`
  iff L3 precision ≥ 0.80 and coverage ≥ 0.25 (`az.selection_metrics`); `pass_L4`
  analogous. For 42 blocks "eligible" = base L3 rate ≥ 0.30 (n=21); for dev files
  **eligible** = base L3 rate ≥ 0.30 (n=22; Sleep excluded, Bone ET excluded).
- For `Random_geometry_matched`, per-unit precision/pass statistics are expectations
  over the 200 draws; for paired differences we pair each score with the same draw
  index set and average the difference (mean over draws of per-unit probability).

## 5. Primary endpoints and exact statistics

### (a) Circularity gap Δ at matched top-25% coverage
Primary contrast: **H4 − PV4** (gate-conditioned ceiling minus strict gate-blind
baseline) in L3 precision, per unit, at matched top-k coverage. Secondary
contrasts (all reported, no claim without consistency): SC6−PV4, W−PV4,
H4−V2_rankavg_mean, H4−V2_logistic_L4, and family contrast
`mean(H4,SC6,W) − mean(PV4,V2_rankavg_mean,V2_logistic_L4)`, plus all pair
differences; L4+ precision for the same contrasts; eligible-subset versions.
- Estimand: equal-weight mean over units of paired differences (units = 42 blocks
  or 24 dev files), separately for LOSO and WG; also pooled-difference over units.
- 95% CIs: (i) paired bootstrap resampling units with replacement (B=2000),
  (ii) **dataset-cluster bootstrap** resampling the 7 block datasets / 8 dev
  datasets with replacement and all their units (B=2000, equal weight per unit
  within the resampled data), percentile intervals, deterministic seed 20261224.
  Primary CI for the decision is the dataset-cluster bootstrap on 42 blocks LOSO;
  all other CIs reported as replication/robustness.
- Decision rule H1a: **confirm** if primary Δ(H4−PV4, L3, 42 blocks, LOSO) ≥ 0.10
  and its paired 95% CI excludes 0; **reject** if that CI includes 0. Confirmation
  additionally requires direction consistency (Δ ≥ 0.10, CI excludes 0) in 42-block
  WG and in dev LOSO/WG to be called replicated; otherwise report domain/mode-specific
  estimates and label H1a not confirmed / heterogeneous.

### (b) Leave-one-dataset-out (LODO) transfer
- 42 blocks: 7 folds, one per dataset. Train transforms/logistic on all issued rows
  of the other 6 datasets pooled; apply to the held-out dataset's block rows (ranking
  within each block for `average_rank01` terms, as `analyze_v3.rank_lodo_score`);
  select top k=15 per block; compute L3/L4 precision and pass.
- Dev: 8 folds, one per dataset. Train on all issued rows of the other 7 datasets
  pooled (all their files); apply to each held-out file; select top k=ceil(0.25n)
  per file; compute L3/L4 precision and pass.
- Score fitting under LODO is mode-independent (no within-dataset fold), so LODO
  pass is computed once per unit; `Random_geometry_matched` LODO = same random
  baseline expectation (200 draws). In addition, within-dataset LOSO and WG both-mode
  pass counts (Section 4) are reported for each score as in v2.
- Dataset-level LODO pass: a dev dataset passes iff **all its eligible files** pass
  L3 (primary); secondary iff ≥50% of its eligible files pass. Report datasets passed
  /8, files passed /24 and /22 eligible, mean L3/L4 precision (LOSO/WG within-dataset
  and LODO separately), per-dataset table.
- Decision rule H1b: a **gate-blind** score is prospectively viable only if LODO
  L3 precision ≥ 0.80 at coverage ≥ 0.25 on **≥ 6/8 dev datasets** (primary all-eligible-files
  criterion) and it also achieves within-dataset both-mode (LOSO and WG) pass on
  ≥ 6/8 datasets (the IDEAS.md "both modes" requirement, since LODO itself is
  mode-independent); otherwise declare **no viable gate-blind prospect**. All
  gate-conditioned comparisons reported descriptively (not eligible for the
  prospective-viability declaration).

### (c) Split conformal risk control (CRC) stress test
Target: conditional selective risk `P(L3=0 | selected)` ≤ α, α ∈ {0.10, 0.20, 0.30}.
Loss ℓ=1{L3=0} on issued rows. Calibration uses **inner-OOF** scores on outer-train
issued rows (inner 4-fold GroupKFold by `seed` for LOSO, by `va_index` for WG,
via `inner_local_splits`; `formula` scores need no fit). For each α and outer fold:
- Candidate thresholds λ are the unique inner-OOF calibration score values.
  For each λ: S(λ)=#cal issued with s ≥ λ; E(λ)=Σ_cal ℓ·1{s ≥ λ}.
- **Pre-specified split-CRC selective-risk rule (ratio +1 correction, B=1)**:
  λ̂(α) = smallest λ (most permissive) with S(λ) ≥ 1 and
  `(E(λ) + 1) / (S(λ) + 1) ≤ α`. If the feasible set is empty → no card selected
  (λ̂=+∞), counted as `empty`.
- Apply λ̂ to outer-test issued rows of the fold (test OOF scores fit on outer-train
  only): selected = {s ≥ λ̂}. Compute per fold: selected count, coverage
  = selected / n_test_rows, realized selective risk = errors/selected (if any),
  violation = risk > α + 1e-12, `vacuous_coverage` = selected>0 and coverage < 0.25,
  `ok` = selected>0, coverage ≥ 0.25, risk ≤ α.
- Also pool across outer folds per unit (block/file): total selected, total errors,
  pooled coverage (total selected / total rows), pooled risk, violation; and pool
  across all units per score/mode/α.
- Secondary reference (not the primary rule): exact monotone marginal-CRC rule
  `(E(λ)+1)/(n_cal+1) ≤ α` (Angelopoulos et al. 2024 form for selected-loss
  expectation), with the same realized conditional-risk diagnostics, to show the
  difference between controlling expected selected loss and conditional risk.
- Reporting per score × α × mode × domain: number of folds; fraction `empty`;
  fraction `vacuous_coverage`; violation rate among non-empty folds; mean/median
  fold coverage; pooled coverage and pooled realized risk; number and fraction of
  units with pooled coverage ≥0.25 and pooled risk ≤ α.
- Decision rule H1c: declare the guarantee empirically supported only if realized
  risk ≤ α on **≥ 90% of held-out folds at α=0.20** (per score/mode/domain); otherwise
  report exchangeability/vacuity failure with numbers. Note the rule is conservative
  and not the exact conditional-risk theorem; it is an assumption audit.

### (d) Class-conditional risk–coverage
- Primary class variable: `true_class` (window's true label; secondary variables
  `predicted_class`, `target_class`; class semantics differ across datasets, so
  never pool class labels across datasets).
- At matched top-25% coverage (k per block/file), within each dataset and class:
  selected count, L3 hits/precision with Wilson 95% CI, L4 precision, per-class
  coverage (selected / class rows). Class precision gap = max − min precision over
  classes with ≥10 selected cards in that dataset (for dev pooled over dataset files;
  for 42 blocks pooled over dataset blocks) per score/mode; also report per-file
  gaps where feasible with ≥5 selected.
- Risk–coverage curves: selection at coverage levels q ∈ {0.10, 0.25, 0.50}
  (top ceil(q·n) per unit) with per-class L3 precision/coverage, for each score/mode
  in both domains (compact per-dataset tables in report.json).
- Class-conditional (Mondrian) threshold check: dev suite, α=0.20, LOSO primary and
  WG secondary, scores `H4_decomp_T_W`, `PV4_rankavg`, `V2_rankavg_mean`. In each
  outer fold, calibrate a per-class CRC threshold on outer-train inner-OOF issued
  rows of that `true_class` using the same ratio rule; if a class has no feasible
  threshold it selects nothing. Apply to outer-test rows; report overall coverage,
  per-class precision/coverage, max class gap among classes with ≥5 selected, and
  compare with the marginal CRC gap at the same α. Decision rule H1d: support
  Mondrian thresholds only if they reduce the max class precision gap by ≥50% vs
  marginal CRC without overall coverage dropping below 25%; otherwise mark
  **not feasible at this n**. Tiny per-class n (2–15) is expected to make this
  vacuous; that is an acceptable result.

## 6. Decision summary (fixed)

| Rule | Confirmed if | Else |
|---|---|---|
| H1a circularity | primary Δ(H4−PV4, L3, 42b, LOSO) ≥ 0.10 and paired 95% CI excludes 0 (plus consistency checks) | reject / not confirmed: CI includes 0 or domain-limited / heterogeneous |
| H1b prospective feasibility | any gate-blind score LODO L3≥0.80@cov≥0.25 on ≥6/8 dev datasets AND within-dataset both-mode ≥6/8 | declare no viable gate-blind prospect |
| H1c conformal | realized risk ≤ α on ≥90% of held-out folds at α=0.20 | report exchangeability/vacuity failure with numbers |
| H1d class-conditional | gap reduction ≥50% without overall coverage <25% | not feasible at this n; report disparity |

All outcomes are reported honestly including negatives. Even a "confirmed" H1a
means only that the observed gate-conditioned advantage is larger than the
gate-blind alternative on these saved TRAIN artifacts; it does not validate any
policy, establish a causal mechanism, or license a TEST/submission decision.
There is no `VERIFIED` claim and no TEST is opened.

## 7. Determinism, outputs and caveats
- Deterministic: fixed seed 20261224 for all bootstraps and random baseline draws;
  sklearn `random_state=0`; `np.argsort(kind="stable")` in ranking.
- Outputs in this directory only: this `protocol.md`, the read-only analysis script
  `analyze_prospective_triage_audit.py`, `report.json`, `summary.md`.
- Known limitations pre-acknowledged: post-hoc choice of scores/groups informed by
  prior TRAIN diagnostics; residual target-selection provenance
  (`explain_best_target(selection="working")`); small n per block (60 cards,
  ~40–50 issued) and tiny per-class n; discrete k=15 / k=ceil(0.25n) pass events;
  non-exchangeable rows (shared seeds/windows/donors/datasets), so CRC is an
  assumption audit not a distribution-free guarantee; dev files overlap in origin
  with the 42 blocks for some datasets (Bone/MTW) so dev is not an independent
  external replication; no TEST evidence.
