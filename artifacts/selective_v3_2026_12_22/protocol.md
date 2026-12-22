# Selective confidence policy v3 — protocol (22 Dec 2026)

Status: focused exploratory development on **official TRAIN only**. No aeon
`split="test"` array is requested, imported, or loaded; no burned TEST rows are
used anywhere. All inputs are the saved TRAIN-only feature JSON artifacts from
`artifacts/next_clean_candidate_2026_12_19/features/` (30 blocks) and
`artifacts/replication_candidate_2026_12_19/features/` (24 blocks, 12 duplicate
block keys collapsed preferring the next-clean file), giving the same 42 unique
clean working-only blocks used in `artifacts/selective_policy_improvement_2026_12_20/`.
Existing repository files are not modified; no commit or push; all new files
live under `artifacts/selective_v3_2026_12_22/`.
Environment: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`,
`.venv/bin/python`.

## 1. Objective and decision rule

The prior exhaustive scan (`selective_policy_improvement_2026_12_20`) tested 25
scores x 6 policies x LOSO/WG on the 42 clean blocks. The best simple fixed
policy was `SC6_rankavg + top25_pooled` (8/42 blocks, 8/21 eligible blocks, in
both LOSO and WG); the existing `SC12` isotonic threshold recipe passed 1/42;
L4+ selectivity was unresolved. We do **not** repeat that scan.

This round asks a narrower question: can a small, pre-specified set of simple
working-only feature blends / robust rank aggregations / gate-decomposition
scores materially exceed 8/42 and clear the >=50% eligible-block bar under
honest nested LOSO/WG cross-fitting, for fixed-coverage top-25% issuance or
label-free threshold+top-up?

Pre-specified improvement bar (same as prior protocol): a single fixed
score+policy recipe that

1. passes in **both** LOSO and WG on >= 50% of the 21 clean blocks with L3+
   base rate >= 30% (i.e. >= 11/21 eligible blocks), and
2. spans >= 2 datasets and >= 2 model families among both-mode passes.

Primary policy is label-free `top25_pooled` (select 15 of 60 cards by
cross-fitted OOF score). Secondary policies inspect the pooled vs
seed-stratified distinction and label-free coverage choice.

## 2. Data and labels

- 42 unique clean blocks = 7 datasets x 3 models (`logreg_flat`, `mlp_flat`,
  `extra_trees_current12`) x 2 configs (`short7_b25`, `mixed_b25`), 60 cards
  per block = 2520 cards; 1765 issued; 782 L3+; 427 L4+.
- Datasets: Computers, MiddlePhalanxOutlineAgeGroup (MPAG),
  MiddlePhalanxOutlineCorrect (MPOC), DistalPhalanxOutlineCorrect (DPOC),
  ProximalPhalanxTW, DistalPhalanxOutlineAgeGroup (DPAG),
  SemgHandSubjectCh2.
- All blocks have `target_selection="working"`,
  `candidate_selection="length_balanced"`, and
  `official_test_arrays_read=false`; the loader asserts these fields and
  records SHA-256 of every file consumed.
- **L3+** = `labels.L3` = issued & transport_pass & specificity_calibrated.
- **L4+** = `labels.L4` = L3 & minimal & seam_pass & noise_stable (secondary).
- Pass definition (primary): selected count >= 15 (coverage >= 25% of 60
  cards), L3 precision >= 0.80 (>= 12/15 when 15 selected). Unissued cards are
  never selectable; coverage denominator is all 60 cards. 21/42 blocks have
  L3+ rate >= 30% ("eligible"); 31/42 have >= 12 L3+ cards (minimum to make
  12/15 possible). Wilson 95% intervals are reported per block but are
  marginal.

## 3. Honest cross-fitting

No held-out outer-fold labels, gates, or labels-derived statistics are used for
score fitting, feature ranking, normalization, calibration, or threshold
choice.

1. **LOSO** (primary): outer `GroupKFold(n_splits=5)` grouped by `seed` (each
   outer test fold = one seed's 12 cards).
2. **WG** (primary, stricter): outer `GroupKFold(n_splits=5)` grouped by
   `va_index` (original TRAIN window), so no TRAIN window appears in both outer
   train and outer test.
3. **Inner calibration** (only for `empq25_topup` and `iso_tau05_topup`):
   within each outer training fold, `GroupKFold(n_splits=min(4,#groups))` on
   the same grouping (seed or `va_index`) produces inner-OOF scores on
   outer-train cards. Inner folds are label-honest: transforms/models are fit
   on inner-train issued rows only and applied to inner-validation rows.
4. Formula rank scores are computed on issued training-fold rows only:
   for each feature, training empirical CDF (ECDF) percentiles are computed
   from the training-fold issued values and applied to all cards; feature
   orientation is pre-specified. No coefficients are learned.
5. Logistic decomposition (H4): L2 `LogisticRegression(C=0.1, max_iter=2000,
   solver="lbfgs", random_state=0)` fit only on issued outer-train rows with
   median imputation and z-scoring from those rows; if one class or zero
   variance, predict the training class rate constant. The auxiliary target
   `gates.transport_pass` is a **training-fold gate label only**; outer test
   gates are never used. Unissued rows are excluded from fitting.
6. All splits deterministic; no shuffling. No TEST rows at any stage.

## 4. Pre-specified hypotheses (5 scores) and comparators

Feature diagnostics (within-block AUC among issued cards vs L3+, and vs
transport_pass / specificity_calibrated) are saved by the final script in
`feature_diagnostics.json`. Preliminary inspection showed: `W` (existing
working confidence) is an extremely strong proxy for the specificity gate
(AUC ~0.91) but not transport (~0.46 given the stored gate; ~0.5 within-block);
`dist_work_ratio_target_pool` is the strongest single gate-free working feature
for L3+ (~0.62 within-block AUC) and predicts both transport (~0.58) and
specificity (~0.65) positively; `margin_top1_top2_after` /`p_target_after`
predict transport positively (~0.63-0.66) but specificity negatively (~0.77),
so their net L3+ signal is ~0.50 — explaining much of SC6's weakness. These
diagnostics used the same 42 blocks, so hypothesis selection is **not fully
blind**; all reported pass counts carry this selection-bias caveat.

All rank blends below are equal-weight means of training-fold ECDF percentiles
(oriented by the listed sign), no learned weights:

- **H1 (primary): `rankavg(W, dist_work_ratio_target_pool)`** — W (+),
  dist_work_ratio_target_pool (+). Hypothesis: W supplies the specificity
  component, distance ratio supplies the complementary transport component.
- **H2 (gate-free): `rankavg(dist_work_ratio_target_pool,
  donor_p_target_work_mean)`** — both (+). Tests whether a gate-free
  distance+donor blend suffices.
- **H3 (gate-free): `rankavg(dist_work_ratio_target_pool,
  selected_margin_is_cand_max, p_target_before)`** — signs (+, -, -). Uses the
  consistent-sign distance / selected-margin / pre-edit target-probability
  diagnostics without W.
- **H4 (gate decomposition): `decomp_T_W`** — fit in-fold L2 logistic
  P(transport_pass | selected_min_target_margin_working,
  margin_top1_top2_after, p_target_after, cand_margin_std,
  dist_work_ratio_target_pool) on issued training rows, then score =
  within-fold rank of predicted P(T) + within-fold rank of W (equal weights).
  Tests an explicit transport/specificity decomposition using training-fold
  transport gate labels only.
- **H5 (3-feature W blend): `rankavg(W, dist_work_ratio_target_pool,
  cand_margin_sel_gap_max)`** — all (+). Robustness around H1 adding the
  next-strongest consistent gate-free feature.

Comparators (same harness, not new hypotheses): prior best
`SC6_rankavg` (six features: p_target_after +, margin_top1_top2_after +,
interval_len_frac -, dist_work_ratio_bank +, donor_p_target_work_mean +,
target_pool_frac_correct +), and single scores `W`,
`dist_work_ratio_target_pool`, `donor_p_target_work_mean`.

## 5. Policies

1. **`top25_pooled`** (primary): select the top `ceil(0.25*60)=15` issued cards
   by outer-OOF score per block. Label-free, fixed coverage.
2. **`top25_seed`** (secondary): within each of the 5 seeds select the top
   `ceil(0.25*12)=3` issued cards by outer-OOF score (seed-stratified; if a
   seed has <3 issued, take all issued). Label-free.
3. **`empq25_topup`** (secondary): per outer fold, compute inner-OOF scores for
   outer-train cards; choose tau as the score threshold selecting the top 25%
   of ALL outer-train cards (label-free empirical coverage calibration,
   unissued = -inf); apply tau to outer-test issued scores; if fewer than 15
   selected, top up by outer score among remaining issued to 15; if more, keep
   all. (Same definition as prior protocol.)
4. **`iso_tau05_topup`** (secondary calibration diagnostic): per outer fold fit
   isotonic regression on inner-OOF issued scores vs training L3 labels; map
   outer scores to calibrated probabilities; select p >= 0.50; top up to 15 by
   calibrated score if fewer, keep all if more. Honest inner calibration.
5. **`top30_pooled`** and **`top35_pooled`** (label-free coverage-choice
   diagnostics): select 18/60 (30%) and 21/60 (35%) issued cards by outer-OOF
   score; pass still requires precision >= 0.80 and coverage >= 0.25. These
   test whether choosing a larger label-free coverage helps or hurts.

## 6. LODO transportability (secondary)

For H1, H2, H3, H4, H5 and SC6 comparator only, evaluate leave-one-dataset-out
(LODO) `top25_pooled`: for a target dataset, ECDF references / logistic
P(T) model are fit on issued rows of all other 6 datasets; apply to target
dataset blocks; rank-based scores use other-dataset ECDF references; H4 uses
other-dataset logistic predictions plus within-block rank of W; select top 15
issued cards per block. No target-dataset labels or gates are used for fitting
or thresholds. LODO has no LOSO/WG split; reported separately.

## 7. Outputs and failure-mode diagnostics

- `feature_diagnostics.json`: per-feature/per-block within-block AUC
  (L3+, transport_pass, specificity_calibrated), oriented mean AUC, sign
  consistency, per-dataset means, W/g_spec circularity crosstabs, and
  correlation/transport-vs-specificity summary.
- `report.json`: per-block, per-score, per-policy, per-mode metrics (selected,
  L3 hits/precision/coverage, Wilson CI, L4 hits/precision, pass flags, seed
  pass counts, audit of split sizes/overlap), aggregates (pass counts overall,
  eligible, both-mode, by dataset/model/config, dataset/model coverage), LODO
  results, diagnostics.
- `per_block_pass_table.csv`: full per-block pass table.
- `summary.md`: exact numbers, per-block passes, eligible pass rate, dataset
  and model coverage, L4+ secondary, diagnostics, limitations, decision.

## 8. Decision interpretation

- If any pre-specified hypothesis+policy clears the bar in both LOSO and WG
  (>=11/21 eligible in both modes, >=2 datasets and >=2 model families), report
  it as a candidate improvement over SC6_rankavg (8/42, 8/21), with explicit
  caveats (W/gate-proxy circularity, dataset coverage, small blocks, L4+
  status, selection bias from diagnostics).
- Otherwise report an honest negative with feature diagnostics.
- Do not fit/freeze a TEST recipe or access any TEST row. No thresholds are
  tuned on burned TEST (none accessed). A clean TEST protocol would require
  independent validation on an unburned dataset/model.
- Honest limitations to carry into the summary: 60 cards/block from ~36-43
  unique TRAIN windows reused across 5 split seeds; tiny inner calibration sets
  (~100 outer-train cards, ~48 inner-OOF); W and gate components overlap
  specificity/L4 gates (circularity caveat, though working-only and leak-free
  wrt TEST); class/seed heterogeneity; 11/42 blocks cannot mathematically pass
  at 25% coverage; transport bottleneck is held out; multi-hypothesis
  post-diagnostic selection; LODO distribution shift; marginal Wilson CIs.
