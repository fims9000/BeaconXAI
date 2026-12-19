# Selective confidence calibration protocol (19 Dec 2026)

Status: exploratory, official TRAIN only. This protocol was written before
extracting new card-level features or fitting any selective-confidence model.
Official TEST arrays of every dataset (including the burned ElectricDevices,
Wafer and LargeKitchenAppliances TEST splits) are never loaded or reused.
Existing package code, scripts, docs and tests are not modified; all new files
live under `artifacts/selective_calibration_2026_12_19/`.

## Goal

Replace/complement the current working-only composite

`W = (specificity_calibrated_ranking + seam_working_pass + minimal +
min(noise_ranking_both_flip/4, 1)) / 4`

with a cross-fitted selective confidence score for BEACON cards. The score
predicts card validity labels

- **L3+**: `issued and gates.transport_pass and gates.specificity_calibrated`
  (valid portable);
- **L4+**: `issued and strong_except_delay` (strong except delay),

from card-level features observable without using held-out transport
confirmation and without using label-defining final gates. Evaluate
risk-coverage, top-25% selective precision and threshold policies on weak
T=720 TRAIN development blocks and on ElectricDevices / Wafer /
LargeKitchenAppliances TRAIN development splits.

## Data blocks (official TRAIN only)

Every block reuses the exact donor-isolated split protocol of the existing
development reports:

1. stratified 70/30 official TRAIN -> `tr` / `va` (`random_state=seed`);
2. stratified 70/30 of `tr` -> `fit_idx` (model only) / `donor_idx`
   (BeaconExplainer donor bank only, `random_state=seed+1`);
3. 12 validation positions per seed via
   `scripts.run_counterfactual_card_audit._select_cases`;
4. per-case explainer seed `seed + validation_position`;
5. `BeaconExplainer` config: `budget`, `lengths`, `n_random=100`,
   `specificity_threshold=0.10`, `selector="ranked_cal"`,
   `max_intervals=1`, `beam_width=15`, `max_changed_fraction=0.35`.

Blocks (5 seeds x 12 cases = 60 pairs each):

| Dataset | Model | Config | Seeds |
|---|---|---|---|
| RefrigerationDevices | `mlp_flat` | `adaptive6_b25`: lengths (36,58,79,115,158,216), budget 25 | 20261259..63 |
| RefrigerationDevices | `mlp_flat` | `mixed_b50`: lengths (5,7,9,12,16,20,24,36,58,79,115,158,216), budget 50 | 20261259..63 |
| RefrigerationDevices | `logreg_flat` | `adaptive6_b25` | 20261259..63 |
| ScreenType | `logreg_flat` | `adaptive6_b25` | 20261284..88 |
| ScreenType | `mlp_flat` | `adaptive6_b25` | 20261284..88 |
| ElectricDevices | `extra_trees_current12` | `short7_b25`: lengths (5,7,9,12,16,20,24), budget 25 | 20261219..23 |
| ElectricDevices | `logreg_flat` | `short7_b25` | 20261219..23 |
| ElectricDevices | `mlp_flat` | `short7_b25` | 20261219..23 |
| Wafer | `extra_trees_current12` | `short7_b25` | 20261321..25 |
| Wafer | `logreg_flat` | `short7_b25` | 20261321..25 |
| Wafer | `mlp_flat` | `short7_b25` | 20261321..25 |
| LargeKitchenAppliances | `logreg_flat` | `short7_b25` (primary) | 20261274..78 |
| LargeKitchenAppliances | `extra_trees_current12` | `short7_b25` (primary) | 20261274..78 |
| LargeKitchenAppliances | `extra_trees_current12` | `adaptive6_b25` (secondary) | 20261274..78 |
| LargeKitchenAppliances | `logreg_flat` | `adaptive6_b25` (secondary) | 20261274..78 |

Models are the frozen factories of the existing development scripts:
`FeatureExtraTrees(300, base.SEED)`,
`SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
random_state=0), scale=True)`,
`SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,), max_iter=80,
early_stopping=True, random_state=0), scale=True)`.

## Feature extraction and leakage taxonomy

For each case we replay the exact `explain_best_target` loop (all alternative
target classes, same original selection key) to reproduce the benchmark card
and also retain the alternative target cards. Primary features are extracted
from the original benchmark card; a secondary pre-transport target policy
chooses the target with the working-only key
`(issued, W, target_probability_after, -target_class)` and is reported as a
sensitivity check (because original `explain_best_target` ranks targets using
`verification_level`, which includes transport_pass).

Feature groups:

- **Independent (non-gate) card features** (`SC-core`, pre-specified primary):
  `p_max_before`, `margin_top1_top2_before`, `p_target_before`,
  `p_target_after`, `margin_top1_top2_after`,
  `selected_min_target_margin_working`, `cand_margin_mean`,
  `log1p_n_working_candidates`, `interval_len_frac`,
  `dist_work_ratio_bank`, `donor_p_target_work_mean`,
  `target_pool_frac_correct`.
  Expanded independent set (`SC-independent-full`) additionally includes
  `delta_p_target`, `p_target_rank_before`/`target_rank_before`,
  `cand_margin_max/median/min/std`, `cand_margin_sel_quantile`,
  `frac_working_masks`, `audited_fraction`, `n_audited_candidates`,
  `interval_center_offset`, `touches_edge`,
  `dist_held_ratio_bank`, `dist_held_vs_work_ratio`,
  `donor_p_target_work_min`, `donor_p_target_held_mean`, `donor_accuracy`,
  `n_classes`, `donor_bank_size`, `target_class_donor_count`,
  `target_class_pool_size`, `class_prior_target`, `after_entropy`,
  `delta_target_margin`, and other purely probabilistic/margin/geometry/donor
  fields defined in the extraction manifest.
- **Gate-proxy working-only features** (excluded from independent):
  W components `g_spec_rank` (`specificity_calibrated_ranking`),
  `g_seam_work` (`seam_working_pass`), `g_minimal`,
  `g_noise_rank_frac` (`min(noise_ranking_both_flip/4, 1)`), W itself, plus
  `g_random_rank_rate`, `g_wrong_any`, `g_noise_count`, candidate-level
  fractions of audited candidates passing those working gates,
  `g_spec_final`/`g_random_final_rate` (final specificity gate is a working-
  donor gate but also directly enters L3), `g_seam_pass`/`g_seam_max_ratio`/
  `g_range_out` (computed over working+heldout donor splices; direct L4
  gates), `g_noise_stable` (deterministic from noise count; direct L4 gate),
  `g_delay_unchanged`/`g_delay_equiv`.
- **Oracle label gates** (diagnostic only, never proposed):
  `transport_pass`, `specificity_calibrated`, `minimal`, `seam_pass`,
  `noise_stable`, `strong_except_delay`, etc.

Primary model comparisons (all cross-fitted on the same outer folds):

1. `W` baseline (existing working confidence; unissued = -1).
2. `W_top25` fixed top-25% policy (existing comparator).
3. `SC-core`: L2 logistic regression on the 12 pre-specified independent
   features, issued cards only, unissued score below all issued.
4. `SC-full`: L2 logistic on the expanded independent feature set.
5. `W+SC-core` / complement: L2 logistic on `SC-core` + W (and W components).
6. `GateProxy`: L2 logistic on independent + all working-only gate proxies
   (circularity/ablation comparison; explicitly partially circular for
   L3/L4).
7. `OracleGates` diagnostic (includes label gates; upper-bound/leakage check,
   not deployable).

Logistic models: median/missing imputation and z-scoring fitted on training
cards only (zero-variance columns dropped in-fold), L2 penalty, C selected by
inner grouped CV from `{0.03, 0.1, 0.3, 1.0}` using inner out-of-fold
log-loss; refusal cards are not used for fitting and receive score 0 (below
issued probabilities). For comparison, a Platt-calibrated score and isotonic
sensitivity are optional/secondary; primary is logistic probability.

## Cross-fitting and statistical reporting

- **Primary cross-fitting: leave-one-seed-out (LOSO)** within each block.
  Outer fold = one split seed (12 cards); training = 4 other seeds of the
  same block (issued cards only). Nested inner CV = leave-one-seed-out among
  the 4 training seeds selects C. OOF scores cover all 60 cards/block.
- **Secondary cross-fitting: leave-one-dataset-out (LODO)**. Hold out an
  entire dataset; train on all issued cards from all other datasets' blocks;
  nested inner leave-one-dataset-out selects C; predict held-out dataset
  blocks. Tests transportability across datasets (no weak-dataset cards in
  training).
- Report both L3+ and L4+ labels separately.
- Metrics per block/policy: AP among issued, ROC AUC if defined, Brier score,
  top-25% fixed-coverage precision (k=ceil(0.25*n)=15 of 60; unissued ranked
  last and count as non-hits), hits/recall, Wilson 95% CI, precision at
  coverage 10/20/25/30/40/50/60% (risk-coverage curve), per-seed fold
  top-25% results (k=3 of 12), and a nested threshold policy (threshold
  chosen on inner OOF training scores to maximize coverage subject to point
  precision >= 0.80; fallback top-25% if no threshold qualifies; evaluated on
  outer fold). Oracle max coverage at point precision >=0.80 on the pooled
  OOF curve is also reported, explicitly labeled oracle/descriptive.
- Wilson intervals are marginal and optimistic because 5 split seeds reuse
  the same 375/1000 official TRAIN windows and cards within a seed share
  model/donor bank. Seed-level results and a seed-cluster bootstrap are
  reported; no confirmatory inference is claimed.
- Success criterion for the key question ("reach selective precision >=80% at
  coverage >=25%") is descriptive: fixed top-25% pooled OOF precision >=0.80
  at coverage 25% (with Wilson CI reported), and nested-threshold policy
  precision >=0.80 with coverage >=25%; feasibility of oracle curve noted
  separately. Multiple blocks/labels/policies are evaluated; all results are
  exploratory and selection risk is flagged.

## Circularity / ablation questions

1. Does `SC-core` (no gate proxies) match or beat W / top-25% on weak T=720
   blocks and retain ED/Wafer/LargeKitchen performance under LOSO?
2. How much does `GateProxy` (including W components and working gate proxies)
   improve over `SC-core`? If the gain is large, this is circular gate leakage
   rather than independent confidence.
3. Does the pre-transport target selection sensitivity change conclusions?
4. Does LODO calibration degrade, revealing cross-dataset base-rate/feature
   shift?

## Checks before analysis

- Rerun cards must match stored existing report summaries for each block
  (issued, verification level, gates, W, target probabilities, failure reason,
  model calls) when that report is available. Any mismatch is investigated and
  reported; no existing files are changed.
- Only `load_classification(..., split="train")` / existing TRAIN loader is used.
- No access to any aeon `split="test"` array; burned TEST reports are not read.
