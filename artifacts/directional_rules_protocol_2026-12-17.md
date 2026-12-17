# Directional-rule benefit protocol, frozen before inspecting the fresh sample (17 Dec 2026)

Parent commit: `fc3d998` (`feature/beacon-next`). Task 5 of
`docs/beacon_2026/README.md`: determine whether directed A→B transition rules
provide a practical benefit beyond a base ranking, a pooled rule queue and a
direction-shuffled control at the same model budget. This is an explanation-
transfer experiment. It does not change the fixed classifier, and the separate
classification experiment below is the only place where fresh-sample true
labels are read.

## Why a new sample is required

The previously reported FordB TEST rows have already been inspected by this
project. They cannot be reused as independent evidence for task 5, and no
threshold, family, rule, donor, queue or metric may be chosen from them.

The fresh sample is the complement of the deterministic development splits
that earlier transition-rule and feature-selection scripts actually used:

- Official UCR FordB archive: TRAIN 3636, TEST 810, T=500, C=1, K=2.
- The earlier split generator (`stratified_threeway`, seed 57) produced
  2545 fit, 545 rule-pool and 546 validation-pool rows. The earlier scripts
  then used 240 rule rows and 160 validation rows from seeded permutations
  (seed 1217), leaving 691 official TRAIN rows outside every used split.
- Fresh sample: those 691 rows, sorted by original TRAIN index. They were not
  used to fit the classifier or scaler, to fit ranking models or transition
  rules, to choose a feature family or guard, or in any reported audit.
- The sample is fixed by construction before any new prediction. Its
  little-endian int64 index array has SHA-256
  `f57212ab7d70dd18149de0bfb89cf5a704e7a762cc3f8f9864963302e1a06071`.
  Expected composition is 347 class-0 and 344 class-1 rows; composition is
  reported only after the index freeze and is not used to select the sample.
- The current official TEST (810 rows) is not read or evaluated by the new
  runner. It is not an alternative sample and cannot confirm or rescue a
  failed result.

FordB has no verified participant, device or session IDs. A row is treated as
one independent series, not as a participant, household or verified
independent physical unit. This limitation is part of the inference.

## Fixed classifier, development gate and frozen transition pipeline

Classifier (frozen after development-only checks):

- aeon 1.5.0 `MiniRocketClassifier`, `n_kernels=1000`,
  `max_dilations_per_kernel=32`, `random_state=57`, `n_jobs=1`.
- Channel standardizer, class profiles, model fit and donor bank are fitted
  only on the 2545 fit rows. The model is fitted on standardized signals and
  receives `[N,T,C]` arrays through the existing pipeline; internally it uses
  the fitted MiniRocket pipeline and its decision function converted to
  two-class log-scores.
- Development quality is measured only on the rule-fit rows (240) and
  validation rows (160), never on the fresh sample. The frozen gate is
  accuracy >= 0.70 and balanced accuracy >= 0.65 on each of those two splits.
  Development-only results already observed before this freeze are:
  rule-fit 0.9375 / 0.9359, validation 0.9625 / 0.9655, combined
  0.9475 / 0.9467. The runner must recompute them and stop before touching
  the fresh sample if either split fails the gate.
- After the development gate and family/guard selection, no model refit,
  feature-family change, rule refit or donor-bank change is permitted.

Transition pipeline (inherited unchanged from the parent transition study):

- Ten all-channel time bins, taper 2 samples, 35% changed-sample cap, all 175
  masks of one to three bins, four donors from a 16-per-class TRAIN bank
  (`seed=67`).
- TRAIN four-donor joint mask hits are measured on the 240 rule-fit rows.
  Ranking families remain profile (0 fitted features), signal (8), position
  (13) and joint (21), with the existing `one_se` selection on the 160
  validation rows and the existing `guard` rule.
- Up to three complementary masks per directed predicted pair are selected by
  the existing greedy coverage rule, requiring at least two new rule-fit
  groups per step. A pooled rule queue (`all`) is fitted the same way.
- Each arm uses a panel of exactly eight distinct masks and the first two
  working donors (Q16). An arm is issued only if one panel mask passes both
  working donors; the chosen mask is then checked on the two remaining
  donors. Missing donors, no passing panel mask, and verification failure all
  count as unsuccessful for the unconditional endpoint.
- Every eligible fresh row therefore costs 16 search examples in every arm,
  plus two audit examples only if a mask is issued. The arms are evaluated on
  the same rows and the same frozen model. Model calls are charged and
  reconciled.

## Four equal-budget arms

For a fresh row with fixed classifier scores and predicted ordered pair A→B:

1. **base** — the selected family's ranking panel, no rule prefix.
2. **global** — the same selected-family panel after prepending the pooled
   TRAIN coverage rules, without duplicates.
3. **pair** — the same selected-family panel after prepending the rules learned
   for that exact directed pair A→B, without duplicates.
4. **shuffled_directions** — the same selected-family panel after prepending
   rules learned after cyclically permuting the direction labels in the
   rule-fit set. FordB is binary, so this is the exact A→B ↔ B→A swap: the
   masks learned from the opposite direction become the prefix for the actual
   direction. The hit matrix and rule-fit groups are unchanged. The panel
   remains exactly eight masks and the model budget is identical.

The shuffled arm is a specificity control, not a claim that reversed rules are
useful. Per-pair rule counts are reported; unequal counts do not change the
eight-mask panel or the 16/18 model-example budget.

## Primary endpoint, unit and minimum practical effect

- **Unit of analysis:** one fresh independent series (one archive row). There
  are 691 paired units. No pseudo-groups or overlapping windows are used as
  independent units.
- **Primary metric:** paired difference in unconditional four-donor transfer
  rate, `Delta = mean_i(pair_hit_i - base_hit_i)`, reported in percentage
  points. All 691 rows are in the denominator.
- **Minimum practically significant effect (MDE):** `+3.0` percentage points.
  This corresponds to at least 21 additional successful explanations among
  691 series. It is fixed before the fresh-sample run and is not changed by
  the observed result.
- **Primary test:** exact two-sided McNemar test on the paired binary transfer
  outcomes (equivalently the exact sign test on discordant series). The
  primary advantage is supported only if `Delta >= +3.0 pp` and `p < 0.05`.
- **Specificity:** if the primary advantage passes, a direction-specific claim
  additionally requires the `pair - global` and `pair - shuffled_directions`
  point estimates to be positive with exact two-sided McNemar p-values passing
  Holm correction at family-wise alpha 0.05 over those two controls. If the
  primary passes but either specificity control does not, the result is at
  most a generic-priority benefit, not evidence that direction specificity is
  useful.
- No optional stopping, sample replacement, threshold search or alternate
  primary endpoint is allowed. Conditional transfer among issued masks,
  per-pair counts, paired bootstrap intervals and other contrasts are
  descriptive only.

## Separate true-label classification experiment

This experiment answers a different question and does not rescue or modify the
primary explanation-transfer result. It uses the same frozen 691 series, the
same fixed classifier and the same frozen directed pair rules.

- **Control:** the fixed classifier's unchanged prediction, `argmax` of its
  original scores. No input correction and no retraining.
- **Treatment:** if the frozen pair policy issues a mask that passes all four
  donors and the chosen mask is one of that pair's learned directed rule
  masks (not a fallback ranking mask), replace the prediction A by the target
  B. All other predictions remain unchanged. The rule, mask, donor and pair
  are chosen without true labels; labels are read only after corrections are
  fixed.
- **Metric:** paired accuracy difference, treatment minus control, on the 691
  true labels, with the same `+3.0 pp` minimum practical effect and exact
  two-sided McNemar test. Balanced accuracy and correction counts are
  reported. A classification-benefit claim requires `Delta >= +3.0 pp` and
  `p < 0.05`; otherwise the result is reported as no demonstrated
  classification benefit.
- Secondary descriptive results may report the same correction using all
  pair-policy successes (including fallback), and global/shuffled prefixes.
  These do not support the primary classification claim.

## Artifacts, leakage checks and reproducibility

The runner writes, in order:

1. `frozen.json` after the development gate, family/guard selection and rule
   fit, before any fresh-sample inference. It contains the split hashes,
   sample-index hash, classifier configuration and development metrics,
   selected family, deployed policy and rule records.
2. `report.json` with arm summaries, paired contrasts, exact tests,
   specificity decisions, per-pair breakdowns and model-call accounting.
3. `outcomes.json` with per-series indices, predicted pairs, arm outcomes and
   chosen masks; it contains no true labels.
4. `classification.json` with the separate true-label correction experiment.

Required checks:

- `set(f)`, `set(r)`, `set(v)` and the 691 fresh indices are pairwise
  disjoint; their union is exactly the 3636 official TRAIN rows.
- The sample index hash equals the frozen value above.
- No TEST array or TEST label is read by the runner.
- The development gate is checked before the fresh sample is touched.
- Every arm has eight candidates per eligible row and the same search budget;
  all model examples reconcile with the ledger.
- Rules are learned only from the 240 rule-fit rows and their TRAIN four-donor
  hits. No fresh-sample label or outcome enters the classifier, scaler, bank,
  rule fit, family selection, guard, donor choice or queue construction.
- The classification experiment is executed only after the primary arm
  outcomes are frozen; true labels do not enter any correction decision.

Reproduction from the repository root:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q tests/test_directional_rules.py tests/test_transition_rules.py tests/test_transition_card.py
python -u scripts/run_directional_rules.py --out results
```

The official archive is prepared by the existing `prepare_archive` helper if
no cached source is supplied. Data files are not committed.

## Interpretation boundary

The fresh sample is a held-out remainder of the official FordB TRAIN half, not
a new external corpus and not the noisy official TEST half. The result speaks
to this archive, this classifier and this fixed intervention operator. It does
not establish participant-level independence, physical realism, causal
effects, drift robustness, device transfer or a general classification gain.
The old TEST result remains retrospective and is not used as confirmation.
