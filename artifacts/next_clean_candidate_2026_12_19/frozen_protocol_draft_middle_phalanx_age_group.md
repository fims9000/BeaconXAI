# FROZEN PROTOCOL DRAFT (NOT EXECUTED): MiddlePhalanxOutlineAgeGroup official TEST

Status: **draft only — NOT frozen, NOT executed, official TEST never loaded.**
Prepared for later review and a single one-shot confirmatory run. It becomes
frozen only at commit time before any call to
`load_classification(name="MiddlePhalanxOutlineAgeGroup", split="test")`.
After that single opening, this dataset's official TEST is burned for
exploratory tuning. All development evidence below is official **TRAIN only**
(`official_test_arrays_read: false`; loader rejects any split other than
`"train"`).

## 1. Dataset, public metadata, and unburned check

- Dataset: official UCR/UEA `MiddlePhalanxOutlineAgeGroup` (bone-age outline
  series; 3 classes, T=80, C=1). Public metadata: TrainSize=400, TestSize=154,
  Length=80, NumberClasses=3, Channels=1; public average TEST 51.3
  windows/class (>=20 requirement).
- Unburned check (19 Dec 2026): case-insensitive whole-name grep across all
  repository text/code/JSON (excluding `.venv`, `.git`) found mentions only in
  the fresh TRAIN-only search artifacts and docs index; no entry in
  `artifacts/burned_tests.md`; no report with `official_test_arrays_read:
  true` mentions it. Any `MiddlePhalanxOutlineAgeGroup_TEST.ts` file in the
  aeon cache is an unread download side effect.
- Disclosed family overlap: the four phalanx datasets share the bone-age image
  family with previously used/logged `PhalangesOutlinesCorrect`,
  `ProximalPhalanxOutlineCorrect`, and `ProximalPhalanxOutlineAgeGroup`
  (the latter burned in an aborted protocol that evaluated no card). This
  dataset's own TEST split has not been opened.

## 2. Development disclosure (official TRAIN only)

Development re-ran all 5 candidates x 3 models x 2 configs under corrected
explicit defaults: `BeaconExplainer.explain_best_target(..., selection=
"working")` and `candidate_selection="length_balanced"` (new default;
legacy `margin_top` was also run on MiddlePhalanxOutlineAgeGroup as
sensitivity). Splits: seeds `20262101..20262105`; stratified 70/30 official
TRAIN -> `tr`/`va` (`random_state=seed`); stratified 70/30 of `tr` ->
disjoint `fit_idx`/`donor_idx` (`random_state=seed+1`); 12 validation cases/
seed (`_select_cases`); per-case seed `split_seed + validation_position`.

Primary candidate: `MiddlePhalanxOutlineAgeGroup` / `extra_trees_current12` /
`short7_b25` / `length_balanced` / `selection="working"` (5 seeds, 60 cards,
36 unique TRAIN windows because the same windows recur across split seeds).

Development results (official TRAIN; Wilson 95% CIs):
- L3+ valid portable: **32/60 = 53.3%** (Wilson 40.9–65.4%).
- L4+ strong_except_delay: **19/60 = 31.7%** (Wilson 21.3–44.2%).
- L5+ strong_with_delay: **9/60 = 15.0%**; issued 53/60 = 88.3%.
- Per-class L3+ (n, L3+/L4+): class0 9/9, 6/9; class1 16/27, 11/27;
  class2 7/24, 2/24. Model validation accuracy 0.758, donor accuracy 0.767;
  mean 3210 model calls/card, 0.82 s/card.
- Selective policies for L3+:
  - `W>=1` (pre-existing working-only confidence): 19/23 = 82.6% precision
    at coverage 38.3% (Wilson 62.9–93.0%), 3/5 seeds >=80%, hits across all 3
    classes (6/11/2); L4+ precision also 19/23 = 82.6%.
  - Seed-stratified top-25% by `W`: 14/15 = 93.3% at coverage 25% (Wilson
    70.2–98.8%), 4/5 seeds >=80%; L4+ 12/15 = 80.0%.
  - Cross-fitted SC-core (fixed C=0.03, isotonic threshold 0.5): LOSO
    27/31 = 87.1% precision at coverage 51.7% (Wilson 71.1–94.9%),
    per-seed 5/6, 4/5, 8/8, 3/4, 7/8 (4/5 >=80%; hits by class 9/13/5);
    window-grouped cross-fit 28/32 = 87.5% at coverage 53.3% (Wilson
    71.9–95.0%), per-seed 4/5, 4/5, 9/9, 3/4, 8/9 (4/5 >=80%; hits 9/14/5).
  - Cross-fitted SC-core top-25% score: LOSO 15/15 = 100% (Wilson 79.6–100%);
    window-grouped 13/15 = 86.7% (Wilson 62.1–96.3%).
- Secondary config `mixed_b25`: L3+ 33/60 = 55.0% (Wilson 42.5–66.9%),
  L4+ 20/60 = 33.3% (Wilson 22.7–45.9%), L5+ 9/60; `W>=1` 20/24 = 83.3% at
  coverage 40.0%, top-25% `W` 13/15 = 86.7%; exploratory only.
- Legacy `margin_top` sensitivity on the same TRAIN splits: `extra_trees`/
  `short7_b25` L3+ 19/60, L4+ 10/60; `mixed_b25` L3+ 19/60, L4+ 12/60;
  `logreg_flat`/`mlp_flat` reproduced the fresh-search margin_top counts
  (e.g. logreg short7 25/60, mlp short7 22/60). `length_balanced` is therefore
  the chosen default and materially improves the extra-trees candidate.

## 3. Frozen TRAIN split and model for card generation (official TRAIN only)

1. Load official TRAIN once via strict loader:
   `aeon.datasets.load_classification(name="MiddlePhalanxOutlineAgeGroup",
   split="train")` (400 windows x 1 channel x 80); map sorted unique TRAIN
   labels to 0..2. The loader must reject any split != "train" before calling
   aeon.
2. Stratified 70/30 TRAIN split seed `20262101` -> `tr`, `va` (va only for
   model diagnostics; never used for card selection).
3. Stratified 70/30 of `tr`, seed `20262102` -> disjoint `fit_idx` (model
   fitting only) and `donor_idx` (BeaconExplainer donor bank/calibration only).
4. **Primary model `extra_trees_current12`:** `FeatureExtraTrees(300,
   seed=20261219)` fitted on `fit_idx` only (12 current-window features;
   frozen factory from `scripts/build_counterfactual_card.py`).
5. **BeaconExplainer config (primary):** `lengths=(5,7,9,12,16,20,24)`,
   `budget=25`, `n_random=100`, `specificity_threshold=0.10`,
   `selector="ranked_cal"`, `max_intervals=1`, `beam_width=15`,
   `max_changed_fraction=0.35`, `noise_repeats=5`, `delay_fraction=0.10`,
   `candidate_selection="length_balanced"`, per-case `config.seed =
   20262101 + case_index` (case_index 0..n-1 in frozen TEST sample order).
6. For each TEST case call explicitly
   `explain_best_target(window, source_id=case_index, selection="working")`
   (held-out transport never selects the target). The returned card's gates/
   levels are evaluation outcomes only, never inputs to the selective policy.
7. Secondary exploratory config `mixed_b25` (lengths `(4,5,6,7,9,12,13,16,18,
   20,24)` = union of short7 and adaptive fractions 0.05..0.30 of T=80
   clipped to [2,28]); same model/donor/splits; descriptive only, no primary
   claim.

## 4. Frozen selective policy (SC-core logistic + isotonic, threshold 0.50)

Training source: the saved official-TRAIN donor-isolated feature file
`artifacts/next_clean_candidate_2026_12_19/features/
middle_phalanx_outline_age_group__extra_trees_current12__short7_b25__length_balanced.json`
(SHA-256 `4915b25ac3e50a2175e3d3eed318d0b63cc9607f2bcbf64ecd11587ff2203bc3`;
60 pairs, 5 seeds, 53 issued; official TRAIN only).

Frozen model artifact: `artifacts/next_clean_candidate_2026_12_19/
selective_model_short7.json` (SHA-256
`31c869f2c449d6f6970a361bfbdfbb16b4f3f518503e612bd05dd8c6f2c7dcdc`). It was
fitted as follows and must not be refitted/tuned after TEST:
- Features (12, ordered): `p_max_before`, `margin_top1_top2_before`,
  `p_target_before`, `p_target_after`, `margin_top1_top2_after`,
  `selected_min_target_margin_working`, `cand_margin_mean`,
  `log1p_n_working_candidates`, `interval_len_frac`, `dist_work_ratio_bank`,
  `donor_p_target_work_mean`, `target_pool_frac_correct`.
  All are working-card observables; no gate indicator, W component,
  randomness/flip rate, seam/noise/minimal/transport/delay gate, or heldout
  donor feature enters the vector. Unissued cards are not used for fitting
  and receive score -1 (below all issued scores).
- Preprocessing: per-feature median imputation and z-scoring fitted on the 53
  issued TRAIN cards (all 12 kept; exact median/mean/sd in the frozen JSON).
- Classifier: L2 `LogisticRegression(C=0.03, max_iter=2000, solver="lbfgs",
  random_state=0)` on standardized features; standardized coefficients
  `[0.05561, 0.04488, -0.14206, -0.13662, -0.05172, -0.03012, 0.13575,
  0.01554, -0.19857, 0.17324, 0.18965, 0.07369]`, intercept `0.45914`.
- Calibration: `IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)`
  fitted on 5-fold leave-one-seed-out out-of-fold logistic probabilities of
  the 53 issued TRAIN cards (knots X `[0.10227, 0.49446, 0.50032, 0.60315,
  0.61750, 0.62342, 0.62378, 0.69523, 0.69613, 0.76871, 0.78235, 0.82707]`,
  Y `[0.18182, 0.18182, 0.27273, 0.27273, 0.66667, 0.66667, 0.81818,
  0.81818, 0.92308, 0.92308, 1.0, 1.0]`; full precision in JSON).
- Selection rule on TEST: compute calibrated probability for each sampled
  card (unissued = -1); select all cards with calibrated probability >= 0.50.
  **Pre-specified top-up safeguard:** if fewer than `ceil(0.25*n)` cards are
  selected, add highest-calibrated-probability unselected cards (ties broken
  by case_index) until exactly `ceil(0.25*n)` are selected. Report the final
  selected set, coverage, precision, Wilson CI; no post-TEST threshold change.

Development estimates for this frozen procedure (optimistic; see risks):
LOSO 27/31 = 87.1% precision at coverage 51.7%, 4/5 seeds >=80%, all 3 classes
contributed hits; window-grouped 28/32 = 87.5% at coverage 53.3%, 4/5 seeds
>=80%. C-grid sensitivity on TRAIN: C=0.03 gave the most consistent LOSO/WG
performance (iso05 precision 87.1%/87.5%; other C values 68–93%, several
failing >=80% on at least one scheme). Top-25% by raw SC-core score:
LOSO 15/15, WG 13/15. Secondary simple policies: `W>=1` 19/23=82.6% @38.3%;
top-25% W 14/15=93.3% @25% (W includes working-gate components and is
partially circular; secondary only).

## 5. Frozen TEST sample rule and abort/power rule (single opening)

1. Pre-opening public-metadata check: expected TestSize=154, NumberClasses=3
   -> average 51.3/class >=20, so eligible. Do not inspect TEST class counts
   before the one-shot opening.
2. Open official TEST exactly once after protocol commit; map labels with the
   frozen TRAIN mapping; if any unseen label occurs, abort and record an
   aborted report (no card evaluated) and mark TEST burned.
3. For each true class c in 0..2, let `avail_c` be its TEST indices; draw
   `n_c = min(20, len(avail_c))` indices without replacement using
   `np.random.default_rng(20262101 + c).choice(avail_c, size=n_c,
   replace=False)`; sort indices within class; concatenate classes 0,1,2 in
   order (expected n=60 if each class has >=20).
4. **Abort rule (no substitution):** before evaluating any card/model, abort
   and record an aborted burned report if any class has zero TEST windows,
   any `n_c < 8`, or total sampled `n < 48`. Rationale: public metadata
   guarantees 154 TEST windows total, and n=48 is the pre-specified power
   floor (exact one-sided binomial H0 p=0.20 alpha=0.05 critical k=15/48;
   power 99.7% at true p=0.50, 99.97% at p=0.55; n=60 critical k=18/60,
   power 99.95% at p=0.50). No substituting extra cards from other classes.
5. True labels are used only for stratified sampling and diagnostic metrics;
   cards receive only windows.

## 6. Co-primary endpoints (primary model/config; both must succeed)

1. **L3+ valid portable rate >= 30%:** L3+ = issued & `transport_pass` &
   `specificity_calibrated` (working-selected target, extra_trees_current12,
   short7_b25, length_balanced). Require observed rate >= 0.30 and one-sided
   exact binomial test vs H0 p=0.20 at alpha=0.05
   (`scipy.stats.binomtest(k, n, 0.20, alternative="greater")`, p<0.05);
   at n=60 this is k>=18/60. Report Wilson 95% CI.
2. **Selective L3+ precision >= 80% at coverage >= 25%:** selected set from
   the frozen SC-core logistic + isotonic policy (threshold 0.50 plus
   pre-specified top-up). Require `selected/n >= 0.25` and
   `L3+ among selected / selected >= 0.80`. Report Wilson 95% CI and per-class
   composition.

Both co-primary endpoints must succeed for a positive confirmatory claim; all
outcomes and refusals reported without suppression. If criterion 1 passes but
criterion 2 fails, claim no positive result (as for burned SyntheticControl).

## 7. Secondary endpoints (exploratory, no multiplicity-adjusted claims)

- L4+ `strong_except_delay` and L5+ `strong_with_delay` rates (Wilson 95% CIs,
  exact p vs H0 0.20); L0–L5 distribution; issued rate; failure reasons;
  per-class L3+/L4+/L5+ counts; TEST accuracy; model calls/time; card counts.
- Secondary selective policies on the same TEST cards: raw SC-core score
  top-25% (fixed 15/60 for n=60), SC-core raw threshold 0.6, `W>=1`,
  seed/class-stratified top-25% W; L4+/L5+ selective metrics; Brier/log-loss
  of isotonic probabilities.
- Secondary config `mixed_b25` (same model/donor/splits/TEST cases):
  descriptive L3+/L4+/L5+, issued, `W>=1`/top-25% W only; no model-based
  selective claim and no influence on primary decision.

## 8. Risks and honesty constraints

- Cross-fitted development estimates are optimistic: 60 cards come from 36
  unique TRAIN windows (same windows recur across overlapping split seeds);
  window-grouped CV still reuses cards/models differently from a fresh TEST;
  model/config/C/feature/policy were selected on the same official TRAIN
  development data; isotonic calibration uses only 53 issued TRAIN cards;
  class0 has only 9 development cases (all L3+); class2 has low L3+ (7/24)
  and L4+ (2/24); L4+ overall is 31.7%, near the 30% threshold; cross-fitted
  SC-core selective precision for L4+ is much lower (~27–33%), so the primary
  selective claim is for L3+ only. SyntheticControl previously passed TRAIN
  selective dev at 84.8% and failed TEST at 67.4%, showing real transport risk.
- The frozen policy uses a single isotropic L2 logistic on 12 working-only
  features and fixed C=0.03/threshold 0.50; no changes to features, C,
  calibration, threshold, or top-up rule are permitted after opening TEST.
- Expected n=60 (cap 20/class); threshold 0.50 selects ~31 cards at dev
  coverage ~52%, so at true precision 0.87 success probability for >=80%
  point precision is ~90% (at 0.85 ~83%); Wilson intervals remain wide and
  will be reported. If TEST distribution shifts lower coverage, the top-up
  guarantees coverage only at the cost of including lower-scoring cards.

## 9. Output and governance

- New output directory only (e.g.
  `artifacts/confirmatory_middle_phalanx_age_group_test_<date>/report.json`),
  recording protocol SHA-256, `official_test_arrays_read: true`, exact TEST
  sample indices/class counts, all card outcomes, frozen model file SHA-256,
  and both co-primary results.
- After the single opening, add MiddlePhalanxOutlineAgeGroup to
  `artifacts/burned_tests.md` before any further use. This draft is not to be
  executed until separately reviewed and frozen.
