# Next clean leak-free confirmatory candidate: protocol (19 Dec 2026)

Status: exploratory development on official **TRAIN only**; written before
running any development block or fitting any selective model in this
directory. Official TEST arrays are never requested or loaded. The loader used
here accepts only `split="train"` and raises `ValueError` for any other split
(including `"test"`) before calling aeon. Existing files are not modified; all
new files live under `artifacts/next_clean_candidate_2026_12_19/`; no commit
or push.

## 1. Context and unburned candidate datasets

Corrected defaults in `beaconxai/`:
`BeaconExplainer.explain_best_target(..., selection="working")` (held-out
transport never chooses the target class) and
`BeaconConfig.candidate_selection="length_balanced"` (working-only round-robin
audit across interval lengths; legacy `margin_top` remains available).

The SyntheticControl official TEST is burned and failed co-primary criterion 2
(W=1 L3+ precision 67.4% at coverage 71.7%); see
`artifacts/burned_tests.md`. ElectricDevices, Wafer, LargeKitchenAppliances,
ProximalPhalanxOutlineAgeGroup (aborted before evaluation), and all datasets
listed in `artifacts/burned_tests.md` are excluded.

Candidate datasets from the fresh TRAIN screen with public metadata
TestSize/NumberClasses >= 20 and zero prior TEST reads:

| Dataset | Train | Public TEST | Test/class | T | K | C | Prior TRAIN dev note |
|---|---:|---:|---:|---:|---:|---:|---|
| Computers | 250 | 250 | 125.0 | 720 | 2 | 1 | logreg short7 L3+36.7%, L4+31.7%; mlp adaptive6 L4+35.0% |
| MiddlePhalanxOutlineAgeGroup | 400 | 154 | 51.3 | 80 | 3 | 1 | mlp short7 L3+36.7%, top25 86.7%; logreg L3+41.7% |
| MiddlePhalanxOutlineCorrect | 600 | 291 | 145.5 | 80 | 2 | 1 | extra_trees L3+26.7%, L4+11.7% |
| DistalPhalanxOutlineCorrect | 600 | 276 | 138.0 | 80 | 2 | 1 | logreg L3+26.7%, L4+15.0% |
| ProximalPhalanxTW | 400 | 205 | 34.2 | 80 | 6 | 1 | weak 1-seed screen (max L4+ 1/12) |

Unburned check: case-insensitive whole-name grep across repository text/code/
JSON (excluding `.venv`, `.git`) finds these names only in the fresh TRAIN-only
search artifacts and the docs index; none appears in `artifacts/burned_tests.md`
or in any report with `official_test_arrays_read: true`. Caveat: the four
phalanx datasets belong to the bone-age family related to previously used
PPOC/PPAG/PhalangesOutlinesCorrect splits (disclosed); their own TEST splits
have not been opened. The prior fresh-search development used legacy
`margin_top`; this protocol re-runs development with corrected explicit
`selection="working"` and `candidate_selection="length_balanced"`.

## 2. Donor-isolated TRAIN development protocol

- Seeds: `20262101..20262105` (same as fresh-search confirmations). Per seed:
  stratified 70/30 official TRAIN -> `tr`/`va` (`random_state=seed`);
  stratified 70/30 of `tr` -> disjoint `fit_idx` (model fitting only) /
  `donor_idx` (BeaconExplainer donor bank only, `random_state=seed+1`).
- Cases: `scripts.run_counterfactual_card_audit._select_cases(va, y, K,
  limit=12)` -> 12 validation positions/seed, 60 pairs per block.
- Models (frozen factories):
  - `logreg_flat`: `SklearnWindowAdapter(LogisticRegression(C=1.0,
    max_iter=500, random_state=0), scale=True)`
  - `mlp_flat`: `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
    max_iter=80, early_stopping=True, random_state=0), scale=True)`
  - `extra_trees_current12`: `FeatureExtraTrees(300, seed=20261219)`
- Explicit config: `budget=25`, `n_random=100`,
  `specificity_threshold=0.10`, `selector="ranked_cal"`, `max_intervals=1`,
  `beam_width=15`, `max_changed_fraction=0.35`, per-case
  `config.seed = split_seed + validation_position`, explicit
  `candidate_selection="length_balanced"`, explicit
  `explain_best_target(window, source_id=vpos, selection="working")`.
- Length configs (pre-specified):
  - `short7_b25`: `(5, 7, 9, 12, 16, 20, 24)`.
  - `mixed_b25`: union of `short7` and adaptive fractions
    `(0.05, 0.08, 0.11, 0.16, 0.22, 0.30)` of `T` rounded and clipped to
    `[2, floor(0.35*T)]`. For `T=80`: `(4, 5, 6, 7, 9, 12, 13, 16, 18, 20,
    24)`. For `Computers` `T=720` (explicit prespecified):
    `(5, 7, 9, 12, 16, 20, 24, 36, 58, 79, 115, 158, 216)`.
- All five datasets x three models x two configs = 30 blocks (1800 cards)
  under `length_balanced`. After the primary development run, legacy
  `margin_top` may be run on up to two top-ranked TRAIN blocks purely as a
  sensitivity comparison; this does not change the primary candidate.
- Endpoints per block: issued rate, L3+ valid portable (`issued &
  transport_pass & specificity_calibrated`), L4+ `strong_except_delay`,
  L5+ `strong_with_delay`, L0-L5 distribution, failure reasons, per-class
  counts, validation/donor accuracy, mean model calls and seconds/card.

## 3. Working-only card features (independent set, no gate indicators)

For each card we store labels/gates for evaluation but the independent feature
vector is computed without any gate indicator, specificity/W component,
random-flip rate, seam/noise/minimal/transport field, or held-out donor
feature. It contains only pre-verification working-card observables:

- Probability/margin features: `p_max_before`, `p_second_before`,
  `margin_top1_top2_before`, `entropy_before`, `p_target_before`,
  `target_rank_before`, `target_margin_before`, `p_max_after`,
  `p_second_after`, `margin_top1_top2_after`, `entropy_after`,
  `p_target_after`, `target_margin_after`, `delta_p_target`,
  `delta_target_margin`, `delta_entropy` (after = working-donor splice).
- Working search/candidate features: `n_candidate_masks`,
  `n_working_candidates`, `n_audited_candidates`, `frac_working_masks`,
  `audited_fraction`, `log1p_n_working_candidates`,
  `log1p_n_audited_candidates`, `selected_min_target_margin_working`,
  `cand_margin_mean/median/max/min/std`, `cand_margin_sel_quantile`,
  `cand_margin_sel_gap_max`, `selected_margin_is_cand_max`.
- Geometry: `total_samples`, `interval_len_frac`, `n_intervals`,
  `interval_start_frac`, `interval_center_frac`, `interval_center_offset`,
  `touches_edge`.
- Model/donor working context only: `dist_bank_mean`,
  `dist_target_pool_mean`, `dist_work_mean/min/max`,
  `dist_work_ratio_bank`, `dist_work_ratio_target_pool`,
  `donor_p_target_work_mean`, `donor_p_target_work_min`, `donor_accuracy`,
  `n_classes`, `donor_bank_size`, `target_class_donor_count`,
  `target_class_pool_size`, `target_pool_frac_correct`, `class_prior_target`,
  `working_donors_n`.
- `SC-core` (primary compact independent set, 12 features, matching prior
  selective-calibration protocol): `p_max_before`,
  `margin_top1_top2_before`, `p_target_before`, `p_target_after`,
  `margin_top1_top2_after`, `selected_min_target_margin_working`,
  `cand_margin_mean`, `log1p_n_working_candidates`, `interval_len_frac`,
  `dist_work_ratio_bank`, `donor_p_target_work_mean`,
  `target_pool_frac_correct`.
- `SC-full`: all independent features above. W and working gate components
  are stored separately as diagnostics only and are excluded from independent
  feature models. Simple gate-free scores evaluated at fixed top-25% coverage:
  `p_target_after`, `target_margin_after`, and
  `gf_min_margin = min(selected_min_target_margin_working,
  target_margin_after)`.

## 4. Pre-specified selective evaluation

Each block (60 cases) is analysed independently; no cross-dataset pooling to
rescue a weak block. Labels are L3+ (primary) and L4+ (secondary).

Simple policies:
- `W>=1` (plus `W>=0.75`, `W>=0.5`): selected = issued & W >= tau; report
  coverage/precision/Wilson 95% CI and per-seed fold precision.
- Seed-stratified top-25% (top `ceil(0.25*12)=3` of 12 cards per seed; 15/60 =
  25% coverage) for `W`, `p_target_after`, `target_margin_after`,
  `gf_min_margin`; pooled top-25% also reported.

Cross-fitted independent-feature model (primary calibrated policy):
- L2 logistic regression on `SC-core` and `SC-full`, issued training cards
  only, median imputation + z-scoring fitted in-fold; unissued cards score -1.
- Outer leave-one-seed-out (5 folds; train on 4 seeds, evaluate held-out 12
  cards). C selected from `{0.03, 0.1, 0.3, 1.0}` by inner leave-one-seed-out
  log-loss on the 4 training seeds.
- Primary metric: held-out seed-stratified top-25% (3 cards/seed -> 15 total)
  precision for L3+ (and L4+), Wilson 95% CI, per-seed fold precision,
  n seeds >=80%, and per-class composition.
- Nested coverage policy: largest per-seed q in `{1/12,...,12/12}` whose
  inner OOF seed-stratified precision >=0.80 (fallback q=0.25), evaluated on
  held-out outer seeds; report coverage/precision.
- Isotonic sensitivity: cross-fitted isotonic regression on the SC-core
  linear/logistic score (ranking unchanged; threshold calibration checked).

Robustness/decision gate for drafting a frozen TEST protocol:
1. L3+ rate >= 30% (18/60) in 5-seed development (Wilson CI reported; L4+
   rate reported and preferred >=30%).
2. A pre-specified selective policy achieves held-out cross-fitted (or fixed
   threshold/top-q) precision >= 80% at coverage >= 25% for L3+: point
   precision >= 0.80 with Wilson 95% CI reported, at least 3/5 held-out seeds
   with per-seed top-3 precision >= 2/3 (for threshold policies: >=80% per
   seed or pooled stability), and selected hits not driven by a single class
   (at least two true classes contribute hits).
3. If no block/policy meets the gate honestly, report a negative result and
   best near-miss; do not force a protocol.

## 5. Honesty and leakage notes

Seeds reuse the same official TRAIN windows and overlap across splits, so
cross-fitted/dev estimates remain optimistic relative to a fresh TEST; Wilson
CIs treat cards as independent and are marginal. Target selection is
working-only (`selection="working"`), but W used by that selector includes
working-gate proxies that partially overlap L3/L4 definitions; all selective
models evaluated here exclude W/gate proxies. No held-out gate or delay
feature enters the independent feature set. Any threshold/feature/model/q
choice for a later TEST protocol must be frozen from TRAIN before opening
TEST; no threshold tuning after TEST.
