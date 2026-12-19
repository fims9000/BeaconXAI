# External replication candidate: protocol (19 Dec 2026)

Status: exploratory development on official **TRAIN only**; written before
running any replication development block or fitting any selective model in
this directory. Official TEST arrays are never requested or loaded. The loader
used here accepts only `split="train"` and raises `ValueError` for any other
split (including `"test"`) before calling aeon. Existing files are not modified;
all new files live under `artifacts/replication_candidate_2026_12_19/`; no
commit or push.

## 1. Purpose

External replication of the first clean leak-free positive BEACON protocol
(MiddlePhalanxOutlineAgeGroup / extra_trees_current12 / short7_b25, whose
official TEST is now burned) on different unburned datasets, using the SAME
frozen methodology/recipe and **no new selective hyperparameter tuning**:
same 12 SC-core working-only features, same preprocessing (median impute +
z-score), same L2 logistic regression `C=0.03`, same isotonic calibration,
same threshold 0.50 plus pre-specified top-up to `ceil(0.25*n)`. Candidate
model/config combinations are exactly the frozen development grid:
`extra_trees_current12`, `logreg_flat`, `mlp_flat` x `short7_b25`,
`mixed_b25`; explicit `selection="working"`, explicit
`candidate_selection="length_balanced"`.

## 2. Candidate datasets and unburned check

Requested starting candidates plus two fresh unmentioned datasets from the
public aeon metadata table (`aeon.datasets.get_dataset_meta_data()`, no TEST
arrays opened), filtered to `TrainSize>=200`, `Length<=1500`,
`2<=NumberClasses<=8`, public `TestSize/NumberClasses>=20`:

| Dataset | Role | Train | Public TEST | TEST/class | T | K | C | Repo mentions before this directory |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ProximalPhalanxTW | requested start | 400 | 205 | 34.2 | 80 | 6 | 1 | prior TRAIN-only fresh-search/next-clean candidate (own TEST unburned) |
| Computers | requested start | 250 | 250 | 125.0 | 720 | 2 | 1 | prior TRAIN-only fresh-search/next-clean candidate (own TEST unburned) |
| DistalPhalanxOutlineAgeGroup | fresh unmentioned | 400 | 139 | 46.3 | 80 | 3 | 1 | zero whole-name mentions in repo docs/code/JSON (excl. `.venv`, `.git`) |
| SemgHandSubjectCh2 | fresh unmentioned | 450 | 450 | 90.0 | 1500 | 5 | 1 | zero whole-name mentions in repo docs/code/JSON (excl. `.venv`, `.git`) |

Unburned check: none of the four is in `artifacts/burned_tests.md`, none has
a report with `official_test_arrays_read: true`, and the two fresh names have
zero case-insensitive whole-name mentions across repository text/code/JSON
before this directory. Any TEST files in the aeon cache are unread download
side effects of `load_classification(..., split="train")`; they are never
opened.

Disclosed family overlap:
- Bone-age image family: ProximalPhalanxTW and DistalPhalanxOutlineAgeGroup
  share the phalanx/bone-age family with previously used/logged
  MPAG (TEST burned by the positive confirmatory run), PPAG (burned aborted,
  no evaluation), PPOC, and PhalangesOutlinesCorrect. Their own TEST splits
  have not been opened.
- SemgHand family: SemgHandSubjectCh2 shares the EMG spectrogram family with
  SemgHandMovementCh2, which was used on official TRAIN only in an earlier
  card line and is not in `artifacts/burned_tests.md`. SemgHandSubjectCh2's
  own TEST split has not been opened.
- Computers is from the UCR DEVICE family like previously used/burned
  ScreenType/LargeKitchenAppliances/ElectricDevices; its own TEST split is
  unburned.

## 3. Donor-isolated TRAIN development protocol (exact frozen recipe)

- Strict loader: `load_official_split(name, split, cache)` raises `ValueError`
  for any `split != "train"` before calling aeon; never requests TEST.
- Seeds: `20262101..20262105`; per seed stratified 70/30 official TRAIN ->
  `tr`/`va` (`random_state=seed`); stratified 70/30 of `tr` -> disjoint
  `fit_idx`/`donor_idx` (`random_state=seed+1`).
- Cases: `scripts.run_counterfactual_card_audit._select_cases(va, y, K,
  limit=12)` -> 12 validation positions/seed, 60 cards per block.
- Models (frozen factories):
  - `logreg_flat`: `SklearnWindowAdapter(LogisticRegression(C=1.0,
    max_iter=500, random_state=0), scale=True)`.
  - `mlp_flat`: `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
    max_iter=80, early_stopping=True, random_state=0), scale=True)`.
  - `extra_trees_current12`: `FeatureExtraTrees(300, seed=20261219)`.
- Explicit `BeaconConfig`: `budget=25`, `n_random=100`,
  `specificity_threshold=0.10`, `selector="ranked_cal"`, `max_intervals=1`,
  `beam_width=15`, `max_changed_fraction=0.35`, explicit
  `candidate_selection="length_balanced"`, per-case
  `config.seed = split_seed + validation_position`, and explicit
  `explain_best_target(window, source_id=vpos, selection="working")`.
- Length configs (same pre-specified rule as MPAG):
  - `short7_b25`: `(5, 7, 9, 12, 16, 20, 24)`.
  - `mixed_b25`: union of `short7` and adaptive fractions
    `(0.05, 0.08, 0.11, 0.16, 0.22, 0.30)` of `T` rounded and clipped to
    `[2, floor(0.35*T)]`. For `T=80`: `(4,5,6,7,9,12,13,16,18,20,24)`; for
    `T=720` (explicit prespecified): `(5,7,9,12,16,20,24,36,58,79,115,158,
    216)`; for `T=1500`: `(5,7,9,12,16,20,24,75,120,165,240,330,450)`.
- Working-only SC-core feature extraction: exact 12 features and extraction
  code from `artifacts/next_clean_candidate_2026_12_19/run_dev.py`:
  `p_max_before`, `margin_top1_top2_before`, `p_target_before`,
  `p_target_after`, `margin_top1_top2_after`,
  `selected_min_target_margin_working`, `cand_margin_mean`,
  `log1p_n_working_candidates`, `interval_len_frac`, `dist_work_ratio_bank`,
  `donor_p_target_work_mean`, `target_pool_frac_correct`. No gate indicator,
  W component, random-flip rate, seam/noise/minimal/transport/delay field, or
  held-out donor feature enters the independent vector.

## 4. Fixed selective evaluation (no tuning)

For every block (dataset x model x config), evaluate the same fixed recipe
independently; no cross-dataset pooling and no C/feature/threshold tuning:

- Label primary: L3+ = `issued & transport_pass & specificity_calibrated`;
  secondary L4+ (`strong_except_delay`) and L5+ (`strong_with_delay`).
- Basic endpoints: L3+/L4+/L5+ rates with Wilson 95% CIs, level distribution,
  failure reasons, issued rate, per-class counts/rates, validation/donor
  accuracy, model calls, seconds/card.
- Simple selective policies: `W>=1` coverage/precision/Wilson/per-seed/class;
  seed-stratified top-25% (`ceil(0.25*12)=3` per seed) for `W`, raw SC-core
  score, and calibrated SC-core score; also pooled top-25%.
- Fixed SC-core calibrated policy: 12 working-only features -> median impute
  (fit in-fold) + z-score (fit in-fold) -> `LogisticRegression(C=0.03,
  max_iter=2000, solver="lbfgs", random_state=0)` trained on issued rows only
  -> isotonic calibration (`IsotonicRegression(out_of_bounds="clip",
  y_min=0, y_max=1)`) fitted on inner-OOF logistic probabilities of issued
  training rows -> select issued cards with calibrated probability >= 0.50.
  **Top-up rule:** if fewer than `ceil(0.25*n)` cards are selected, add
  highest-calibrated-probability unselected cards (ties by stable case/row
  order) until exactly `ceil(0.25*n)` are selected; unissued cards score -1.
  Report both raw threshold>=0.50 and threshold+top-up selection.
- Two cross-fit schemes, both with fixed C=0.03 (no inner C selection):
  1. **Leave-one-seed-out (LOSO):** outer GroupKFold by seed (5 folds);
     inner GroupKFold by seed (4 folds) on the 4 training seeds for isotonic
     OOF calibration; outer logistic refit on training issued rows.
  2. **Window-grouped (WG):** outer GroupKFold by original TRAIN window index
     (`va_index`, min(5, #unique) folds); inner GroupKFold by window on outer
     training windows for isotonic OOF calibration; outer logistic refit on
     training issued rows. Ensures the same TRAIN window is never in both
     calibration/training and held-out folds.
- Cross-fit metrics for L3+ (and L4+/L5+ among selected): selected count,
  coverage, hits, precision, Wilson 95% CI, per-seed selected/hits/precision,
  hits/selected by true class, number of true classes with hits, recall.
- Decision gate: a block meets the primary replication gate if:
  1. 5-seed TRAIN development L3+ rate >= 30% (>=18/60), and
  2. fixed SC-core cross-fit threshold 0.50 + top-up precision >= 80% at
     coverage >= 25% in **both** LOSO and window-grouped CV.
  Seed robustness diagnostics: number of seeds with per-seed precision
  >= 80% (and >= 2/3), per-class hit composition (hits not driven by a single
  class when K>2), L4+ rate, and secondary configs. A block meeting the gate
  is a candidate for a frozen one-shot TEST protocol draft; if none meets the
  gate honestly, record negative results and recommend the best near-miss
  without forcing a protocol.
- If a block meets the gate, fit/freeze the same SC-core logistic+isotonic
  artifact on that block's TRAIN features only (C=0.03, same features,
  isotonic on 5-fold LOSO OOF probabilities, threshold 0.50, top-up
  `ceil(0.25*n)`) and write a frozen protocol DRAFT for its still-unburned
  official TEST with public-metadata sample cap 20/class and abort/power
  rule. TEST is never executed here.

## 5. Honesty and leakage notes

Seeds reuse overlapping official TRAIN windows across split seeds, so
cross-fitted development estimates remain optimistic relative to a fresh
TEST; Wilson CIs treat cards as marginally independent and are reported with
that caveat. Development is TRAIN-only; no official TEST array is opened.
Working target selection uses `selection="working"`, and independent features
exclude W/gate proxies. No post-TEST or post-dev tuning of C, features,
threshold, isotonic, or top-up is permitted.
