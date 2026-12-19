# Fair budget-matched competitor baseline protocol (2026-12-19)

Status: exploratory development protocol, frozen before final baseline runs.
Scope: official **TRAIN only**; no aeon `split="test"` or `*_TEST.ts` array is
ever loaded. No existing file outside
`artifacts/competitor_baselines_2026_12_19/` is modified. No commit/push.

Development disclosure: during protocol design, BEACON fixed-target and
all-target call counts/levels were probed on one seed (20261219), 2 cases
(plus a 12-case call-count probe on the same seed) of ElectricDevices
`logreg_flat`/`mlp_flat` and Wafer `logreg_flat`. No baseline result was
inspected before freezing this protocol. Those probes only loaded official
TRAIN and were used to choose a hard budget that covers BEACON fixed-target
`explain` (observed max 4460 calls).

## Goal

Compare BEACON verified interval counterfactual cards against reproducible
time-series counterfactual/attribution baselines on identical models, splits,
evaluation windows, donor banks, fixed target, and hard model-call budget.
Exact official implementations of Native Guide, DiscoX, FastPACE and CoMTE are
not installed (no torch/tensorflow/stumpy/official code); the implemented
methods are clearly labelled proxies/baselines, and the literature positioning
is recorded separately in `competitor_review.md` and `summary.md`.

## Shared experimental setup (identical to model_agnostic protocol)

For each dataset/model combination:

- Datasets: ElectricDevices official TRAIN (`N=8926, T=96, C=1, 7 classes`)
  with `logreg_flat` and `mlp_flat`; Wafer official TRAIN
  (`N=1000, T=152, C=1, 2 classes`) with `logreg_flat`.
- Loader: `scripts.run_beacon_explainer_benchmark._load_train` (requests
  `split="train"` only). In the harness, `aeon.datasets.load_classification`
  and `scripts.build_counterfactual_card_pack.load_classification` are
  monkeypatched to raise if any split other than `"train"` is requested.
- Split seeds: `20261219, 20261220, 20261221, 20261222, 20261223` (5 seeds if
  runtime feasible after the planned 2-seed check; final report states the
  actual seeds run). Per seed:
  1. stratified 70/30 official-TRAIN split (`random_state=seed`) -> `tr`, `va`;
  2. stratified 70/30 split of `tr` (`random_state=seed+1`) -> disjoint
     `fit_idx` (model fit only) and `donor_idx` (donor bank + calibration
     statistics, never seen by the fitted model);
  3. 12 validation cases via `run_counterfactual_card_audit._select_cases(va,
     y, n_classes, limit=12)`.
- Models (frozen, no tuning): `logreg_flat` =
  `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
  random_state=0), scale=True)`; `mlp_flat` =
  `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
  max_iter=80, early_stopping=True, random_state=0), scale=True)`, fitted on
  `fit_idx` only.
- BeaconExplainer is constructed on the same fitted model and
  `windows[donor_idx], y[donor_idx]`. `BeaconConfig`: lengths
  `(5,7,9,12,16,20,24)`, budget 25, n_random 100, specificity_threshold 0.10,
  selector `ranked_cal`, max_intervals 1, taper 2, other defaults unchanged.
  Per-case control seed `split_seed + validation_position`.
- Target: **fixed target** = second-highest predicted alternative class
  (`np.argsort(-probs, kind="stable")[1]`), same as `BeaconExplainer.explain`
  default and identical for every method on a case.
- Working/held-out donors and wrong-class controls are selected exactly as in
  `BeaconExplainer.explain`: `_donor_indices(target,x)` sorted by mean squared
  window distance over correct-target donor windows; working donors = first 2,
  held-out donors = next 2, wrong-class groups = first 2 donors of every
  other class (when available). No method may use held-out donors during
  search; only the shared verification audit may use them.
- Every method constructs edits with the same BEACON interval splice operator
  `_splice_intervals(x, donor, intervals, taper=2)`; all edits are finite
  `[T,C]` windows.

## Hard model-call budget and accounting

- Hard cap: **B = 5000 model input windows per case** for every method
  (including the initial prediction call, all search evaluations, all
  verification/gate evaluations, and the final `probs_after` call).
- Every model evaluation goes through `BeaconExplainer._probs` (or
  `_eval_masks`), which increments `BeaconExplainer.model_calls`; an
  independent counting wrapper around the fitted model records the same rows
  and asserts equality after each case. Batch evaluations check remaining
  budget before submitting; no batch is silently truncated. All methods
  record actual model calls and wall time.
- Baseline search stops with a reserve of 550 calls for the shared
  single/multi-candidate verification audit (exact audit call count is
  computed before auditing using the same `_random_interval_mask` RNG logic;
  audited candidate count is reduced if needed so total calls <= 5000).

## Methods

1. **BEACON fixed target (`beacon_fixed`)**: `BeaconExplainer.explain(x,
   target=fixed_target, source_id=vpos)` with the frozen config. Reported
   actual calls include initial probs, search, `_audit_selected`, and
   `probs_after` exactly as measured externally. If any BEACON fixed-target
   case exceeds 5000 calls, it is reported as a protocol deviation with actual
   cost (no silent truncation); design probes indicate it stays below 5000.
2. **Random geometry-matched interval donor search (`random_geometry_matched`)**:
   same mask grid as BEACON (all single intervals from the frozen lengths with
   `length <= floor(0.35*T)`), same working-donor pair, same two-stage search
   (donor0 all masks; donor1 on donor0 flips; working-success = flips on both),
   same candidate budget cap 25, same `_audit_selected` gates and
   `_select_candidate` selector. The only difference from BEACON: the audited
   candidate subset is drawn uniformly at random (seeded RNG
   `cfg.seed + 777`) from working-success masks (as many as fit <=25 and the
   hard budget), instead of BEACON's top-25 by minimum working-donor target
   margin. This isolates BEACON's margin ranking/selection under matched
   geometry and gates.
3. **Native-Guide-style occlusion-guided donor splice (`native_guide_occlusion`)**:
   per-timestep occlusion importance with train-mean background over the
   donor bank (`T` model calls; score = absolute drop in predicted-class
   probability), nearest target donor w0 as NUN (then w1 as a second guide if
   needed). For lengths L=3..T in increasing order, find the contiguous
   interval maximizing summed occlusion importance and substitute that donor
   fragment; stop at the first working-donor target flip. If the strict
   saliency path finds no flip, a secondary pass tries the top-3 saliency
   intervals for BEACON lengths `(5,7,9,12,16,20,24)` with both working donors
   within the budget. The first found candidate is audited once. (Proxy, not
   official Native Guide code; no CAM/gradients available for sklearn models.)
4. **SHAP top-interval donor splice (`shap_interval_donor`)**:
   `BeaconExplainer.explain_segments(x, target=predicted_class,
   method="shapley", n_segments=12, budget=512, seed=cfg.seed)` (existing
   stratified weighted-regression Shapley map, 512 model calls). Segments are
   ranked by signed support for the predicted class. Candidate masks in order:
   union of top-m segments (m=1.. up to total length <= floor(0.35*T)), then
   single intervals centered on top segments dilated over the BEACON lengths
   / upward to max_changed_fraction; each candidate is spliced with w0 then
   w1 until first target flip, then audited once. Multi-segment masks are
   allowed; BEACON's own minimality gate is evaluated by the shared audit.
5. **LIME top-feature interval donor splice (`lime_interval_donor`)**:
   `lime.lime_tabular.LimeTabularExplainer` on flattened raw timesteps with
   the donor bank as `training_data`, `mode="classification"`,
   `discretize_continuous=False`, `feature_selection="none"`,
   `random_state=cfg.seed`, `labels=(predicted_class,)`, `num_samples=256`,
   `num_features=min(20,T)`. Predictions are routed through the same counted
   budget guard. Features are ranked by positive LIME coefficient for the
   predicted class. Candidate masks in order: single-step interval of top
   feature; merged contiguous runs of top-k feature indices (k up to 6,
   total length <= floor(0.35*T)); bounding single interval of top-k features
   when span <= floor(0.35*T); and BEACON-length dilations centered on the
   top feature. Splice with w0 then w1 until first target flip, then audit
   once. LIME runtime/algorithm errors are recorded as method failure, not
   replaced.

Explicitly not implemented as executable baselines here: official Native
Guide (needs CAM/gradient weights or official code), DiscoX (matrix profile /
stumpy not installed), CoMTE (multivariate channel search; our datasets are
univariate), FastPACE/Multi-SpaCE (pinned upstream requires torch/TF and
adapted settings; earlier repo pilot noted in literature review).

## Verification and metrics (shared audit)

For each baseline candidate mask, the harness calls
`BeaconExplainer._audit_selected` with the same working donors, held-out
donors, wrong-class groups, config (n_random=100, specificity threshold 0.10,
noise repeats 5, delay 10%, taper 2, seed) as BEACON, and derives gates,
verification level 0-5, failure reason, working confidence W, specificity
random/wrong-class rates, seam/range/noise/delay checks using the exact same
logic as `BeaconExplainer.explain`. Refusals (no working flip within budget)
are level 0, `issued=False`, failure `no_flip_within_budget` (or BEACON's own
reason for BEACON cards).

Reported metrics per row and aggregated per dataset/model/method:

- Raw validity: working flip found/issued (and predicted target after edit).
- Verification gates: transport on 2 held-out donors, specificity calibrated
  (wrong-class any absent and random interval flip rate <= 0.10 over N=100),
  minimal, seam/range, noise stable, delay unchanged; L3+ =
  issued+transport+specificity; L4+ = L3+ + minimal+seam+noise; L5+ = L4+ +
  delay unchanged; L0-L5 distribution and failure reasons.
- Sparsity: number of intervals, total interval samples, fraction of window
  interval samples, fraction of entries actually changed (`|edit-x|>1e-9`).
- Proximity: L1, L2, Linf, relative L2 (to max(||x||,||donor||)), mean absolute
  difference, computed on the selected edit (working donor used, or donor0 for
  BEACON card).
- Specificity: wrong-class any, random interval flip rate (final and ranking
  seeds), seam max ratio q99, range-out values.
- Cost: actual model calls (mean/median/max), wall seconds, whether <= 5000.
- Selective W diagnostics computed from the shared audit candidate fields:
  mean W, W>=1 coverage/precision for L3+/L4+, AP of W for L3+/L4+, top-25%
  by W (may be dominated by BEACON's selection semantics; reported for
  descriptive comparison only).

Aggregation: per dataset/model/method pooled over all pairs (and per seed
saved); conditional-on-issued summaries plus all-pair rates; paired
differences versus BEACON fixed target per case. Five split seeds reuse the
same official TRAIN pool: exploratory, no confirmatory significance claims.

## Existing all-target BEACON reference (not budget-matched primary)

Read-only context numbers are taken from existing official-TRAIN reports
(`artifacts/model_agnostic_benchmark_2026_12_19/report.json` for
ElectricDevices and `artifacts/model_agnostic_wafer_2026_12_19/report.json`
for Wafer), both with `official_test_arrays_read: false`. They use the same
splits/cases/models but `explain_best_target` (only 2 classes for Wafer) and
are labelled as non-identical target-choice/budget reference, not the primary
fixed-target budget-matched comparison.

## Amendment A1 (2026-12-19, post-run metadata correction, no primary change)

The "Existing all-target BEACON reference" section initially assumed the
existing Wafer report used the same split seeds as the ElectricDevices report.
On verification, `artifacts/model_agnostic_benchmark_2026_12_19/report.json`
uses seeds `20261219..20261223` (matching this run), whereas
`artifacts/model_agnostic_wafer_2026_12_19/report.json` uses seeds
`20261321..20261325` (different splits). The report now records
`source_seeds` and `same_seeds_as_this_run` for each reference; the Wafer
all-target reference is context only and is not a paired comparison. The
primary fixed-target, budget-matched comparison (all methods, all datasets,
same seeds `20261219..20261223`) is unchanged.

## Outputs

All under `artifacts/competitor_baselines_2026_12_19/`:
`protocol.md`, `competitor_review.md`, `run_competitor_baselines.py`,
`report.json`, `summary.md`.
