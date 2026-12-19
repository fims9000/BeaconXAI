# FROZEN PROTOCOL DRAFT (NOT EXECUTED): SyntheticControl official TEST

Status: **draft only — NOT frozen, NOT executed, official TEST never loaded.**
This protocol is prepared for later review and a single one-shot confirmatory
run. It becomes frozen only at commit time before any call to
`load_classification(name="SyntheticControl", split="test")`. After that single
opening, SyntheticControl official TEST is burned for exploratory tuning.

## Data, unburned status, and development disclosure

- Official UCR `SyntheticControl`: public metadata TrainSize=300, TestSize=300,
  Length=60, NumberClasses=6, Channels=1, Type=SIMULATED. Official TEST is
  unburned: zero repo mentions before 19 Dec 2026, not in
  `artifacts/burned_tests.md`, and all development reports here have
  `official_test_arrays_read: false`.
- Development used only official TRAIN (300 windows; 6 classes; T=60), split
  seeds `20262101..20262105`, donor-isolated 70/30 then 70/30 splits, 12
  validation cases/seed, primary config `mixed_b25` with `logreg_flat` and
  explicit `explain_best_target(selection="working")` (leak-free working-only
  target ranking). 5-seed development (60 pairs): L3+ 39/60 = 65.0%,
  L4+ 39/60 = 65.0%, L5+ 5/60 = 8.3%, W=1 selective L3+/L4+ 39/46 = 84.8% at
  coverage 76.7%, pooled top-25% L3+/L4+ 12/15 = 80.0%, validation accuracy
  0.847, 0.22 s/card. Seed 20262101 was the 1-seed screening seed and is
  included in the 5-seed block (disclosed).

## Frozen TRAIN split and models (official TRAIN only)

1. Load official TRAIN once via
   `aeon.datasets.load_classification(name="SyntheticControl", split="train")`
   (300 x 1 x 60); map sorted unique TRAIN labels to 0..5.
2. Stratified 70/30 TRAIN split, seed `20262101` -> `tr`, `va` (va only for
   model diagnostics; never used for card selection).
3. Stratified 70/30 of `tr`, seed `20262102` -> `fit_idx` (model only) and
   `donor_idx` (BeaconExplainer donor bank/calibration only, disjoint from
   model fitting).
4. **Primary model `logreg_flat`:** `SklearnWindowAdapter(LogisticRegression(
   C=1.0, max_iter=500, random_state=0), scale=True)` on flattened `[60]`
   windows fitted on `fit_idx` only.
5. Secondary models (exploratory only; no influence on primary decision):
   `mlp_flat` (`SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
   max_iter=80, early_stopping=True, random_state=0), scale=True)`) and
   `extra_trees_current12` (`FeatureExtraTrees(300, seed=20261219)`), same
   fit_idx and donor_idx.

## Frozen BeaconExplainer config (primary)

`lengths=(3,5,7,9,10,12,13,16,18,20,24)` (mixed: union of short7
`(5,7,9,12,16,20,24)` and adaptive fractions
`(0.05,0.08,0.11,0.16,0.22,0.30)` of T=60 clipped to `[2, 21]`),
`budget=25`, `n_random=100`, `specificity_threshold=0.10`,
`selector="ranked_cal"`, `max_intervals=1`, `beam_width=15`,
`max_changed_fraction=0.35`, `noise_repeats=5`, `delay_fraction=0.10`;
per-case seed `20262101 + case_index`; explicit
`explain_best_target(window, source_id=case_index, selection="working")`
(held-out transport never used to select target). Secondary config
`short7_b25` with the same settings is reported only as sensitivity.

## Frozen TEST sample rule (single opening)

1. Load official SyntheticControl TEST once after protocol commit; map labels
   with the frozen TRAIN mapping (unseen label aborts).
2. For each true class c in 0..5 draw `n_c = min(20, available_c)` indices
   without replacement using `np.random.default_rng(20262101 + c).choice(...,
   size=n_c, replace=False)`, sort within class, concatenate classes 0..5 in
   order. Expected n=120 if TEST is balanced 50/class (public metadata
   TestSize=300, 6 classes).
3. **Abort rule (no substitution):** if any class has zero TEST windows, any
   `n_c < 20`, or total n < 116, abort without evaluating any card and record
   an aborted burned report. 116 is the smallest n with >=80% exact one-sided
   binomial power at alpha=0.05 to detect true L3+ rate 0.30 vs H0 0.20;
   substituting a smaller sample would make the primary test underpowered.
   Per-class counts and actual n are reported; coverage denominator is n.
4. True labels are used only for stratified selection and diagnostic metrics;
   explainer/cards receive only windows.

## Sample size and power rationale

- Expected n = 6 classes x 20/class = 120 cases (cap 20/class gives equal
  class weight and limits runtime: ~120 x 0.22 s ~= 26 s card time plus model
  fitting).
- Primary L3+ test H0 p=0.20 vs one-sided alpha=0.05: at n=120 the critical
  region is >=32/120 (26.7%). Exact power is 81.4% if true p=0.30, 98.0% at
  p=0.35, >99.9% at p=0.40, and ~100% at the development p=0.65. Minimal n
  for 80% power at p=0.30 vs 0.20 is 116, motivating the abort floor.
- Expected L3+ rate 39/60=65.0% has Wilson 95% CI [52.4%, 75.8%] in
  development; with n=120 an observed 65% (78/120) gives Wilson 95% CI
  approximately [56%, 73%], excluding 30% and 20%.
- Selective W=1 policy selects cards with `issued=True and
  working_confidence >= 1.0` (working-only fraction from specificity ranking,
  seam-working, minimal, and noise; no held-out transport/delay features).
  Development precision 39/46=84.8% at coverage 76.7% (Wilson 95% CI
  71.8-92.4%). With ~92 selected cases at n=120, a true precision of 0.85
  yields ~89% probability of observing point precision >=80% and Wilson half-
  width ~0.08; fixed top-25% would use only 30 cases (Wilson half-width
  ~0.14), so W=1 is the pre-specified primary selective policy with pooled
  top-25% (k=ceil(0.25*n)=30) as secondary. SC-core is NOT used because prior
  calibration work (`artifacts/selective_calibration_2026_12_19/summary.md`)
  found it unstable for strong L4+ confidence and because target selection is
  already fixed to working-only; W is pre-specified and leak-free.

## Co-primary endpoints (primary model `logreg_flat`, config `mixed_b25`)

1. **Valid portable card rate L3+ >= 30%** and one-sided exact binomial test
   against H0 p=0.20 (scipy `binomtest(k, n, 0.20, alternative="greater")`,
   p < 0.05). L3+ = issued + `transport_pass` (two held-out donors unseen by
   model) + `specificity_calibrated` (no wrong-class donor flips and
   N=100 random-interval flip rate <= 0.10).
2. **Selective precision L3+ >= 80% at coverage >= 25%** using the frozen
   working-only policy `W >= 1.0` among issued cards: rank/select cards with
   `issued and working_confidence >= 1.0`; coverage = selected/n; precision =
   fraction of selected satisfying L3+. Success requires both point estimates
   coverage >= 0.25 and precision >= 0.80 (Wilson 95% CIs reported).

Both co-primary endpoints must succeed for a positive confirmatory claim; all
outcomes and refusals are reported without suppression.

## Secondary endpoints (exploratory, no multiplicity-adjusted claims)

- L4+ `strong_except_delay` rate and L5+ `strong_with_delay` rate with Wilson
  95% CIs and exact binomial p vs H0 0.20; L0-L5 distribution; issued rate;
  failure reasons; per-class L3+/L4+/L5+ counts (class-weight balance checked).
- Selective metrics for L3+/L4+/L5+ at W thresholds {0.5,0.75,1.0}, pooled
  top-25% k=30, AP, model calls/time; TEST accuracy; TRAIN validation/donor
  accuracy.
- Secondary models/models configs (`short7_b25` logreg; `mlp_flat`,
  `extra_trees_current12` with `mixed_b25`) on the same frozen 120 cases, no
  change to primary decision.

## Output and governance

- Output `artifacts/confirmatory_synthetic_control_test_2026_12_19/report.json`
  (new directory only), protocol SHA-256 recorded, `official_test_arrays_read:
  true`, and a burn row added to `artifacts/burned_tests.md` before any further
  use. This draft is not to be executed until separately reviewed/frozen.
