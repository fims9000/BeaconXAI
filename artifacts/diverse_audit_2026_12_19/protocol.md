# Diversity-aware working-only candidate auditing protocol (2026-12-19)

Status: exploratory development protocol, frozen before the final 5-seed
comparison (screening on split seed 20261219 is disclosed below). Scope:
official **TRAIN only**; no aeon `split="test"` or `*_TEST.ts` array is
requested. The loader guard from
`artifacts/competitor_baselines_2026_12_19/run_competitor_baselines.py` is
imported and active (aeon/pack/benchmark `load_classification` reject any
split other than `"train"`). No existing file outside
`artifacts/diverse_audit_2026_12_19/` is modified. No commit/push.

## Motivation

In `artifacts/competitor_baselines_2026_12_19`, BEACON fixed-target
top-25-by-working-margin selection scored 74/180 L3+ and 63/180 L4+ pooled,
whereas a random geometry-matched audit subset of working-success masks scored
82/180 L3+ and 65/180 L4+ under the same gates, selector, donors, target, and
5000-window budget. This protocol tests whether a simple, deterministic,
working-only diversity-aware candidate-audit subset improves verified card
quality over the margin top-25 baseline and the random geometry-matched
control, without using held-out donor/transport/specificity/noise gates for
candidate selection.

## Shared experimental setup (frozen, identical to competitor baselines)

- Experiments: ElectricDevices official TRAIN (`T=96`, 7 classes) with
  `logreg_flat` and `mlp_flat`; Wafer official TRAIN (`T=152`, 2 classes)
  with `logreg_flat`.
- Seeds: `20261219, 20261220, 20261221, 20261222, 20261223`; 12 validation
  cases per split (60 pairs per combination, 180 pairs total).
- Splits: stratified 70/30 TRAIN split (`random_state=seed`) -> `tr`, `va`;
  stratified 70/30 split of `tr` (`random_state=seed+1`) -> disjoint
  `fit_idx` (model fit only) and `donor_idx` (donor bank + calibration,
  never seen by the fitted model). Cases:
  `run_counterfactual_card_audit._select_cases(va, y, n_classes, limit=12)`.
- Models: `SklearnWindowAdapter` with frozen `logreg_flat` /
  `mlp_flat` definitions from `scripts.run_model_agnostic_benchmark`.
- Explainer/config: identical `BeaconConfig(lengths=(5,7,9,12,16,20,24),
  budget=25, n_random=100, specificity_threshold=0.10, max_intervals=1,
  taper=2, seed=split_seed+validation_position)`.
- Fixed target: second-highest predicted alternative class; identical on a
  case for every policy.
- Working/held-out donors and wrong-class groups: identical `_donor_indices`
  and `_wrong_groups` selection to `BeaconExplainer.explain`.
- Candidate space/search: same mask grid as BEACON (all single intervals
  from frozen lengths `<= floor(0.35*T)`), same two-stage working-donor
  search (donor0 flips; donor1 flips on donor0 flips), working-success masks
  flip on both working donors. All policies audit at most
  `config.budget = 25` working-success masks; a policy may audit fewer only
  if the next candidate would exceed the hard budget. Audit cost is computed
  with the exact `_random_interval_mask` RNG logic (`audit_call_cost`) before
  adding each candidate.
- Hard cap: **5000 model input windows per case** for every policy including
  initial prediction, search, margin computations, shared audit, and final
  `probs_after`. Independent `CountingModel` and `BeaconExplainer.model_calls`
  counters must agree exactly after every row.
- Shared audit: chosen masks are passed to `BeaconExplainer._audit_selected`
  with the exact same working donors, 2 held-out donors, wrong-class groups,
  N=100 calibrated random-interval controls, seam/range, 5 noise repeats,
  10% delay checks, and `_select_candidate` (`ranked_cal`) selector. Levels,
  failure reasons, gates, and working confidence W use the exact
  `BeaconExplainer` / competitor-script formulas.

## Candidate-audit policies (selection uses only working-donor evidence)

All policies operate ONLY on the working-success masks, their working-donor
margins (computed on the two working donors), interval geometry
(length/position), and, for one proxy policy, the seam proxy computed from
working-donor edits + donor-bank calibration. No held-out donor, transport,
specificity, noise, delay, or target-after audit field is used to order
candidates.

1. **`margin_top25` (BEACON baseline)**: exact `BeaconExplainer.explain`
   fixed-target card; audit top 25 working-success masks by minimum working
   target margin (`np.argsort(-min_margin, kind="stable")[:25]`).
2. **`random_matched` (control)**: exact competitor
   `random_geometry_matched` implementation: uniform random seeded
   permutation (`cfg.seed+777`) of all working-success masks, audit up to 25
   subject to budget; same gates/selector.
3. **`length_balanced`**: partition working-success masks by interval length
   (valid frozen lengths present); within each length sort by descending
   minimum working margin (stable mask order tie-break); round-robin across
   lengths in `config.lengths` order until 25 slots/budget. Guarantees
   approximate equal allocation across available interval lengths.
4. **`position_balanced`**: partition by temporal midpoint into 6 equal bins
   `min(5, floor(6 * ((a+b)/2) / T))`; within each bin sort by descending
   minimum working margin; round-robin across nonempty bins in index order.
   Spreads audit slots along the time axis independent of length.
5. **`geometry_strata`**: partition by `(interval length, temporal midpoint
   in 4 equal bins)` (up to 28 strata; midpoint bin
   `min(3, floor(4 * ((a+b)/2) / T))`); within each stratum sort by descending
   minimum working margin. Priority order: each round contributes at most one
   not-yet-selected candidate per nonempty stratum (its next-best by working
   margin); strata within a round are ordered by that candidate's working
   margin descending (ties by `(length, bin)`). If more nonempty strata than
   remaining slots, the highest-margin per-stratum candidate among remaining
   strata is taken. This spreads audit slots across both length and time
   while retaining within-stratum working margin ranking.
6. **`seam_margin_top25` (working-only proxy)**: compute for each
   working-success mask whether its two working-donor edits pass the
   existing seam/range working proxy (`_seam_range(..., use_indices=[0,1])`,
   using donor-bank q99/min/max calibration; zero extra model calls). Rank by
   `(seam_working_pass descending, min working margin descending, mask
   order)`, take top 25 subject to budget.

All policies are deterministic given the case/config seed and working data.
`random_matched` uses its own seeded permutation as in the original baseline.
The `margin_top25` and `random_matched` rows must reproduce the existing
competitor report rows exactly on all checked fields (issued, raw_flip,
verification_level, intervals, selected_donor_id, model_calls, failure_reason,
strong flags); this is verified automatically against
`artifacts/competitor_baselines_2026_12_19/report.json`.

## Screening and finalization rule

- Screening (exploratory, before final 5-seed run): run policies on split
  seed `20261219` only (12 cases x 3 combinations = 36 paired cases) to check
  implementation, budget, and basic behavior. Based on screening and
  scientific parsimony, pre-specify **at most two diversity-aware policies**
  (from `length_balanced`, `position_balanced`, `geometry_strata`,
  `seam_margin_top25`) for the final 5-seed comparison, alongside both
  controls. The final report will state which policies were selected and show
  per-seed results separately so seed 20261219 screening disclosure is
  transparent. No policy parameters are tuned on held-out gates beyond this
  single-seed screen; the geometry bin counts are fixed a priori as above.
- Final 5-seed run: at least ElectricDevices `logreg_flat`/`mlp_flat` and
  Wafer `logreg_flat`, seeds `20261219..20261223`, 12 cases/split, all
  pre-specified policies. All official TRAIN only.

## Evaluation and reporting

- Metrics per row/policy: raw flip/issued, L3+, L4+, L5+, gate pass rates
  (transport, specificity, minimal, seam, noise, delay; wrong-class any;
  random flip rate), sparsity/number of samples/changed fraction,
  proximity (L1/L2/Linf/relative L2/mean abs), model calls (search/audit/total
  mean/median/max), wall seconds, selective W diagnostics (AP W for L3+/L4+,
  W>=1 coverage/precision, top25% L4+ precision).
- Paired per-seed and pooled comparisons: policy vs `margin_top25` and vs
  `random_matched`; report discordant counts (ref-only / policy-only) for
  issued, L3+, L4+, L5+; also compare `random_matched` vs `margin_top25`.
- Report informative-case diagnostics separately (cases with
  `n_working_success > 25`, where policies can actually differ).
- Honest interpretation: exploratory reused-TRAIN splits, no confirmatory
  significance claims; if diversity-aware policies do not clearly beat both
  controls, record the negative result and analyze why.

## Outputs

All new outputs under `artifacts/diverse_audit_2026_12_19/`:
`protocol.md`, `run_diverse_audit.py`, `screening_report.json` (if run),
`report.json`, `summary.md`, `make_summary.py`.

## Amendment A1 (post-screening, before final 5-seed run)

Screening was run on split seed `20261219` only (36 paired cases, 12 per
dataset/model) across all six policies; exact reproduction of
`margin_top25`/`beacon_fixed` and `random_matched`/`random_geometry_matched`
was verified (0 mismatches on 36/36 rows for each control). Screening pooled
results: `margin_top25` L3+ 16/36, L4+ 13/36, L5+ 0; `random_matched` 20/36,
17/36, 1; `length_balanced` 19/36, 17/36, 2; `geometry_strata` 19/36,
17/36, 2; `position_balanced` 17/36, 14/36, 0; `seam_margin_top25` 16/36,
14/36, 0. No audit candidate was skipped for budget.

Based on this single-seed screen and parsimony, the final 5-seed comparison
pre-specifies **two** diversity-aware policies, `length_balanced` (interval
length diversity) and `geometry_strata` (length x temporal-midpoint strata),
alongside the two controls (`margin_top25`, `random_matched`). The weaker
screening variants (`position_balanced`, `seam_margin_top25`) are not carried
into the final run. Seed 20261219 is included in the final 5 seeds for
consistency with the existing benchmark protocol; per-seed results are
reported separately and the screening disclosure remains explicit.
