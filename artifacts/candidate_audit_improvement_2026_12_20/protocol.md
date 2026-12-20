# Principled candidate-audit improvement protocol (2026-12-20)

Status: exploratory development protocol, frozen before screening; screening on
split seed `20261219` only, followed by a recorded pre-specification amendment
before the final 5-seed run. Scope: official **TRAIN only**; no aeon
`split="test"` or `*_TEST.ts` array is loaded. The loader guard from
`artifacts/competitor_baselines_2026_12_19/run_competitor_baselines.py` is
imported and active (`aeon`/`pack`/`benchmark` `load_classification` reject
any split other than `"train"`). No pre-existing file is modified; no
commit/push. All new files live under
`artifacts/candidate_audit_improvement_2026_12_20/`.

## Motivation and baseline

`artifacts/diverse_audit_2026_12_19` showed that the original BEACON
working-margin top-25 candidate audit (`margin_top25`, 74/180 L3+, 63/180
L4+, 10/180 L5+) and a random geometry-matched audit (`random_matched`,
82/65/12) are improved by `length_balanced` (round-robin across frozen
interval lengths, best working margin within each length; 90/180 L3+,
76/180 L4+, 15/180 L5+ on 5 seeds, 180 fixed-target pairs). This protocol
tests whether a further principled improvement over `length_balanced` is
possible under the same exact setup, gates, and 5000-model-window hard cap,
using only working-donor evidence and working-only donor-bank evidence for
candidate selection.

## Shared experimental setup (frozen, identical to diverse_audit)

- Experiments: ElectricDevices official TRAIN (`T=96`, 7 classes) with
  `logreg_flat` and `mlp_flat`; Wafer official TRAIN (`T=152`, 2 classes)
  with `logreg_flat`.
- Seeds: `20261219, 20261220, 20261221, 20261222, 20261223`; 12 validation
  cases per split (`audit._select_cases(va, y, n_classes, limit=12)`), 60
  pairs per dataset/model, 180 pairs total.
- Splits, model definitions, explainer config, fixed second-best target,
  working/helded-out donor selection, wrong-class groups, mask grid
  (`lengths=(5,7,9,12,16,20,24)`, all single intervals with
  `L <= floor(0.35*T)`), two-stage working-donor search, candidate budget
  (`config.budget=25`), hard cap 5000 model input windows per case, exact
  `CountBudget`/`CountingModel` accounting, shared `_audit_selected` audit,
  gates, levels, failure reasons, selective `W`, and `ranked_cal` selector:
  identical to `artifacts/diverse_audit_2026_12_19/run_diverse_audit.py`
  (which reuses `artifacts/competitor_baselines_2026_12_19`).
- Controls (`margin_top25`, `random_matched`) and the current
  `length_balanced` baseline are executed via the existing runner code so
  they reproduce the existing reports exactly on all checked fields:
  `margin_top25`/`random_matched` vs competitor report (180/180 rows) and
  `length_balanced` vs diverse-audit report (180/180 rows). Screening/trial
  checks also verify exact equality on seed `20261219`.

## Working-only candidate policy space (screened on seed 20261219)

All selection signals use only: the working-success masks, their working
donor margins / target probabilities (the two working donors), interval
geometry (length and temporal midpoint), budget counters, and (for stability
policies) additional *target-class correct* donor-bank windows that are
explicitly NOT the held-out verification donors. Held-out transport, final
specificity controls, seam/noise/delay gates, and target-after audit fields
are NEVER used to order, prefilter, or choose the candidate audit subset; they
only appear in the shared audit and evaluation after the subset is fixed.

Registered screening policies (in addition to the three controls):

1. **`short_weighted_invsqrt`**: length-prioritized allocation. Present
   interval lengths receive quotas proportional to weight
   `w(L) = (min_valid_length / L)**0.5` (deterministic largest-remainder
   apportionment to 25 slots, capped by available working-success candidates;
   leftovers redistributed by higher weight, shorter length tie-break).
   Within each length candidates are sorted by descending minimum working
   margin (stable index tie-break). Audit order is round-major across lengths
   in config order respecting quotas, then remaining candidates by
   round-robin. Principled rationale: specificity calibration improves for
   shorter same-geometry random controls, so mildly over-allocating short
   lengths may raise selector yield without abandoning longer transport
   candidates.
2. **`short_weighted_inv`**: same allocation mechanism with stronger weight
   `w(L) = (min_valid_length / L)**1.0` (screening check of sensitivity to
   short-length prior; no tuning beyond the two fixed exponents 0.5 and 1.0).
3. **`margin_length_penalty_half`**: global ranking by expected utility
   score `min_margin * (min_valid_length / L)**0.5`, descending, stable mask
   index tie-break; take first 25 subject to budget. Tests margin penalized
   smoothly by length instead of explicit quota diversity.
4. **`pos_diverse_balanced`**: equal-length round-robin allocation as in
   `length_balanced`, but within each length the candidates are first spread
   across 4 temporal-midpoint bins (`min(3, floor(4*midpoint/T))`) by
   round-robin over nonempty bins in bin order, best minimum working margin
   within each bin (then subsequent rounds). Tests temporal-position
   diversity within each length.
5. **`targetprob_balanced`**: equal-length round-robin allocation as in
   `length_balanced`; within each length candidates are sorted by descending
   mean working target probability after splice across the two working donors
   (tie: min_margin descending, index). Tests donor-aware selection by
   working target probability instead of margin.
6. **`stable_balanced`**: equal-length round-robin allocation; working-donor
   stability prefilter before auditing. Additional target-donor windows are
   `pool[4:6]` where `pool = ex._donor_indices(target, x)` (working donors are
   `pool[0:2]`, held-out verification donors are `pool[2:4]`; additional
   donors are disjoint and never used as verification donors). Up to 2 extra
   donors are evaluated on a budget-safe shortlist of the top `K_L` candidates
   per length (desired `K_L = min(n_L, max(q_eff_L, 8))`, where `q_eff_L` is
   the per-length count selected by the baseline length-balanced preliminary
   set). Extra calls are spent only if
   `safe_extra = budget.remaining - (base_audit_cost + 1 + 128)` covers them
   (128-call control-union safety buffer; base audit cost computed exactly by
   `audit_call_cost` on the preliminary chosen masks). If the desired pool
   exceeds budget, `K_L` is extended above `q_eff_L` in config-length order
   until the call budget is used; if even the preliminary selected set cannot
   be evaluated, the policy deterministically falls back to
   `length_balanced` without extra calls. Within each length, evaluated
   candidates are ranked by `(extra_pass_rate descending, min_margin
   descending, index)`; unevaluated candidates follow in margin order.
   Extra-donor pass rate is the fraction of available extra donors where the
   mask flips the model to target.
7. **`stable_blend_balanced`**: identical extra-donor prefilter and budget
   logic as `stable_balanced`, but within-length ranking uses the blended
   score `min_margin * (1 + extra_pass_rate)` (descending; tie:
   `extra_pass_rate`, `min_margin`, index). Tests a softer stability prior
   that does not completely override working margin.
8. **`stable_short_invsqrt`**: combines `short_weighted_invsqrt` length
   allocation with the `stable_balanced` prefilter and strict
   `(extra_pass_rate, min_margin)` within-length ranking. Tests whether the
   two mechanisms are complementary.

All policies are deterministic given case data/config seed; tie-breaks are
stable by mask index. Extra-donor prefilter notes record the donor ids,
number of candidates evaluated, actual extra model calls, and fallback
status. No candidate-count changes: all policies audit up to 25 candidates
subject to the same exact budget check used by the existing harness.

## Screening and finalization rule

- Screening run: split seed `20261219` only (36 cases: 12 per combination)
  for all controls and all eight registered screening policies. Output:
  `screening_report.json`. Screening checks schema/budget/control equality
  and reports pooled/per-combo L3+/L4+/L5+, gate pass rates, calls, and
  paired discordance vs `length_balanced` and `margin_top25`.
- Amendment A1 (written before final 5-seed run): based on the single-seed
  screen and scientific parsimony, pre-specify **at most two** new policies
  to carry into the final 5-seed comparison alongside controls
  `margin_top25`, `random_matched`, and `length_balanced`. Selection
  preference: consistent L3+/L4+ gains over `length_balanced` (and no clear
  regression), budget safety, and a simple working-only mechanism. Seed
  `20261219` is included in the final 5 seeds for consistency; screening
  disclosure is explicit and per-seed results are shown separately.
- Final 5-seed run: same 3 combinations x 5 seeds x 12 cases = 180 paired
  cases, with controls + the pre-specified new policies. Output:
  `report.json` (row-level + summaries + paired contrasts vs
  `length_balanced` and `margin_top25`, informative-case diagnostics,
  per-combo/per-seed results, mechanism diagnostics, budget/time,
  selective-W metrics). `summary.md` is generated from `report.json`.
- Honest interpretation: exploratory reused official-TRAIN splits, no
  confirmatory claim; if no new policy clearly improves over
  `length_balanced`, record the negative result with exact numbers. If a
  consistent paired gain is supported, provide an exact algorithm
  specification/pseudocode and an optional standalone prototype module under
  this directory for later integration (no existing file edits).

## Amendment A1 (post-screening, before final 5-seed run)

Screening was run on split seed `20261219` only (36 paired cases: 12 per
combination) for all 11 policies; output `screening_report.json`. Exact
control reproduction was verified: `margin_top25` vs competitor
`beacon_fixed` 0 mismatches on 36/36 rows; `random_matched` vs
`random_geometry_matched` 0 mismatches; `length_balanced` vs
`artifacts/diverse_audit_2026_12_19/report.json` 0 mismatches on 36/36 rows
(checked issued, raw_flip, verification_level, intervals, selected_donor_id,
model_calls, failure_reason, strong flags, gates, working_confidence). All
rows were within the 5000-window hard cap.

Screening pooled results (36 cases; all policies issued 31/36):

| Policy | L3+ | L4+ | L5+ | mean calls | max calls | paired vs length_balanced L3+/L4+ (ref-only/method-only) |
|---|---:|---:|---:|---:|---:|---|
| margin_top25 | 16 | 13 | 0 | 2639 | 4460 | L3 3/0; L4 4/0 |
| random_matched | 20 | 17 | 1 | 2748 | 4504 | L3 0/1; L4 1/1 |
| length_balanced | 19 | 17 | 2 | 2910 | 4860 | — |
| short_weighted_invsqrt | 20 | 18 | 2 | 2910 | 4860 | L3 0/1; L4 0/1 |
| short_weighted_inv | 20 | 18 | 2 | 2910 | 4860 | L3 0/1; L4 0/1 |
| margin_length_penalty_half | 17 | 14 | 0 | 2686 | 4169 | L3 2/0; L4 3/0 |
| pos_diverse_balanced | 19 | 17 | 2 | 2910 | 4864 | L3 0/0; L4 0/0 |
| targetprob_balanced | 19 | 17 | 2 | 2910 | 4860 | L3 0/0; L4 0/0 |
| stable_balanced | 19 | 17 | 2 | 2957 | 4860 | L3 0/0; L4 0/0 |
| stable_blend_balanced | 19 | 17 | 2 | 2957 | 4860 | L3 0/0; L4 0/0 |
| stable_short_invsqrt | 20 | 18 | 2 | 2957 | 4860 | L3 0/1; L4 0/1 |

Stability prefilter notes on screening: applied on 21/36 cases, skipped
because all working-success candidates were already selected (n<=25) on
9/36, skipped for budget on 1/36, and absent/unreachable on 5/36 (no working
success refusal); extra prefilter calls averaged 47.1 and maxed at 112; no
budget skip among final audited candidates and max total calls 4860.

Pre-specification decision: carry **two** new policies into the final 5-seed
comparison alongside controls `margin_top25`, `random_matched`, and
`length_balanced`:

1. **`short_weighted_invsqrt`** — the strongest simple length-prioritized
   allocation (mild exponent 0.5) with screening +1 L3+/+1 L4+ and no losses
   vs `length_balanced`, identical mean calls, no extra complexity.
2. **`stable_short_invsqrt`** — the strongest combined policy tying the top
   screening result, testing whether the working-only extra-donor stability
   prefilter adds anything beyond the short-length allocation prior.

`short_weighted_inv` was not carried because its screening L3+/L4+ result
was identical to `short_weighted_invsqrt` while using a more extreme prior;
`margin_length_penalty_half` regressed, and pure position/target-probability/
stability variants showed no screening gain. No policy parameters are changed
after screening; seed `20261219` remains in the final 5-seed run and its
screening disclosure is explicit.
