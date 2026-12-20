# Algorithm specification (working-only candidate-audit policies)

All candidate ordering uses only working-donor evidence: the set of
working-success masks, their minimum working-donor target margins, interval
geometry, budget counters, and (stability variant only) additional
target-class-correct donor-bank windows `pool[4:6]` that are disjoint from the
working donors `pool[:2]` and held-out verification donors `pool[2:4]`.
Held-out transport, specificity calibration, seam/noise/delay gates and
target-after values are never consulted before the audit subset is fixed.

## Policy A: `short_weighted_invsqrt` (length-prioritized allocation)

Inputs: `working_success` (single-interval masks in grid order),
`min_margin[i]` = minimum of the two working-donor target margins,
`valid_lengths` = frozen config lengths in config order (`(5,7,9,12,16,20,24)`
filtered by `2 <= L <= max(2, floor(max_changed_fraction*T))`), `total=25`.
Parameters fixed a priori: exponent `p = 0.5`.

Pseudocode:

```
1. Group candidate indices by interval length L = b - a.
   Let present = [L in valid_lengths if group(L) nonempty], in config order.
2. For each L in present:
       sort group[L] by (-min_margin[i], mask_index i).
3. min_len = min(present)
   weight[L] = (min_len / L) ** 0.5
4. Quotas q[L] (largest remainder, capped by capacity):
       raw[L] = total * weight[L] / sum(weight)
       q[L] = min(floor(raw[L]), len(group[L]))
       while sum(q) < min(total, sum capacities):
           choose L with q[L] < capacity maximizing
             (raw[L] - q[L], weight[L], -L)
           q[L] += 1
5. Build full ordering:
       pointer[L] = 0
       for round r = 0,1,...,max(q)-1:
           for L in present (config order):
               if r < q[L]:
                   append group[L][pointer[L]]; pointer[L] += 1
       then append all remaining unevaluated candidates by round-robin over
       present lengths (config order) for budget-fallback completeness.
6. Choose candidates in this order up to total=25, admitting a mask only if
   audit_call_cost(ex, chosen + [mask], wrong_groups) + 1 <= budget.remaining
   (same exact shared audit-cost check as the frozen harness).
7. Pass chosen masks to the unchanged shared _audit_selected + ranked_cal.
```

Notes: in the target harness groups are large enough that the first 25 picks
have per-length counts `[5,5,4,3,3,3,2]` for lengths
`[5,7,9,12,16,20,24]`. No additional model calls beyond the two-stage search,
working-donor margins and shared audit. Deterministic with stable mask-index
tie-breaks.

## Policy B: `stable_short_invsqrt` (Policy A + working-donor stability prefilter)

Inputs: Policy A inputs plus `pool = ex._donor_indices(target, x)`,
`work_ids = pool[:2]`, `held_ids = pool[2:4]`, `wrong_groups`, and the model
budget `remaining`. Constants fixed a priori:
`MAX_EXTRA_DONORS = 2`, `POOL_PER_LENGTH = 8`, `CALL_BUFFER = 128`,
exponent `p = 0.5`.

Pseudocode:

```
1. Compute the Policy A margin-sorted groups and baseline full order `base_order`
   (also its quotas; weighted allocator as above).
2. If len(working_success) <= 25: return base_order (no extra calls; all
   candidates audited anyway).
3. extra_ids = pool[4 : 4 + min(2, len(pool)-4)] excluding work/held ids.
   If empty: return base_order.
4. Simulate baseline audit selection on base_order with budget check:
   `base_chosen`, and exact `base_cost = audit_call_cost(ex, base_chosen, wrong_groups)`.
   If base_chosen empty: return base_order.
5. safe_extra = budget.remaining - (base_cost + 1 + 128).
   If safe_extra < len(extra_ids) * len(base_chosen): return base_order
   (budget-safety fallback).
6. Count q_eff[L] = number of base_chosen masks of length L (sum <= 25).
   Desired shortlist per length:
       K_des[L] = min(len(group[L]), max(q_eff[L], 8))
   If len(extra_ids)*sum(K_des) <= safe_extra:
       K[L] = K_des[L]
   Else:
       max_nodes = floor(safe_extra / len(extra_ids))
       K[L] = min(len(group[L]), q_eff[L])
       remaining = max_nodes - sum(K[L])
       if remaining <= 0: return base_order
       round-robin over present lengths (config order) increment K[L] while
       K[L] < K_des[L] and remaining > 0.
7. Evaluation shortlist = concatenation over present order of
   top K[L] candidates by margin in group[L].
   Evaluate all (shortlist mask x extra donor) spliced windows in one call;
   cost = len(shortlist) * len(extra_ids) <= safe_extra model windows.
   For each candidate i: pass_rate[i] = fraction of extra donors where
     argmax(model(edit(x, extra_donor, mask))) == target.
8. Rebuild each length group order:
       evaluated = margin-sorted top K[L] candidates
       sort evaluated by (-pass_rate[i], -min_margin[i], mask_index i)
       rest = remaining candidates in margin order
       new_group[L] = evaluated + rest
9. Rebuild full order with the same weighted length quotas (group sizes are
   unchanged so the quotas are identical to Policy A), using round-major
   allocation respecting quotas, then round-robin remainder.
10. Verify simulated new selection cost fits: if
    new_cost + 1 > budget.remaining, return base_order (fallback; safe because
    CALL_BUFFER reserved 128 calls above base audit cost).
11. Pass selected 25 masks to unchanged shared _audit_selected + ranked_cal.
```

Budget property: extra-donor prefilter consumes at most
`safe_extra = remaining - base_audit_cost - 1 - 128` model windows, so the
chosen audit + final `probs_after` remains within the 5000-window hard cap.
The 128-call buffer absorbs the small variation in the union of random
same-geometry controls when candidate positions change; if the new audit cost
still exceeds remaining budget the policy deterministically falls back to the
Policy A baseline order.

## Integration recommendation (for a later patch, not applied here)

Add a new `candidate_selection` value (e.g. `"short_weighted"`) in
`BeaconExplainer.explain` that mirrors Policy A: group working-success masks by
length, sort within length by working margin, compute quotas with weight
`(min_len/L)**0.5`, and audit in round-major order using the existing config
budget. This costs zero extra model calls beyond the existing search/margins
and requires no change to gates/selector. If Policy B shows a consistent
paired gain in the final report, add an optional stability prefilter gated by
an explicit model-call budget/`remaining` check; otherwise keep only the
simpler Policy A. A standalone prototype is in `prototype_candidate_policy.py`.
