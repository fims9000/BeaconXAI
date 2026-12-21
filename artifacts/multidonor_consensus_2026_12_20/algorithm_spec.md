# Multi-donor working-consensus search: algorithm specification and prototype path

Status: experimental prototype from `artifacts/multidonor_consensus_2026_12_20/`; no
existing BeaconXAI file is modified. All evidence in the companion report is
official TRAIN only, leak-free, with fixed second-best target selection,
`candidate_selection="length_balanced"`, and paired k=2 vs k=3/k=4 comparisons.

## Mechanism

For a fitted model `f`, source window `x`, fixed leak-free target class `t`
(here the second-highest-probability alternative class from `f(x)`), and
frozen donor bank `X_train`:

1. `pool = BeaconExplainer._donor_indices(t, x)` (target-class predicted-
   correct donors if >=4, else all target-class donors, sorted by Euclidean
   window distance).
2. Consensus integer `k` (baseline `k=2`; candidates `k=3,4`):
   - working donors `W_ids = pool[:k]`
   - held-out transport donors `H_ids = pool[k:k+2]`
   - if `len(pool) < k+2`, refuse with `insufficient_target_donors` (no
     fallback, no held-out reuse).
   Held-out donors are strictly disjoint and are not read by search,
   candidate ordering, target selection, working/control/noise/delay/seam-
   working checks, or the selector; they appear only in the existing
   transport and `seam_pass` verification gates.
3. Mask grid: all single intervals `((a,a+L),)` for `L in frozen config
   lengths` with `2 <= L <= floor(0.35*T)` and `0 <= a <= T-L`.
4. Sequential consensus filter:
   - evaluate all grid masks spliced from `W_ids[0]`; keep masks with
     `argmax f(edit) == t`;
   - for `j=1..k-1`, evaluate surviving masks from `W_ids[j]` and keep masks
     with `argmax f(edit) == t`;
   - `working_success` = masks flipping **all k** working donors. For `k=2`
     this is exactly the existing two-stage BEACON search.
5. Working margins: for each mask in `working_success`, evaluate the splice
   on all `k` working donors and set
   `min_margin = min_j (p_t(edit_j) - max_{c!=t} p_c(edit_j))`.
6. Candidate ordering (`length_balanced`): group masks by interval length
   `L`; sort each group by `(-min_margin, mask_index)`; round-robin across
   present lengths in config order. Take up to `config.budget = 25` masks,
   admitting a mask only if its exact audit call cost plus final
   `probs_after` fits the remaining per-case budget (record skipped masks).
7. Shared audit/gates with all `k` working donors (generalizing
   `BeaconExplainer._audit_selected`):
   - random same-geometry controls (N=100 final and N=100 ranking, exact RNG
     seeds `cfg.seed+1000+len(mask)` / `cfg.seed+7000+len(mask)`) and wrong-
     class controls are evaluated on working windows; a random control counts
     as a flip only if all `k` working donors flip to `t`;
   - held-out transport requires all 2 held-out donors to flip;
   - working margins (and minimality for multi-interval masks) over all `k`
     working donors;
   - `seam_pass` over all `k` working + 2 held-out edits; `seam_working_pass`
     (selector/W) over all `k` working edits;
   - noise stability (5 repeats) over all `k` working donors; delay
     unchanged over all `k`; delay equivariance over all `k` working edits;
   - `_select_candidate` (`ranked_cal`), level/failure mapping and working
     confidence `W` formula are unchanged; their working-only components are
     evaluated over all `k` working donors.
   For `k=2` this reproduces the existing explainer/diverse-audit behavior
   exactly (verified on binary Computers archived blocks modulo the one
   expected pre-explain probability call of `explain_best_target`).

## Pseudocode

```text
function explain_consensus_k(x, target, k, budget_cap):
    probs0 = f(x)                              # 1 window
    pool = donor_indices(target, x)            # sorted target donors
    if len(pool) < k + 2: return refusal("insufficient_target_donors")
    W = pool[:k]; H = pool[k:k+2]
    wrong = wrong_groups(pred, target, x)
    grid = masks(config.lengths, T, max_frac=0.35)
    survivors = grid
    for j in 0..k-1:
        if len(survivors) > budget.remaining - RESERVE:
            survivors = survivors[:max(0, budget.remaining - RESERVE)]
        preds = f_batch([splice(x, X_train[W[j]], m) for m in survivors])
        survivors = [m for m,p in zip(survivors, preds) if argmax(p)==target]
        if survivors empty: return refusal("no_working_interval")
    WS = survivors
    if len(WS)*k > budget.remaining - RESERVE:
        WS = WS[:max(0, (budget.remaining - RESERVE)//k)]
    margins = f_batch([splice(x, X_train[w], m) for m in WS for w in W])
    min_margin = min over k working donors
    order = length_balanced(WS, min_margin, config.lengths)
    chosen = []
    for idx in order:
        if len(chosen) >= config.budget: break
        if exact_audit_cost_k(chosen + [WS[idx]], wrong, k) + 1 <= budget.remaining:
            chosen.append(WS[idx])
    if chosen empty: return refusal("insufficient_budget_for_audit")
    audit = audit_selected_k(x, W, H, wrong, target, chosen, k)
    selected = select_candidate_ranked_cal(audit.candidates)
    gates = ... # existing formula
    level, failure = derive_level(gates)
    W_conf = working_confidence(selected)
    probs_after = f(splice(x, X_train[W[0]], selected.intervals)) # if budget remains
    return issued card(pred, target, selected, gates, level, W_conf, ...)
```

Exact audit cost for `C` candidates and `k` working donors:

```
unique_final  = union over masks in C of _random_interval_mask(mask, seed+1000+len(mask), 100)
unique_rank   = union over masks in C of _random_interval_mask(mask, seed+7000+len(mask), 100)
cost = (|unique_final| + |unique_rank| + noise_repeats*C + 3*C) * k   # controls,
       # working margins, noise, delay unchanged, delay equivariance
     + C * 2                 # held-out transport donors
     + C * sum(len(g) for g in wrong_groups)
     + sum(len(mask) * k for mask in C if len(mask) > 1)  # minimality
       # note: 3*C in k-term = working margins + delay unchanged + delay equiv
```
(full implementation: `audit_call_cost_k` in `run_multidonor_consensus.py`).

## Budget handling

`CallBudget` wraps `BeaconExplainer._probs` and refuses any batch exceeding
the remaining cap; an independent `CountingModel` counter must agree exactly
with `ex.model_calls` after every row. Search stages and margin evaluation
truncate only if `remaining - AUDIT_RESERVE` is insufficient (recorded in row
notes); candidate admission checks exact `audit_call_cost_k + 1`; final
`probs_after` uses the remaining 1 window. Per-case caps in this experiment:
8000 windows for T<=100 configs, 30000 for T=720 Computers mixed (baseline
grid alone is 8618 masks and historical baseline averaged ~13.6k calls/card).
Actual mean/max calls and seconds are reported for every method.

## Empirical outcome (official TRAIN, 5 seeds, 300 paired cases per k)

Full numbers are in `report.json`/`summary.md`; screening is in
`screening_report.json`. Summary:
- `k=2` baseline: issued 203/300, L3+ 99, L4+ 67, L5+ 28, transport/issued
  63.5%, mean 6482 calls/card (max 23917).
- `k=3`: issued 177, L3+ 95, L4+ 62, L5+ 22, transport/issued 72.9%; L3/L4/L5
  slightly lower, selective precision not improved (W top-25% L3 65.3% vs
  66.7%; SC6 cross-fit top-25% pooled L3 64.0%/65.3% vs 66.7%/68.0%),
  53 donor-insufficient refusals (vs 8). Not an improvement.
- `k=4`: issued 169/300 (-16.7% relative), L3+ 111/300 (37.0% vs 33.0%),
  L4+ 73/300 (24.3% vs 22.3%), L5+ 23/300 (7.7% vs 9.3%), transport/issued
  84.6% vs 63.5% (paired among both-issued 125→143, discordant 11/29,
  p=0.0064), specificity/issued 80.5% vs 77.8%, noise/issued 68.6% vs 63.1%,
  delay/issued 35.5% vs 38.9%. Selective: W>=1 L3 precision 76.8% vs 65.4%
  (coverage 33.0% vs 34.7%); W top-25% pooled L3 78.7% vs 66.7% (top-25%
  per-seed 84.0% vs 64.0%); per-block SC6_rankavg top-25% L3 passed both
  LOSO/WG in Computers logreg (14/15) and MPAG WG only (12/15); L4 selective
  remained unresolved. Donor-insufficient refusals 57 (vs 8); per-row budget
  skips 5268 candidate attempts (vs 0), mean calls +21.6% (7878, max 29992);
  mean wall time +33%.

Interpretation: `k=3` is a negative result; `k=4` is a **conditional
transport/precision-oriented gain at a clear coverage/donor/budget cost**, not
an unqualified dominance and not confirmatory. Per-combo gains were seen in 4
of 5 combos (Computers logreg, Computers MLP slight, DPAG, MPAG) and were
negative in the sparse fixed-target ProximalPhalanxTW block; per-seed L3+
never decreased for k=4 (improved 3/5, tied 2/5). The draft unburned TEST
protocol `draft_frozen_protocol_computers_test.md` tests the strongest
still-unburned block (Computers logreg/mixed) and is not executed here.

## Prototype integration path (not applied to package)

If a future frozen protocol supports consensus-k, the minimal integration
would be additive and backward-compatible:

1. Add optional `working_consensus_k: int = 2` to `BeaconConfig` (validated
   `>=2`); keep default 2 so existing behavior is unchanged.
2. In `BeaconExplainer.explain`, after `pool = self._donor_indices(target,x)`:
   use `work_ids = pool[:k]`, `held_ids = pool[k:k+2]`; require
   `len(pool) >= k+2`; sequential filter over `work_ids`; evaluate margins
   over all `work_ids`.
3. Generalize `_audit_selected` hardcoded `[0,1]` / `range(2)` assumptions:
   - `seam_work`: `use_indices=list(range(len(working_windows)))`;
   - delay equivariance: loop `range(len(working_windows))` and reshape
     `(n_cand, len(working_windows))`;
   - everything already using `working_windows` automatically generalizes.
4. Generalize any budget/cost helper (`audit_call_cost`) to the same k
   factors; keep `candidate_selection="length_balanced"` unchanged.
5. Preserve/track a `consensus_k` field in `ExplanationCard` config/output
   and record donor refusal reasons. Existing callers using k=2 see no
   behavioral change.

The standalone executable prototype is
`artifacts/multidonor_consensus_2026_12_20/run_multidonor_consensus.py`
(`run_k_case`, `audit_selected_k`, `audit_call_cost_k`), with no imports
required by the package. Any adoption should be gated on independent
unburned TEST evidence under a pre-frozen protocol; the exploratory TRAIN
comparison here is not confirmatory.
