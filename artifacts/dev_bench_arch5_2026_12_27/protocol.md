# Dev bench arch5: WVS vote statistics as selective score (TRAIN/val only, exploratory, NOT confirmatory)

Date: 2026-12-27. Artifact dir: `artifacts/dev_bench_arch5_2026_12_27/`.
Execution of Dreamer v5 Rank 1 (`.research/IDEAS_v5.md`) as an exploratory
TRAIN/val test only. No TEST split requested/read (guarded TRAIN-only loader);
no commit; no edits to `frozen/`, `.research/`, `beaconxai/explainer.py`, or
prior artifact dirs; all writes stay in this directory (bytecode writes
disabled). No threshold tuning; failures/negatives kept.

## Fixed base

- Same 13-dataset dev bench, data/splits/seeds, model `extra_trees_current12`,
  `mixed_b25` lengths, card config, target rule, pooled transport `m=8,k=4`,
  specificity/minimal/seam/noise/delay formulas, and fixed margin policy
  top-25 summary as `artifacts/dev_bench_2026_12_26/` and
  `artifacts/dev_bench_arch4_2026_12_26/`.
- Architecture: arch4 wrapper logic unchanged (variant A: working panel
  `pool[:6]`, working-success iff >=3/6 flips; held-out `pool[6:8]`; pooled
  transport on `pool[6:14]`; deterministic baseline fallback 2/2 if eligible
  target pool < 14 or < 2 distinct donor records). No selector, issuance,
  gate, mask-order, RNG, or model-call change.
- Arch4 reference numbers: `dev_bench_arch4_2026_12_26/report.json`; baseline
  `dev_bench_2026_12_26/report.json`. Outcomes of every arch5 case must match
  arch4 case-by-case on all existing outcome keys.

## WVS extraction (no extra model calls)

arch4 already computes the working-panel flip matrix per candidate mask
(`wp` in the voting branch, `qc` for pairs; fallback branch requires both of
2 working donors). arch5 records the vote count for each mask:
`vote_by_mask[mask] = # working-panel donors flipping to target`.

- Per audited candidate dict: add `working_votes` (int) alongside unchanged
  `min_target_margin_working`.
- Per case (`counts`):
  - `vote_sel`: working votes of the selected mask.
  - `vote_pool_mean`: mean `working_votes` over the audited candidate pool
    (the <= budget=25 masks passed to `_audit_selected`).
  - `vote_pool_max`: max `working_votes` over that pool.
  - `n_vote_ge4`: count of audited candidates with `working_votes >= 4`.
  - `vote_sel_frac`, `vote_pool_mean_frac`: divide by effective working panel
    size (`wpn` = 6 non-fallback, 2 fallback).
  - `working_panel_votes_n` (wpn), `working_vote_threshold_eff`,
    `wvs_available` (True iff a selected candidate + audited pool exist),
    `wvs_after_working_search`, `vote_search_max` (diagnostic for refusals).
- Fallback cards use wpn=2; both working donors must flip, so their recorded
  vote counts are 2/2 (`vote_sel=2`, fractions 1.0, `n_vote_ge4=0`).
- Availability rule: `issued` in this bench means a selected card/interval
  (gate failures still have `issued=True`; refusals/shortages have
  `issued=False`). WVS is expected available for all issued cases; refusal and
  shortage (unissued) cards have no selected/pool votes (`wvs_available=False`,
  fields None). In selective scoring, unissued cases are hard-masked to `-inf`
  after WVS computation (same fixed-policy convention: unissued=-inf, no
  top-up). We verify no unissued enters top-K and report raw availability.

## Selective scores compared on val (per dataset, K = ceil(0.25*n))

All scores are defined on issued cases; unissued -> `-inf`; ties broken by
ascending `case_index` (same as fixed policy). Pre-specified scores:

1. `margin_fixed`: arch4 fixed policy score `margin_before` if issued else
   `-inf` (must reproduce arch4 `policy_top25` exactly).
2. `vote_sel`: `vote_sel` if issued else `-inf`.
3. `vote_mean`: `vote_pool_mean` if issued else `-inf`.
4. `n_vote_ge4`: `n_vote_ge4` if issued else `-inf`.
5. `vote_sel_frac` (sensitivity for fallback panel-size difference):
   `vote_sel_frac` if issued else `-inf`.
6. `rank_combo_all3`: within dataset among issued cases, average descending
   rank (average ties) of `vote_sel`, `vote_pool_mean`, `n_vote_ge4`,
   normalized to [0,1] (best=1, worst=0; per-dataset ordering identical to
   negative mean rank).
7. `rank_combo_sel_mean`: same normalized mean rank for `vote_sel`,
   `vote_pool_mean`.
8. `rank_combo_sel_margin`: same normalized mean rank for `vote_sel` and
   `margin_before` (does WVS add to the existing margin ranking?).
9. `lex_sel_mean_v4`: lexicographic `vote_sel`, `vote_pool_mean`,
   `n_vote_ge4` encoded as `10000*vote_sel + 100*vote_pool_mean +
   n_vote_ge4` (bounds mean<=6, n<=25 guarantee exact ordering).

Metrics per dataset and aggregate:
- top-25 precision = selected L3+^pool hits / K; selected issued count;
  `all_K_issued` = all K selected are issued; coverage = selected issued / n.
- Tie sensitivity: exact expected hits under uniform random tie-breaking at
  the top-K boundary (analytic hypergeometric mean within the boundary tie
  group).
- Macro over datasets (mean/median) and micro (pooled hits / pooled K,
  all-K-issued dataset count); compare full 13-bench values against baseline
  and arch4 fixed margin policy reports.
- Secondary exploratory diagnostics (not a decision rule): among issued
  cases, Spearman(`vote_sel`, `flip_count`) pooled and AUC of each score for
  L3+^pool (Mann-Whitney, ties 0.5) pooled/per dataset, delta vs margin.

## Verification rules

- Loader guard self-test rejects any non-TRAIN split.
- Model/split/accuracy/lengths verified vs baseline report for all 13
  datasets (as in arch4).
- Every arch5 case matches arch4 report exactly on existing outcome keys
  (`issued`, `transport_pass`, `specificity_calibrated`, `L3plus_pool`,
  `L4plus_pool`, `L5plus_pool`, `level`, `failure_reason`, `intervals`,
  `flip_count`, `flip_rate`, `pooled_donor_shortage`, `working_donor_indices`,
  `heldout_donor_indices`, `pooled_heldout_donor_indices`, `mask_length`,
  `pooled_donor_records`, fallback flags/pool counts); `margin_before`,
  probs, pred/target match too.
- WVS invariants: every issued case `wvs_available=True`, `vote_sel ==
  selected candidate.working_votes`, candidate `working_votes` in
  [0, wpn], `vote_sel >= effective threshold`, `vote_pool_mean ==
  mean(candidate working_votes)`, `n_vote_ge4 == count(candidate votes >=4)`;
  every unissued case `wvs_available=False` with None score fields and
  `-inf` policy margin.
- Determinism rerun on PowerCons (non-fallback) and SyntheticControl
  (fallback).
- Runtime cap ~20 min (`--jobs 4`); a small subset smoke run is done first to
  validate invariants before the full 13-dataset run.

## Artifacts

- `arch5_wrapper.py` (arch4 logic + vote capture), `run_arch5.py`,
  `analyze_wvs.py`, `verify_arch5.py`, `make_summary.py`,
  `report_subset.json` (smoke), `report.json` (full 13), `analysis.json`,
  `summary.md`, `verify.log`, `run.log`, `RUN_LOG.md`.
