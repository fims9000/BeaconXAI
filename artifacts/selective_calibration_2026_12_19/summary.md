# Independent / cross-fitted selective confidence for BEACON cards (19 Dec 2026)

Scope: official TRAIN only. No aeon `split="test"` array was requested or
loaded; the burned ElectricDevices / Wafer / LargeKitchenAppliances TEST
reports were not read or reused. Existing `beaconxai/`, `scripts/`, `docs/`
and `tests/` files were not modified; all new files are under
`artifacts/selective_calibration_2026_12_19/`. All results are exploratory
development results on official TRAIN, not confirmatory.

Protocol: `artifacts/selective_calibration_2026_12_19/protocol.md` plus
amendment A1 (`protocol_amendment_A1.md`, which documents the switch to
seed-stratified top-25% as primary metric and the separation of post-hoc
exploratory variants). Scripts:
- `extract_features.py` — replays 15 donor-isolated TRAIN blocks
  (5 seeds x 12 cases = 60 pairs/block; 900 rows total) and stores rich
  card-level feature rows under `features/*.json` + `feature_manifest.json`.
- `analyze_selective.py` — nested LOSO and LODO cross-fitting, W baseline,
  risk-coverage / top-25% / nested coverage-policy metrics (`report.json`,
  `risk_coverage_metrics.csv`).
- `exploratory_posthoc.py` — clearly separated post-hoc compact entropy
  variants (`posthoc_report.json`; pre-transport sensitivity in
  `posthoc_pretransport.json`).

Sanity: rerun cards match existing development report cards for all 15 blocks
(900/900) on issued status, verification level, strong flags, W, all gates,
target probabilities and model calls. Twenty-one rows in four ED/Wafer blocks
differ only in `failure_reason` string (`working_only` in older stored reports
vs `noise_failed`/`seam_failed` in the current explainer); all labels/gates
are identical.

## 1. Feature audit: what is observable without transport / circular gates

Card-level feature groups (full lists in `feature_manifest.json`):

| Group | Examples | Verdict |
|---|---|---|
| Independent (`SC-core` 12, `SC-full` 63) | probabilities/margins before+after, `entropy_after`, `p_target_after`, `margin_top1_top2_after`, working `min_target_margin_working`, candidate margin stats, `n_working_candidates`/`log1p`, interval length fraction/location, donor distances normalized to bank/target pool, donor target probabilities/pool correctness, donor accuracy, class priors | No gate indicator, random-flip rate, seam/noise/minimal/specificity/transport field. Values are pre-transport observables for a fixed target, **but** the benchmark card's target was chosen by `explain_best_target`, whose ranking uses `verification_level` (includes transport); see pre-transport sensitivity in §5. |
| Working gate proxies (`GateProxy_*`) | W itself, `specificity_calibrated_ranking`, `seam_working_pass`, `minimal`, `noise_ranking_both_flip`, random flip rates, `wrong_any`, final working specificity, delay equivariance, candidate-level gate fractions | Observable on working donors without heldout transport predictions, but directly overlaps L3/L4 gate definitions (circular). Excluded from independent ablation. |
| Held-out / direct label gates (`OracleGates_diagnostic`) | `transport_pass`, `specificity_calibrated`, `seam_pass`/seam ratio/range-out (computed over working+heldout donor splices), `noise_stable`, strong flags | Direct label/held-out components; diagnostic only, never proposed. |

No separate calibration-only donor split was generated: extra-donor transport
probes would be another proxy of held-out transport and add model calls; donor
distance/probability features use only the pre-existing donor bank and model
probabilities already available during card construction.

Why W is partially circular (all 786 issued cards across 15 blocks):
- 463 issued cards have W=1. Among them `noise_stable=1` and `minimal=1` for
  **100%**, `spec_rank=1` and `seam_work=1` for **100%**, `spec_final=1` for
  94.2%, `seam_pass=1` for 98.9%; their L4+ rate is 70.2% versus 0.9% among
  W<1 issued cards (overall issued L4+ rate 41.7%).
- Cause: for single-interval cards `minimal` is always true, and
  `min(noise_ranking_both_flip/4,1)=1` is algebraically equivalent to
  `noise_stable` (noise count >=4 of 5). W=1 therefore encodes three of the
  four L4 gates and correlates strongly with the fourth (specificity, which L3
  already requires).

## 2. Primary pre-specified LOSO results (seed-stratified top-25%, k=3/seed)

Primary metric per amendment A1: within each held-out seed (12 cards) select
top 3 by cross-fitted score; hits/15 = precision at 25% coverage, Wilson 95%
CI. `W` baseline is shown both under this metric and under the existing
pooled-60 definition (which matches stored reports). `nested` is the nested
coverage policy (inner OOF picks largest per-batch q with point precision
>=0.80, fallback q=0.25; evaluated on held-out outer batches).

### Weak T=720 key blocks, L3+ valid portable

| Block | Model | Top-25% seed-stratified (hits/15, Wilson 95%) | Pooled raw OOF | AP | Nested policy |
|---|---|---:|---:|---:|---:|
| Refrigeration MLP adaptive6_b25 | W baseline | 0.667 (10/15) [0.417,0.848] | 0.533 | 0.618 | (W=1: 0.618 @0.567) |
| | SC-core | 0.400 (6/15) [0.198,0.643] | 0.267 | 0.406 | 0.462 @0.217 |
| | SC-full | 0.400 (6/15) [0.198,0.643] | 0.400 | 0.410 | 0.400 @0.250 |
| | W+SC-core | 0.400 (6/15) [0.198,0.643] | 0.333 | 0.452 | 0.462 @0.217 |
| | GateProxy_core | 0.400 (6/15) [0.198,0.643] | 0.467 | 0.488 | 0.400 @0.250 |
| | GateProxy_full | 0.467 (7/15) [0.248,0.699] | 0.400 | 0.458 | 0.467 @0.250 |
| | OracleGates_diag | 0.867 (13/15) [0.621,0.963] | 1.000 | 0.983 | 0.684 @0.317 |
| Refrigeration MLP mixed_b50 | W baseline | 0.600 (9/15) [0.357,0.802] | 0.533 | 0.600 | (W=1: 0.600 @0.667) |
| | SC-core | 0.467 (7/15) [0.248,0.699] | 0.400 | 0.474 | 0.538 @0.217 |
| | SC-full | 0.533 (8/15) [0.301,0.752] | 0.533 | 0.497 | 0.533 @0.250 |
| | W+SC-core | 0.467 (7/15) [0.248,0.699] | 0.400 | 0.465 | 0.467 @0.250 |
| | GateProxy_core | 0.600 (9/15) [0.357,0.802] | 0.600 | 0.587 | 0.571 @0.233 |
| | GateProxy_full | 0.533 (8/15) [0.301,0.752] | 0.667 | 0.557 | 0.533 @0.250 |
| | OracleGates_diag | 0.933 (14/15) [0.702,0.988] | 1.000 | 0.989 | 0.800 @0.417 |
| ScreenType LogReg adaptive6_b25 | W baseline | 0.667 (10/15) [0.417,0.848] | 0.733 | 0.718 | (W=1: 0.718 @0.650) |
| | **SC-core** | **0.867 (13/15) [0.621,0.963]** | **0.867** | **0.804** | **0.867 @0.250** |
| | **SC-full** | **0.867 (13/15) [0.621,0.963]** | **0.867** | **0.869** | 0.783 @0.383 |
| | **W+SC-core** | **0.800 (12/15) [0.548,0.930]** | **0.867** | **0.858** | 0.762 @0.350 |
| | GateProxy_core | 0.800 (12/15) [0.548,0.930] | 0.800 | 0.853 | 0.739 @0.383 |
| | GateProxy_full | 1.000 (15/15) [0.796,1.000] | 1.000 | 0.941 | 0.808 @0.433 |
| | OracleGates_diag | 1.000 (15/15) [0.796,1.000] | 1.000 | 0.991 | 0.759 @0.483 |
| ScreenType MLP adaptive6_b25 | W baseline | 0.533 (8/15) [0.301,0.752] | 0.400 | 0.515 | (W=1: 0.514 @0.583) |
| | SC-core | 0.600 (9/15) [0.357,0.802] | 0.467 | 0.533 | 0.600 @0.250 |
| | SC-full | 0.533 (8/15) [0.301,0.752] | 0.600 | 0.592 | 0.615 @0.217 |
| | W+SC-core | 0.533 (8/15) [0.301,0.752] | 0.533 | 0.520 | 0.533 @0.250 |
| | GateProxy_core | 0.600 (9/15) [0.357,0.802] | 0.667 | 0.591 | 0.600 @0.250 |
| | GateProxy_full | 0.533 (8/15) [0.301,0.752] | 0.600 | 0.625 | 0.533 @0.250 |
| | OracleGates_diag | 0.933 (14/15) [0.702,0.988] | 1.000 | 0.998 | 0.778 @0.300 |
| Refrigeration LogReg adaptive6_b25 | W baseline | 0.400 (6/15) [0.198,0.643] | 0.533 | 0.405 | (W=1: 0.444 @0.300) |
| | SC-core | 0.400 (6/15) [0.198,0.643] | 0.400 | 0.348 | 0.462 @0.217 |
| | SC-full | 0.333 (5/15) [0.152,0.583] | 0.333 | 0.358 | 0.333 @0.250 |
| | W+SC-core | 0.400 (6/15) [0.198,0.643] | 0.400 | 0.357 | 0.400 @0.250 |
| | GateProxy_core | 0.467 (7/15) [0.248,0.699] | 0.333 | 0.428 | 0.538 @0.217 |
| | GateProxy_full | 0.467 (7/15) [0.248,0.699] | 0.400 | 0.362 | 0.467 @0.250 |
| | OracleGates_diag | 0.667 (10/15) [0.417,0.848] | 0.733 | 1.000 | 0.778 @0.150 |

### Weak T=720 key blocks, L4+ strong_except_delay

| Block | Model | Top-25% seed-stratified (hits/15, Wilson 95%) | Pooled raw OOF | AP | Nested policy |
|---|---|---:|---:|---:|---:|
| Refrigeration MLP adaptive6_b25 | W baseline | 0.667 (10/15) [0.417,0.848] | 0.533 | 0.618 | W=1 0.618@0.567 |
| | SC-core / SC-full / W+SC-core | 0.400 / 0.467 / 0.400 | 0.200 / 0.400 / 0.333 | 0.369 / 0.438 / 0.445 | 0.400 / 0.467 / 0.400 @0.250 |
| | GateProxy_core / GateProxy_full | 0.467 / 0.533 | 0.400 / 0.467 | 0.498 / 0.480 | 0.467 / 0.533 @0.250 |
| | OracleGates_diag | 0.867 (13/15) [0.621,0.963] | 1.000 | 1.000 | 0.684 @0.317 |
| Refrigeration MLP mixed_b50 | W baseline | 0.600 (9/15) [0.357,0.802] | 0.533 | 0.600 | W=1 0.600@0.667 |
| | SC-core / SC-full / W+SC-core | 0.400 / 0.533 / 0.400 | 0.333 / 0.533 / 0.333 | 0.421 / 0.495 / 0.438 | 0.400 / 0.533 / 0.400 @0.250 |
| | GateProxy_core / GateProxy_full | 0.600 / 0.600 | 0.533 / 0.667 | 0.576 / 0.624 | 0.615 / 0.600 @0.217-0.250 |
| | OracleGates_diag | 0.933 (14/15) [0.702,0.988] | 1.000 | 1.000 | 0.800 @0.417 |
| ScreenType LogReg adaptive6_b25 | W baseline | 0.667 (10/15) [0.417,0.848] | 0.733 | 0.718 | W=1 0.718@0.650 |
| | SC-core | 0.733 (11/15) [0.480,0.891] | 0.733 | 0.718 | 0.769 @0.217 |
| | **SC-full** | **0.933 (14/15) [0.702,0.988]** | **0.867** | **0.870** | 0.750 @0.333 |
| | W+SC-core | 0.733 (11/15) [0.480,0.891] | 0.933 | 0.861 | 0.647 @0.283 |
| | GateProxy_core | 0.800 (12/15) [0.548,0.930] | 0.933 | 0.913 | 0.750 @0.400 |
| | GateProxy_full | 1.000 (15/15) [0.796,1.000] | 1.000 | 0.967 | 0.815 @0.450 |
| | OracleGates_diag | 1.000 (15/15) [0.796,1.000] | 1.000 | 1.000 | 0.786 @0.467 |
| ScreenType MLP adaptive6_b25 | W baseline | 0.533 (8/15) [0.301,0.752] | 0.400 | 0.514 | W=1 0.514@0.583 |
| | SC-core / SC-full / W+SC-core | 0.533 / 0.533 / 0.533 | 0.400 / 0.533 / 0.600 | 0.446 / 0.601 / 0.517 | 0.533 / 0.533 / 0.533 @0.250 |
| | GateProxy_core / GateProxy_full | 0.600 / 0.600 | 0.667 / 0.733 | 0.631 / 0.680 | 0.600 / 0.600 @0.250 |
| | OracleGates_diag | 0.800 (12/15) [0.548,0.930] | 1.000 | 1.000 | 0.769 @0.217 |
| Refrigeration LogReg adaptive6_b25 | W baseline | 0.400 (6/15) [0.198,0.643] | 0.533 | 0.394 | W=1 0.444@0.300 |
| | SC-core / SC-full / W+SC-core | 0.333 / 0.333 / 0.333 | 0.333 / 0.333 / 0.333 | 0.267 / 0.278 / 0.323 | 0.333 @0.250 all |
| | GateProxy_core / GateProxy_full | 0.333 / 0.333 | 0.267 / 0.267 | 0.320 / 0.302 | 0.333 @0.250 all |
| | OracleGates_diag | 0.600 (9/15) [0.357,0.802] | 0.667 | 1.000 | 0.643 @0.233 |

### Per-seed fold top-3 precision (each seed 12 cards; 3 selected)

- Refrigeration MLP adaptive6_b25 L3+: W `[1.00,0.33,0.67,0.67,0.67]` (1/5
  seeds >=80%); SC-core `[0.33,0.00,0.33,0.33,1.00]`; SC-full
  `[0.67,0.00,0.33,0.00,1.00]`; GateProxy_full `[0.67,0.00,0.33,0.33,1.00]`;
  Oracle `[1.00,0.67,1.00,0.67,1.00]`.
- Refrigeration MLP mixed_b50 L3+: W `[0.67,0.33,0.67,0.67,0.67]` (0/5 >=80%);
  SC-core `[0.67,0.00,0.33,0.67,0.67]`; SC-full `[0.67,0.33,0.33,0.67,0.67]`;
  GateProxy_full `[0.67,0.33,0.33,0.67,0.67]`.
- ScreenType LogReg adaptive6_b25 L3+: W `[1.00,0.33,0.67,1.00,0.33]` (2/5
  >=80%); SC-core `[0.67,1.00,1.00,1.00,0.67]` (3/5); SC-full same fold pattern
  as SC-core (3/5); W+SC-core `[0.67,0.67,1.00,1.00,0.67]` (2/5); GateProxy_full
  `[1,1,1,1,1]`.
- ScreenType LogReg adaptive6_b25 L4+: SC-full
  `[1.00,1.00,1.00,1.00,0.67]` (4/5 >=80%); SC-core
  `[0.67,1.00,0.67,1.00,0.33]` (2/5); W same as L3.
- Seed-cluster bootstrap (1000 resamples of 5 seed batches) 25% precision:
  ScreenType LogReg L3+ W [0.400,0.933], SC-core [0.733,1.000], SC-full
  [0.733,1.000]; ScreenType LogReg L4+ SC-full [0.800,1.000], SC-core
  [0.533,0.933]; Refrigeration MLP adaptive6 L3+ W [0.467,0.867], SC-core
  [0.133,0.733], SC-full [0.067,0.733]; mixed_b50 L3+ W [0.467,0.667],
  SC-core [0.200,0.667], SC-full [0.400,0.667]. All intervals are wide and
  optimistic because seeds reuse the same official TRAIN windows.

### Risk-coverage curves (seed-stratified; precision @ actual coverage)

ScreenType LogReg adaptive6_b25 L3+:
- W: 0.60@0.17, 0.67@0.25, 0.65@0.33, 0.72@0.42, 0.73@0.50, 0.70@0.67.
- SC-core: 0.90@0.17, 0.87@0.25, 0.80@0.33, 0.72@0.42, 0.67@0.50,
  0.62@0.67.
- SC-full: 1.00@0.17, 0.87@0.25, 0.75@0.33, 0.80@0.42, 0.77@0.50,
  0.68@0.67.
- Oracle max coverage at point precision >=0.80: SC-core 0.333, SC-full
  0.417, W 0.167 (descriptive oracle, not nested).

ScreenType LogReg adaptive6_b25 L4+:
- SC-core: 0.90@0.17, 0.73@0.25, 0.65@0.33, 0.60@0.42, 0.63@0.50,
  0.60@0.67.
- SC-full: 1.00@0.17, 0.93@0.25, 0.80@0.33, 0.76@0.42, 0.70@0.50,
  0.65@0.67; oracle max coverage at >=0.80 = 0.333.

Refrigeration MLP adaptive6_b25 L3+:
- W: 0.60@0.17, 0.67@0.25, 0.65@0.33, 0.56@0.42, 0.57@0.50, 0.50@0.67.
- SC-core: 0.30@0.17, 0.40@0.25, 0.45@0.33, 0.52@0.42, 0.47@0.50,
  0.47@0.67; SC-full: 0.40@0.17, 0.40@0.25, 0.40@0.33, 0.48@0.42,
  0.53@0.50, 0.47@0.67; oracle max coverage at >=0.80 = 0 for both.

Refrigeration MLP mixed_b50 L3+:
- W: 0.50@0.17, 0.60@0.25, 0.65@0.33, 0.64@0.42, 0.63@0.50, 0.55@0.67.
- SC-core: 0.30@0.17, 0.47@0.25, 0.55@0.33, 0.60@0.42, 0.53@0.50,
  0.53@0.67; SC-full: 0.60@0.17, 0.53@0.25, 0.50@0.33, 0.52@0.42,
  0.50@0.50, 0.50@0.67; oracle max coverage at >=0.80 = 0 for both.

## 3. LODO (leave-one-dataset-out) cross-fitted calibration

Outer fold holds out an entire dataset; model trained on issued cards from
all other datasets; inner leave-one-dataset-out selects C; same nested
coverage policy. Key blocks (seed-stratified top-25%):

| Block | Label | W | SC-core | SC-full | W+SC-core | GateProxy_core |
|---|---|---:|---:|---:|---:|---:|
| Refrigeration MLP adaptive6_b25 | L3+ | 0.667 | 0.467 | 0.533 | 0.467 | 0.600 |
| | L4+ | 0.667 | 0.467 | 0.667 | 0.600 | 0.600 |
| Refrigeration MLP mixed_b50 | L3+ | 0.600 | 0.533 | 0.667 | 0.533 | 0.667 |
| | L4+ | 0.600 | 0.400 | 0.733 | 0.667 | 0.667 |
| ScreenType LogReg adaptive6_b25 | L3+ | 0.667 | **0.800** | **0.933** | **0.867** | **0.933** |
| | L4+ | 0.667 | **0.800** | **0.800** | **0.800** | **0.933** |
| ScreenType MLP adaptive6_b25 | L3+ | 0.533 | 0.600 | 0.600 | 0.667 | 0.600 |
| | L4+ | 0.533 | 0.467 | 0.333 | 0.467 | 0.667 |
| Refrigeration LogReg adaptive6_b25 | L3+ | 0.400 | 0.467 | 0.467 | 0.467 | 0.600 |
| | L4+ | 0.400 | 0.467 | 0.467 | 0.467 | 0.533 |

LODO does not rescue RefrigerationDevices MLP (best 0.667 L3 /0.733 L4, below
80% at 25%) but confirms strong transportability of independent confidence on
ScreenType LogReg and Wafer LogReg (Wafer LogReg SC-core 0.933 L3 / 1.000 L4;
SC-full 0.800/0.933). On retention blocks LODO is mixed: ED ET L3 0.40/0.47
(SC-core/full) vs W 0.67, ED MLP L4 SC-core 0.60 vs W 1.00, LK LogReg short7
L4 SC-core 0.67 vs W 0.87; W+SC-core retains more (ED ET L4 0.47 = W, LK
LogReg short7 L4 0.80 vs W 0.87, ED MLP L4 1.00). Full numbers in
`report.json` `lodo.blocks`.

## 4. Retention on ElectricDevices / Wafer / LargeKitchenAppliances TRAIN

Seed-stratified top-25% (hits/15 [Wilson 95%]):

| Block | Label | W | SC-core | SC-full | W+SC-core | GateProxy_core |
|---|---|---:|---:|---:|---:|---:|
| ED ET short7 | L3+ | 0.667 (10) | 0.467 (7) | **0.800 (12)** | 0.667 (10) | 0.867 (13) |
| | L4+ | 0.467 (7) | 0.267 (4) | 0.267 (4) | 0.467 (7) | 0.533 (8) |
| ED LogReg short7 | L3+ | 0.933 (14) | **0.933 (14)** | 0.867 (13) | **0.933 (14)** | 1.000 (15) |
| | L4+ | 0.933 (14) | 0.867 (13) | 0.733 (11) | **1.000 (15)** | 0.867 (13) |
| ED MLP short7 | L3+ | 1.000 (15) | 1.000 (15) | 1.000 (15) | 1.000 (15) | 1.000 (15) |
| | L4+ | 1.000 (15) | 0.933 (14) | 1.000 (15) | 1.000 (15) | 1.000 (15) |
| Wafer ET short7 | L3+ | 0.333 (5) | 0.200 (3) | 0.467 (7) | 0.400 (6) | 0.600 (9) |
| | L4+ | 0.333 (5) | 0.333 (5) | 0.400 (6) | 0.533 (8) | 0.467 (7) |
| Wafer LogReg short7 | L3+ | 0.733 (11) | **0.800 (12)** | **0.933 (14)** | **0.800 (12)** | 0.933 (14) |
| | L4+ | 0.733 (11) | **0.800 (12)** | **0.933 (14)** | **0.800 (12)** | 0.933 (14) |
| Wafer MLP short7 | L3+/L4+ | 0.600 (9) | 0.600 (9) | 0.600 (9) | 0.600 (9) | 0.600 (9) |
| LK ET adaptive6 (secondary) | L3+ | 0.933 (14) | 0.867 (13) | 0.867 (13) | **0.800 (12)** | 0.933 (14) |
| | L4+ | 0.867 (13) | 0.533 (8) | 0.467 (7) | 0.867 (13) | 0.800 (12) |
| LK ET short7 (primary) | L3+ | 0.667 (10) | 0.733 (11) | **0.800 (12)** | 0.733 (11) | 0.667 (10) |
| | L4+ | 0.667 (10) | 0.533 (8) | 0.533 (8) | **0.800 (12)** | 0.667 (10) |
| LK LogReg adaptive6 | L3+ | 0.667 (10) | 0.667 (10) | 0.600 (9) | 0.733 (11) | 0.733 (11) |
| | L4+ | 0.667 (10) | 0.467 (7) | 0.600 (9) | 0.733 (11) | 0.733 (11) |
| LK LogReg short7 (primary) | L3+ | 0.867 (13) | **0.933 (14)** | **0.800 (12)** | **0.933 (14)** | 0.933 (14) |
| | L4+ | 0.867 (13) | **0.400 (6)** | **0.333 (5)** | **0.933 (14)** | 0.933 (14) |

Retention verdict: `SC-core` is not a safe drop-in replacement for W across
all blocks. It retains or improves high-L3 blocks (ED LogReg/MLP 0.93/1.00,
Wafer LogReg 0.80, LK LogReg short7 L3 0.93) and improves ED ET L3 (0.80 for
SC-full), but it **collapses strong L4+ confidence** on well-performing LK
blocks (LK LogReg short7 0.40 vs W 0.87; LK ET adaptive 0.53 vs 0.87), ED ET
L4 (0.27 vs 0.47), and Wafer ET. W+SC-core is the better complement: it
retains/improves W on most ED/LK/Wafer blocks (ED LogReg L4 1.00, LK LogReg
short7 L4 0.93, LK ET adaptive L4 0.87, ED MLP 1.00, LK ET short7 L4 0.80,
Wafer ET L4 0.53 vs 0.33) while still failing/underperforming on
Refrigeration MLP and ScreenType MLP.

## 5. Critical caveat: pre-transport target selection sensitivity

`explain_best_target` ranks alternative target cards by
`(verification_level, W, target_probability_after, -target_class)`, and
`verification_level` includes `transport_pass`. Thus even for purely
pre-transport *feature values* computed from the selected card, the selected
target/card itself was chosen using held-out transport confirmation. To test a
strictly pre-transport pipeline, we re-selected the target with the working-only
key `(issued, W, target_probability_after, target_probability_before,
-target_class)` and re-evaluated the same models (same feature sets and
nested CV) on those pre-transport target cards. The target matched the original
benchmark card in only 43-51/60 cases on the weak blocks (49/60 Refrigeration
MLP adaptive, 51/60 mixed_b50, 48/60 ScreenType LogReg, 47/60 ScreenType MLP).

Pretransport-target seed-stratified top-25% L3+/L4+ (W baseline / SC-core /
SC-full / W+SC-core / GateProxy_core):

| Block | L3+ | L4+ |
|---|---|---|
| Refrigeration MLP adaptive6_b25 | 0.533 / 0.400 / 0.467 / 0.400 / 0.267 | 0.533 / 0.267 / 0.400 / 0.467 / 0.333 |
| Refrigeration MLP mixed_b50 | 0.533 / 0.333 / 0.400 / 0.267 / 0.400 | 0.533 / 0.200 / 0.467 / 0.333 / 0.400 |
| ScreenType LogReg adaptive6_b25 | 0.600 / 0.600 / 0.667 / 0.733 / 0.600 | 0.600 / 0.667 / 0.600 / 0.733 / 0.667 |
| ScreenType MLP adaptive6_b25 | 0.400 / 0.333 / 0.400 / 0.400 / 0.400 | 0.400 / 0.533 / 0.467 / 0.400 / 0.267 |

Under this stricter pre-transport target selection **no model reaches 80% at
>=25% coverage on any weak T=720 block**; even W drops to 0.533-0.60.
ScreenType LogReg's headline SC-core L3+ 0.867 and SC-full L4+ 0.933 therefore
depend materially on post-transport target/card selection in
`explain_best_target`. This is a second circularity/selection channel beyond
gate-feature leakage and must be fixed if confidence is needed before held-out
transport confirmation (freeze a working-only target rule or a fixed target,
then recalibrate).

## 6. Post-hoc exploratory entropy variants (selection-biased; not primary)

After observing that `entropy_after` (normalized model-output entropy after
the working-donor intervention) was strongly oriented with validity while the
63-feature SC-full logistic overfit, we evaluated compact post-hoc variants
(explicitly exploratory/selection-biased). `entropy_after` oriented AUC is
~0.79 on Refrigeration MLP adaptive/mixed and ScreenType LogReg; validity is
associated with **modest flips / higher residual entropy and smaller working
margins**, the opposite of naive "higher working margin = better" intuition
(often the high-margin cards fail random-interval specificity). Key LOSO
seed-stratified top-25% results:

| Block | entropy_only L3+ | W+entropy L3+ | entropy_only L4+ | W+entropy L4+ |
|---|---:|---:|---:|---:|
| Refrigeration MLP adaptive6_b25 | 0.733 (11/15) [0.480,0.891] | 0.733 (11/15) | 0.667 (10/15) | 0.733 (11/15) |
| Refrigeration MLP mixed_b50 | **0.800 (12/15) [0.548,0.930]** | **0.800 (12/15)** | 0.733 (11/15) | **0.800 (12/15)** |
| ScreenType LogReg adaptive6_b25 | 0.867 (13/15) [0.621,0.963] | 0.867 (13/15) [0.621,0.963] | 0.800 (12/15) | 0.867 (13/15) |
| ScreenType MLP adaptive6_b25 | 0.467 (7/15) | 0.467 (7/15) | 0.400 (6/15) | 0.467 (7/15) |
| ED ET short7 | 0.600 | 0.733 | 0.200 | 0.467 |
| ED LogReg short7 | 0.533 | 0.933 | 0.400 | 0.933 |
| ED MLP short7 | 0.933 | 1.000 | 0.933 | 1.000 |
| Wafer ET short7 | 0.133 | 0.400 | 0.333 | 0.400 |
| Wafer LogReg short7 | 0.867 | 0.867 | 0.867 | 0.867 |
| LK LogReg short7 | 0.800 | 0.867 | 0.333 | 0.733 |
| LK ET adaptive6 | 0.867 | 0.933 | 0.400 | 0.800 |

Caveats on post-hoc variants:
- On Refrigeration MLP mixed_b50, fixed seed-stratified top-25% reaches 0.80
  for L3+ (12/15, Wilson lower 0.548) and L4+ (W+entropy), but the raw pooled
  OOF top-25% is only 0.533 (fold intercept/scale shift), the nested coverage
  policy gives 0.667-0.769 @ 0.217-0.250 (below 80%), only 2/5 seeds reach
  >=80% fold precision, and LODO drops to 0.467-0.733 for L4+.
- `W+entropy` retains/improves W on most ED/LK/Wafer blocks, but degrades
  LK LogReg short7 L4+ (0.867 -> 0.733, nested 0.684@0.317), LK ET adaptive
  L4+ (0.867 -> 0.800, nested 0.737@0.317), ScreenType MLP (0.533 -> 0.467),
  and Wafer MLP is unchanged; ED LogReg nested coverage policy is 0.767@0.50
  on L4+ despite fixed top25 0.933.
- Pre-transport target selection again drops all weak-block numbers to
  0.333-0.600 (posthoc_pretransport.json), so the entropy gains share the
  target-selection caveat in §5.
- Because the feature/model was selected after inspecting these same TRAIN
  blocks, its numbers are selection-biased; treat it as an exploratory
  hypothesis, not confirmatory evidence.

## 7. Statistical honesty / limitations

- 60 cards per block = 5 seeds x 12 cases; primary policy selects 15 cards
  (3 per seed). Wilson CIs are wide: e.g., 13/15 -> [0.621,0.963], 12/15 ->
  [0.548,0.930], 14/15 -> [0.702,0.988]. Seed-cluster bootstrap intervals are
  also wide (e.g., ScreenType LogReg SC-core L3 [0.733,1.000],
  Refrigeration MLP adaptive SC-core [0.133,0.733]).
- The 5 split seeds reuse the same official TRAIN windows (375 for
  Refrigeration/ScreenType/LargeKitchen, 1000 for Wafer, etc.); cards/seeds
  are correlated and bootstrap/Wilson CIs are optimistic.
- Nested LOSO outer folds fit separate logistic models; raw OOF probabilities
  are not on a common scale. Amendment A1 makes seed-stratified top-25% /
  risk curves primary; pooled raw OOF top-25% is also reported for
  comparability (and matches existing W benchmark numbers). Nested coverage
  policy chooses q from inner OOF only and can over-cover (e.g., ScreenType
  SC-full L3 chose q=0.33-0.42, outer precision 0.783@0.383).
- Many blocks/labels/models/feature sets were compared; no multiplicity
  correction; everything is exploratory. Only official TRAIN was used; no
  burned TEST was touched.
- Inner C selection often chose very small C (0.03) for the 63-feature
  SC-full/full gate models because n_issued is ~40-55 per fold; high
  dimensionality with 60 cards is fragile. `entropy_after` post-hoc selection
  is the clearest selection-risk example.

## 8. Direct answers and recommendations

1. **RefrigerationDevices (MLP adaptive6/mixed_b50): can we reach selective
   precision >=80% at coverage >=25% without circular gates?**
   - Pre-specified independent confidence: **NO**. SC-core seed-top25 L3+ is
     0.400 (adaptive6) / 0.467 (mixed_b50); SC-full 0.400 / 0.533; W baseline
     0.667 / 0.600. L4+ is worse (SC-core 0.400/0.400, SC-full 0.467/0.533,
     W 0.667/0.600). Even GateProxy_core/full (working gates) stay <=0.600;
     only OracleGates (transport + final gates) reach 0.867-0.933, proving
     the remaining signal is mostly label-gate/transport overlap.
   - Post-hoc entropy_only / W+entropy reach a borderline 0.733 (adaptive6)
     and 0.800 fixed seed-top25 (mixed_b50 L3, 12/15 Wilson [0.548,0.930])
     but fail the nested coverage policy (0.667-0.769 @ ~0.22-0.25), raw
     pooled OOF top25 (0.533 W+entropy mixed; 0.467 entropy-only adaptive6),
     and pre-transport target selection (<=0.600). **Verdict: still fails** a
     robust >=80% @ >=25% criterion.
   - Refrigeration LogReg adaptive6 is uniformly weak (<=0.467); ScreenType
     MLP also fails (<=0.600 vs W 0.533).
2. **ScreenType (LogReg adaptive6): can we reach selective precision >=80% at
   coverage >=25% without circular gates?**
   - Under the existing benchmark cards: **YES for L3+** with pre-specified
     independent SC-core: seed-stratified top25 0.867 (13/15, Wilson
     [0.621,0.963]), pooled raw 0.867, AP 0.804, nested coverage policy
     0.867@0.250; SC-full also 0.867 L3+ (AP 0.869) and 0.933 (14/15
     [0.702,0.988]) L4+ at fixed top25 (pooled raw 0.867; nested policy 0.750
     @0.333). W baseline is 0.667 seed-stratified /0.733 pooled top25 (W=1
     0.718@0.650). This is a real improvement from non-gate features on this
     block and is the strongest positive result.
   - **However**, under strict pre-transport target selection (`explain_best_target`
     replaced by working-only target key), ScreenType LogReg drops to
     0.600/0.667/0.733 (SC-core/SC-full/W+SC-core) for L3+ and
     0.667/0.600/0.733 for L4+ (W 0.600) -> **NO under a fully pre-transport
     pipeline**. The apparent pass relies on post-transport target selection
     and must not be presented as pre-transport independent confidence.
3. **Retention on ED/Wafer/LK development splits under cross-fitting:** SC-core
   retains >=80% on ED LogReg (0.933 L3/0.867 L4), ED MLP (1.000/0.933),
   Wafer LogReg (0.800/0.800), LK LogReg short7 L3 (0.933) and improves Wafer
   LogReg/ED ET L3 (SC-full 0.800/0.933), but **fails retention on strong L4+
   for LK LogReg short7 (0.400 vs W 0.867), LK ET adaptive (0.533 vs W 0.867),
   ED ET L4 (0.267 vs 0.467), Wafer ET**, and has weak LODO on ED ET/LK L4.
   W+SC-core retains W much better (ED LogReg L4 1.000, ED MLP 1.000, LK
   LogReg short7 L4 0.933, LK ET adaptive L4 0.867, Wafer LogReg 0.800) but
   still drops on Refrigeration MLP and gives no Refrigeration gain.
4. **Circularity ablation:** excluding W/gate proxies costs a lot where gates
   nearly encode labels: GateProxy_full 1.000 on ScreenType LogReg L3/L4 vs
   SC-core 0.867/0.733 and SC-full 0.867/0.933; GateProxy_core 0.933 vs
   SC-core 0.400 on LK LogReg short7 L4; OracleGates 0.867-1.000 on weak
   blocks. W itself has near-deterministic overlap with L4 gate conditions
   (§1). Independent confidence still carries real non-gate signal
   (ScreenType LogReg, Wafer LogReg, ED LogReg/MLP, LK LogReg short7 L3) but
   is not universally a replacement.

**What to freeze for future TEST (untouched data only; burned ED/Wafer/LK
TESTs must not be reused):**
- Freeze the pre-specified **`SC-core`** pipeline (12 non-gate features, L2
  logistic, inner-group LOSO C selection by mean per-fold log-loss,
  seed-stratified top-25% / nested coverage policy) as the independent
  candidate, and evaluate it alongside **W** and **`W+SC-core`** as the
  complement baseline in a single frozen protocol on a genuinely untouched
  dataset/TEST. Do **not** freeze GateProxy_* or OracleGates (circular), and
  do not claim 80%@25% for RefrigerationDevices or for pre-transport target
  selection.
- If the team wants to test the entropy signal, freeze `PostHoc_W_plus_entropy`
  (`W` + `entropy_after` logistic) only as a separately labeled,
  pre-registered **exploratory challenger** with the exact feature list and
  nested policy fixed before opening a new TEST; its current numbers are
  post-hoc selection-biased, rely on post-transport target selection, and
  degrade LK LogReg short7 L4/pre-transport, so it is not ready to displace W
  or SC-core.
- For any future claim of confidence **before** held-out transport
  confirmation, first change target selection to a working-only rule (or fixed
  target) and re-calibrate; our pre-transport replay shows none of the current
  models reach >=80% @25% on weak T=720 blocks, so the honest status is
  **negative for strict pre-transport confidence** and **positive only on
  ScreenType LogReg L3+ (SC-core; L4+ SC-full fixed top25) under the existing
  post-transport `explain_best_target` card protocol**.

## 9. Artifact index

Under `artifacts/selective_calibration_2026_12_19/`:
- `protocol.md`, `protocol_amendment_A1.md` — pre-specified design + A1
  metric/nested-policy correction and post-hoc separation.
- `extract_features.py`, `feature_manifest.json`, `features/*.json` — 15
  blocks, 900 card rows with full feature dicts, labels, W baseline,
  pre-transport target replay, sanity checks.
- `analyze_selective.py`, `report.json`, `risk_coverage_metrics.csv` — all
  primary results (LOSO/LODO/pre-transport, W baselines, risk curves, nested
  policies, Wilson/bootstrap CIs, fold metadata).
- `exploratory_posthoc.py`, `posthoc_report.json`,
  `posthoc_pretransport.py`, `posthoc_pretransport.json` — clearly labeled
  post-hoc entropy variants and pre-transport sensitivity.
- Logs: `extraction.log`, `analysis.log`, `posthoc.log`.
- Reproduction (single-thread env):
  `PYTHONWARNINGS=ignore OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  MKL_NUM_THREADS=1 .venv/bin/python
  artifacts/selective_calibration_2026_12_19/extract_features.py` then
  `.../analyze_selective.py` and optionally `.../exploratory_posthoc.py`.
