# BeaconExplainer all-target development protocol (19 Dec 2026)

Motivation: the new model-agnostic `BeaconExplainer` API currently explains a
fixed target (second-highest alternative). In SHAP/LIME-style usage the user
asks for an explanation of the prediction; choosing the most attainable
verified alternative target may improve valid-card coverage without changing
verification thresholds. Only official TRAIN ElectricDevices; official TEST
never loaded. Post-hoc exploratory; one split was probed during API
development (disclosed).

Protocol:
- same 5 stratified 70/30 TRAIN splits (`seeds=20261219…23`), 12 validation
  cases/split, current12 ExtraTrees, motif-interval method with lengths
  {5,7,9,12,16,20,24}, budget 25, calibrated specificity N=100 rate <=0.10,
  selector ranked_cal; per-pair control seed = split_seed + validation_pos;
- compare two API modes on every validation window:
  1. fixed target: second-highest predicted alternative (`explain`);
  2. all-target: try every alternative target and return the best card ranked
     by L5>L4>L3>L2>L1>L0, then working confidence W, then target probability
     (`explain_best_target`);
- report L0–L5 distributions, `strong_except_delay`, `strong_with_delay`,
  issued coverage, selective precision/coverage/recall at W thresholds
  {0.5,0.75,1.0}, average precision of W for L4+, and model calls/window.
  All cards use the same thresholds; only target choice changes.
  If positive on development, freeze and test on fresh TRAIN datasets before
  any official TEST.

Output: `artifacts/beacon_explainer_benchmark_2026_12_19/`.
