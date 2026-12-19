# BeaconExplainer all-target development protocol: multiclass fresh datasets (19 Dec 2026)

Extends `beacon_explainer_alltarget_protocol_2026-12-19.md` to two multiclass
TRAIN-only datasets previously used only for motif-interval evaluation:
RefrigerationDevices (seeds 20261259…63) and ScreenType (seeds 20261284…88).
Frozen config: lengths {5,7,9,12,16,20,24}, budget25, calibrated specificity
N=100 rate<=0.10, selector ranked_cal, fixed-target (second-highest) vs
best-target API. Report L0–L5, strong_except_delay, strong_with_delay,
issued, selective precision/coverage at W thresholds, AP, model calls.
Official TEST never loaded; exploratory. Outputs under
`artifacts/beacon_explainer_benchmark_2026_12_19/<dataset>/`.
