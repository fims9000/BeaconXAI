# Amendment A1 to the paired model ablation (18 Dec 2026)

The first execution of `run_model_ablation_electric.py` configured
`catch24:ExtraTrees` without `class_weight="balanced"`. That did not match the
`catch24:ExtraTrees` model that produced the +8.32 pp balanced-accuracy gain
in `artifacts/electric_devices_catch24_2026_12_18/report.json`, which used
`class_weight="balanced"`. The initial report is preserved as
`artifacts/card_audit_model_ablation_2026_12_18/report_initial_unweighted.json`.

This amendment:

- makes the primary `catch24_extra_trees` use `class_weight="balanced"` to
  match the observed feature-check model;
- reports `catch24_extra_trees_unweighted` (`class_weight=None`) as a
  sensitivity analysis, matching the unweighted `current12:ExtraTrees`
  baseline hyperparameters;
- keeps the same 60 paired ElectricDevices pairs, requested targets, fixed
  target donor IDs, all-175-mask audit, and TRAIN-only protocol;
- adds an explicit paired bootstrap metric for
  `oracle_with_delay` and actual pairing checks instead of a hard-coded flag.

This is a transparent post-hoc correction after the initial run was observed;
all results remain exploratory and no model is selected on official TEST.
