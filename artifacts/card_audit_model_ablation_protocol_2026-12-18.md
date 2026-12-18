# Paired model ablation for ElectricDevices cards (18 Dec 2026)

Exploratory paired comparison on **ElectricDevices** (official TRAIN only;
official TEST never loaded). Follow-up to the selector/oracle ablation:
same 60 pairs as `artifacts/card_audit_ablation_2026_12_18/report.json`
(same 5 split seeds, same validation positions, same requested target `B`
and the same working/held-out target donor IDs selected under the original
`current12:ExtraTrees` model). Only the audited model changes.

Models:
- reference: `current12:ExtraTrees` from the existing ablation report;
- `catch24_extra_trees` (300 trees, `max_features="sqrt"`,
  `min_samples_leaf=1`, `class_weight="balanced"`, fixed
  `random_state=20261219`, Catch22+Catch24 features from
  `extract_catch22_features`), matching `catch24:ExtraTrees` in
  `artifacts/electric_devices_catch24_2026_12_18/report.json`;
- `catch24_extra_trees_unweighted` (same Catch24 features and
  hyperparameters, but `class_weight=None`, matching the unweighted
  `current12:ExtraTrees` baseline);
- `minirocket`: `aeon` `MiniRocketClassifier` (`n_kernels=2000`,
  `max_dilations_per_kernel=32`, `class_weight="balanced"`,
  `random_state=20261219`, `n_jobs=-1`) on raw windows.

The first executed version of this protocol accidentally omitted
`class_weight="balanced"` from `catch24:ExtraTrees`; it is retained as
`report_initial_unweighted.json` and documented in
`card_audit_model_ablation_amendment_A1_2026-12-18.md`. The final protocol
therefore reports both the balanced model (primary, matching the prior
feature check) and the unweighted variant (sensitivity), plus MiniRocket.

For each model/pair, if the model already predicts the requested target `B`
at baseline, the pair is marked `baseline_already_target` and excluded from
issued/strong counts (reported separately). Otherwise run the same
all-175-mask evaluation as the selector ablation, with fixed target donors;
wrong-class controls use model-specific TRAIN donor pools; ranking uses
disjoint working-only seeds as in Amendment A1. Report `first_fit`,
`ranked`, `oracle_except_delay`, `oracle_with_delay`, gate-oracle pairs,
candidate tiers, delay modes, and paired bootstrap differences vs
`current12` (2000 pair resamples, seed 20261219). No confirmatory claim.

Output: `artifacts/card_audit_model_ablation_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_model_ablation_electric.py \
  --out artifacts/card_audit_model_ablation_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
