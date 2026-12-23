# RUN_LOG — PTB-XL fold-9 mlp_flat / richer-feature ET diagnostic (EXPLORATORY)

**Scope:** folds 1–9 ONLY; fold 10 never read/downloaded/listed. Exploratory
fold-9 diagnostic (selection/interpretation on fold 9), NOT confirmatory.
Writes only inside `artifacts/ptbxl_mlp_diag_2026_12_26/`. No edits to frozen
artifacts or `.research`; no commit; no `aeon`.

## Data / loader / config

- Cache: `/tmp/opencode/ptbxl`; guarded loader `ptbxl_io.py` +
  `run_preflight.load_prepared_arrays` with read-only
  `artifacts/external_ptbxl_2026_12_26/frozen_arms.json` and
  `download_manifest.json`. Arms: fit 6000 (3000/class), donor 1000
  (500/500), val 200 fold-9 (100/100); E3 exclusions 0.
- Standard config A (same as `artifacts/ptbxl_standard_diag_2026_12_26/`):
  lengths `(5,7,9,12,16,20,24,50,80,110,160,220,300)`, budget 25,
  n_random 100, specificity_threshold 0.10, taper 2, noise_std_fraction 0.10,
  noise_repeats 5, delay_fraction 0.10, max_changed_fraction 0.35,
  max_intervals 1, beam_width 15, min_mask_fraction 0.0,
  selector `ranked_cal`, candidate_selection `length_balanced`;
  seed `2026122606+ci`, target `1-pred`, standard `BeaconExplainer`.

## 1. Primary test: mlp_flat (cards skipped)

Definition (exact copy of `next_clean_candidate_2026_12_19/run_dev.py`
`make_model("mlp_flat")`):
`SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,), max_iter=80, early_stopping=True, random_state=0), scale=True)`.

Command:
```
.venv/bin/python artifacts/ptbxl_mlp_diag_2026_12_26/run_mlp_diag.py --workers 4
```
Result (report_model.json / report_mlp_diag.json):
- fit 6000, early-stopped at `n_iter_=20` (`best_validation_score_=0.5817`);
  fit time 3.66–7.33 s across two identical runs.
- fold-9 val accuracy **0.555** (per-class 0.60/0.51; confusion
  `[[60,40],[49,51]]`); donor bank accuracy **0.551**.
- Reference frozen `extra_trees_current12`: val 0.710, donor 0.695.
- 0.555 ≤ 0.710 => **cards skipped honestly** (`cards_skipped=true`,
  no card artifacts written for mlp_flat). MLP is near the label-permutation
  chance level (0.565), i.e. raw flattened-window MLP does not learn this
  benchmark.

## 2. Optional quick ExtraTrees on richer features (no cards for non-best)

Command:
```
.venv/bin/python artifacts/ptbxl_mlp_diag_2026_12_26/run_rich_et_check.py
```
Classifier: `ExtraTreesClassifier(n_estimators=300, max_features="sqrt",
min_samples_leaf=1, random_state=20261219)` on same fit arm.
Results (`report_rich_et.json`):
- current12 (sanity): d=12, val **0.710**, donor 0.695 (reproduces baseline).
- fft16: d=24, val 0.735, donor 0.704.
- fft32: d=40, val 0.740, donor 0.738.
- anfis (`_anfis_features`): d=14, val 0.745, donor 0.717.
- current12+anfis: d=26, val **0.765**, donor 0.741.

## 3. Secondary check: config A cards for current12+anfis ET (val > 0.710)

Exploratory secondary check; variant selected by fold-9 val accuracy.
Command:
```
.venv/bin/python artifacts/ptbxl_mlp_diag_2026_12_26/run_rich_et_cards.py
```
All 200 fold-9 val cases completed (no partial); 126.89 s wall (4 workers;
mean 2.52 s/case, median 2.03, max 9.28). Results
(`report_rich_et_cards.json`, `cases_rich_et_cards.json.gz`):
- accuracy **0.765** (per-class 0.81/0.72; confusion `[[81,19],[28,72]]`).
- issued **140/200 = 0.70** (baseline A 145/200 = 0.725).
- L3+ **32/200 = 0.16** (baseline A 30/200 = 0.15).
- L4+ 26, L5+ 9 (baseline A 24 / 6).
- transport among issued **49/140 = 0.350** (baseline A 39/145 = 0.269).
- specificity among issued **115/140 = 0.821** (baseline A 126/145 = 0.869).
- failure reasons: no_working_interval 60, transport_failed 91,
  delay_failed 17, non_specific 17, noise_failed 6, full_verified 9.
- levels 0..5: 60, 91, 17, 6, 17, 9.
- mask lengths issued: `{5:1, 12:5, 16:4, 20:2, 24:7, 50:14, 80:7, 110:18,
  160:15, 220:31, 300:36}`; mean 168.6, median 160.

## Verdict (exploratory only)

- `mlp_flat` fails clearly (0.555 ≤ 0.710): raw flattened MLP is too weak for
  the 1000-sample input; does not enter cards.
- Richer-feature ET raises fold-9 accuracy 0.710 → 0.765 and transport
  0.269 → 0.350, but L3+ stays ~0.16 (gate 0.35), transport still far below
  gate 0.65, issued fraction slightly down, specificity down. Stronger
  classical accuracy alone does not solve the L3+/transport bottleneck.
- Fold-9 exploratory only; any configuration choice would need a NEW protocol
  freeze before a one-shot fold-10 test. Fold 10 untouched.
