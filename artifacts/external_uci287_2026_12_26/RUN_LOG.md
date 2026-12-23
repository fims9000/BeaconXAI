# RUN_LOG — UCI 287 TRAIN-only preflight (2026-12-26 protocol draft)

## Environment
- venv: `.venv`; python 3.11.15; numpy 2.3.5; scikit-learn 1.8.0; scipy 1.17.1; no aeon; no GPU.
- `beaconxai/explainer.py`, `adapters.py`, `concept_adapters.py` untouched (standard `BeaconExplainer` + frozen `BeaconConfig` used).
- No commit; frozen artifacts/docs/.research untouched.

## Data acquisition (exact commands / URLs)
- UCI API metadata id=287 (checked): 15 participants, 7 activities, 52 Hz, uncalibrated tri-axial CSV `seq,x,y,z,label`, labels 1..7.
- `https://archive.ics.uci.edu/static/public/287/activity+recognition+from+single+chest+mounted+accelerometer.zip` returned HTTP 404; downloaded the archive's legacy URL instead:
  `https://archive.ics.uci.edu/ml/machine-learning-databases/00287/Activity%20Recognition%20from%20Single%20Chest-Mounted%20Accelerometer.zip`
- Saved `/tmp/opencode/uci287/uci287.zip`, 11256835 bytes, SHA-256 `0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed` (matches expected `0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed`).
- Zip members listed from central directory only; README read (metadata); TEST CSV members never opened.

## Split (re-applied to actual zip stems, hash rule)
- Stems: ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15']
- Matches expected 1..15 and protocol expected split: True
- fit=['1', '2', '4', '8', '10', '12'], donor=['3', '5', '6', '9'], val=['7', '13'], TEST=['11', '14', '15'] (never read)

## Preflight command
`/home/lebedeffson/Code/BeaconXAI/.venv/bin/python artifacts/external_uci287_2026_12_26/run_preflight.py --workers 8 --guard-tests-result 5 passed in 0.07s`

## Results (TRAIN/validation only; TEST unread)
- Models: {"logreg_flat": {"val_accuracy": 0.505, "val_per_class_accuracy": {"0": 0.4, "1": 0.61}, "donor_bank_accuracy": 0.48833333333333334, "fit_seconds": 0.65, "artifact": "/tmp/opencode/uci287/frozen_artifacts/model_logreg_flat.pkl", "artifact_sha256": "601898fdefac8d152d8d14b26da711835d87380e7334932a471111701f788e14", "artifact_bytes": 11030, "role": "descriptive_baseline"}, "extra_trees_current12": {"val_accuracy": 0.83, "val_per_class_accuracy": {"0": 0.82, "1": 0.84}, "donor_bank_accuracy": 0.85, "fit_seconds": 0.24, "artifact": "/tmp/opencode/uci287/frozen_artifacts/model_extra_trees_current12.pkl", "artifact_sha256": "4bd92cb2c3e3ace9f19d170d5bead6bb6dd039c27c4fd3ef611333ca7ac38e00", "artifact_bytes": 21730189, "role": "primary"}}
- Label-permutation control val_acc: 0.4350 (seed 2026122705)
- Val n=200; issued=90 (0.45); L3+=30 (0.15); L4+=14; L5+=4
- transport among issued=41/90=0.45555555555555555; specificity among issued=77/90=0.8555555555555555
- failure reasons: {'delay_failed': 10, 'full_verified': 4, 'no_working_interval': 110, 'noise_failed': 16, 'non_specific': 11, 'transport_failed': 49}
- mask lengths (issued): {'12': 17, '16': 13, '20': 14, '24': 32, '5': 6, '7': 2, '9': 6}
- policy: {"fitted": true, "kind": "logistic_regression", "status": "fit", "artifact": "/home/lebedeffson/Code/BeaconXAI/artifacts/external_uci287_2026_12_26/frozen_policy_val.json", "sha256": "47213ec506b79c70b1a64aa75b09c3a0d6920c2e11881740e9758cb05982c6d5", "n_rows": 90, "n_positive": 30, "n_negative": 60, "features": ["p_target_before", "margin_top1_top2_before", "log1p_n_working_candidates", "interval_len_frac", "dist_work_ratio_bank", "donor_p_target_work_mean", "target_pool_frac_correct"], "fallback_signs": null, "in_sample_fit": true, "note": "fit and evaluated on the same TRAIN-val cards; descriptive only, optimistic/overfit caveat", "top25_ceil_k": 50, "coverage": 0.25, "top25_L3plus_count": 21, "top25_precision": 0.42, "top25_issued_count": 50, "top25_selects_at_least_k_issued": true, "top25_wilson95": [0.2937500335471198, 0.5576655823142176], "among_issued_top_k": 50, "among_issued_top_L3plus_count": 21, "among_issued_top_precision": 0.42, "issued_count": 90, "random_top25_control_seed": 2026122707, "random_top25_L3plus_count": 7, "random_top25_precision": 0.14}
- gate: {"G1_primary_val_acc_ge_0.75": {"value": 0.83, "pass": true}, "G2_val_L3plus_rate_ge_0.35": {"value": 0.15, "pass": false}, "G3_transport_issued_ge_0.65": {"value": 0.45555555555555555, "pass": false}, "G3_issued_count_ge_20": {"value": 90, "pass": true}, "G3_issued_fraction_ge_0.50": {"value": 0.45, "pass": false}, "preflight_extra_checks": {"pass": true}, "all_val_cases_scored": {"value": 200, "expected": 200, "pass": true}}
- gate_pass=False; outcome: TRAIN-only preflight STOPPED: no-burn gate FAILED; TEST subjects unread, no re-split

## Tests
- Guard/loader tests command: `.venv/bin/python -m pytest artifacts/external_uci287_2026_12_26/test_uci287_guard.py -q`
- Result: 5 passed in 0.07s

## Artifacts
- `report.json`, `TRAIN_PREFLIGHT_REPORT.md`, `LOCK_MANIFEST.json` (draft), `frozen_config.json`, `frozen_arms.json`, `data_manifest.json`, `frozen_policy_val.json`, `val_cards_summary.json`; full cards gz in cache.
