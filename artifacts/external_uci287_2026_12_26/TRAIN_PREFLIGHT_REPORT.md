# UCI 287 chest-accelerometer TRAIN-only preflight report

**Outcome:** `TRAIN-only preflight STOPPED: no-burn gate FAILED; TEST subjects unread, no re-split`
**No-burn gate:** FAIL (TRAIN val only; TEST subjects ['11', '14', '15'] never opened/read).

## Stems and split (hash rule re-applied before any CSV content read)

- Zip stems: `['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15']` (equal 1..15: True)
- Split matches protocol expected: True (ranked order: `['12', '4', '1', '10', '8', '2', '3', '9', '6', '5', '7', '13', '11', '15', '14']`)
- fit: `['1', '2', '4', '8', '10', '12']`; donor: `['3', '5', '6', '9']`; val: `['7', '13']`; TEST (unread): `['11', '14', '15']`
- Subjects loaded: `['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '12', '13']`; TEST never read: True
- Zip SHA-256: `0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed` (source URL legacy archive path; static/public URL was 404)

## Gate conditions

| condition | value | pass |
|---|---|---|
| G1_primary_val_acc_ge_0.75 | 0.83 | True |
| G2_val_L3plus_rate_ge_0.35 | 0.15 | False |
| G3_transport_issued_ge_0.65 | 0.45555555555555555 | False |
| G3_issued_count_ge_20 | 90 | True |
| G3_issued_fraction_ge_0.50 | 0.45 | False |
| preflight_extra_checks | - | True |
| all_val_cases_scored | 200 | True |

## Data / preflight checks

- Windows (T=104, stride 104, non-overlap, per-channel z-score): fit=800+800 (6 subjects), donor=300+300 (4), val=100+100 (2)
- Per-arm class counts/types: {"fit": {"n_records": 1600, "n_class0_standing": 800, "n_class1_walking": 800, "n_subjects": 6, "subjects": ["1", "2", "4", "8", "10", "12"], "pool_windows_class0": 1105, "pool_windows_class1": 1407, "windows_subject_breakdown": {"1": {"0": 76, "1": 136}, "2": {"0": 172, "1": 107}, "4": {"0": 139, "1": 129}, "8": {"0": 169, "1": 133}, "10": {"0": 165, "1": 125}, "12": {"0": 79, "1": 170}}}, "donor": {"n_records": 600, "n_class0_standing": 300, "n_class1_walking": 300, "n_subjects": 4, "subjects": ["3", "5", "6", "9"], "pool_windows_class0": 499, "pool_windows_class1": 974, "windows_subject_breakdown": {"3": {"0": 24, "1": 80}, "5": {"0": 71, "1": 72}, "6": {"0": 143, "1": 64}, "9": {"0": 62, "1": 84}}}, "val": {"n_records": 200, "n_class0_standing": 100, "n_class1_walking": 100, "n_subjects": 2, "subjects": ["7", "13"], "pool_windows_class0": 178, "pool_windows_class1": 426, "windows_subject_breakdown": {"7": {"0": 53, "1": 55}, "13": {"0": 47, "1": 45}}}}
- Pairwise subject-disjoint fit/donor/val: True
- Both classes >=5 each arm: True
- No non-finite samples: True

## Model (primary fixed by protocol, not selected on val)

- Primary: **extra_trees_current12**
- logreg_flat (descriptive_baseline): val_acc=0.5050, per_class={'0': 0.4, '1': 0.61}, donor_bank_acc=0.4883, fit=0.65s, sha=601898fdefac...
- extra_trees_current12 (primary): val_acc=0.8300, per_class={'0': 0.82, '1': 0.84}, donor_bank_acc=0.8500, fit=0.24s, sha=4bd92cb2c3e3...
- Label-permutation control (extra_trees_current12, seed 2026122705): val_acc=0.4350

## Val card metrics (standard BeaconExplainer, frozen BeaconConfig)

- n cases: 200 (Standing=100, Walking=100)
- L3+: 30/200 = 0.15 (Wilson 95% CI [0.10713593562241995, 0.20605579284166659])
- L4+: 14/200 = 0.07
- L5+: 4/200 = 0.02
- issued: 90/200 = 0.45
- transport among issued: 41/90 = 0.45555555555555555
- specificity among issued: 77/90 = 0.8555555555555555
- failure reasons (all cards): {'delay_failed': 10, 'full_verified': 4, 'no_working_interval': 110, 'noise_failed': 16, 'non_specific': 11, 'transport_failed': 49}
- failure reasons (issued): {'delay_failed': 10, 'full_verified': 4, 'noise_failed': 16, 'non_specific': 11, 'transport_failed': 49}
- mask lengths (issued intervals): {'12': 17, '16': 13, '20': 14, '24': 32, '5': 6, '7': 2, '9': 6}
- L3+ by true class: {'0_standing': {'count': 9, 'n': 100}, '1_walking': {'count': 21, 'n': 100}}
- L3+ stratified pred==true: {'correct_pred': {'L3plus': 24, 'n': 166}, 'wrong_pred': {'L3plus': 6, 'n': 34}}
- subject breakdown: {"13": {"n": 92, "L3plus": 15, "issued": 44, "transport_pass_issued": 23, "specificity_calibrated_issued": 35, "accuracy": 0.8152173913043478}, "7": {"n": 108, "L3plus": 15, "issued": 46, "transport_pass_issued": 18, "specificity_calibrated_issued": 42, "accuracy": 0.8425925925925926}}
- specificity random flip rate mean (issued): 0.11517996702999987
- subject-clustered bootstrap L3+ (10,000, seed 2026122710): {"seed": 2026122710, "n_boot": 10000, "unit": "subject cluster", "n_subjects": 2, "point": 0.15, "ci95": [0.1388888888888889, 0.16304347826086957], "subject_l3": {"13": {"n": 92, "L3plus": 15}, "7": {"n": 108, "L3plus": 15}}}

## Gate-blind pre-edit policy (fit on TRAIN val; in-sample descriptive)

- kind: logistic_regression, status: fit, n_rows=90, n_pos=30, n_neg=60
- features: ['p_target_before', 'margin_top1_top2_before', 'log1p_n_working_candidates', 'interval_len_frac', 'dist_work_ratio_bank', 'donor_p_target_work_mean', 'target_pool_frac_correct']
- coef: [-0.0455, 0.0455, -0.2231, 0.0965, -0.0426, -0.1925, -0.068], intercept: -0.0577
- val top-25% (k=50): precision=0.42 (21/50), coverage=0.25
- selects >=k issued: True; issued in top-k=50
- among-issued top-k precision: 0.42 (21/50)
- random top-25% control (seed 2026122707): precision=0.14
- Caveat: policy is fit and evaluated on the same val cards; precision is optimistic/in-sample, not a gate.

## Timings (seconds)

- {'load_window_s': 0.5, 'model_fit_s': 0.99, 'cards_s': 5.2, 'cards_seconds_per_case': 0.026}
- total: 7.19

## Guard tests

- Command: `.venv/bin/python -m pytest artifacts/external_uci287_2026_12_26/test_uci287_guard.py -q`
- Result: 5 passed in 0.07s

## Blockers / not done

- NO-BURN GATE FAILED on TRAIN val: G2_val_L3plus_rate_ge_0.35=0.15; G3_transport_issued_ge_0.65=0.45555555555555555; G3_issued_fraction_ge_0.50=0.45 -> protocol STOP; TEST unread; no re-split
- final frozen PROTOCOL copy not written (coordinator instruction: report only); used PROTOCOL_DRAFT.md
- human sign-off / final protocol freeze before lock (protocol §4 SHA-lock checklist)
- git commit + clean tree record not made (no commit in this run)
- burn-log row append at TEST open not performed; artifacts/burned_tests.md untouched
- independent Reviewer read-only audit pending
- TEST-open runner not implemented/executed; TEST subject stems ['11', '14', '15'] never opened/read
- policy val precision is in-sample (fit and scored on same val cards) -> descriptive only, overfit caveat

## Notes

- No `aeon` used. No files outside `artifacts/external_uci287_2026_12_26/` modified (no commit; frozen artifacts/docs/.research untouched).
- Standard `beaconxai.explainer.BeaconExplainer` / `BeaconConfig` defaults used unchanged; explicit `explain(x, target=1-pred, source_id=ci)`.
- TEST subject CSVs (11, 15, 14) were never opened, hashed or parsed; only central-directory file names/sizes and README/metadata were inspected.
- `extra_trees_current12` model pickles and full val cards gz are in `/tmp/opencode/uci287` (hashes in `LOCK_MANIFEST.json` draft).
- `LOCK_MANIFEST.json` is a DRAFT pre-lock manifest; no SHA lock / commit yet.

