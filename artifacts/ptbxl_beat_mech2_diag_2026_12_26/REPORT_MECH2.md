# PTB-XL beat-level mechanical selection diagnostic (EXPLORATORY)

**Status:** exploratory fold-9 diagnostic (selection on fold 9); NOT confirmatory. Fold 10 untouched; folds 1-9 only.

- Generated at unix: 1798096478.605684
- Baseline reference: T=80 ET current12, lengths `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, frac 0.35, max_intervals 1: val acc 0.750, issued 151/200=0.755, L3+ 57/200=0.285, L4+ 44, L5+ 5, transport 67/151=0.444, specificity 140/151=0.927.
- Stage gate: issued >= 0.50, L3+ >= 0.35 (or >= 0.30), transport >= 0.50-0.65, specificity >= 0.85.

## Datasets

### T=80

- model val acc: 0.750 (per-class {'0': 0.86, '1': 0.64}); donor acc 0.702; fit 0.23s; extraction 2.82s.
- confusion rows=true cols=pred: [[86, 14], [36, 64]]
- samples: {'fit': {'n': 6000, 'n_norm': 3000, 'n_abnormal': 3000, 'unique_patients': 3672, 'unique_records': 3842}, 'donor': {'n': 1000, 'n_norm': 500, 'n_abnormal': 500, 'unique_patients': 625, 'unique_records': 636}, 'val': {'n': 200, 'n_norm': 100, 'n_abnormal': 100, 'unique_patients': 124, 'unique_records': 125}}
- patient overlap: {'fit_donor': 0, 'fit_val': 0, 'donor_val': 0}
- beat extraction: fit pool=78075/records=6000; donor pool=12962/records=1000; val pool=2646/records=200

### T=120

- model val acc: 0.785 (per-class {'0': 0.84, '1': 0.73}); donor acc 0.705; fit 0.21s; extraction 2.68s.
- confusion rows=true cols=pred: [[84, 16], [27, 73]]
- samples: {'fit': {'n': 6000, 'n_norm': 3000, 'n_abnormal': 3000, 'unique_patients': 3605, 'unique_records': 3795}, 'donor': {'n': 1000, 'n_norm': 500, 'n_abnormal': 500, 'unique_patients': 635, 'unique_records': 648}, 'val': {'n': 200, 'n_norm': 100, 'n_abnormal': 100, 'unique_patients': 123, 'unique_records': 124}}
- patient overlap: {'fit_donor': 0, 'fit_val': 0, 'donor_val': 0}
- beat extraction: fit pool=74751/records=6000; donor pool=12391/records=1000; val pool=2547/records=200

## Reproducibility validation (T=80 vs baseline cases)

- {'n_cases': 200, 'pred_match': True, 'y_match': True, 'record_peak_match': True, 'probs_max_abs_diff': 0.0, 'probs_allclose_1e-8': True, 'val_accuracy': 0.75}

## Variants

### A) t80_lengths_to_28_budget40 (T=80)

- config: `{'lengths': [4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24, 26, 28], 'budget': 40, 'n_random': 100, 'specificity_threshold': 0.1, 'taper': 2, 'noise_std_fraction': 0.1, 'noise_repeats': 5, 'delay_fraction': 0.1, 'max_changed_fraction': 0.35, 'max_intervals': 1, 'beam_width': 15, 'min_mask_fraction': 0.0, 'selector': 'ranked_cal', 'candidate_selection': 'length_balanced', 'seed': '2026122606+ci', 'target': '1-pred'}`
- cases: 200/200 (complete=True); wall 27.85s (per-case mean 0.553, median 0.668, max 0.807)
- val acc: 0.750; confusion [[86, 14], [36, 64]]
- issued: 155/200 = 0.775
- L3+: 59/200 = 0.295; L4+ 46 (0.230); L5+ 5 (0.025)
- transport among issued: 69/155 = 0.445
- specificity among issued: 144/155 = 0.929
- failure reasons all: {'delay_failed': 41, 'full_verified': 5, 'no_working_interval': 45, 'noise_failed': 11, 'non_specific': 10, 'seam_failed': 2, 'transport_failed': 86}
- failure reasons issued: {'delay_failed': 41, 'full_verified': 5, 'noise_failed': 11, 'non_specific': 10, 'seam_failed': 2, 'transport_failed': 86}
- levels: {'0': 45, '1': 86, '2': 10, '3': 13, '4': 41, '5': 5}
- gates issued: {'transport_pass': 69, 'specificity_calibrated': 144, 'minimal': 155, 'seam_pass': 150, 'noise_stable': 120, 'delay_pass_unchanged': 33}
- mask total-length counts issued: {'4': 9, '5': 6, '6': 9, '7': 8, '9': 27, '12': 11, '13': 11, '16': 8, '18': 11, '20': 14, '24': 12, '26': 11, '28': 18}
- mask total-length dist issued: {'n': 155, 'min': 4, 'max': 28, 'mean': 15.341935483870968, 'median': 13.0}
- n_intervals counts issued: {'1': 155}
- interval length counts issued: {'4': 9, '5': 6, '6': 9, '7': 8, '9': 27, '12': 11, '13': 11, '16': 8, '18': 11, '20': 14, '24': 12, '26': 11, '28': 18}

### B) t80_max_intervals2 (T=80)

- config: `{'lengths': [4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24], 'budget': 25, 'n_random': 100, 'specificity_threshold': 0.1, 'taper': 2, 'noise_std_fraction': 0.1, 'noise_repeats': 5, 'delay_fraction': 0.1, 'max_changed_fraction': 0.35, 'max_intervals': 2, 'beam_width': 15, 'min_mask_fraction': 0.0, 'selector': 'ranked_cal', 'candidate_selection': 'length_balanced', 'seed': '2026122606+ci', 'target': '1-pred'}`
- cases: 200/200 (complete=True); wall 28.45s (per-case mean 0.556, median 0.623, max 1.380)
- val acc: 0.750; confusion [[86, 14], [36, 64]]
- issued: 151/200 = 0.755
- L3+: 58/200 = 0.290; L4+ 44 (0.220); L5+ 6 (0.030)
- transport among issued: 68/151 = 0.450
- specificity among issued: 140/151 = 0.927
- failure reasons all: {'delay_failed': 38, 'full_verified': 6, 'no_working_interval': 49, 'noise_failed': 12, 'non_specific': 10, 'seam_failed': 2, 'transport_failed': 83}
- failure reasons issued: {'delay_failed': 38, 'full_verified': 6, 'noise_failed': 12, 'non_specific': 10, 'seam_failed': 2, 'transport_failed': 83}
- levels: {'0': 49, '1': 83, '2': 10, '3': 14, '4': 38, '5': 6}
- gates issued: {'transport_pass': 68, 'specificity_calibrated': 140, 'minimal': 151, 'seam_pass': 146, 'noise_stable': 113, 'delay_pass_unchanged': 31}
- mask total-length counts issued: {'4': 12, '5': 5, '6': 9, '7': 10, '9': 27, '12': 12, '13': 12, '16': 10, '18': 12, '20': 17, '24': 25}
- mask total-length dist issued: {'n': 151, 'min': 4, 'max': 24, 'mean': 13.6158940397351, 'median': 13.0}
- n_intervals counts issued: {'1': 151}
- interval length counts issued: {'4': 12, '5': 5, '6': 9, '7': 10, '9': 27, '12': 12, '13': 12, '16': 10, '18': 12, '20': 17, '24': 25}

### C) t120_et_current12_scaled_lengths (T=120)

- config: `{'lengths': [6, 8, 9, 11, 14, 18, 20, 24, 27, 30, 36], 'budget': 25, 'n_random': 100, 'specificity_threshold': 0.1, 'taper': 2, 'noise_std_fraction': 0.1, 'noise_repeats': 5, 'delay_fraction': 0.1, 'max_changed_fraction': 0.35, 'max_intervals': 1, 'beam_width': 15, 'min_mask_fraction': 0.0, 'selector': 'ranked_cal', 'candidate_selection': 'length_balanced', 'seed': '2026122606+ci', 'target': '1-pred'}`
- cases: 200/200 (complete=True); wall 26.63s (per-case mean 0.528, median 0.640, max 0.739)
- val acc: 0.785; confusion [[84, 16], [27, 73]]
- issued: 154/200 = 0.770
- L3+: 59/200 = 0.295; L4+ 45 (0.225); L5+ 10 (0.050)
- transport among issued: 72/154 = 0.468
- specificity among issued: 131/154 = 0.851
- failure reasons all: {'delay_failed': 35, 'full_verified': 10, 'no_working_interval': 46, 'noise_failed': 14, 'non_specific': 13, 'transport_failed': 82}
- failure reasons issued: {'delay_failed': 35, 'full_verified': 10, 'noise_failed': 14, 'non_specific': 13, 'transport_failed': 82}
- levels: {'0': 46, '1': 82, '2': 13, '3': 14, '4': 35, '5': 10}
- gates issued: {'transport_pass': 72, 'specificity_calibrated': 131, 'minimal': 154, 'seam_pass': 150, 'noise_stable': 116, 'delay_pass_unchanged': 42}
- mask total-length counts issued: {'6': 11, '8': 10, '9': 12, '11': 14, '14': 18, '18': 15, '20': 10, '24': 14, '27': 13, '30': 12, '36': 25}
- mask total-length dist issued: {'n': 154, 'min': 6, 'max': 36, 'mean': 19.98051948051948, 'median': 18.0}
- n_intervals counts issued: {'1': 154}
- interval length counts issued: {'6': 11, '8': 10, '9': 12, '11': 14, '14': 18, '18': 15, '20': 10, '24': 14, '27': 13, '30': 12, '36': 25}

## Notes

- Exploratory fold-9 diagnostic only; any config choice informed by fold-9 results requires a NEW protocol freeze before a one-shot fold-10 test.
- Fold-10 metadata/signals never read/downloaded; no frozen artifact, .research or explainer.py edited; no commit; no aeon.
- Writes only into artifacts/ptbxl_beat_mech2_diag_2026_12_26/.
