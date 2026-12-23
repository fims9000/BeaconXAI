# PTB-XL beat-level fold-9 diagnostic (EXPLORATORY)

**Status:** exploratory fold-9 diagnostic (selection on fold 9); NOT confirmatory. Fold 10 untouched; folds 1-9 only.

- Generated at unix: 1798059117.5356646
- Window: T=80 samples (0.8 s at 100 Hz), Lead II, R-peak centered ([p-40, p+40)), per-beat z-score (population std, max(std,1e-8)).
- R-peak detector: full-record Lead II z-scored; `scipy.signal.find_peaks(distance=30, prominence=0.8)`; interior peaks only.
- Frozen arms (patient-disjoint): fit/donor folds 1-8, val fold 9.
- Caps per class: {'fit': 3000, 'donor': 500, 'val': 100}.
- Model: `extra_trees_current12`; fold-9 val acc = 0.75 (threshold 0.70 -> card run executed).
- Case seed: `2026122606+ci`; target = `1-pred`.
- Config: `{'lengths': [4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24], 'budget': 25, 'n_random': 100, 'specificity_threshold': 0.1, 'taper': 2, 'noise_std_fraction': 0.1, 'noise_repeats': 5, 'delay_fraction': 0.1, 'max_changed_fraction': 0.35, 'max_intervals': 1, 'beam_width': 15, 'min_mask_fraction': 0.0, 'selector': 'ranked_cal', 'candidate_selection': 'length_balanced', 'seed': '2026122606+ci', 'explainer': 'beaconxai.explainer.BeaconExplainer', 'target': '1-pred'}`

## Beat extraction

- fit: records=6000, loaded=6000, without_beats=0, load_errors=0, peaks_raw=86027, peaks_interior=78075, pool_beats=78075 -> sampled=6000 (NORM 3000, ABNORMAL 3000)
- donor: records=1000, loaded=1000, without_beats=0, load_errors=0, peaks_raw=14269, peaks_interior=12962, pool_beats=12962 -> sampled=1000 (NORM 500, ABNORMAL 500)
- val: records=200, loaded=200, without_beats=0, load_errors=0, peaks_raw=2922, peaks_interior=2646, pool_beats=2646 -> sampled=200 (NORM 100, ABNORMAL 100)
- Patient overlap fit∩donor=0, fit∩val=0, donor∩val=0.

## Card metrics (200 fold-9 val beats, 100/class)

- cases: 200/200 (complete=True)
- val accuracy: 0.75 (per-class {'0': 0.86, '1': 0.64})
- confusion matrix rows=true cols=pred: [[86, 14], [36, 64]]
- issued: 151/200 = 0.755
- L3+: 57/200 = 0.285
- L4+: 44 (0.22), L5+: 5 (0.025)
- transport among issued: 67/151 = 0.44370860927152317
- specificity among issued: 140/151 = 0.9271523178807947
- failure reasons (all): {'delay_failed': 39, 'full_verified': 5, 'no_working_interval': 49, 'noise_failed': 11, 'non_specific': 10, 'seam_failed': 2, 'transport_failed': 84}
- failure reasons unissued: {'no_working_interval': 49}
- failure reasons issued: {'delay_failed': 39, 'full_verified': 5, 'noise_failed': 11, 'non_specific': 10, 'seam_failed': 2, 'transport_failed': 84}
- mask length counts (issued): {'4': 10, '5': 6, '6': 9, '7': 8, '9': 28, '12': 12, '13': 12, '16': 10, '18': 12, '20': 17, '24': 27}
- mask length dist (issued): {'n': 151, 'min': 4, 'max': 24, 'mean': 13.880794701986755, 'median': 13.0}
- L3+ by true class: {'0': {'count': 32, 'n': 100}, '1': {'count': 25, 'n': 100}}
- L3+ stratified pred==true: {'correct_pred': {'L3plus': 42, 'n': 150}, 'wrong_pred': {'L3plus': 15, 'n': 50}}
- gates on issued: {'transport_pass': 67, 'specificity_calibrated': 140, 'minimal': 151, 'seam_pass': 146, 'noise_stable': 114, 'delay_pass_unchanged': 31}
- wall seconds: 34.0 (per-case mean 0.67554, median 0.8055000000000001, max 1.213)

## Notes

- Exploratory fold-9 diagnostic only; any config choice informed by fold-9 results requires a NEW protocol freeze before a one-shot fold-10 test.
- Fold-10 metadata/signals never read/downloaded; no frozen artifact or `.research` file edited; no commit; no aeon.
- Writes only into artifacts/ptbxl_beat_diag_2026_12_26/.
