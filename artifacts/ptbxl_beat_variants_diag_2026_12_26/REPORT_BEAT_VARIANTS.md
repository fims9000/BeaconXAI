# PTB-XL beat-level variant diagnostic, fold 9 (EXPLORATORY)

**Status:** exploratory fold-9 diagnostic (selection/evaluation on fold 9); NOT confirmatory. Fold 10 untouched; folds 1-9 only.

- Generated at unix: 1798059496.3516762
- Frozen arms: fit 6000 beats (3000/class), donor 1000 (500/500), val 200 (100/100, fold 9), patient-disjoint, same caps/seeds as `ptbxl_beat_diag_2026_12_26`.
- R-peak detector: `scipy.signal.find_peaks(distance=30, prominence=0.8)` on z-scored full-record Lead II; interior peaks only; per-beat z-score (population std, max(std,1e-8)).
- Cards: standard BeaconExplainer, beat-diagnostic config unchanged, run only if val acc >= 0.7; case seed `2026122606+ci`; target `1-pred`; per-variant cap 600.0 s.
- Stage gate: {'val_accuracy': 0.75, 'L3plus_rate': 0.35, 'transport_among_issued_rate': 0.5, 'specificity_among_issued_rate': 0.85, 'issued_fraction': 0.5}

## Variants

### A_t80_logreg_flat

- window T=80, feature_dim=80, model=make_model('logreg_flat') = SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500, random_state=0), scale=True)
- fit=1.91 s; fold-9 val acc = **0.73** (per-class {'0': 0.73, '1': 0.73}); donor acc 0.749; confusion [[73, 27], [27, 73]]
- cards: cases 200/200 (complete=True, partial=False), wall=3.09 s (mean 0.059145, median 0.014, max 0.215)
- val acc=0.73; issued 87/200 = 0.435
- L3+ 41/200 = 0.205; L4+ 28 (0.14); L5+ 6 (0.03)
- transport among issued 47/87 = 0.5402298850574713; specificity among issued 81/87 = 0.9310344827586207
- failure reasons (all): {'delay_failed': 22, 'full_verified': 6, 'no_working_interval': 113, 'noise_failed': 13, 'non_specific': 6, 'transport_failed': 40}
- failure reasons issued: {'delay_failed': 22, 'full_verified': 6, 'noise_failed': 13, 'non_specific': 6, 'transport_failed': 40}
- mask lengths issued: {'4': 3, '5': 2, '6': 3, '7': 3, '9': 16, '12': 6, '13': 7, '16': 8, '18': 10, '20': 11, '24': 18}; dist {'n': 87, 'min': 4, 'max': 24, 'mean': 15.264367816091953, 'median': 16.0}
- gates on issued: {'transport_pass': 47, 'specificity_calibrated': 81, 'minimal': 87, 'seam_pass': 87, 'noise_stable': 61, 'delay_pass_unchanged': 34}
- stage gate: {'val_accuracy': False, 'L3plus_rate': False, 'transport_among_issued_rate': True, 'specificity_among_issued_rate': True, 'issued_fraction': False} -> all_pass=False

### B_t80_et_current12_plus_anfis

- window T=80, feature_dim=26, model=ExtraTreesClassifier(n_estimators=300, max_features='sqrt', min_samples_leaf=1, random_state=20261219) on time_series_window_features(n_fft_bands=4) + _anfis_features
- fit=0.31 s; fold-9 val acc = **0.79** (per-class {'0': 0.85, '1': 0.73}); donor acc 0.755; confusion [[85, 15], [27, 73]]
- cards: cases 200/200 (complete=True, partial=False), wall=16.66 s (mean 0.329465, median 0.4105, max 0.506)
- val acc=0.79; issued 139/200 = 0.695
- L3+ 35/200 = 0.175; L4+ 26 (0.13); L5+ 2 (0.01)
- transport among issued 61/139 = 0.43884892086330934; specificity among issued 105/139 = 0.7553956834532374
- failure reasons (all): {'delay_failed': 24, 'full_verified': 2, 'no_working_interval': 61, 'noise_failed': 8, 'non_specific': 26, 'seam_failed': 1, 'transport_failed': 78}
- failure reasons issued: {'delay_failed': 24, 'full_verified': 2, 'noise_failed': 8, 'non_specific': 26, 'seam_failed': 1, 'transport_failed': 78}
- mask lengths issued: {'4': 7, '5': 10, '6': 9, '7': 8, '9': 13, '12': 14, '13': 16, '16': 9, '18': 13, '20': 18, '24': 22}; dist {'n': 139, 'min': 4, 'max': 24, 'mean': 14.007194244604317, 'median': 13.0}
- gates on issued: {'transport_pass': 61, 'specificity_calibrated': 105, 'minimal': 139, 'seam_pass': 137, 'noise_stable': 105, 'delay_pass_unchanged': 34}
- stage gate: {'val_accuracy': True, 'L3plus_rate': False, 'transport_among_issued_rate': False, 'specificity_among_issued_rate': False, 'issued_fraction': True} -> all_pass=False

### C_t120_et_current12_plus_anfis

- window T=120, feature_dim=26, model=T=120; selected model/features = B (ET on current12+anfis), because val_acc_B >= val_acc_A on T=80
- fit=0.3 s; fold-9 val acc = **0.805** (per-class {'0': 0.83, '1': 0.78}); donor acc 0.764; confusion [[83, 17], [22, 78]]
- cards: cases 200/200 (complete=True, partial=False), wall=15.17 s (mean 0.29803, median 0.312, max 0.606)
- val acc=0.805; issued 107/200 = 0.535
- L3+ 31/200 = 0.155; L4+ 23 (0.115); L5+ 4 (0.02)
- transport among issued 48/107 = 0.4485981308411215; specificity among issued 88/107 = 0.822429906542056
- failure reasons (all): {'delay_failed': 19, 'full_verified': 4, 'no_working_interval': 93, 'noise_failed': 7, 'non_specific': 17, 'seam_failed': 1, 'transport_failed': 59}
- failure reasons issued: {'delay_failed': 19, 'full_verified': 4, 'noise_failed': 7, 'non_specific': 17, 'seam_failed': 1, 'transport_failed': 59}
- mask lengths issued: {'4': 8, '5': 7, '6': 5, '7': 9, '9': 8, '12': 9, '13': 9, '16': 9, '18': 8, '20': 12, '24': 23}; dist {'n': 107, 'min': 4, 'max': 24, 'mean': 14.36448598130841, 'median': 13.0}
- gates on issued: {'transport_pass': 48, 'specificity_calibrated': 88, 'minimal': 107, 'seam_pass': 105, 'noise_stable': 80, 'delay_pass_unchanged': 34}
- stage gate: {'val_accuracy': True, 'L3plus_rate': False, 'transport_among_issued_rate': False, 'specificity_among_issued_rate': False, 'issued_fraction': True} -> all_pass=False

## Notes

- Exploratory fold-9 diagnostic only; any config choice informed by fold-9 results requires a NEW protocol freeze before a one-shot fold-10 test. Fold 10 untouched; no tuning after fold 10.
- No frozen artifact or `.research` file edited; no commit; no aeon.
- Writes only into artifacts/ptbxl_beat_variants_diag_2026_12_26/.
