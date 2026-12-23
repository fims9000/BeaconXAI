# Standard BeaconExplainer fold-9 diagnostic (EXPLORATORY)

**Status:** exploratory fold-9 diagnostic (selection on fold 9); NOT confirmatory. Fold 10 untouched; folds 1-9 only.

- Generated at unix: 1798057367.295508
- Selected frozen model: `extra_trees_current12` (sha256 `b44cf1fcf5fb3ac9be0f5e7f3bd28ba8e1a42851e2ee01aa1c04cc4489a2b847`)
- Model accuracy on fold-9 val: 0.71
- Full lengths: `[5, 7, 9, 12, 16, 20, 24, 50, 80, 110, 160, 220, 300]`
- Case seed: `2026122606+ci`

## Config summaries

### standard_ranked_cal

- config: `{'lengths': [5, 7, 9, 12, 16, 20, 24, 50, 80, 110, 160, 220, 300], 'budget': 25, 'n_random': 100, 'specificity_threshold': 0.1, 'taper': 2, 'noise_std_fraction': 0.1, 'noise_repeats': 5, 'delay_fraction': 0.1, 'max_changed_fraction': 0.35, 'max_intervals': 1, 'beam_width': 15, 'min_mask_fraction': 0.0, 'selector': 'ranked_cal', 'candidate_selection': 'length_balanced', 'seed': '2026122606+ci', 'explainer': 'beaconxai.explainer.BeaconExplainer', 'target': '1-pred'}`
- cases: 200/200 (complete=True)
- issued: 145/200 = 0.725
- L3+: 30/200 = 0.15
- L4+: 24 (0.12), L5+: 6 (0.03)
- transport among issued: 39/145 = 0.2689655172413793
- specificity among issued: 126/145 = 0.8689655172413793
- failure reasons (all): {'delay_failed': 18, 'full_verified': 6, 'no_working_interval': 55, 'noise_failed': 5, 'non_specific': 9, 'seam_failed': 1, 'transport_failed': 106}
- failure reasons unissued: {'no_working_interval': 55}
- failure reasons issued: {'delay_failed': 18, 'full_verified': 6, 'noise_failed': 5, 'non_specific': 9, 'seam_failed': 1, 'transport_failed': 106}
- mask length counts (issued): {'5': 5, '7': 4, '9': 4, '12': 3, '16': 3, '20': 2, '24': 8, '50': 11, '80': 8, '110': 24, '160': 19, '220': 17, '300': 37}
- mask length dist (issued): {'n': 145, 'min': 5, 'max': 300, 'mean': 152.51724137931035, 'median': 160.0}
- confusion matrix rows=true cols=pred: [[81, 19], [39, 61]]
- accuracy: 0.71 (per-class {'0': 0.81, '1': 0.61})
- L3+ by true class: {'0': {'count': 17, 'n': 100}, '1': {'count': 13, 'n': 100}}
- L3+ stratified pred==true: {'correct_pred': {'L3plus': 21, 'n': 142}, 'wrong_pred': {'L3plus': 9, 'n': 58}}
- gates on issued: {'transport_pass': 39, 'specificity_calibrated': 126, 'minimal': 145, 'seam_pass': 143, 'noise_stable': 111, 'delay_pass_unchanged': 47}
- no-burn thresholds: {'G1_accuracy_ge_0.75': {'value': 0.71, 'threshold': 0.75, 'pass': False}, 'G2_L3plus_rate_ge_0.35': {'value': 0.15, 'threshold': 0.35, 'pass': False}, 'G3_transport_among_issued_ge_0.65': {'value': 0.2689655172413793, 'threshold': 0.65, 'pass': False}, 'G3_issued_count_ge_20': {'value': 145, 'threshold': 20, 'pass': True}, 'G3_issued_fraction_ge_0.50': {'value': 0.725, 'threshold': 0.5, 'pass': True}}
- all thresholds pass: False
- wall seconds: 58.21 (per-case mean 1.15336, median 1.0895000000000001, max 2.919)

### standard_first_fit

- config: `{'lengths': [5, 7, 9, 12, 16, 20, 24, 50, 80, 110, 160, 220, 300], 'budget': 25, 'n_random': 100, 'specificity_threshold': 0.1, 'taper': 2, 'noise_std_fraction': 0.1, 'noise_repeats': 5, 'delay_fraction': 0.1, 'max_changed_fraction': 0.35, 'max_intervals': 1, 'beam_width': 15, 'min_mask_fraction': 0.0, 'selector': 'first_fit', 'candidate_selection': 'gate_blind_length', 'seed': '2026122606+ci', 'explainer': 'beaconxai.explainer.BeaconExplainer', 'target': '1-pred'}`
- cases: 200/200 (complete=True)
- issued: 145/200 = 0.725
- L3+: 21/200 = 0.105
- L4+: 6 (0.03), L5+: 2 (0.01)
- transport among issued: 22/145 = 0.15172413793103448
- specificity among issued: 136/145 = 0.9379310344827586
- failure reasons (all): {'delay_failed': 4, 'full_verified': 2, 'no_working_interval': 55, 'noise_failed': 15, 'non_specific': 1, 'transport_failed': 123}
- failure reasons unissued: {'no_working_interval': 55}
- failure reasons issued: {'delay_failed': 4, 'full_verified': 2, 'noise_failed': 15, 'non_specific': 1, 'transport_failed': 123}
- mask length counts (issued): {'5': 43, '7': 10, '9': 3, '12': 3, '16': 4, '20': 3, '24': 2, '50': 16, '80': 10, '110': 19, '160': 8, '220': 12, '300': 12}
- mask length dist (issued): {'n': 145, 'min': 5, 'max': 300, 'mean': 80.89655172413794, 'median': 50.0}
- confusion matrix rows=true cols=pred: [[81, 19], [39, 61]]
- accuracy: 0.71 (per-class {'0': 0.81, '1': 0.61})
- L3+ by true class: {'0': {'count': 10, 'n': 100}, '1': {'count': 11, 'n': 100}}
- L3+ stratified pred==true: {'correct_pred': {'L3plus': 12, 'n': 142}, 'wrong_pred': {'L3plus': 9, 'n': 58}}
- gates on issued: {'transport_pass': 22, 'specificity_calibrated': 136, 'minimal': 145, 'seam_pass': 135, 'noise_stable': 66, 'delay_pass_unchanged': 47}
- no-burn thresholds: {'G1_accuracy_ge_0.75': {'value': 0.71, 'threshold': 0.75, 'pass': False}, 'G2_L3plus_rate_ge_0.35': {'value': 0.105, 'threshold': 0.35, 'pass': False}, 'G3_transport_among_issued_ge_0.65': {'value': 0.15172413793103448, 'threshold': 0.65, 'pass': False}, 'G3_issued_count_ge_20': {'value': 145, 'threshold': 20, 'pass': True}, 'G3_issued_fraction_ge_0.50': {'value': 0.725, 'threshold': 0.5, 'pass': True}}
- all thresholds pass: False
- wall seconds: 52.43 (per-case mean 1.0415200000000002, median 1.0379999999999998, max 2.007)

## Preflight proposal reference (CC-CARD restricted, read-only)

- L3+: 4/200 = 0.02
- issued: 54/200 = 0.27
- transport among issued: 20/54 = 0.37037037037037035
- specificity among issued: 22/54 = 0.4074074074074074
- L4+: 1, L5+: 0
- failure reasons: {'delay_failed': 1, 'no_working_interval': 146, 'noise_failed': 3, 'non_specific': 16, 'transport_failed': 34}
- mask lengths (issued): {'100': 2, '50': 52}

## Notes

- Standard `beaconxai.explainer.BeaconExplainer` (not ProposalBeaconExplainer).
- Same fold-9 val windows, frozen extra_trees_current12 model, donor bank and fit data as the preflight; only the candidate-mask search/config changed.
- Target = 1 - pred (binary); case seed 2026122606+ci.
- Exploratory diagnostic only: any config choice informed by fold-9 results would require a NEW protocol freeze before a one-shot fold-10 test.
- Fold-10 metadata/signals never read/downloaded; no frozen artifact or `.research` file edited; no commit; no aeon.
