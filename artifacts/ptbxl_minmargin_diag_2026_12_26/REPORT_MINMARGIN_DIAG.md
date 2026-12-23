# Minimum-working-margin wrapper fold-9 diagnostic (EXPLORATORY)

**Status:** exploratory fold-9 diagnostic (selection on fold 9); NOT confirmatory. Fold 10 untouched; folds 1-9 only.

- Generated at unix: 1798058621.3120627
- Selected frozen model: `extra_trees_current12` (sha256 `b44cf1fcf5fb3ac9be0f5e7f3bd28ba8e1a42851e2ee01aa1c04cc4489a2b847`)
- Model accuracy on fold-9 val: 0.71
- Mask band lengths: `[50, 75, 100, 125, 150, 175, 200]` (5-20% of T=1000)
- Case seed: `2026122606+ci`

## Selection rule (gate-blind minimum working margin)

- Standalone artifact-local wrapper `MinMarginExplainer`; `beaconxai/explainer.py` unmodified.
- Same fold-9 val windows, frozen extra_trees_current12 model, donor bank, fit data, target=1-pred, budget 25, n_random 100, specificity_threshold 0.10, max_intervals 1 as standard config A.
- Consensus working set W = nearest-first target-class donors (excluding held-out transport donors pool[2:4]) until >=4 donors and >=2 distinct patient_ids.
- Candidate pool = single-interval band masks flipping W[0] and W[1].
- Selection score over ALL W donors, gate-blind: min target-class margin (minmargin_band5_20) or mean margin minus std (meanstd_band5_20). No held-out donor, specificity, noise, seam or delay outcome used in selection.
- Tie-break: geometry only - shorter total mask length, then lexicographic interval tuple.
- Selected mask alone audited by unchanged standard gate code.
- Stage-gate (exploratory): transport/issued >= 0.50 AND issued >= 0.50 AND specificity/issued >= 0.85.

## Config summaries

### minmargin_band5_20

- config: `{'lengths': [50, 75, 100, 125, 150, 175, 200], 'budget': 25, 'n_random': 100, 'specificity_threshold': 0.1, 'taper': 2, 'noise_std_fraction': 0.1, 'noise_repeats': 5, 'delay_fraction': 0.1, 'max_changed_fraction': 0.35, 'max_intervals': 1, 'beam_width': 15, 'min_mask_fraction': 0.0, 'selector': 'ranked_cal', 'candidate_selection': 'length_balanced', 'min_donors': 4, 'min_records': 2, 'ranking_policy': 'min_margin', 'seed': '2026122606+ci', 'explainer': 'MinMarginExplainer', 'target': '1-pred'}`
- cases: 200/200 (complete=True)
- issued: 129/200 = 0.645
- L3+: 12/200 = 0.06
- L4+: 4 (0.02), L5+: 1 (0.005)
- transport among issued: 45/129 = 0.3488372093023256
- specificity among issued: 64/129 = 0.49612403100775193
- stage-gate: {'checks': {'transport_among_issued_ge_0.50': {'value': 0.3488372093023256, 'threshold': 0.5, 'pass': False}, 'issued_fraction_ge_0.50': {'value': 0.645, 'threshold': 0.5, 'pass': True}, 'specificity_among_issued_ge_0.85': {'value': 0.49612403100775193, 'threshold': 0.85, 'pass': False}}, 'pass': False, 'meaning': 'PASS -> candidate for a NEW frozen protocol (still exploratory; not a confirmatory result)'}
- failure reasons (all): {'delay_failed': 3, 'full_verified': 1, 'no_working_interval': 71, 'noise_failed': 8, 'non_specific': 33, 'transport_failed': 84}
- failure reasons unissued: {'no_working_interval': 71}
- failure reasons issued: {'delay_failed': 3, 'full_verified': 1, 'noise_failed': 8, 'non_specific': 33, 'transport_failed': 84}
- mask length counts (issued): {'50': 8, '75': 9, '100': 9, '125': 17, '150': 23, '175': 26, '200': 37}
- mask length dist (issued): {'n': 129, 'min': 50, 'max': 200, 'mean': 151.1627906976744, 'median': 150.0}
- confusion matrix rows=true cols=pred: [[81, 19], [39, 61]]
- accuracy: 0.71 (per-class {'0': 0.81, '1': 0.61})
- L3+ by true class: {'0': {'count': 6, 'n': 100}, '1': {'count': 6, 'n': 100}}
- L3+ stratified pred==true: {'correct_pred': {'L3plus': 10, 'n': 142}, 'wrong_pred': {'L3plus': 2, 'n': 58}}
- gates on issued: {'transport_pass': 45, 'specificity_calibrated': 64, 'minimal': 129, 'seam_pass': 122, 'noise_stable': 85, 'delay_pass_unchanged': 44}
- wall seconds: 40.33 (per-case mean 1.1926400000000001, median 1.0125, max 3.509)

### meanstd_band5_20

- config: `{'lengths': [50, 75, 100, 125, 150, 175, 200], 'budget': 25, 'n_random': 100, 'specificity_threshold': 0.1, 'taper': 2, 'noise_std_fraction': 0.1, 'noise_repeats': 5, 'delay_fraction': 0.1, 'max_changed_fraction': 0.35, 'max_intervals': 1, 'beam_width': 15, 'min_mask_fraction': 0.0, 'selector': 'ranked_cal', 'candidate_selection': 'length_balanced', 'min_donors': 4, 'min_records': 2, 'ranking_policy': 'mean_minus_std', 'seed': '2026122606+ci', 'explainer': 'MinMarginExplainer', 'target': '1-pred'}`
- cases: 200/200 (complete=True)
- issued: 129/200 = 0.645
- L3+: 12/200 = 0.06
- L4+: 5 (0.025), L5+: 1 (0.005)
- transport among issued: 47/129 = 0.3643410852713178
- specificity among issued: 62/129 = 0.4806201550387597
- stage-gate: {'checks': {'transport_among_issued_ge_0.50': {'value': 0.3643410852713178, 'threshold': 0.5, 'pass': False}, 'issued_fraction_ge_0.50': {'value': 0.645, 'threshold': 0.5, 'pass': True}, 'specificity_among_issued_ge_0.85': {'value': 0.4806201550387597, 'threshold': 0.85, 'pass': False}}, 'pass': False, 'meaning': 'PASS -> candidate for a NEW frozen protocol (still exploratory; not a confirmatory result)'}
- failure reasons (all): {'delay_failed': 4, 'full_verified': 1, 'no_working_interval': 71, 'noise_failed': 7, 'non_specific': 35, 'transport_failed': 82}
- failure reasons unissued: {'no_working_interval': 71}
- failure reasons issued: {'delay_failed': 4, 'full_verified': 1, 'noise_failed': 7, 'non_specific': 35, 'transport_failed': 82}
- mask length counts (issued): {'50': 8, '75': 6, '100': 9, '125': 15, '150': 21, '175': 24, '200': 46}
- mask length dist (issued): {'n': 129, 'min': 50, 'max': 200, 'mean': 156.3953488372093, 'median': 175.0}
- confusion matrix rows=true cols=pred: [[81, 19], [39, 61]]
- accuracy: 0.71 (per-class {'0': 0.81, '1': 0.61})
- L3+ by true class: {'0': {'count': 7, 'n': 100}, '1': {'count': 5, 'n': 100}}
- L3+ stratified pred==true: {'correct_pred': {'L3plus': 10, 'n': 142}, 'wrong_pred': {'L3plus': 2, 'n': 58}}
- gates on issued: {'transport_pass': 47, 'specificity_calibrated': 62, 'minimal': 129, 'seam_pass': 124, 'noise_stable': 83, 'delay_pass_unchanged': 42}
- wall seconds: 35.38 (per-case mean 1.047015, median 0.885, max 3.267)

## Baseline reference (read-only): standard_ranked_cal (config A)

- issued: 145/200 = 0.725
- L3+: 30/200 = 0.15
- L4+: 24, L5+: 6
- transport among issued: 39/145 = 0.2689655172413793
- specificity among issued: 126/145 = 0.8689655172413793
- failure reasons: {'delay_failed': 18, 'full_verified': 6, 'no_working_interval': 55, 'noise_failed': 5, 'non_specific': 9, 'seam_failed': 1, 'transport_failed': 106}
- mask lengths (issued): {'5': 5, '7': 4, '9': 4, '12': 3, '16': 3, '20': 2, '24': 8, '50': 11, '80': 8, '110': 24, '160': 19, '220': 17, '300': 37}

## Notes

- Exploratory diagnostic only: any config choice informed by fold-9 results would require a NEW protocol freeze before a one-shot fold-10 test.
- Fold-10 metadata/signals never read/downloaded; no frozen artifact or `.research` file edited; no commit; no aeon.
