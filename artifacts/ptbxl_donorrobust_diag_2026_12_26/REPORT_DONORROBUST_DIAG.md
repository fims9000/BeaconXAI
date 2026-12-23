# Donor-consensus wrapper fold-9 diagnostic (EXPLORATORY)

**Status:** exploratory fold-9 diagnostic (selection on fold 9); NOT confirmatory. Fold 10 untouched; folds 1-9 only.

- Generated at unix: 1798058270.6687253
- Selected frozen model: `extra_trees_current12` (sha256 `b44cf1fcf5fb3ac9be0f5e7f3bd28ba8e1a42851e2ee01aa1c04cc4489a2b847`)
- Model accuracy on fold-9 val: 0.71
- Full lengths: `[5, 7, 9, 12, 16, 20, 24, 50, 80, 110, 160, 220, 300]`
- Case seed: `2026122606+ci`

## Selection rule (gate-blind donor consensus)

- Same fold-9 val windows, frozen model, donor bank, fit data, lengths 5..300, budget 25, n_random 100 as standard config A.
- Candidate pool identical to standard `working_success`: masks flipping both standard working donors pool[0], pool[1].
- Fixed consensus subset W = [pool[0], pool[1]] + pool[4:4+(K-2)] with K=8, target-class donors only, explicitly disjoint from held-out transport donors pool[2:4].
- Score = number of W donors flipped (pred==target) by the mask. No margins, gate outcomes, random controls, noise, seam or delay used for selection. Tie-break: shorter total length, then lexicographic interval tuple.
- Selected mask alone is audited by unchanged standard gate code (held-out transport, specificity, seam/range, noise, delay).

## Config summaries

### donor_consensus_k8

- config: `{'lengths': [5, 7, 9, 12, 16, 20, 24, 50, 80, 110, 160, 220, 300], 'budget': 25, 'n_random': 100, 'specificity_threshold': 0.1, 'taper': 2, 'noise_std_fraction': 0.1, 'noise_repeats': 5, 'delay_fraction': 0.1, 'max_changed_fraction': 0.35, 'max_intervals': 1, 'beam_width': 15, 'min_mask_fraction': 0.0, 'selector': 'ranked_cal', 'candidate_selection': 'length_balanced', 'consensus_k': 8, 'consensus_policy': 'flip_count_then_geometry', 'seed': '2026122606+ci', 'explainer': 'DonorConsensusExplainer', 'target': '1-pred'}`
- cases: 200/200 (complete=True)
- issued: 145/200 = 0.725
- L3+: 38/200 = 0.19
- L4+: 15 (0.075), L5+: 6 (0.03)
- transport among issued: 50/145 = 0.3448275862068966
- specificity among issued: 104/145 = 0.7172413793103448
- failure reasons (all): {'delay_failed': 9, 'full_verified': 6, 'no_working_interval': 55, 'noise_failed': 23, 'non_specific': 12, 'transport_failed': 95}
- failure reasons unissued: {'no_working_interval': 55}
- failure reasons issued: {'delay_failed': 9, 'full_verified': 6, 'noise_failed': 23, 'non_specific': 12, 'transport_failed': 95}
- mask length counts (issued): {'5': 33, '7': 8, '9': 1, '12': 1, '20': 1, '24': 1, '50': 4, '80': 9, '110': 8, '160': 15, '220': 27, '300': 37}
- mask length dist (issued): {'n': 145, 'min': 5, 'max': 300, 'mean': 148.4551724137931, 'median': 160.0}
- confusion matrix rows=true cols=pred: [[81, 19], [39, 61]]
- accuracy: 0.71 (per-class {'0': 0.81, '1': 0.61})
- L3+ by true class: {'0': {'count': 22, 'n': 100}, '1': {'count': 16, 'n': 100}}
- L3+ stratified pred==true: {'correct_pred': {'L3plus': 21, 'n': 142}, 'wrong_pred': {'L3plus': 17, 'n': 58}}
- gates on issued: {'transport_pass': 50, 'specificity_calibrated': 104, 'minimal': 145, 'seam_pass': 141, 'noise_stable': 72, 'delay_pass_unchanged': 48}
- no-burn thresholds: {'G1_accuracy_ge_0.75': {'value': 0.71, 'threshold': 0.75, 'pass': False}, 'G2_L3plus_rate_ge_0.35': {'value': 0.19, 'threshold': 0.35, 'pass': False}, 'G3_transport_among_issued_ge_0.65': {'value': 0.3448275862068966, 'threshold': 0.65, 'pass': False}, 'G3_issued_count_ge_20': {'value': 145, 'threshold': 20, 'pass': True}, 'G3_issued_fraction_ge_0.50': {'value': 0.725, 'threshold': 0.5, 'pass': True}}
- all thresholds pass: False
- wall seconds: 54.32 (per-case mean 1.6014499999999998, median 1.2770000000000001, max 5.963)

## Baseline reference (read-only): standard_ranked_cal

- issued: 145/200 = 0.725
- L3+: 30/200 = 0.15
- L4+: 24, L5+: 6
- transport among issued: 39/145 = 0.2689655172413793
- specificity among issued: 126/145 = 0.8689655172413793
- failure reasons: {'delay_failed': 18, 'full_verified': 6, 'no_working_interval': 55, 'noise_failed': 5, 'non_specific': 9, 'seam_failed': 1, 'transport_failed': 106}
- mask lengths (issued): {'5': 5, '7': 4, '9': 4, '12': 3, '16': 3, '20': 2, '24': 8, '50': 11, '80': 8, '110': 24, '160': 19, '220': 17, '300': 37}

## Notes

- Standalone artifact-local wrapper `DonorConsensusExplainer`; `beaconxai/explainer.py` unmodified.
- Exploratory diagnostic only: any config choice informed by fold-9 results would require a NEW protocol freeze before a one-shot fold-10 test.
- Fold-10 metadata/signals never read/downloaded; no frozen artifact or `.research` file edited; no commit; no aeon.
