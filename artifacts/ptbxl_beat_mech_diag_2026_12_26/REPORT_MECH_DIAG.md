# PTB-XL beat-level mechanical selection diagnostic (EXPLORATORY)

**Status:** exploratory fold-9 diagnostic (selection on fold 9); NOT confirmatory. Fold 10 untouched; folds 1-9 only.

- Generated at unix: 1798095997.0475569
- Model: `extra_trees_current12`; fold-9 val acc = 0.75 (unchanged; threshold 0.70).
- Beat windows: T=80 (0.8 s at 100 Hz), Lead II, fold-9 val = 200 beats (100/class), same as beat diagnostic.
- Donor bank: same 1000 donor beats (500/class); base working 2 nearest correct target donors; held-out 2 next nearest correct target donors (same as baseline).
- Consensus working donors: >=4 correct target-class donors from >=2 distinct donor records, disjoint from held-out donor indices; fixed before ranking. Values observed: donors=[4], records=[3, 4].
- Config kept: lengths `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, n_random 100, specificity_threshold 0.10, taper 2, noise 0.10/5, delay 0.10, max_changed_fraction 0.35, max_intervals 1, selector `ranked_cal` / candidate_selection `length_balanced` (config unchanged; custom selection replaces selector choice).
- Candidate pool for wrappers: ALL working-success masks (both base working donors flip to target; lengths 4..24; single interval). Selected mask audited with the unmodified parent gate definitions.
- A `consensus_A`: rank by consensus flip count; tie shorter, then lexicographic; no gate outcomes/post-edit terms.
- B `consensus_specificity_B`: score = consensus flip count - 8.0 * random_proxy_flip_rate; 20 random same-length intervals on query (own interval excluded; RNG seed offset 50000, disjoint from gate seeds), base 2 working donors, both-must-flip; model calls only; tie shorter, then lexicographic.

## Results

| metric | baseline | A consensus | B robust |
|---|---|---|---|
| val accuracy | 0.75 | 0.75 | 0.75 |
| issued count | 151 | 151 | 151 |
| issued fraction | 0.755 | 0.755 | 0.755 |
| L3+ count | 57 | 53 | 51 |
| L3+ rate | 0.285 | 0.265 | 0.255 |
| L4+ count | 44 | 19 | 17 |
| L5+ count | 5 | 3 | 4 |
| transport (issued count) | 67 | 64 | 64 |
| transport (issued rate) | 0.44370860927152317 | 0.423841059602649 | 0.423841059602649 |
| specificity (issued count) | 140 | 119 | 122 |
| specificity (issued rate) | 0.9271523178807947 | 0.7880794701986755 | 0.8079470198675497 |

## Failure reasons (all cases)

- baseline: `{'delay_failed': 39, 'full_verified': 5, 'no_working_interval': 49, 'noise_failed': 11, 'non_specific': 10, 'seam_failed': 2, 'transport_failed': 84}`
- A consensus: `{'delay_failed': 16, 'full_verified': 3, 'no_working_interval': 49, 'noise_failed': 25, 'non_specific': 11, 'seam_failed': 9, 'transport_failed': 87}`
- B robust: `{'delay_failed': 13, 'full_verified': 4, 'no_working_interval': 49, 'noise_failed': 24, 'non_specific': 13, 'seam_failed': 10, 'transport_failed': 87}`

## Levels (0..5)

- baseline: `{'0': 49, '1': 84, '2': 10, '3': 13, '4': 39, '5': 5}`
- A consensus: `{'0': 49, '1': 87, '2': 11, '3': 34, '4': 16, '5': 3}`
- B robust: `{'0': 49, '1': 87, '2': 13, '3': 34, '4': 13, '5': 4}`

## Gates on issued

- baseline: `{'transport_pass': 67, 'specificity_calibrated': 140, 'minimal': 151, 'seam_pass': 146, 'noise_stable': 114, 'delay_pass_unchanged': 31}`
- A consensus: `{'transport_pass': 64, 'specificity_calibrated': 119, 'minimal': 151, 'seam_pass': 134, 'noise_stable': 56, 'delay_pass_unchanged': 33}`
- B robust: `{'transport_pass': 64, 'specificity_calibrated': 122, 'minimal': 151, 'seam_pass': 133, 'noise_stable': 63, 'delay_pass_unchanged': 27}`

## Mask lengths (issued)

- baseline: counts=`{'4': 10, '5': 6, '6': 9, '7': 8, '9': 28, '12': 12, '13': 12, '16': 10, '18': 12, '20': 17, '24': 27}`
- A consensus: counts=`{'4': 40, '5': 21, '6': 9, '7': 5, '9': 14, '12': 16, '13': 8, '16': 8, '18': 5, '20': 11, '24': 14}`
- B robust: counts=`{'4': 29, '5': 25, '6': 13, '7': 7, '9': 15, '12': 10, '13': 13, '16': 8, '18': 5, '20': 14, '24': 12}`

## Selection diagnostics

- A consensus: selection_diagnostics=`{'consensus_flip_count_issued_dist': {'2': 5, '3': 24, '4': 122}, 'consensus_flip_count_issued_mean': 3.774834437086093, 'consensus_n_donors_values': [4], 'consensus_n_records_values': [3, 4], 'random_proxy_flip_rate_issued_mean': None, 'random_proxy_flip_rate_issued_median': None, 'random_proxy_zero_fraction_issued': None}`; seconds_per_case=`{'mean': 0.4385550000000001, 'median': 0.514, 'max': 0.657}`; wall_seconds=22.05
- B robust: selection_diagnostics=`{'consensus_flip_count_issued_dist': {'2': 5, '3': 34, '4': 112}, 'consensus_flip_count_issued_mean': 3.7086092715231787, 'consensus_n_donors_values': [4], 'consensus_n_records_values': [3, 4], 'random_proxy_flip_rate_issued_mean': 0.028145695364238412, 'random_proxy_flip_rate_issued_median': 0.0, 'random_proxy_zero_fraction_issued': 0.6754966887417219}`; seconds_per_case=`{'mean': 0.591155, 'median': 0.7004999999999999, 'max': 0.958}`; wall_seconds=29.83

## Per-case changes vs baseline

- A consensus: `{'same_interval_count': 17, 'changed_interval_count': 134, 'L3plus_gained_vs_baseline': 15, 'L3plus_lost_vs_baseline': 19, 'transport_gained_vs_baseline': 18, 'transport_lost_vs_baseline': 21, 'specificity_gained_vs_baseline': 0, 'specificity_lost_vs_baseline': 21, 'both_L3plus_count': 38}`
- B robust: `{'same_interval_count': 16, 'changed_interval_count': 135, 'L3plus_gained_vs_baseline': 12, 'L3plus_lost_vs_baseline': 18, 'transport_gained_vs_baseline': 14, 'transport_lost_vs_baseline': 17, 'specificity_gained_vs_baseline': 0, 'specificity_lost_vs_baseline': 18, 'both_L3plus_count': 39}`

## Notes

- Exploratory fold-9 diagnostic only; any config/selection choice informed by fold 9 needs a NEW protocol freeze before a one-shot fold-10 test.
- Fold-10 metadata/signals never read/downloaded/listed; no frozen artifact or `.research` file edited; `beaconxai/explainer.py` untouched; no commit; no aeon.
- Writes only into artifacts/ptbxl_beat_mech_diag_2026_12_26/.
