# Q1 validation baselines vs BEACON pooled-v2 cards

**Status:** VALIDATION-ONLY baselines (PTB-XL fold 9 beat, CinC 2017 val beats); **NOT TEST confirmatory**. Fold 10 and CinC TEST split 80-99 were never read/listed/extracted.

- Gate: `pooled_transport_m8_k4_v2` (m=8, k=4, >=2 donor records); same model `extra_trees_current12`, donor bank, config, seeds.
- Baselines use random interval length uniform over grid [4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24] and uniform valid start; no model search.
- (a) splice same working donor (`pool[:2][0]`), same `taper=2`; issued = both working donors flip to target (same working-donor check as BEACON search); single query-donor flip reported separately.
- (b) same random interval distribution, donor uniformly sampled from the target-class donor pool; issued = edit flips query.
- (c) same random interval distribution, interval set to zeros; issued = zero-filled edit flips query.
- Gate audit for every proposed interval mask uses the same `PooledTransportExplainer._audit_selected` working/held-out donors, pooled m=8/k=4 transport, specificity, seam/noise/delay gates.
- Random top-25% = K=ceil(0.25*200)=50 cases uniformly drawn from the 200 BEACON cases, precision on L3+^pool; compared to fixed margin policy (issued margin descending, unissued -inf).

## ptbxl_fold9_beat

- val accuracy: 0.7500; n=200 (NORM/N 100, ABNORMAL/A 100)
- **BEACON pooled-v2**: issued 151/200 (0.7550), L3+^pool 111/200 (0.5550), transport/issued 122/151 (0.8079), specificity/issued 140/151 (0.9272)
  - failure reasons: {'delay_failed': 72, 'full_verified': 10, 'no_working_interval': 49, 'noise_failed': 25, 'non_specific': 11, 'seam_failed': 4, 'transport_failed': 29}

- **a_random_same_length_donor**: issued 23/200 (0.1150), L3+^pool 6/200 (0.0300), transport/issued 19/23 (0.8260869565217391), specificity/issued 7/23 (0.30434782608695654), mask-gate L3+ all 15/200 (0.0750)
  - raw_flip=23/200 (0.1150); gate pass all={'transport_pass': 38, 'specificity_calibrated': 148, 'minimal': 200, 'seam_pass': 187, 'noise_stable': 18, 'delay_pass_unchanged': 29}; failure reasons={'full_verified': 2, 'no_working_interval': 177, 'noise_failed': 2, 'non_specific': 13, 'seam_failed': 2, 'transport_failed': 4}
  - working donor0/1/both flip: 29/36/23
- **b_random_donor_fragment**: issued 46/200 (0.2300), L3+^pool 2/200 (0.0100), transport/issued 19/46 (0.41304347826086957), specificity/issued 16/46 (0.34782608695652173), mask-gate L3+ all 10/200 (0.0500)
  - raw_flip=46/200 (0.2300); gate pass all={'transport_pass': 35, 'specificity_calibrated': 143, 'minimal': 200, 'seam_pass': 191, 'noise_stable': 23, 'delay_pass_unchanged': 37}; failure reasons={'no_working_interval': 154, 'noise_failed': 1, 'non_specific': 17, 'seam_failed': 1, 'transport_failed': 27}
- **c_zero_fill_occlusion**: issued 55/200 (0.2750), L3+^pool 11/200 (0.0550), transport/issued 30/55 (0.5454545454545454), specificity/issued 26/55 (0.4727272727272727), mask-gate L3+ all 14/200 (0.0700)
  - raw_flip=55/200 (0.2750); gate pass all={'transport_pass': 39, 'specificity_calibrated': 148, 'minimal': 200, 'seam_pass': 192, 'noise_stable': 23, 'delay_pass_unchanged': 27}; failure reasons={'delay_failed': 2, 'no_working_interval': 145, 'noise_failed': 7, 'non_specific': 19, 'seam_failed': 2, 'transport_failed': 25}

- **Random top-25% selective precision** (BEACON L3+^pool, K=50): random mean=0.5544 (95% draw interval [0.4400, 0.6800], std=0.0605), P(precision>=0.80)=0.0000; fixed-margin policy=40/50 (0.8000), all_K_issued=True

## cinc2017_val

- val accuracy: 0.5950; n=200 (NORM/N 100, ABNORMAL/A 100)
- **BEACON pooled-v2**: issued 160/200 (0.8000), L3+^pool 96/200 (0.4800), transport/issued 117/160 (0.7312), specificity/issued 136/160 (0.8500)
  - failure reasons: {'delay_failed': 48, 'full_verified': 9, 'no_working_interval': 40, 'noise_failed': 37, 'non_specific': 21, 'seam_failed': 2, 'transport_failed': 43}

- **a_random_same_length_donor**: issued 25/200 (0.1250), L3+^pool 3/200 (0.0150), transport/issued 21/25 (0.84), specificity/issued 4/25 (0.16), mask-gate L3+ all 12/200 (0.0600)
  - raw_flip=25/200 (0.1250); gate pass all={'transport_pass': 46, 'specificity_calibrated': 130, 'minimal': 200, 'seam_pass': 191, 'noise_stable': 58, 'delay_pass_unchanged': 43}; failure reasons={'delay_failed': 2, 'full_verified': 1, 'no_working_interval': 175, 'non_specific': 18, 'transport_failed': 4}
  - working donor0/1/both flip: 41/48/25
- **b_random_donor_fragment**: issued 53/200 (0.2650), L3+^pool 9/200 (0.0450), transport/issued 27/53 (0.5094339622641509), specificity/issued 25/53 (0.4716981132075472), mask-gate L3+ all 16/200 (0.0800)
  - raw_flip=53/200 (0.2650); gate pass all={'transport_pass': 45, 'specificity_calibrated': 131, 'minimal': 200, 'seam_pass': 195, 'noise_stable': 56, 'delay_pass_unchanged': 42}; failure reasons={'delay_failed': 2, 'no_working_interval': 147, 'noise_failed': 7, 'non_specific': 18, 'transport_failed': 26}
- **c_zero_fill_occlusion**: issued 50/200 (0.2500), L3+^pool 9/200 (0.0450), transport/issued 22/50 (0.44), specificity/issued 21/50 (0.42), mask-gate L3+ all 18/200 (0.0900)
  - raw_flip=50/200 (0.2500); gate pass all={'transport_pass': 40, 'specificity_calibrated': 137, 'minimal': 200, 'seam_pass': 190, 'noise_stable': 54, 'delay_pass_unchanged': 45}; failure reasons={'delay_failed': 3, 'full_verified': 1, 'no_working_interval': 150, 'noise_failed': 4, 'non_specific': 13, 'seam_failed': 1, 'transport_failed': 28}

- **Random top-25% selective precision** (BEACON L3+^pool, K=50): random mean=0.4800 (95% draw interval [0.3600, 0.6000], std=0.0614), P(precision>=0.80)=0.0000; fixed-margin policy=35/50 (0.7000), all_K_issued=True

## Verdict (validation only)

- **ptbxl_fold9_beat**: BEACON pooled-v2 L3+^pool=0.555 (issued 0.755, transport/issued 0.808, specificity/issued 0.927); a_random_same_length_donor L3+^pool 6/200=0.030 vs BEACON 111/200=0.555 (delta -0.525 pp); b_random_donor_fragment L3+^pool 2/200=0.010 vs BEACON 111/200=0.555 (delta -0.545 pp); c_zero_fill_occlusion L3+^pool 11/200=0.055 vs BEACON 111/200=0.555 (delta -0.500 pp); random top-25% precision=0.554 vs fixed-margin policy=0.800.
- **cinc2017_val**: BEACON pooled-v2 L3+^pool=0.480 (issued 0.800, transport/issued 0.731, specificity/issued 0.850); a_random_same_length_donor L3+^pool 3/200=0.015 vs BEACON 96/200=0.480 (delta -0.465 pp); b_random_donor_fragment L3+^pool 9/200=0.045 vs BEACON 96/200=0.480 (delta -0.435 pp); c_zero_fill_occlusion L3+^pool 9/200=0.045 vs BEACON 96/200=0.480 (delta -0.435 pp); random top-25% precision=0.480 vs fixed-margin policy=0.700.

## Limitations

- These are validation baselines for Q1, not TEST confirmatory results.
- Baselines use one-shot random proposals with no model search (audit calls
  only), whereas BEACON searches a budget-25 candidate grid; model-call/search
  budgets are therefore unequal by design ("no model search" per request).
- Gate audits apply shared donor-splice gate semantics to every proposed
  interval mask; for zero-fill occlusion the raw zero-fill edit flip is
  reported separately from mask-based pooled transport/specificity.
- PTB-XL fold-9 gate/beat choices and the CinC preflight are exploratory
  selection contexts; no TEST/fold10 artifact was read or written.

These are validation baselines for Q1; they are NOT confirmatory TEST results. No TEST/fold10 artifact was read or written.
