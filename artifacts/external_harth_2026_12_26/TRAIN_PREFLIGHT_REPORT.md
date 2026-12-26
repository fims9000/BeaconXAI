# HARTH TRAIN-only preflight report

**Outcome:** `TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN`
**No-burn gate:** FAIL (fit/donor/val only; TEST subjects S012,S024,S025,S026 and windows.npz never opened/read).

- Model: `extra_trees_current12`; gate `pooled_transport_m8_k4_v2` (m=8, k=4, >=2 donor subjects)
- Source: HF mirror `imics-lab-txst/harth` commit `18d13fc1da2103492454d3f3b5cab443c4c23699`; 18 allowed per-subject Parquet files, 163688492 bytes; SHA-256 verified against HF `x-linked-etag`; TEST files accessed: 0; windows.npz accessed: False
- Frozen split manifest: `10359d6c5d39d1136052d216040cfa364a94246ae70756c9c0458ef9723a8b08`; protocol draft SHA-256: `cee364c5b692b8d861021057b19328677bd7357bf92757ac827c3acd0e01043f`
- Schema: exact A1 columns verified for all 18 allowed files; required activity names verified; T=100, C=6, 50 Hz; windows.json rate/length/seconds confirmed; source zip SHA matches F2

## Gate conditions (pre-registered; no-burn)

| condition | value | threshold | pass |
|---|---|---|---|
| G1_val_acc_ge_0.75 | 0.98 | 0.75 | True |
| G2_val_L3plus_ge_0.35 | 0.095 | 0.35 | False |
| G3_transport_issued_ge_0.50 | 0.605263 | 0.5 | True |
| G4_specificity_issued_ge_0.85 | 0.868421 | 0.85 | True |
| G5_issued_count_and_fraction | 38 (0.19) | >=20 and >=0.5 | False |

## Pools (windows, T=100, per-window per-channel z-score)

- fit: sampled=1600 by_class={'0': 800, '1': 800} available={'0': 20918, '1': 6506} subjects_sampled=12 subjects_by_class={'0': ['S006', 'S010', 'S014', 'S015', 'S016', 'S018', 'S019', 'S020', 'S021', 'S023', 'S027', 'S029'], '1': ['S006', 'S010', 'S014', 'S015', 'S016', 'S018', 'S019', 'S020', 'S021', 'S023', 'S027', 'S029']} exclusions={'other_activity_rows': 819950, 'empty_activity_rows': 0, 'remainder_rows_dropped': 102410, 'windows_excluded_nonfinite': 0, 'windows_excluded_flatline': 48}
- donor: sampled=400 by_class={'0': 200, '1': 200} available={'0': 6315, '1': 1999} subjects_sampled=4 subjects_by_class={'0': ['S008', 'S009', 'S013', 'S028'], '1': ['S008', 'S009', 'S013', 'S028']} exclusions={'other_activity_rows': 245828, 'empty_activity_rows': 0, 'remainder_rows_dropped': 30480, 'windows_excluded_nonfinite': 0, 'windows_excluded_flatline': 0}
- val: sampled=200 by_class={'0': 100, '1': 100} available={'0': 4341, '1': 993} subjects_sampled=2 subjects_by_class={'0': ['S017', 'S022'], '1': ['S017', 'S022']} exclusions={'other_activity_rows': 146098, 'empty_activity_rows': 0, 'remainder_rows_dropped': 24713, 'windows_excluded_nonfinite': 0, 'windows_excluded_flatline': 0}

## Val metrics (T=100, standard config)

- val accuracy: 0.9800 (by class: {'0': 0.96, '1': 1.0})
- issued: 38/200 = 0.1900
- L3+^pool: 19/200 = 0.0950
- transport among issued: 23/38 = 0.6053
- specificity among issued: 33/38 = 0.8684
- L4+^pool: 17; L5+^pool: 4 (secondary only)
- failure reasons: {'delay_failed': 13, 'full_verified': 4, 'no_working_interval': 162, 'noise_failed': 2, 'non_specific': 4, 'transport_failed': 15}
- mask lengths issued: {'5': 2, '7': 1, '9': 4, '12': 3, '16': 7, '20': 7, '24': 14}
- pooled donor distinct subjects: {'2': 31, '3': 5, '4': 2}; min=2
- per-class: {'0': {'n': 100, 'L3plus': 6, 'issued': 10, 'accuracy': 0.96}, '1': {'n': 100, 'L3plus': 13, 'issued': 28, 'accuracy': 1.0}}
- pred==true strat: {'pred_eq_true': {'n': 196, 'L3plus': 17, 'issued': 35}, 'pred_ne_true': {'n': 4, 'L3plus': 2, 'issued': 3}}
- per-subject: {'S017': {'n': 85, 'issued': 16, 'L3plus': 8, 'transport': 10, 'specificity': 13, 'pred_eq_true': 82}, 'S022': {'n': 115, 'issued': 22, 'L3plus': 11, 'transport': 13, 'specificity': 20, 'pred_eq_true': 114}}
- top-1-subject share of L3+ hits: 0.5789473684210527

## Fixed gate-blind policy (descriptive on val; no tuning)

- K=ceil(0.25 n)=50; selected issued=38; hits=19; precision=0.3800; coverage=0.1900; all_K_issued=False; descriptive criterion2 pass=False
- random top-25% control: {'n': 200, 'K': 50, 'draws': 10000, 'seed': 2026122707, 'scope': 'random subset of all cases (not restricted to issued)', 'precision_mean': 0.094778, 'precision_p95': 0.16, 'precision_p99': 0.18, 'hits_mean': 4.7389, 'hits_max': 11, 'all_K_issued_fraction': 0.0}

## Descriptive controls

- label-permutation fit control val accuracy: 0.52 (seed 2026122711)
- subject-clustered bootstrap: {'draws': 2000, 'seed': 2026122710, 'clusters': 2, 'cluster_ids': ['S017', 'S022'], 'L3plus_rate_ci95': [0.09411764705882353, 0.09565217391304348], 'accuracy_ci95': [0.9647058823529412, 0.991304347826087], 'note': 'coarse with only 2 val subject clusters; descriptive only'}

## Timings (seconds)

- {'verify_source_s': 5.57, 'pools_s': 1.65, 'model_fit_s': 0.22, 'val_cards_s': 53.77, 'label_permutation_s': 0.28, 'total_s': 61.67}

## Blockers / not done / disclosure

- Protocol remains DRAFT; no human approval / FROZEN status yet; no git commit made.
- TEST subjects S012,S024,S025,S026 and windows.npz were never downloaded, opened, parsed, or scored; TEST remains unread/unburned; no burn-log row created.
- TEST runner not implemented/executed; one-shot burn requires lock + human authorization after gate PASS.
- Source is third-party HF mirror conversion at pinned commit; file SHA-256 verified against HF x-linked-etag and schema/rows checked for the 18 allowed files only; all rows were not independently recomputed against the official UCI zip.
- Windows are non-overlapping 100-row blocks from continuous rows; this deliberately differs from the mirror's pre-segmented windows.npz/2 s majority-vote windows and from the original 1 s har paper; results are not a reproduction of mirror benchmark numbers.
- S006 10 ms timestamp anomaly is disclosed, windowed by row count; median time diffs per subject reported in pools stats.
- Static Sitting/Standing windows may be amplified sensor noise after per-window z-score; pre-z std quantiles reported in pool stats.
- Val has only 2 subject clusters and TEST has only 4; exact binomial and case-level criteria ignore clustering and are anti-conservative; subject-clustered bootstrap is coarse.
- LOCK_MANIFEST_DRAFT.json is a draft; independent Reviewer/Hookkeeper sign-off not yet recorded; no TEST open authorized by this report.
