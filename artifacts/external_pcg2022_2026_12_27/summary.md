# PCG / CirCor 2022 TRAIN/val preflight: arch4 working-panel voting

**Outcome:** `TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN`
**No-burn gate:** FAIL (fit/donor/val only; TEST patients blocked, never read).

Exploratory TRAIN/val only; NOT confirmatory; no freeze; no commit.

## Fixed base

- Dataset: CirCor v1.0.3 / PhysioNet Challenge 2022 training, patient-disjoint split manifest SHA-256 `9cb51d4a0866daec9e19ac6984cce9281c433a549e086cf2eb78072a96cea2c2`.
- Preprocessing: 4000->200 Hz polyphase decimation, T=200 (1.0 s) non-overlapping windows, per-window z-score, 5 locations pooled.
- Model `extra_trees_current12` (seed 20261219); gate `pooled_transport_m8_k4_v2` (m=8, k=4, >=2 donor patients).
- arch4 wrapper: working panel 6 nearest target donors >=3/6; seam/delay held-out `pool[6:8]`; pooled m=8/k=4 on `pool[6:14]`; fallback to baseline (2/2, `pool[2:10]`) iff eligible pool <14 or <2 distinct donor patients.
- Caps per class fit/donor/val = 800/200/100; seeds 2026122901/2026122902/2026122903; case seed 2026122906 + ci.

## Pools (windows, T=200, per-window z-score)

- fit: sampled=1600 by_class={'0': 800, '1': 800} available={'0': 32626, '1': 8425} patients_sampled={'0': 372, '1': 112} records_loaded=1827 excluded_format=0 zero_windows=0 unknown_patients_excluded=35
- donor: sampled=400 by_class={'0': 200, '1': 200} available={'0': 11100, '1': 2484} patients_sampled={'0': 109, '1': 28} records_loaded=599 excluded_format=0 zero_windows=0 unknown_patients_excluded=19
- val: sampled=200 by_class={'0': 100, '1': 100} available={'0': 5192, '1': 1111} patients_sampled={'0': 58, '1': 20} records_loaded=287 excluded_format=0 zero_windows=0 unknown_patients_excluded=4

## Val metrics

- val accuracy: 0.5900 (by class: {'0': 0.58, '1': 0.6})
- issued: 177/200 = 0.8850
- L3+^pool: 123/200 = 0.6150
- transport among issued: 132/177 = 0.7458
- specificity among issued: 168/177 = 0.9492
- L4+^pool: 70; L5+^pool: 26 (secondary only)
- failure reasons: {'delay_failed': 44, 'full_verified': 26, 'no_working_interval': 23, 'noise_failed': 52, 'non_specific': 9, 'seam_failed': 1, 'transport_failed': 45}
- mask lengths issued: {'5': 22, '7': 17, '9': 27, '12': 27, '16': 22, '20': 21, '24': 41}
- pooled donor distinct patients: {'4': 1, '5': 3, '6': 21, '7': 53, '8': 99}; min=4
- per-class: {'0': {'n': 100, 'L3plus': 56, 'issued': 85, 'accuracy': 0.58}, '1': {'n': 100, 'L3plus': 67, 'issued': 92, 'accuracy': 0.6}}
- per-location: {'AV': {'n': 40, 'issued': 35, 'L3plus': 27}, 'MV': {'n': 83, 'issued': 76, 'L3plus': 54}, 'PV': {'n': 41, 'issued': 37, 'L3plus': 23}, 'TV': {'n': 36, 'issued': 29, 'L3plus': 19}}
- pred==true strat: {'pred_eq_true': {'n': 118, 'L3plus': 72, 'issued': 105}, 'pred_ne_true': {'n': 82, 'L3plus': 51, 'issued': 72}}
- distinct val patients: 78; top-1-patient share of L3+ hits: 0.04878048780487805
- mean seconds/card: 0.7097149999999999

## Fixed gate-blind margin policy top25 (descriptive; no tuning)

- K=ceil(0.25 n)=50; selected issued=50; hits=28; precision=0.5600; coverage=0.2500; all_K_issued=True; descriptive criterion2 pass=False
- random top25 control: {'n': 200, 'K': 50, 'draws': 200, 'seed': 2026122907, 'scope': 'random subset of all cases (not restricted to issued)', 'all': {'precision_mean': 0.6175, 'precision_p95': 0.7, 'precision_p99': 0.74, 'hits_mean': 30.875, 'hits_max': 39, 'all_K_issued_fraction': 0.0}, 'issued_only': {'n_issued': 177, 'precision_mean': 0.6951999999999999, 'precision_p95': 0.8, 'hits_mean': 34.76}}

## No-burn gate (pre-registered; no tuning)

| condition | value | threshold | pass |
|---|---|---|---|
| G1_val_acc_ge_0.75 | 0.59 | 0.75 | False |
| G2_val_L3plus_ge_0.35 | 0.615 | 0.35 | True |
| G3_transport_issued_ge_0.50 | 0.745763 | 0.5 | True |
| G4_specificity_issued_ge_0.85 | 0.949153 | 0.85 | True |
| G5_issued_count_and_fraction | 177 (0.885) | >=20 and >=0.5 | True |

## Fallback and determinism verification

- fallback cases: 0; issued among fallback: 0; shortage: 0; hybrid shortage total: 0
- pool eligible donors range: [97,103]; distinct records range: [26,73]
- fallback predicate violations: on_sufficient=[] no_fallback_on_insufficient=[]
- fallback vs baseline exact matches: 0/0; mismatches: []
- determinism: {'performed': True, 'case_indices': [0, 3], 'diffs': {'0': [], '3': []}, 'passed': True}

## Controls (descriptive)

- label-permutation fit control val accuracy: 0.61 (seed 2026122911)
- patient-cluster bootstrap: {'draws': 2000, 'seed': 2026122910, 'clusters': 78, 'cluster_ids': ['46579', '46778', '49561', '49574', '49595', '49631', '49641', '49853', '49900', '49966', '49999', '50005', '50089', '50153', '50159', '50164', '50174', '50213', '50225', '50271', '50311', '50391', '50619', '50641', '50644', '50646', '50676', '50731', '50770', '50807', '50829', '51064', '68219', '68222', '68303', '68363', '68432', '68436', '68478', '68545', '68827', '69068', '69106', '69159', '83094', '84687', '84710', '84735', '84750', '84768', '84804', '84854', '84877', '84922', '84935', '84939', '84942', '84970', '84977', '84992', '85046', '85100', '85114', '85127', '85132', '85145', '85151', '85153', '85168', '85172', '85181', '85192', '85226', '85230', '85241', '85269', '85270', '85339'], 'L3plus_rate_ci95': [0.5270672978243022, 0.6941747572815534], 'accuracy_ci95': [0.5123887092266538, 0.6667025862068964], 'fixed_policy_precision_ci95': [0.42857142857142855, 0.6964706873315362], 'prob_theta_ge_0.30': 1.0, 'prob_criterion2_descriptive': 0.0005, 'all_K_issued_fraction': 1.0, 'note': 'patient-cluster bootstrap; descriptive only, coarse for few Present patients'}

## Caveats / disclosure

- Exploratory TRAIN/val only, NOT confirmatory; TEST patients are blocked and were never read/opened; no burn-log row; no freeze; no commit.
- Val arm has 94 patients (90 non-Unknown: 70 Absent, 20 Present); case-level exact binomial ignores patient clustering and is anti-conservative; patient-cluster bootstrap is descriptive and coarse for the ~20 Present patients.
- Patient-level label inherited by all recordings/windows: Present patients may be recorded at non-murmur locations, adding label noise; no location filtering (label-derived) applied.
- 4000->200 Hz decimation + per-window z-score discards >100 Hz and loudness; windows are phase-unaligned, T=200 (1.0 s), non-overlapping; not comparable to paper PCG benchmarks.
- Fixed margin policy top25 is descriptive on val (no tuning, no top-up); arch4 panel/vote/m/k/fallback are frozen from dev bench, no PCG threshold tuning.
- Protocol remains DRAFT; independent Reviewer/Hookkeeper sign-off not recorded; TEST one-shot burn requires lock + human authorization after gate PASS.
