# Gate-blind prospective triage audit — TRAIN-only summary (24 Dec 2026)

Status: **exploratory, post-hoc-choice, TRAIN-only audit of already-saved artifacts**. `protocol.md` was written before scoring; `report.json` holds all per-unit/per-fold numbers; `analyze_prospective_triage_audit.py` is the deterministic runner (seed 20261224). **No TEST array was read (`official_test_arrays_read: false`), `aeon` was never imported, no dataset was loaded, no existing repository file was modified, no commit, no VERIFIED claim, no submission decision.** Only 42 clean TRAIN blocks (7 datasets, 60 cards each) and 24 saved TRAIN dev feature files (8 datasets) were scored. The dev suite overlaps in origin with some block datasets (MTW/Bone) and is not an independent external replication.

## 1. Headline (all four pre-specified rules evaluated)

1. **H1a circularity gap — NOT confirmed on the primary test.** Primary contrast `H4_decomp_T_W − PV4_rankavg` in top-25% L3 precision on the 42 clean blocks (LOSO): **Δ = -0.0032** (unit-bootstrap 95% CI [-0.038, +0.033]; dataset-cluster 95% CI [-0.059, +0.046]; fraction of blocks with positive Δ = 0.38). The CI includes 0 and Δ < 0.10, so the rule rejects. 42-block WG: Δ = +0.0111 [-0.059, +0.075]. Dev suite: LOSO **+0.106** [+0.059, +0.165], WG **+0.112** [+0.063, +0.165] — a dev-only gap, not replicated on the 42 blocks. The family contrast (mean of H4/SC6/W minus mean of PV4/V2_rankavg_mean/V2_logistic_L4) is small/inconsistent: 42b LOSO +0.024 [+0.010, +0.047], 42b WG +0.023 [-0.003, +0.061], dev LOSO −0.009 [-0.026, +0.009], dev WG −0.014 [-0.030, +0.005]; `W_single` alone is much worse than PV4 on dev (−0.121/−0.107). **L4+ secondary contrast is consistently positive** for H4−PV4: 42b +0.089 [+0.041, +0.143] LOSO / +0.092 [+0.044, +0.143] WG; dev +0.184 / +0.185 (CIs exclude 0). The circularity signal is therefore concentrated in L4+ (and dev L3+ for H4/SC6), not in 42-block L3+ selective precision.
2. **H1b prospective feasibility — no viable gate-blind prospect.** No gate-blind score (PV4, V2_rankavg_mean, V2_logistic_L4) reaches LODO L3 precision ≥ 0.80 at coverage ≥ 0.25 on ≥ 6/8 dev datasets (primary all-eligible-files criterion; sleep has 0 eligible files so the eligible dataset denominator is 7). Best gate-blind LODO: `V2_logistic_L4` passes **15/24 files (15/22 eligible)** with mean LODO L3 precision **0.745**, but only **3/7** eligible datasets pass all-eligible-files and **3/7** pass within-dataset both-mode. PV4: 8/24 files, 1/7 datasets, mean L3 0.672; V2_rankavg_mean: 12/24 files, 1/7, 0.725. Gate-conditioned reference also fails the same LODO criterion (H4 13/24 files, 1/7 datasets, mean L3 0.719; SC6 14/24 files, 3/7, 0.732), so LODO transfer is weak across the board.
3. **H1c split-CRC stress test — exchangeability + vacuity failure.** At α=0.20, no score/mode/domain has realized risk ≤ α on ≥90% of held-out folds under the pre-specified ratio rule `(E+1)/(S+1) ≤ α` (empty folds count as failures). The fraction of folds with risk ≤ α is **0.03–0.21 on 42 blocks** and **0.03–0.43 on dev**; empty-fold fractions are 0.38–0.94 (blocks 0.63–0.94, dev 0.25–0.92); vacuous coverage (<25%) adds 0.02–0.17; among non-empty folds the violation rate is **0.31–0.72** (blocks 0.44–0.61 non-random; dev 0.31–0.44 non-random; random 0.71–0.72 blocks / 0.64–0.67 dev). Pooled realized conditional risk at α=0.20 is **0.20–0.31** for non-random scores on blocks (0.23–0.31) and dev (0.20–0.29), versus α=0.20. The marginal-CRC reference (`(E+1)/(n+1) ≤ α`) buys coverage (~0.28 blocks, ~0.47–0.52 dev) but violates conditional risk badly (violation rate 0.60–0.78; pooled risk 0.30–0.43), showing the gap between controlling expected selected loss and conditional selective risk. α=0.10 is more vacuous; α=0.30 still has fold risk≤α rates 0.06–0.27 (blocks) / 0.29–0.48 (dev) and pooled risk 0.25–0.38 (above α on blocks, near α on dev).
4. **H1d class-conditional risk–coverage — large disparities; Mondrian check is vacuous.** At matched top-25% coverage, within-dataset max class precision gaps among classes with ≥10 selected are large (LOSO: dev PV4 max 0.701, H4 0.646, V2_rankavg_mean 0.574, V2_logistic_L4 0.437, random 0.804; 42 blocks PV4 max 0.400, H4 0.678, SC6 0.700, V2_rankavg_mean 0.576, V2_logistic_L4 0.675, random 0.356). Example (dev, PV4, LOSO): Flood1 class 0 20 selected / precision 0.30 vs class 1 40 / 0.82; Flood2 class 0 11 / 0.18 vs class 1 34 / 0.88; Flood3 class 0 8 / 0.38 vs class 1 37 / 0.84; Bone classes 0/1/2: 3/0.00, 20/0.25, 7/0.43. **Mechanical H1d rule fires in 2/6 dev cells** (PV4 WG gap 0.846→0.018; V2_rankavg_mean WG 0.705→0.257; coverage 26.1%/27.9%), but **substantively not feasible**: Mondrian calibration at per-class n deselects whole classes (dev marginal zero-selected class-cell fraction 0.36–0.40 vs Mondrian 0.52–0.56; e.g. PV4 WG Mondrian leaves Flood1/2/3 and AsphaltRegularity each with only one active class selected). H1d substantive result: **not feasible at this n**.

## 2. Score overview (within-dataset cross-fit, top-25% coverage)

`pass` = L3 precision ≥ 0.80 and coverage ≥ 0.25. Dev per-file k = ceil(0.25n); blocks k=15. PV4/H4/SC6/V2 numbers reproduce `preverification_policy_v2_2026_12_23` exactly on the shared harness.

| Score | Family | 42b both-mode pass (/42, elig /21) | 42b mean L3 LOSO/WG | Dev both-mode pass (/24, elig /22) | Dev mean L3 LOSO/WG | Dev mean L4 LOSO/WG |
|---|---|---|---|---|---|---|
| H4_decomp_T_W | GC | 14/42, 12/21 | 0.567/0.570 | 14/24, 14/22 | 0.787/0.779 | 0.759/0.751 |
| SC6_rankavg | GC | 8/42, 8/21 | 0.510/0.505 | 15/24, 15/22 | 0.762/0.753 | 0.698/0.692 |
| W_single | GC | 9/42, 6/21 | 0.575/0.575 | 4/24, 4/22 | 0.560/0.560 | 0.541/0.541 |
| PV4_rankavg | GB | 12/42, 12/21 | 0.570/0.559 | 9/24, 9/22 | 0.681/0.667 | 0.575/0.566 |
| V2_rankavg_mean | GB | 12/42, 12/21 | 0.544/0.543 | 12/24, 12/22 | 0.716/0.725 | 0.615/0.628 |
| V2_logistic_L4 | GB | 3/42, 3/21 | 0.463/0.479 | 12/24, 12/22 | 0.738/0.743 | 0.652/0.656 |
| Random_geometry_matched | random | 0/42, 0/21 | 0.440/0.440 | 1/24, 1/22 | 0.521/0.521 | 0.444/0.444 |

## 3. Circularity gap Δ at matched top-25% coverage (L3 precision unless noted)

Paired per-unit difference (mean over units); 95% CI = dataset-cluster bootstrap (2000 draws). Positive = gate-conditioned score higher than comparator.

| Domain | Mode | Contrast | Δ mean | cluster 95% CI | frac units >0 |
|---|---|---|---|---|---|
| blocks | loso | H4_decomp_T_W − PV4_rankavg | -0.0032 | [-0.059, +0.046] | 0.38 |
| blocks | wg | H4_decomp_T_W − PV4_rankavg | +0.0111 | [-0.059, +0.075] | 0.38 |
| dev | loso | H4_decomp_T_W − PV4_rankavg | +0.1060 | [+0.059, +0.165] | 0.71 |
| dev | wg | H4_decomp_T_W − PV4_rankavg | +0.1115 | [+0.063, +0.165] | 0.71 |
| blocks | loso | SC6_rankavg − PV4_rankavg | -0.0603 | [-0.152, +0.011] | 0.24 |
| blocks | loso | W_single − PV4_rankavg | +0.0048 | [-0.027, +0.041] | 0.38 |
| blocks | loso | H4_decomp_T_W − V2_rankavg_mean | +0.0222 | [-0.030, +0.057] | 0.43 |
| blocks | loso | H4_decomp_T_W − V2_logistic_L4 | +0.1032 | [+0.032, +0.183] | 0.67 |
| blocks | loso | mean(GC) − mean(GB) | +0.0243 | [+0.010, +0.047] | 0.55 |
| blocks | wg | mean(GC) − mean(GB) | +0.0228 | [-0.003, +0.061] | 0.57 |
| dev | loso | SC6_rankavg − PV4_rankavg | +0.0806 | [+0.016, +0.147] | 0.62 |
| dev | loso | W_single − PV4_rankavg | -0.1208 | [-0.205, -0.029] | 0.21 |
| dev | loso | H4_decomp_T_W − V2_rankavg_mean | +0.0713 | [+0.029, +0.125] | 0.71 |
| dev | loso | H4_decomp_T_W − V2_logistic_L4 | +0.0487 | [+0.013, +0.087] | 0.62 |
| dev | loso | mean(GC) − mean(GB) | -0.0088 | [-0.026, +0.009] | 0.54 |
| dev | wg | mean(GC) − mean(GB) | -0.0141 | [-0.030, +0.005] | 0.42 |
| blocks | loso | H4_decomp_T_W − PV4_rankavg (L4+) | +0.0889 | [+0.041, +0.143] | 0.64 |
| blocks | wg | H4_decomp_T_W − PV4_rankavg (L4+) | +0.0921 | [+0.044, +0.143] | 0.64 |
| dev | loso | H4_decomp_T_W − PV4_rankavg (L4+) | +0.1841 | [+0.148, +0.229] | 0.96 |
| dev | wg | H4_decomp_T_W − PV4_rankavg (L4+) | +0.1854 | [+0.159, +0.225] | 1.00 |
| blocks | loso | H4_decomp_T_W − random | +0.1271 | [+0.062, +0.193] | 0.81 |
| blocks | loso | PV4_rankavg − random | +0.1303 | [+0.066, +0.204] | 0.79 |
| dev | loso | H4_decomp_T_W − random | +0.2663 | [+0.213, +0.318] | 0.92 |
| dev | loso | PV4_rankavg − random | +0.1603 | [+0.101, +0.200] | 0.83 |

H1a rule check: primary Δ ≥ 0.10 with paired 95% CI excluding 0 → **false** (Δ=-0.0032, cluster CI [-0.059, +0.046]; CI includes 0 = True). Dev L3+ gap is real on those files (Δ≈+0.11, CI excludes 0) but does not replicate on the 42 clean blocks; L4+ gap is positive on both domains/modes (secondary, not the pre-specified H1a endpoint).

## 4. Leave-one-dataset-out (LODO) transfer

Fit ECDF/logistic on pooled issued rows of the other datasets; top-k per held-out block/file. Dataset primary pass = all eligible files pass L3 (dev: 22 eligible files across 7 datasets with eligible files; sleep has no eligible file). The threshold in H1b is ≥6/8 datasets.

| Score | Family | Dev LODO files pass (/24, elig /22) | Dev LODO mean L3/L4 | Primary datasets passed | Majority datasets passed | Within both-mode datasets passed | 42b LODO pass (/42, elig /21) | 42b LODO mean L3 |
|---|---|---|---|---|---|---|---|---|
| H4_decomp_T_W | GC | 13/24, 13/22 | 0.719/0.694 | 1/7 (middle_phalanx_tw) | 5 | 2 | 11/42, 11/21 | 0.594 |
| SC6_rankavg | GC | 14/24, 14/22 | 0.732/0.657 | 3/7 (flood_modeling2_disc, flood_modeling3_disc, middle_phalanx_tw) | 5 | 3 | 8/42, 8/21 | 0.525 |
| W_single | GC | 4/24, 4/22 | 0.560/0.541 | 0/7 (none) | 1 | 0 | 9/42, 6/21 | 0.575 |
| PV4_rankavg | GB | 8/24, 8/22 | 0.672/0.567 | 1/7 (middle_phalanx_tw) | 2 | 1 | 12/42, 12/21 | 0.546 |
| V2_rankavg_mean | GB | 12/24, 12/22 | 0.725/0.625 | 1/7 (middle_phalanx_tw) | 5 | 1 | 12/42, 12/21 | 0.519 |
| V2_logistic_L4 | GB | 15/24, 15/22 | 0.745/0.652 | 3/7 (flood_modeling2_disc, flood_modeling3_disc, middle_phalanx_tw) | 5 | 3 | 10/42, 10/21 | 0.525 |
| Random_geometry_matched | random | 1/24, 1/22 | 0.521/0.444 | 0/7 (none) | 0 | 0 | 0/42, 0/21 | 0.440 |

H1b conclusion: **no_viable_gate_blind_prospect** (gate-blind viable scores: none). Best gate-blind LODO file pass is V2_logistic_L4 (15/24) and best LODO mean L3 is 0.745, but dataset-level all-eligible-files pass is only 3/7 (Flood2, Flood3, MTW) and within-dataset both-mode is 3/7 — below the ≥6 threshold. Gate-conditioned H4/SC6 also fail (1/7 and 3/7).

## 5. Split-CRC stress test (α = 0.10 / 0.20 / 0.30)

Pre-specified ratio rule `(E+1)/(S+1) ≤ α` calibrated on inner-OOF outer-train issued rows; empty folds count as failures for the ≥90% criterion. Table below is **α = 0.20**; all α values are in `report.json`.

| Domain | Mode | Score | Fold risk≤α (all folds) | Violation rate (non-empty) | Empty folds | Vacuous cov<25% | Mean fold cov | Pooled risk | Unit ok rate |
|---|---|---|---|---|---|---|---|---|---|
| blocks | loso | H4_decomp_T_W | 0.148 | 0.483 | 0.714 | 0.110 | 0.086 | 0.258 | 0.071 |
| blocks | loso | SC6_rankavg | 0.110 | 0.439 | 0.805 | 0.067 | 0.060 | 0.257 | 0.048 |
| blocks | loso | W_single | 0.067 | 0.548 | 0.852 | 0.038 | 0.051 | 0.312 | 0.071 |
| blocks | loso | PV4_rankavg | 0.110 | 0.566 | 0.748 | 0.076 | 0.086 | 0.269 | 0.095 |
| blocks | loso | V2_rankavg_mean | 0.133 | 0.472 | 0.748 | 0.124 | 0.079 | 0.253 | 0.071 |
| blocks | loso | V2_logistic_L4 | 0.033 | 0.611 | 0.914 | 0.019 | 0.032 | 0.300 | 0.024 |
| blocks | loso | Random_geometry_matched | 0.018 | 0.713 | 0.937 | 0.036 | 0.014 | 0.541 | 0.095 |
| blocks | wg | H4_decomp_T_W | 0.205 | 0.449 | 0.629 | 0.157 | 0.103 | 0.236 | 0.119 |
| blocks | wg | SC6_rankavg | 0.100 | 0.533 | 0.786 | 0.067 | 0.068 | 0.314 | 0.071 |
| blocks | wg | W_single | 0.062 | 0.536 | 0.867 | 0.038 | 0.052 | 0.265 | 0.048 |
| blocks | wg | PV4_rankavg | 0.157 | 0.441 | 0.719 | 0.038 | 0.105 | 0.227 | 0.167 |
| blocks | wg | V2_rankavg_mean | 0.133 | 0.491 | 0.738 | 0.076 | 0.087 | 0.259 | 0.119 |
| blocks | wg | V2_logistic_L4 | 0.090 | 0.486 | 0.824 | 0.057 | 0.062 | 0.287 | 0.071 |
| blocks | wg | Random_geometry_matched | 0.016 | 0.722 | 0.941 | 0.031 | 0.013 | 0.588 | 0.048 |
| dev | loso | H4_decomp_T_W | 0.425 | 0.311 | 0.383 | 0.092 | 0.270 | 0.208 | 0.250 |
| dev | loso | SC6_rankavg | 0.425 | 0.320 | 0.375 | 0.108 | 0.265 | 0.200 | 0.333 |
| dev | loso | W_single | 0.033 | 0.600 | 0.917 | 0.000 | 0.063 | 0.287 | 0.042 |
| dev | loso | PV4_rankavg | 0.242 | 0.442 | 0.567 | 0.100 | 0.197 | 0.242 | 0.125 |
| dev | loso | V2_rankavg_mean | 0.375 | 0.392 | 0.383 | 0.167 | 0.254 | 0.223 | 0.208 |
| dev | loso | V2_logistic_L4 | 0.308 | 0.393 | 0.492 | 0.067 | 0.231 | 0.203 | 0.333 |
| dev | loso | Random_geometry_matched | 0.039 | 0.671 | 0.880 | 0.051 | 0.046 | 0.367 | 0.167 |
| dev | wg | H4_decomp_T_W | 0.367 | 0.362 | 0.425 | 0.083 | 0.255 | 0.199 | 0.375 |
| dev | wg | SC6_rankavg | 0.367 | 0.405 | 0.383 | 0.158 | 0.249 | 0.206 | 0.333 |
| dev | wg | W_single | 0.058 | 0.417 | 0.900 | 0.000 | 0.066 | 0.205 | 0.083 |
| dev | wg | PV4_rankavg | 0.242 | 0.431 | 0.575 | 0.125 | 0.183 | 0.212 | 0.208 |
| dev | wg | V2_rankavg_mean | 0.342 | 0.397 | 0.433 | 0.067 | 0.245 | 0.200 | 0.375 |
| dev | wg | V2_logistic_L4 | 0.258 | 0.436 | 0.542 | 0.067 | 0.226 | 0.199 | 0.333 |
| dev | wg | Random_geometry_matched | 0.042 | 0.644 | 0.883 | 0.055 | 0.040 | 0.303 | 0.250 |

Condensed α=0.10 and α=0.30 (ratio rule), non-random key scores (full table in `report.json`):

| α | Domain/mode | Score | Fold risk≤α | Violation (non-empty) | Empty | Mean cov | Pooled risk |
|---|---|---|---|---|---|---|---|
| 0.10 | blocks/loso | H4_decomp_T_W | 0.029 | 0.600 | 0.929 | 0.013 | 0.273 |
| 0.10 | blocks/loso | PV4_rankavg | 0.024 | 0.667 | 0.929 | 0.021 | 0.259 |
| 0.10 | blocks/loso | V2_rankavg_mean | 0.038 | 0.529 | 0.919 | 0.022 | 0.218 |
| 0.10 | blocks/loso | V2_logistic_L4 | 0.005 | 0.500 | 0.990 | 0.005 | 0.083 |
| 0.10 | blocks/loso | Random_geometry_matched | 0.000 | 0.773 | 0.998 | 0.000 | 0.574 |
| 0.10 | blocks/wg | H4_decomp_T_W | 0.048 | 0.412 | 0.919 | 0.022 | 0.164 |
| 0.10 | blocks/wg | PV4_rankavg | 0.048 | 0.375 | 0.924 | 0.022 | 0.164 |
| 0.10 | blocks/wg | V2_rankavg_mean | 0.033 | 0.462 | 0.938 | 0.021 | 0.212 |
| 0.10 | blocks/wg | V2_logistic_L4 | 0.019 | 0.333 | 0.971 | 0.007 | 0.118 |
| 0.10 | blocks/wg | Random_geometry_matched | 0.000 | 0.972 | 0.997 | 0.001 | 0.789 |
| 0.10 | dev/loso | H4_decomp_T_W | 0.192 | 0.425 | 0.667 | 0.125 | 0.157 |
| 0.10 | dev/loso | PV4_rankavg | 0.058 | 0.611 | 0.850 | 0.080 | 0.194 |
| 0.10 | dev/loso | V2_rankavg_mean | 0.150 | 0.333 | 0.775 | 0.091 | 0.182 |
| 0.10 | dev/loso | V2_logistic_L4 | 0.058 | 0.650 | 0.833 | 0.080 | 0.215 |
| 0.10 | dev/loso | Random_geometry_matched | 0.004 | 0.684 | 0.987 | 0.003 | 0.348 |
| 0.10 | dev/wg | H4_decomp_T_W | 0.200 | 0.467 | 0.625 | 0.136 | 0.130 |
| 0.10 | dev/wg | PV4_rankavg | 0.058 | 0.611 | 0.850 | 0.066 | 0.126 |
| 0.10 | dev/wg | V2_rankavg_mean | 0.117 | 0.533 | 0.750 | 0.094 | 0.137 |
| 0.10 | dev/wg | V2_logistic_L4 | 0.092 | 0.450 | 0.833 | 0.073 | 0.109 |
| 0.10 | dev/wg | Random_geometry_matched | 0.004 | 0.606 | 0.989 | 0.002 | 0.295 |
| 0.30 | blocks/loso | H4_decomp_T_W | 0.224 | 0.484 | 0.567 | 0.161 | 0.336 |
| 0.30 | blocks/loso | PV4_rankavg | 0.176 | 0.532 | 0.624 | 0.165 | 0.305 |
| 0.30 | blocks/loso | V2_rankavg_mean | 0.186 | 0.500 | 0.629 | 0.163 | 0.324 |
| 0.30 | blocks/loso | V2_logistic_L4 | 0.062 | 0.711 | 0.786 | 0.094 | 0.381 |
| 0.30 | blocks/loso | Random_geometry_matched | 0.055 | 0.710 | 0.811 | 0.060 | 0.498 |
| 0.30 | blocks/wg | H4_decomp_T_W | 0.267 | 0.440 | 0.524 | 0.177 | 0.315 |
| 0.30 | blocks/wg | PV4_rankavg | 0.210 | 0.488 | 0.590 | 0.167 | 0.326 |
| 0.30 | blocks/wg | V2_rankavg_mean | 0.181 | 0.519 | 0.624 | 0.168 | 0.333 |
| 0.30 | blocks/wg | V2_logistic_L4 | 0.157 | 0.468 | 0.705 | 0.126 | 0.311 |
| 0.30 | blocks/wg | Random_geometry_matched | 0.058 | 0.658 | 0.831 | 0.054 | 0.471 |
| 0.30 | dev/loso | H4_decomp_T_W | 0.442 | 0.411 | 0.250 | 0.383 | 0.272 |
| 0.30 | dev/loso | PV4_rankavg | 0.367 | 0.429 | 0.358 | 0.342 | 0.290 |
| 0.30 | dev/loso | V2_rankavg_mean | 0.450 | 0.386 | 0.267 | 0.394 | 0.286 |
| 0.30 | dev/loso | V2_logistic_L4 | 0.483 | 0.318 | 0.292 | 0.360 | 0.253 |
| 0.30 | dev/loso | Random_geometry_matched | 0.118 | 0.587 | 0.714 | 0.150 | 0.317 |
| 0.30 | dev/wg | H4_decomp_T_W | 0.417 | 0.438 | 0.258 | 0.380 | 0.274 |
| 0.30 | dev/wg | PV4_rankavg | 0.292 | 0.545 | 0.358 | 0.340 | 0.311 |
| 0.30 | dev/wg | V2_rankavg_mean | 0.375 | 0.483 | 0.275 | 0.386 | 0.297 |
| 0.30 | dev/wg | V2_logistic_L4 | 0.417 | 0.383 | 0.325 | 0.352 | 0.260 |
| 0.30 | dev/wg | Random_geometry_matched | 0.122 | 0.569 | 0.718 | 0.141 | 0.310 |

H1c conclusion: **exchangeability_and_vacuity_failure** (supported keys: none). The failure has two parts: (i) the ratio-corrected rule is largely **vacuous at this n** (most folds find no feasible threshold, coverage collapses), and (ii) whenever it does select, the nominal conditional-risk bound is violated on a large fraction of folds and in pooled risk. The exact marginal-CRC reference (E+1)/(n+1) preserves coverage but violates conditional risk on 60–78% of non-empty folds (pooled risk 0.30–0.43), confirming that non-exchangeability (shared seeds/windows/donors/datasets) plus conditional-vs-marginal mismatch break the guarantee.

## 6. Class-conditional risk–coverage and Mondrian check

Primary class = `true_class`; within each dataset at matched top-25% coverage, gap = max−min L3 precision across classes with ≥10 selected cards (classes with fewer selected are not eligible for the gap). Classes never pool across datasets.

| Score | 42b LOSO mean/max gap (#ds) | 42b WG mean/max gap (#ds) | Dev LOSO mean/max gap (#ds) | Dev WG mean/max gap (#ds) |
|---|---|---|---|---|
| H4_decomp_T_W | 0.267/0.678 (5) | 0.268/0.678 (5) | 0.263/0.646 (3) | 0.240/0.583 (3) |
| SC6_rankavg | 0.273/0.700 (6) | 0.279/0.747 (6) | 0.245/0.646 (3) | 0.245/0.625 (3) |
| W_single | 0.203/0.281 (6) | 0.203/0.281 (6) | 0.485/0.905 (6) | 0.485/0.905 (6) |
| PV4_rankavg | 0.211/0.400 (6) | 0.167/0.333 (6) | 0.339/0.701 (4) | 0.345/0.671 (4) |
| V2_rankavg_mean | 0.247/0.576 (6) | 0.261/0.583 (6) | 0.230/0.574 (3) | 0.249/0.655 (3) |
| V2_logistic_L4 | 0.221/0.675 (7) | 0.165/0.525 (7) | 0.233/0.437 (3) | 0.217/0.312 (3) |
| Random_geometry_matched | 0.193/0.356 (5) | 0.193/0.356 (5) | 0.465/0.804 (6) | 0.465/0.804 (6) |

Per-class examples at q=0.25 (LOSO; selected / L3 precision):

- dev / PV4_rankavg / flood_modeling1_disc: c0:20/0.30, c1:40/0.82
- dev / PV4_rankavg / flood_modeling2_disc: c1:34/0.88, c0:11/0.18
- dev / PV4_rankavg / flood_modeling3_disc: c0:8/0.38, c1:37/0.84
- dev / PV4_rankavg / bone_prob_age_group: c0:3/0.00, c1:20/0.25, c2:7/0.43
- dev / PV4_rankavg / asphalt_regularity_uni: c0:59/0.85, c1:1/0.00
- blocks / PV4_rankavg / proximal_phalanx_tw: c0:40/0.62, c1:13/0.62, c2:14/0.79, c3:12/0.58, c4:4/0.00, c5:7/0.14
- blocks / PV4_rankavg / semg_hand_subject_ch2: c0:58/0.33, c1:10/0.60, c2:5/0.20, c3:7/0.00, c4:10/0.20
- blocks / PV4_rankavg / middle_phalanx_outline_correct: c0:61/0.39, c1:29/0.31

Secondary class variables at top-25% (predicted_class / target_class; full per-class tables and gaps in `report.json`) show similar disparity. Dev LOSO max dataset gaps for predicted_class: PV4 0.941, H4 0.756, V2_rankavg_mean 0.534, V2_logistic_L4 0.343; target_class: PV4 0.941, H4 0.756, V2_rankavg_mean 0.534, V2_logistic_L4 0.551. Per-unit (block/file) true_class gaps among classes with ≥5 selected (q=0.25, in `report.json`): dev PV4 LOSO feasible in 9/24 files (mean gap 0.286, max 0.732) vs V2_logistic_L4 5/24 (0.208/0.389); 42 blocks PV4 LOSO feasible in 18/42 blocks (mean 0.201, max 0.571), H4 19/42 (0.227/0.600).
Risk–coverage grid q={0.10, 0.25, 0.50} is in `report.json` (`class_conditional.results`). Gap is larger at q=0.50 and not assessable at q=0.10 in most datasets because too few cards are selected per class (feasible-gap datasets collapse to 1 for dev PV4 LOSO at q=0.10).

### Mondrian (per-class CRC) check at α=0.20 (dev)

| Score | Mode | Marginal cov | Marginal max gap | Mondrian cov | Mondrian max gap | Gap reduction | Zero-selected class-cell fraction (marg → mond) | Mechanical rule | Substantive feasible |
|---|---|---|---|---|---|---|---|---|---|
| H4_decomp_T_W | loso | 0.317 | 0.853 | 0.295 | 0.762 | 0.107 | 0.360 → 0.560 | False | False |
| H4_decomp_T_W | wg | 0.302 | 0.755 | 0.282 | 0.581 | 0.230 | 0.360 → 0.520 | False | False |
| PV4_rankavg | loso | 0.256 | 0.867 | 0.283 | 0.750 | 0.135 | 0.360 → 0.560 | False | False |
| PV4_rankavg | wg | 0.244 | 0.846 | 0.261 | 0.018 | 0.979 | 0.360 → 0.560 | True | False |
| V2_rankavg_mean | loso | 0.304 | 0.840 | 0.305 | 0.867 | -0.031 | 0.360 → 0.520 | False | False |
| V2_rankavg_mean | wg | 0.297 | 0.705 | 0.279 | 0.257 | 0.635 | 0.400 → 0.560 | True | False |

H1d conclusion: **mechanical_rule_fires_but_vacuous_class_deselection** (mechanical supported: ['PV4_rankavg|wg', 'V2_rankavg_mean|wg']; substantively supported: none). Per-class n (~2–15) makes Mondrian thresholds either empty or class-selective: the nominal gap reduction in the two mechanical WG cells arises because minority classes receive zero selection, not because precision is equalized while retaining coverage. At this n a class-conditional guarantee is not feasible; the disparity itself is the reportable result.

## 7. Decision summary (pre-specified rules)

| Rule | Pre-specified decision rule | Outcome |
|---|---|---|
| H1a circularity | primary Δ(H4−PV4, L3, 42b, LOSO) ≥ 0.10 and paired 95% CI excludes 0 | **not confirmed** (Δ=-0.0032, CI includes 0); dev-only L3 gap +0.11; L4+ gap +0.089…+0.185 across domains |
| H1b prospective feasibility | gate-blind LODO L3≥0.80@cov≥0.25 on ≥6/8 dev datasets in both modes | **no_viable_gate_blind_prospect**; best gate-blind dataset pass 3/7 (V2_logistic_L4), file pass 15/24 |
| H1c conformal | realized risk ≤ α on ≥90% of held-out folds at α=0.20 | **exchangeability_and_vacuity_failure**; fold risk≤α ≤0.43 (dev) / ≤0.21 (blocks), high vacuity + violations |
| H1d class-conditional | gap reduced ≥50% without coverage <25% | **mechanical_rule_fires_but_vacuous_class_deselection**; 2/6 mechanical WG cells, 0/6 substantive due to class deselection |

## 8. Caveats, limits, and what is NOT claimed

- Exploratory/post-hoc: feature partition, scores and rules were pre-specified for this run but informed by prior TRAIN diagnostics; no confirmatory status.
- Residual target-selection circularity: every saved row comes from explain_best_target(selection='working'), which ranks targets using (issued, W, target_probability_after, target_probability_before, -target_class); 'gate-blind' is feature-level only and does not imply independence from target selection.
- Small n: 60-card blocks, ~40-50 issued cards; dev files 60-120 rows; per-class n is 2-15; top-k pass events are discrete (k=15/23/30).
- Non-exchangeability: rows share seeds, windows, donors and dataset/model origins; split-CRC is a stress test/assumption audit, not a distribution-free guarantee; the ratio rule is a pre-specified conservative operationalisation, not an exact theorem for conditional risk.
- Dev overlaps with 42-block origins for some datasets (MTW/Bone) and is not an independent external replication; all saved artifacts are TRAIN-only.
- No NEW data, no TEST opened, no aeon import, no existing file modified, no VERIFIED claim, no submission decision.
- The dev suite was read for context and is partly the same origin as the 42 blocks for MTW/Bone; both are TRAIN-only saved artifacts. This is a post-hoc audit, not a prospective trial.
- Class labels are dataset-specific and small; class-conditional gaps are descriptive and partly driven by class base rates and small selected counts, not causal fairness estimates.
- The CRC ratio rule and its +1 correction are a conservative pre-specified operationalisation; the exact CRC paper's monotone marginal-loss form is reported only as a secondary reference. Neither gives a valid guarantee here because rows are not exchangeable.
- No claim of the form ‘first’, ‘nobody has studied’, or ‘verified’ is made. The audit is compatible with existing counterfactual-XAI selective-prediction literature and imports no unverified citations.

## 9. Files and reproduction

- `protocol.md` — pre-specified partition, scores, endpoints, decision rules (written before scoring).
- `analyze_prospective_triage_audit.py` — deterministic read-only runner (seed 20261224; reads only saved `official_test_arrays_read: false` JSONs via `analyze_v3.load_clean_blocks` / the v2 dev list).
- `report.json` — full per-unit metrics, fold CRC details, LODO, contrasts with bootstrap CIs, class-conditional tables, Mondrian checks, decision summary.
- `summary.md` — this file; `run.log` — run output.
- Runtime ~17 s on CPU; no `aeon`/dataset/TEST access; no existing file modified; no commit.
