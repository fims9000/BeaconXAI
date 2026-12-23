# Strictly pre-verification selective policy v2 — exploratory TRAIN-only summary (23 Dec 2026)

Deliverables in this directory: `protocol.md` (written before any new scoring;
10 pre-specified scores + comparator definitions + dev suite), `report.json`
(full per-block / per-file / per-dataset / cross-file results), `run_policy_v2.py`
(reproducible runner), `summary.md` (this file). **No official TEST was read,
`aeon` was never imported, no dataset was loaded, and no existing repository
file was modified or committed.** Only saved TRAIN-only feature JSONs with
`official_test_arrays_read: false` were read (42 clean blocks + 24 dev files /
8 datasets).

## 1. Headline answer

**No strictly pre-verification score beats H4 (or SC6) on multi-dataset dev or
L4+, and none improves the 42-block eligible pass rate above PV4's 12/21.**
However, **several pre-verification scores clearly beat PV4 on the multi-dataset
dev suite and on dev L4+ precision**; the gains are real but modest and
dataset-dependent.

- **Best balanced replacement for PV4: `V2_rankavg_mean` = PV4 +
  `cand_margin_mean` (+).** Ties PV4 on 42-block eligible both-mode pass
  (12/21 = 57.1%, the same 12 blocks), and improves dev: **12/24 files pass
  (vs PV4 9/24)**, mean L3 **0.716 / 0.725** (LOSO/WG) vs PV4 0.681 / 0.667,
  mean L4 **0.615 / 0.628** vs 0.575 / 0.566, dev L4 pass **7/24** vs 3/24.
  It does **not** improve 42-block mean L3 (0.544 / 0.543 vs 0.570 / 0.559)
  or 42-block L4 (seed-set eligible L4 pass 0/21 vs PV4 1/21).
- **Best dev pass count: `V2_rankavg_donormin` = PV4 + `donor_p_target_work_min` (+).**
  **14/24 dev files pass (14/22 eligible = 63.6%), tying H4's 14/24**, but
  mean L3 0.710 / 0.712 and mean L4 0.606 are well below H4 (0.787 / 0.779;
  0.759), and 42-block eligible pass drops to 8/21 (38.1%).
- **Best dev mean precision / worst-case: `V2_logistic_L4` (L2 logistic on 9
  pre-verification features, trained on training-fold L4+ labels).** Dev mean
  L3 **0.738 / 0.743**, mean L4 **0.652 / 0.656**, dev L4 pass **7/24**,
  best eligible-file worst-case L3 precision **0.47**, and it passes all files
  in 3/8 datasets (MTW, Flood2, Flood3, matching SC6). **But** 42-block eligible
  pass is only 3/21 (14.3%) — the per-60-card-block logistic is unstable.
  `V2_logistic_L3` gives dev mean L3 0.729 / 0.722, L4 0.634, 11/24 pass, but
  42-block eligible 8/21.
- **H4 remains the reference ceiling** (uses `W` + after/selected features):
  42-block 14/42 and 12/21 eligible, mean L4 0.408; dev 14/24 pass, mean L3
  0.787 / 0.779, L4 0.759 / 0.751, L4 pass 13/24, cross-file L4 15/23.
  **SC6** has the highest dev L3 pass count (15/24, 15/22 eligible = 68.2%) and
  dev L4 pass 11/24. No pre-verification score reaches those L4 numbers.

## 2. All 14 pre-specified/comparator scores

42 blocks: both-mode `top25_pooled` (k=15) pass (L3 precision >= 0.80, coverage
>= 0.25). Dev: 24 files, per-file cross-fit, k = ceil(0.25*n) (30/23/15).
Dev "pass" = both LOSO and WG modes pass L3 >= 0.80.

| Score | 42b both L3 | 42b elig (/21) | 42b mean L3 L/W | 42b L4 elig | 42b mean L4 L/W | Dev L3 pass (/24) | Dev elig (/22) | Dev mean L3 L/W | Dev L4 pass (/24) | Dev mean L4 L/W | Dev elig worst L3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **V2_rankavg_mean** | 12/42 | **12/21 (57.1%)** | 0.544/0.543 | 0/21 | 0.311/0.310 | **12/24** | **12/22** | **0.716/0.725** | **7/24** | **0.615/0.628** | 0.20 |
| V2_rankavg_donormin | 8/42 | 8/21 (38.1%) | 0.549/0.549 | 0/21 | 0.310/0.306 | **14/24** | **14/22** | 0.710/0.712 | 6/24 | 0.606/0.606 | 0.27 |
| V2_rankavg_bank | 11/42 | 11/21 (52.4%) | 0.568/0.567 | 0/21 | 0.314/0.314 | 6/24 | 6/22 | 0.594/0.598 | 2/24 | 0.506/0.513 | 0.33 |
| V2_rankavg_prob | 10/42 | 10/21 (47.6%) | 0.541/0.551 | 0/21 | 0.324/0.319 | 7/24 | 7/22 | 0.629/0.619 | 2/24 | 0.540/0.536 | 0.20 |
| V2_rankavg_search | 7/42 | 6/21 (28.6%) | 0.529/0.529 | 0/21 | 0.281/0.281 | 8/24 | 8/22 | 0.624/0.622 | 3/24 | 0.559/0.561 | 0.27 |
| V2_rankavg_margins | 11/42 | 11/21 (52.4%) | 0.554/0.552 | 0/21 | 0.313/0.308 | 8/24 | 8/22 | 0.679/0.678 | 3/24 | 0.576/0.570 | 0.20 |
| V2_rankavg_distwork | 10/42 | 9/21 (42.9%) | 0.540/0.549 | 0/21 | 0.298/0.316 | 6/24 | 6/22 | 0.622/0.606 | 2/24 | 0.533/0.520 | 0.27 |
| V2_rankavg_broad | 9/42 | 9/21 (42.9%) | 0.533/0.544 | 0/21 | 0.300/0.297 | 7/24 | 7/22 | 0.611/0.606 | 2/24 | 0.529/0.534 | 0.20 |
| V2_logistic_L3 | 8/42 | 8/21 (38.1%) | 0.500/0.486 | 0/21 | 0.265/0.257 | 11/24 | 11/22 | 0.729/0.722 | 6/24 | 0.634/0.634 | 0.40 |
| **V2_logistic_L4** | 3/42 | 3/21 (14.3%) | 0.463/0.479 | 0/21 | 0.238/0.256 | 12/24 | 12/22 | **0.738/0.743** | 7/24 | **0.652/0.656** | **0.47** |
| *PV4 (baseline)* | 12/42 | 12/21 (57.1%) | 0.570/0.559 | 1/21 | 0.319/0.306 | 9/24 | 9/22 | 0.681/0.667 | 3/24 | 0.575/0.566 | 0.33 |
| *H4 (W + after)* | 14/42 | 12/21 (57.1%) | 0.567/0.570 | 3/21 | 0.408/0.398 | 14/24 | 14/22 | 0.787/0.779 | 13/24 | 0.759/0.751 | 0.33 |
| *SC6 (after/geom)* | 8/42 | 8/21 (38.1%) | 0.510/0.505 | 0/21 | 0.327/0.317 | 15/24 | 15/22 | 0.762/0.753 | 11/24 | 0.698/0.692 | 0.27 |
| *W (gate composite)* | 9/42 | 6/21 (28.6%) | 0.575/0.575 | 3/21 | 0.465/0.465 | 4/24 | 4/22 | 0.560/0.560 | 4/24 | 0.541/0.541 | 0.20 |

Dev worst-case includes the two intentionally kept low-base-rate stress files
(bone ET L3 21.7%, sleep L3 20.0%), which every policy fails; the last column is
worst L3 precision across the 22 eligible files only.

### Comparator reproduction sanity check (PV4 reference)

Recomputed PV4 matches the 22 Dec TRAIN-only references on the same ET files
under this per-file harness: MTW **84/90**; Flood1 ET **33/45 = 73.3%**;
Flood3 ET **34/45 = 75.6%**; AsphaltRegularity ET **40/45 LOSO / 38/45 WG**;
H4 MTW **89/90**. The dev gain of `V2_rankavg_mean` is not only pass-count
noise: on those ET-only sums it gives MTW **85/90 LOSO, 86/90 WG**, Flood1 ET
**38/45 (84.4%) LOSO / 36/45 WG**, Flood3 ET **37/45 (82.2%) both**, while
AsphaltRegularity ET is **37/45 LOSO / 38/45 WG** (slightly lower LOSO, tied
WG vs PV4). H4/SC6 remain higher on L4+ and on most mean-precision comparisons.

## 3. Per-dataset / seed-set dev pass rate and worst-case

Cells are `both-mode pass files / eligible files` with `(worst L3 precision
across those files)`; Bone has only 1 eligible file (logreg); Sleep has 0
eligible files and is excluded from this table (all policies fail both-mode L3 pass; best single-mode precision is 6/15 = 40%, LOSO <= 4/15).

| Dataset (eligible files) | V2_mean | V2_donormin | V2_logistic_L4 | PV4 | H4 | SC6 |
|---|---|---|---|---|---|---|
| middle_phalanx_tw (3) | 3/3 (0.90) | 3/3 (0.83) | 3/3 (0.83) | 3/3 (0.83) | 3/3 (0.97) | 3/3 (0.90) |
| bone_prob_age_group (1) | 0/1 (0.20) | 0/1 (0.33) | 0/1 (0.53) | 0/1 (0.33) | 0/1 (0.33) | 0/1 (0.27) |
| flood_modeling1_disc (4) | 2/4 (0.40) | 3/4 (0.27) | 2/4 (0.60) | 1/4 (0.40) | 2/4 (0.40) | 3/4 (0.40) |
| flood_modeling2_disc (3) | 2/3 (0.60) | 2/3 (0.67) | 3/3 (0.80) | 1/3 (0.47) | 3/3 (0.87) | 3/3 (0.87) |
| flood_modeling3_disc (3) | 2/3 (0.73) | 2/3 (0.73) | 3/3 (0.80) | 0/3 (0.67) | 2/3 (0.73) | 3/3 (0.80) |
| asphalt_regularity_uni (4) | 2/4 (0.60) | 3/4 (0.60) | 1/4 (0.47) | 3/4 (0.67) | 3/4 (0.67) | 2/4 (0.67) |
| asphalt_pavement_type_uni (4) | 1/4 (0.48) | 1/4 (0.52) | 0/4 (0.47) | 1/4 (0.52) | 1/4 (0.57) | 1/4 (0.52) |

- Datasets where **all** eligible files pass in both modes: `V2_logistic_L4`
  and SC6 = 3/8 (MTW, Flood2, Flood3); H4 = 2/8; `V2_rankavg_mean` /
  `V2_rankavg_donormin` / PV4 = 1/8 (MTW only).
- **AsphaltPavement remains the hardest** (1/4 pass for PV4/H4/SC6/V2_mean/
  V2_donormin; 0/4 for V2_logistic_L4/L3; best new score is `V2_rankavg_search`
  2/4 but it collapses on Flood1/2/3). No candidate reliably fixes the Asphalt
  regime that PV4 failed on real TEST (12/20 = 60%).
- Cross-file leave-one-file-out (secondary; 23 files, Sleep excluded) confirms:
  `V2_logistic_L4` 15/23 L3 pass, **13/23 L4 pass**, mean L3 0.760, L4 0.699;
  `V2_logistic_L3` 15/23 L3, 8/23 L4; `V2_rankavg_donormin` 14/23 L3, 7/23 L4;
  `V2_rankavg_mean` 13/23 L3, 6/23 L4; PV4 9/23 L3, 3/23 L4; H4 15/23 L3,
  15/23 L4; SC6 14/23 L3, 9/23 L4. Logistic models gain when trained on more
  pooled rows; per-file cross-fit (the stricter primary metric) is much harder.

## 4. Does anything beat PV4 / H4 on L4+?

- **vs PV4 (dev): yes, modestly.** 4 of 10 new scores (`V2_rankavg_mean`,
  `V2_rankavg_donormin`, `V2_logistic_L3`, `V2_logistic_L4`) improve dev L3
  pass count (12–14 vs 9/24), dev mean L3, dev L4 mean (0.606–0.656 vs
  0.575/0.566), dev L4 pass (6–7 vs 3/24) and worst eligible L3 (0.20–0.47 vs
  0.33 for logistic variants). Best dev L4 mean is `V2_logistic_L4` at
  0.652/0.656 (+0.077/+0.090 over PV4).
- **vs PV4 (42 blocks): no.** `V2_rankavg_mean` ties eligible pass 12/21 (same
  12 blocks) but mean L3 is slightly lower and eligible L4 pass is 0/21 vs
  PV4 1/21 (`computers__logreg_flat`). All new scores are 0/21 eligible L4 pass
  on the 42 blocks; PV4 has 1, H4 and W have 3.
- **vs H4: no.** On dev, H4 mean L4 is 0.759/0.751 (best new 0.652/0.656),
  L4 pass 13/24 (best new 7/24), mean L3 0.787/0.779 (best new 0.738/0.743);
  only `V2_rankavg_donormin` ties H4's L3 pass count (14/24) with much lower
  precision. On 42 blocks H4 has 14/42 and 3/21 eligible L4 pass vs 0/21 for all
  new scores. `V2_logistic_L4` is the closest pre-verification approach on dev
  L4, but it is not a reliable 42-block policy (3/21).
- **vs SC6: no** on dev pass count (15/24 vs best new 14/24) or L4 pass
  (11/24 vs 7/24). SC6 uses `*_after` + `interval_len_frac`; it is a
  post-verification reference, not a valid pre-verification comparator in the
  policy sense.

## 5. Honest caveats (read before using any number)

1. **Exploratory, not confirmatory.** The 42 blocks and dev files were already
   used to select H1–H5/SC6/H4/models/PV4; feature signs and the 9-feature
   logistic set were informed by saved TRAIN-only diagnostics
   (`feature_diagnostics.json`, L3 univariate AUCs) and theory. Ten new scores
   are screened without a fresh holdout; selection bias is real. No score here
   is a frozen policy and none was tuned on TEST.
2. **Residual target-selection circularity.** Every saved row came from
   `explain_best_target(selection="working")`, which ranks target classes by
   `(issued, W, target_probability_after, target_probability_before,
   -target_class)`. Even Group A features are conditioned on working gates `W`
   at the target-choice step; "strictly pre-verification" is true only at the
   feature-computation level, not row provenance. This cannot be undone without
   regenerating cards from raw TRAIN data.
3. **L4+ is a post-verification gate composite** (strong_except_delay). L4+
   precision is not independent validation; H4/SC6/W are reference ceilings that
   use gate/after features. `V2_logistic_L4` additionally uses training-fold
   L4+ labels as its supervised target (honest in-fold, but supervision is a
   gate-outcome label), so it is a different kind of "pre-verification" policy
   from the rank averages.
4. **Tiny n / discrete passes.** 42 blocks (21 eligible), 24 dev files / 8
   datasets, per-file k=15/23/30; a single card moves a 15-card pass (12/15 =
   80%). Per-file ECDF/logistic fits use small folds (~40 issued train rows);
   logistic instability is visible in the 42-block collapse of `V2_logistic_L4`
   (3/21) despite strong dev means. Bone ET (L3 21.7%) and Sleep (20.0%) are
   structurally almost unable to pass at k=15; they are kept as stress tests.
5. **Dev composition / overlap.** MTW's three 120-card seed sets share validation
   windows across seeds (54–56 of ~75–79 per pair, up to 8× reuse); within-file
   LOSO folds are seed-disjoint but reuse windows across seeds, and WG folds
   group by `va_index` but windows are not fully disjoint across seeds. Dev
   seeds 20262101–15 overlap across datasets but datasets are different. The
   cross-file LOO check is a partial robustness check, not independent data.
6. **Asphalt remains unsolved.** PV4's real-TEST failure on AsphaltRegularity
   (12/20) is consistent with the TRAIN dev signal: no candidate passes all 3
   AsphaltRegularity ET sets, and AsphaltPavement has 0–2/4 pass for every
   score. Do not treat any of these exploratory scores as a fix for Asphalt.
7. **No TEST touched.** MiddlePhalanxTW/Flood/Asphalt/Sleep/etc. TEST splits were
   never read; all dev artifacts explicitly record
   `official_test_arrays_read: false` and `target_selection: "working"`.

## 6. Recommended next step

Treat `V2_rankavg_mean` as the minimal strictly pre-verification upgrade to PV4
if a policy must preserve PV4's 42-block eligible pass set; treat
`V2_logistic_L4` / `V2_logistic_L3` as exploratory evidence that supervised
pre-verification ranking helps dev L4+ and worst-case precision but is unstable
on 60-card blocks. Any confirmatory claim would require fresh TRAIN data or a
frozen one-shot TEST protocol evaluated once, with the circularity and
supervision caveats above disclosed.
