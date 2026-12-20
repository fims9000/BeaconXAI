# Selective confidence policy improvement — summary (20 Dec 2026)

Status: exploratory development on **official TRAIN only**; `official_test_arrays_read: false`.
No aeon `split="test"` array was requested or loaded. All inputs are saved
TRAIN-only feature JSON artifacts. Existing repository files were not modified;
no commit or push; all new files are under
`artifacts/selective_policy_improvement_2026_12_20/`. Commands ran with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.

Protocol: `protocol.md`. Scripts: `analyze_policy.py` (pre-specified 25 scores x
6 policies x LOSO/WG), `analyze_lodo.py`, `analyze_old.py`,
`analyze_exploratory.py`, `summarize.py`. Outputs: `report.json` (full primary
results + aggregate), `lodo_report.json`, `old_sensitivity_report.json`,
`exploratory_report.json`, `per_block_pass_table.csv`,
`full_policy_pass_counts.csv`, `logs/`.

## 1. Data

- Primary clean set: **42 unique blocks** = 30 next-clean blocks + 24
  replication blocks minus 12 duplicate block keys (Computers and
  ProximalPhalanxTW). For every duplicate the 60 rows are identical on
  features, labels, gates, baseline W, target, seed and window keys (only
  per-card timing and metadata differ), verified in `report.json`
  (`load_report.duplicates`). All have explicit `target_selection="working"`
  and `candidate_selection="length_balanced"`.
- 7 datasets x 3 models (`logreg_flat`, `mlp_flat`, `extra_trees_current12`) x
  2 configs (`short7_b25`, `mixed_b25`) = 42 blocks, 60 cards each = **2520
  cards**; **1765 issued**, **782 L3+** (31.0% overall), **427 L4+**, 167 L5+.
- 21/42 blocks have L3+ rate >=30%; 31/42 have >=12 L3+ cards (needed to be
  mathematically able to reach 12/15 at 25% coverage); 15/42 have >=12 L4+;
  only 7/42 have L4+ rate >=30%.
- Transport pass rate among issued cards: median **56.8%**, range **24.0–87.5%**
  across blocks. This held-out-gate bottleneck strongly limits attainable
  precision from working-only features.
- 15 old selective-calibration blocks (ElectricDevices, Wafer,
  LargeKitchenAppliances, RefrigerationDevices, ScreenType) are
  **target-selection-leakage-marked** and excluded from all primary numbers.
  They were analyzed separately only as sensitivity (stored leaky cards and
  explicit `pretransport_card`).

## 2. Cross-fitting validation and policy definitions

Honest cross-fitting used outer `GroupKFold(5)` by seed (LOSO) or by original
TRAIN window `va_index` (WG); inner calibration folds were grouped inside the
outer-train only. Logistic/rank transforms, calibration, thresholds and
top-ups never saw held-out labels. The harness reproduced the existing frozen
SC12 recipe on overlapping blocks exactly, e.g. MPAG/extra_trees/short7:
27/31 (87.1%) @51.7% LOSO and 28/32 (87.5%) @53.3% WG (same as the prior
replication summary); Computers/logreg/mixed: 32/48 (66.7%) @80.0% LOSO and
32/49 (65.3%) @81.7% WG.

Policies evaluated per score (details in `protocol.md`): `top25_pooled`
(select 15/60 by OOF score), `top25_seed` (top 3 of each seed's 12),
`iso_tau05_raw` / `iso_tau05_topup` (inner-OOF isotonic, threshold 0.50, top-up
to 15), `empq25_topup` (inner-OOF empirical threshold selecting ~25% of
training cards, then outer selection + top-up to 15), and `nested_prec_q`
(inner precision >=0.80 coverage-quantile with fallback q=0.25). Unissued
cards are never selectable; coverage denominator is 60.

## 3. Headline result: no broadly generalizing simple policy

Pre-specified decision bar: >=50% of the 21 L3+>=30% clean blocks passing in
**both** LOSO and WG, spanning >=2 datasets and >=2 model families. **No policy
met this bar.** Best pre-specified fixed candidates:

| Score + policy | LOSO pass /42 | WG pass /42 | Both /42 | Both eligible /21 | Both rep24 /24 | Both fresh12 /12 | Datasets passed (both) |
|---|---:|---:|---:|---:|---:|---:|---|
| SC12_C0.03 / iso_tau05_topup (existing recipe) | 4 | 4 | 1 | 1 | 0 | 0 | MPAG:1 |
| SC12_C0.03 / empq25_topup | 8 | 6 | 6 | 4 | 2 | 2 | MPAG:4, DPAG:2 |
| SC6_rankavg / top25_pooled | 8 | 8 | 8 | 8 | 2 | 0 | MPAG:6, Computers:1, ProximalTW:1 |
| SC6_rankavg / empq25_topup | 8 | 8 | 8 | 8 | 2 | 0 | MPAG:6, Computers:1, ProximalTW:1 |
| SC6_rankavg / top25_seed | 3 | 3 | 3 | 3 | 1 | 0 | MPAG:2, ProximalTW:1 |
| SC4_C0.03 / empq25_topup | 9 | 10 | 9 | 7 | 4 | 4 | MPAG:5, DPAG:4 |
| SCfull_C0.1 / top25_pooled | 11 | 8 | 8 | 8 | 2 | 1 | MPAG:6, DPAG:1, ProximalTW:1 |
| W / top25_pooled (circular gate proxy) | 9 | 9 | 9 | 6 | 4 | 4 | DPAG:4, MPAG:4, DPOC:1 |
| W_plus_SC4_C0.03 / empq25_topup | 10 | 11 | 8 | 6 | 4 | 4 | DPAG:4, MPAG:4 |

Here `rep24` is the 24-block replication directory set (12 duplicate + 12 new)
and `fresh12` is the 12 new DistalPhalanxOutlineAgeGroup + SemgHandSubjectCh2
blocks. MPAG = MiddlePhalanxOutlineAgeGroup; DPAG =
DistalPhalanxOutlineAgeGroup; DPOC = DistalPhalanxOutlineCorrect.

Key observations:

- The existing SC12 logistic+isotonic threshold-0.50 recipe passes both CV
  schemes on only **1/42** clean blocks (MPAG/extra_trees/short7) and **0/24**
  replication blocks both modes (3/24 LOSO pass, of which 2 eligible; 0/24 WG),
  exactly reproducing the negative replication. On Computers/logreg/mixed it
  selects 32/48 = 66.7% @80% LOSO and 32/49 = 65.3% @81.7% WG, far from 80%.
- **Best pre-specified simple score: `SC6_rankavg`** (equal-weight average of
  training-fold empirical-CDF percentiles of six working-only independent
  features: `p_target_after` +, `margin_top1_top2_after` +, `interval_len_frac`
  -, `dist_work_ratio_bank` +, `donor_p_target_work_mean` +,
  `target_pool_frac_correct` +). With `top25_pooled` or target-TRAIN
  `empq25_topup`, it passes both LOSO and WG in **8/42 blocks, 8/21 eligible
  (38.1%)**, across 3 datasets and all 3 model families, but is concentrated:
  all 6/6 MPAG blocks, ProximalPhalanxTW/extra_trees/mixed_b25, and
  Computers/logreg_flat/mixed_b25. It fails all 6 SemgHandSubjectCh2, all 6
  DistalPhalanxOutlineAgeGroup, all 6 DistalPhalanxOutlineCorrect, all 6
  MiddlePhalanxOutlineCorrect, 5/6 Computers (including both MLP blocks) and
  5/6 ProximalPhalanxTW blocks.
- **Fixes specific requested failures:** `SC6_rankavg` fixes Computers
  logreg_flat/mixed_b25 (L3 32/60, L4 31/60): **12/15 = 80.0% @25.0%** in both
  LOSO and WG (Wilson 54.8–93.0%; 3/5 seeds >=80% each scheme), where SC12
  isotonic was 66.7%/65.3%; L4 precision is 11/15 = 73.3% both (still below
  80%). It also fixes ProximalPhalanxTW/extra_trees/mixed_b25 (L3 25/60, L4
  13/60): **13/15 = 86.7% @25% LOSO** and **14/15 = 93.3% @25% WG** (Wilson
  62.1–96.3 / 70.2–98.8; 3/5 and 4/5 seeds >=80%), where SC12 isotonic LOSO
  passed 17/21=81.0% @35% but WG failed 19/28=67.9% @46.7%. Caveat: classes 4
  and 5 have zero selected cards in this block (small classes), and L4
  precision is 73.3% both.
- **Best for DistalPhalanxOutlineAgeGroup / MPAG:** simple 4-feature L2
  logistic `SC4_C0.03` (features `margin_top1_top2_after`,
  `interval_len_frac`, `dist_work_ratio_bank`, `donor_p_target_work_mean`,
  C=0.03) with `empq25_topup` passes both modes in **9/42 blocks (7/21
  eligible; 4/12 fresh blocks)** — all four DistalPhalanxOutlineAgeGroup
  blocks (DPAG extra_trees mixed/short7 and MLP mixed/short7; the two MLP
  blocks have L3 17/60 <30% and are not eligible) and 5/6 MPAG blocks. E.g.
  DPAG/extra_trees/short7: LOSO 19/22 = 86.4% @36.7%, WG 15/17 = 88.2% @28.3%.
  It fails Computers, ProximalPhalanxTW, SemgHandSubjectCh2, DPOC and MPOC,
  and its L4 precision on DPAG extra_trees is only 10–14%.
- **W (circular) does not solve the problem:** W top25_pooled passes 9/42 but
  only 6/21 eligible; W>=1 fixed threshold passes only 2/42 (both MPAG
  extra_trees; mean selected 18.5/60, mean precision 54.5%); W>=0.875 passes
  6/42 (4/21 eligible). W aggregates working-only gate diagnostics that
  overlap L4 gates and correlate with specificity, yet still fails Computers,
  Proximal and Semg because transport_pass is held out.
- Complex strong-L2 logistic on all 56 independent features (`SCfull_C0.1`)
  reaches only 8/42 both modes (8/21 eligible; 11 LOSO / 8 WG) and is not
  simple; wide models did not beat simple rank averaging.
- **Post-hoc exploratory results remain negative:** all-56-feature single-score
  scan (both orientations, top25 pooled) peaks at **7/42** blocks
  (`dist_work_max` +, `dist_work_ratio_target_pool` +, `dist_work_ratio_bank`
  +, `donor_p_target_work_mean` +, `cand_margin_std` +, `cand_margin_sel_gap_max`
  +, `cand_margin_max` +/variants; mean top25 hits 7.1–7.9/15). Adaptive
  in-fold univariate rank-average over k in {1,2,3,4,6,8,12,20,56} peaks at
  k=12/20 with 12/42 both-mode pooled passes (10/21 eligible = 47.6%), still
  below the 50% bar and still concentrated in MPAG/DPAG/Proximal (fails
  Computers, Semg, MPOC, DPOC). Post-hoc `top_scan_12` rank-average passes
  12/42 (10 eligible) but only MPAG+DPAG. These are selection-biased and do
  not establish broad generalization.

### Remaining failures (selected exact numbers, L3+ unless stated)

| Block | L3/L4 | tr% | SC12 iso LOSO / WG | SC6-rankavg top25 LOSO / WG | SC6-rankavg empq25 LOSO / WG | SC4-C0.03 empq25 LOSO / WG | W top25 LOSO / WG |
|---|---:|---:|---|---|---|---|---|
| Computers/logreg/mixed | 32/31 | 66% | 32/48 .67@.80 / 32/49 .65@.82 | 12/15 .80@.25 PASS / 12/15 .80@.25 PASS | 12/15 .80@.25 PASS / 12/15 .80@.25 PASS | 12/17 .71@.28 / 9/15 .60@.25 | 9/15 .60@.25 / 9/15 .60@.25 |
| Computers/logreg/short7 | 22/19 | 58% | 21/36 .58@.60 / 22/38 .58@.63 | 8/15 .53@.25 / 8/15 .53@.25 | 8/15 .53@.25 / 8/15 .53@.25 | 8/15 .53@.25 / 6/15 .40@.25 | 11/15 .73@.25 / 11/15 .73@.25 |
| Computers/mlp/mixed | 28/27 | 61% | 27/49 .55@.82 / 26/49 .53@.82 | 9/15 .60@.25 / 9/15 .60@.25 | 9/15 .60@.25 / 9/15 .60@.25 | 6/15 .40@.25 / 5/15 .33@.25 | 7/15 .47@.25 / 7/15 .47@.25 |
| ProximalTW/extra_trees/mixed | 25/13 | 74% | 17/21 .81@.35 PASS / 19/28 .68@.47 | 13/15 .87@.25 PASS / 14/15 .93@.25 PASS | 14/16 .88@.27 PASS / 14/15 .93@.25 PASS | 13/18 .72@.30 / 15/20 .75@.33 | 11/15 .73@.25 / 11/15 .73@.25 |
| ProximalTW/extra_trees/short7 | 20/10 | 76% | 11/18 .61@.30 / 9/15 .60@.25 | 10/15 .67@.25 / 11/15 .73@.25 | 10/15 .67@.25 / 11/15 .73@.25 | 9/15 .60@.25 / 11/17 .65@.28 | 10/15 .67@.25 / 10/15 .67@.25 |
| DPAG/extra_trees/mixed | 27/6 | 72% | 25/41 .61@.68 / 24/39 .62@.65 | 6/15 .40@.25 / 7/15 .47@.25 | 6/15 .40@.25 / 7/15 .47@.25 | 22/26 .85@.43 PASS / 14/17 .82@.28 PASS | 13/15 .87@.25 PASS / 13/15 .87@.25 PASS |
| DPAG/extra_trees/short7 | 25/3 | 70% | 25/31 .81@.52 PASS / 25/32 .78@.53 | 4/15 .27@.25 / 6/15 .40@.25 | 4/15 .27@.25 / 6/15 .40@.25 | 19/22 .86@.37 PASS / 15/17 .88@.28 PASS | 13/15 .87@.25 PASS / 13/15 .87@.25 PASS |
| DPAG/mlp/mixed | 17/9 | 88% | 15/18 .83@.30 PASS / 13/20 .65@.33 | 9/15 .60@.25 / 9/15 .60@.25 | 9/15 .60@.25 / 11/16 .69@.27 | 14/17 .82@.28 PASS / 16/19 .84@.32 PASS | 13/15 .87@.25 PASS / 13/15 .87@.25 PASS |
| SemgCh2/logreg/mixed | 23/19 | 58% | 4/15 .27@.25 / 6/15 .40@.25 | 7/15 .47@.25 / 7/15 .47@.25 | 7/15 .47@.25 / 7/15 .47@.25 | 5/15 .33@.25 / 4/15 .27@.25 | 6/15 .40@.25 / 6/15 .40@.25 |
| SemgCh2/mlp/mixed | 28/23 | 54% | 9/18 .50@.30 / 5/15 .33@.25 | 11/15 .73@.25 / 11/15 .73@.25 | 11/15 .73@.25 / 12/16 .75@.27 | 8/15 .53@.25 / 7/15 .47@.25 | 10/15 .67@.25 / 10/15 .67@.25 |
| MPAG/extra_trees/short7 | 32/19 | 79% | 27/31 .87@.52 PASS / 28/32 .88@.53 PASS | 13/15 .87@.25 PASS / 13/15 .87@.25 PASS | 13/15 .87@.25 PASS / 13/15 .87@.25 PASS | 20/22 .91@.37 PASS / 19/21 .90@.35 PASS | 13/15 .87@.25 PASS / 13/15 .87@.25 PASS |
| MPAG/logreg/mixed | 28/11 | 56% | 21/30 .70@.50 / 21/26 .81@.43 PASS | 13/15 .87@.25 PASS / 13/15 .87@.25 PASS | 13/15 .87@.25 PASS / 13/15 .87@.25 PASS | 18/21 .86@.35 PASS / 17/19 .89@.32 PASS | 11/15 .73@.25 / 11/15 .73@.25 |

Cell format: `L3 hits/selected precision@coverage`; PASS = precision >=0.80 and
coverage >=0.25.

### L4+ selectivity

No gate-free pre-specified score/policy passed L4+ >=80% at >=25% coverage in
both LOSO and WG on more than 1 block (best: 1 block for `p_target_after` and
`selected_min_target_margin_working`; `GateComponents_C0.03` circular passes 1
block in both modes; the circular `W` top25_pooled passes 3 blocks both modes
and W top25_seed/empq25 2). Even on strong-L4 blocks, e.g. Computers/logreg/mixed
(L4 31/60), SC6_rankavg L4 precision is 11/15 = 73.3% both modes; on
Proximal extra_trees/mixed 11/15 = 73.3%; on DPAG extra_trees selected L4
precision is only 10–14%. L4+ selectivity is unresolved.

## 4. Calibration/threshold findings

Across the 25 pre-specified scores, summed both-mode L3 pass counts (of 25 x
42 = 1050 score-block opportunities; eligible in parentheses) were:

- `top25_pooled`: **103 (97 eligible)**
- `empq25_topup`: **102 (84 eligible)**
- `top25_seed`: 53 (53)
- `iso_tau05_raw`: 29 (25); `iso_tau05_topup`: 29 (25)
- `nested_prec_q`: **4 (4)**

`empq25_topup` (target-TRAIN empirical coverage threshold per outer fold +
top-up to 15) handled fold-specific probability-scale shifts better than
pooled raw logistic scores, lifting SC4_C0.03 from 4/42 both-mode top25_pooled
passes to 9/42, and sometimes selecting >25% coverage at >=80% precision
(e.g. DPAG/extra_trees/mixed LOSO 22/26 = 85% @43.3%). Isotonic threshold 0.50
was unstable on small inner OOF calibration sets and did not outperform raw
scores. The nested empirical-precision quantile policy was worst: inner OOF
precision rarely reached 0.80 (fallback q=0.25 in 81.4% of 10,500 folds); when
it did qualify it often chose q>0.25 (e.g. 0.417–0.50) and outer precision
fell below 0.80. Altogether this is an honest negative result for the
pre-specified generalization bar, with a useful methodological finding that
simple rank scores + simple target-TRAIN coverage-threshold/top-up are more
stable than 12-feature isotonic thresholding.

## 5. LODO transportability (secondary)

Leave-one-dataset-out with labels/thresholds from other datasets only (nested
leave-one-other-dataset-out for logistic calibration) did not rescue breadth:
best LODO both counts were `W` top25_pooled / empq25_topup / nested_prec_q
**9/42** (6 eligible); `dist_work_ratio_target_pool` iso_tau05_topup **8/42**
(8 eligible); `SC12_C0.03` top25/iso/nested and `SC6_C0.03`/`SC4_C0.03`
top25/nested and `SC6_rankavg` top25/nested **8/42** (8 eligible), all
concentrated in MPAG/DPAG; zero passes in Computers, SemgHandSubjectCh2, MPOC,
or DPOC for the top candidates. Full details: `lodo_report.json`.

## 6. Leakage-marked old blocks sensitivity

For the 15 historical selective-calibration blocks (never mixed into primary
counts): stored main-leakage cards reach at most **6/15** both-mode passes
(W top25_pooled; W_plus_SC4_C0.03 empq25_topup; SCfull_C0.1 empq25_topup;
SC12_C0.03 empq25_topup 5/15). The explicit working-only `pretransport_card`
sensitivity reaches at most **3/15** (W top25_pooled; W_plus_SC4_C0.03
empq25_topup; SCfull_C0.1 empq25_topup; SC12_C0.03 empq25_topup 2/15). This
confirms leakage inflates apparent selectivity and does not overturn the clean
negative result. Full details: `old_sensitivity_report.json`.

## 7. Per-block pass table (all 42 clean blocks)

Bold = pass under that mode; each cell is L3 hits/selected (LOSO / WG); full
precision, coverage, Wilson intervals, L4 metrics and diagnostics are in
`per_block_pass_table.csv` and `report.json`. Elig=Y means L3+ rate >=30%.
`DPAG`/`DPOC`/`MPAG`/`MPOC` are Distal/Middle Phalanx datasets; `SemgCh2` is
SemgHandSubjectCh2; `W+SC4-empq` is circular-diagnostic W_plus_SC4_C0.03.

| Block | L3 | L4 | Elig | SC12-iso L/W | SC12-empq L/W | SC6rk-t25 L/W | SC6rk-empq L/W | SC4-empq L/W | SCfull.1-t25 L/W | W-t25 L/W | W+SC4-empq L/W |
|---|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Computers/extra_trees_current12/mixed_b25 | 15 | 13 | N | 5/15 / 5/15 | 5/15 / 2/15 | 5/15 / 4/15 | 5/15 / 4/15 | 2/15 / 3/15 | 4/15 / 3/15 | 5/15 / 5/15 | 3/15 / 2/15 |
| Computers/extra_trees_current12/short7_b25 | 14 | 11 | N | 2/15 / 5/15 | 3/15 / 4/15 | 3/15 / 3/15 | 3/15 / 3/15 | 2/15 / 2/15 | 3/15 / 4/15 | 5/15 / 5/15 | 2/15 / 3/15 |
| Computers/logreg_flat/mixed_b25 | 32 | 31 | Y | 32/48 / 32/49 | 12/19 / 12/18 | **12/15** / **12/15** | **12/15** / **12/15** | 12/17 / 9/15 | 10/15 / 9/15 | 9/15 / 9/15 | 12/17 / 9/15 |
| Computers/logreg_flat/short7_b25 | 22 | 19 | Y | 21/36 / 22/38 | 9/16 / 7/15 | 8/15 / 8/15 | 8/15 / 8/15 | 8/15 / 6/15 | 8/15 / 7/15 | 11/15 / 11/15 | 8/15 / 8/15 |
| Computers/mlp_flat/mixed_b25 | 28 | 27 | Y | 27/49 / 26/49 | 4/15 / 3/15 | 9/15 / 9/15 | 9/15 / 9/15 | 6/15 / 5/15 | 8/15 / 8/15 | 7/15 / 7/15 | 7/15 / 7/15 |
| Computers/mlp_flat/short7_b25 | 17 | 15 | N | 9/22 / 7/15 | 6/15 / 8/15 | 9/15 / 9/15 | 9/15 / 9/15 | 10/15 / 8/15 | 6/15 / 10/15 | 7/15 / 7/15 | 9/15 / 8/15 |
| DPAG/extra_trees_current12/mixed_b25 | 27 | 6 | Y | 25/41 / 24/39 | 19/25 / 13/18 | 6/15 / 7/15 | 6/15 / 7/15 | **22/26** / **14/17** | **12/15** / 11/15 | **13/15** / **13/15** | **18/22** / **16/19** |
| DPAG/extra_trees_current12/short7_b25 | 25 | 3 | Y | **25/31** / 25/32 | **19/23** / 12/16 | 4/15 / 6/15 | 4/15 / 6/15 | **19/22** / **15/17** | **13/15** / **14/15** | **13/15** / **13/15** | **19/21** / **17/19** |
| DPAG/logreg_flat/mixed_b25 | 29 | 13 | Y | 29/50 / 26/47 | 7/16 / 9/15 | 9/15 / 9/15 | 9/15 / 9/15 | 8/15 / 9/15 | 8/15 / 11/15 | 11/15 / 11/15 | 10/15 / **15/18** |
| DPAG/logreg_flat/short7_b25 | 25 | 12 | Y | 15/29 / 15/25 | 11/18 / 10/16 | 8/15 / 8/15 | 8/15 / 8/15 | 9/15 / 10/15 | 8/15 / 10/15 | 11/15 / 11/15 | 15/19 / 13/17 |
| DPAG/mlp_flat/mixed_b25 | 17 | 9 | N | **15/18** / 13/20 | **12/15** / **13/16** | 9/15 / 9/15 | 9/15 / 11/16 | **14/17** / **16/19** | **12/15** / 10/15 | **13/15** / **13/15** | **12/15** / **16/19** |
| DPAG/mlp_flat/short7_b25 | 17 | 10 | N | 15/20 / 13/20 | **12/15** / **14/17** | 9/15 / 9/15 | 9/15 / 9/15 | **12/15** / **16/19** | **12/15** / 10/15 | **13/15** / **13/15** | **12/15** / **16/19** |
| DPOC/extra_trees_current12/mixed_b25 | 11 | 4 | N | 5/15 / 3/15 | 8/20 / 3/15 | 5/15 / 6/15 | 5/15 / 6/15 | 9/21 / 6/15 | 6/15 / 4/15 | 6/15 / 6/15 | 7/15 / 5/15 |
| DPOC/extra_trees_current12/short7_b25 | 11 | 5 | N | 4/15 / 3/15 | 8/20 / 4/15 | 5/15 / 6/15 | 5/15 / 6/15 | 9/22 / 6/15 | 8/15 / 5/15 | 7/15 / 7/15 | 7/15 / 7/15 |
| DPOC/logreg_flat/mixed_b25 | 19 | 12 | Y | 6/15 / 5/15 | 9/15 / 10/15 | 5/15 / 4/15 | 6/16 / 4/15 | 3/15 / 4/15 | 10/15 / 9/15 | 10/15 / 10/15 | 2/15 / 3/15 |
| DPOC/logreg_flat/short7_b25 | 18 | 11 | Y | 3/15 / 7/15 | 7/16 / 7/15 | 5/15 / 4/15 | 5/15 / 4/15 | 4/15 / 4/15 | 9/15 / 9/15 | 9/15 / 9/15 | 4/15 / 4/15 |
| DPOC/mlp_flat/mixed_b25 | 17 | 10 | N | 17/27 / 16/26 | 8/15 / 13/22 | 9/15 / 8/15 | 9/15 / 9/16 | 9/15 / 16/25 | 9/15 / 10/15 | **12/15** / **12/15** | 13/18 / 16/22 |
| DPOC/mlp_flat/short7_b25 | 16 | 10 | N | 16/27 / 16/27 | 8/15 / 12/19 | 7/15 / 7/15 | 7/15 / 7/16 | 8/15 / 15/25 | 9/15 / 9/15 | 11/15 / 11/15 | 12/17 / 16/21 |
| MPAG/extra_trees_current12/mixed_b25 | 33 | 20 | Y | 30/42 / **31/34** | **17/19** / **18/19** | **14/15** / **14/15** | **14/15** / **14/15** | **17/19** / **17/18** | **13/15** / **14/15** | **13/15** / **13/15** | **27/29** / **21/23** |
| MPAG/extra_trees_current12/short7_b25 | 32 | 19 | Y | **27/31** / **28/32** | **23/25** / **17/19** | **13/15** / **13/15** | **13/15** / **13/15** | **20/22** / **19/21** | **14/15** / **13/15** | **13/15** / **13/15** | **20/22** / **21/23** |
| MPAG/logreg_flat/mixed_b25 | 28 | 11 | Y | 21/30 / **21/26** | **19/20** / **15/17** | **13/15** / **13/15** | **13/15** / **13/15** | **18/21** / **17/19** | **13/15** / **15/15** | 11/15 / 11/15 | 18/23 / **16/18** |
| MPAG/logreg_flat/short7_b25 | 28 | 10 | Y | 21/32 / **18/22** | **18/20** / **16/17** | **13/15** / **13/15** | **13/15** / **13/15** | **18/22** / **16/18** | **15/15** / **14/15** | 10/15 / 10/15 | **18/22** / **16/18** |
| MPAG/mlp_flat/mixed_b25 | 27 | 12 | Y | 27/38 / 27/38 | **12/15** / 10/15 | **12/15** / **12/15** | **12/15** / **12/15** | **14/17** / **15/18** | **13/15** / **15/15** | **13/15** / **13/15** | **16/17** / **18/21** |
| MPAG/mlp_flat/short7_b25 | 25 | 11 | Y | 25/38 / 24/36 | 15/20 / 11/16 | **12/15** / **12/15** | **12/15** / **12/15** | 14/21 / **13/16** | **12/15** / **15/15** | **13/15** / **13/15** | 16/21 / **16/18** |
| MPOC/extra_trees_current12/mixed_b25 | 16 | 8 | N | 2/15 / 5/15 | 3/15 / 6/18 | 4/15 / 4/15 | 4/15 / 4/15 | 4/15 / 7/15 | 4/15 / 6/15 | 7/15 / 7/15 | 11/22 / 9/20 |
| MPOC/extra_trees_current12/short7_b25 | 15 | 7 | N | 2/15 / 6/15 | 4/15 / 6/18 | 3/15 / 3/15 | 3/15 / 3/15 | 6/18 / 6/15 | 4/15 / 6/15 | 7/15 / 7/15 | 9/16 / 9/17 |
| MPOC/logreg_flat/mixed_b25 | 22 | 6 | Y | 7/15 / 7/15 | 8/15 / 7/15 | 10/15 / 9/15 | 10/15 / 9/15 | 5/15 / 7/15 | 7/15 / 7/15 | 7/15 / 7/15 | 5/15 / 7/15 |
| MPOC/logreg_flat/short7_b25 | 20 | 7 | Y | 5/15 / 3/15 | 4/15 / 5/15 | 7/15 / 6/15 | 7/15 / 6/15 | 4/15 / 3/15 | 7/15 / 4/15 | 7/15 / 7/15 | 4/15 / 4/15 |
| MPOC/mlp_flat/mixed_b25 | 5 | 0 | N | 1/15 / 2/15 | 4/23 / 2/16 | 3/15 / 3/15 | 3/15 / 3/15 | 5/23 / 4/16 | 1/15 / 2/15 | 2/15 / 2/15 | 4/22 / 4/17 |
| MPOC/mlp_flat/short7_b25 | 6 | 0 | N | 2/15 / 1/15 | 6/22 / 4/16 | 4/15 / 3/15 | 4/15 / 3/15 | 6/23 / 5/19 | 3/15 / 4/15 | 2/15 / 2/15 | 6/23 / 6/19 |
| ProximalTW/extra_trees_current12/mixed_b25 | 25 | 13 | Y | **17/21** / 19/28 | 13/17 / 15/20 | **13/15** / **14/15** | **14/16** / **14/15** | 13/18 / 15/20 | **12/15** / **13/15** | 11/15 / 11/15 | **16/19** / 16/22 |
| ProximalTW/extra_trees_current12/short7_b25 | 20 | 10 | Y | 11/18 / 9/15 | 12/17 / 10/16 | 10/15 / 11/15 | 10/15 / 11/15 | 9/15 / 11/17 | 10/15 / 10/15 | 10/15 / 10/15 | **14/17** / 16/21 |
| ProximalTW/logreg_flat/mixed_b25 | 10 | 4 | N | 3/15 / 3/15 | 7/16 / 8/16 | 8/15 / 8/15 | 8/15 / 7/15 | 7/15 / 8/15 | 3/15 / 5/15 | 7/15 / 7/15 | 8/15 / 8/15 |
| ProximalTW/logreg_flat/short7_b25 | 9 | 3 | N | 3/15 / 3/15 | 7/20 / 7/18 | 7/15 / 6/15 | 7/15 / 6/15 | 7/22 / 8/19 | 3/15 / 4/15 | 7/15 / 7/15 | 7/18 / 8/17 |
| ProximalTW/mlp_flat/mixed_b25 | 10 | 0 | N | 8/15 / 9/15 | 9/15 / 10/18 | 8/15 / 7/15 | 8/15 / 7/15 | 7/15 / 6/15 | 8/15 / 7/15 | 8/15 / 8/15 | 7/15 / 8/17 |
| ProximalTW/mlp_flat/short7_b25 | 10 | 0 | N | 6/15 / 5/15 | 9/16 / 8/17 | 6/15 / 7/15 | 6/15 / 7/15 | 6/15 / 6/15 | 8/15 / 7/15 | 8/15 / 8/15 | 8/15 / 7/15 |
| SemgCh2/extra_trees_current12/mixed_b25 | 15 | 13 | N | 3/15 / 4/15 | 9/24 / 7/15 | 7/15 / 7/15 | 7/15 / 7/15 | 9/24 / 3/15 | 7/15 / 6/15 | 6/15 / 6/15 | 9/24 / 6/15 |
| SemgCh2/extra_trees_current12/short7_b25 | 7 | 6 | N | 1/15 / 1/15 | 0/15 / 0/15 | 3/15 / 3/15 | 3/15 / 3/15 | 0/15 / 1/15 | 1/15 / 2/15 | 4/15 / 4/15 | 2/15 / 2/15 |
| SemgCh2/logreg_flat/mixed_b25 | 23 | 19 | Y | 4/15 / 6/15 | 6/15 / 6/15 | 7/15 / 7/15 | 7/15 / 7/15 | 5/15 / 4/15 | 7/15 / 7/15 | 6/15 / 6/15 | 10/15 / 6/15 |
| SemgCh2/logreg_flat/short7_b25 | 5 | 1 | N | 1/15 / 1/15 | 3/15 / 0/15 | 2/15 / 2/15 | 2/15 / 2/15 | 2/15 / 0/15 | 4/15 / 3/15 | 4/15 / 4/15 | 3/15 / 1/15 |
| SemgCh2/mlp_flat/mixed_b25 | 28 | 23 | Y | 9/18 / 5/15 | 10/16 / 8/15 | 11/15 / 11/15 | 11/15 / 12/16 | 8/15 / 7/15 | 7/15 / 5/15 | 10/15 / 10/15 | 11/15 / 9/15 |
| SemgCh2/mlp_flat/short7_b25 | 3 | 3 | N | 2/15 / 0/15 | 3/15 / 3/15 | 3/15 / 3/15 | 3/15 / 3/15 | 1/15 / 3/17 | 3/15 / 0/15 | 3/15 / 3/15 | 1/15 / 3/16 |

## 8. Honest limitations

- **Small reused blocks:** 60 cards/block come from 36–43 unique TRAIN windows
  reused across 5 split seeds; WG CV avoids using the same window in train and
  test, but cross-fitted TRAIN estimates remain optimistic relative to a fresh
  TEST. Wilson CIs are marginal and assume independent cards; seed/window
  dependence widens real uncertainty.
- **Low validity / transport bottleneck:** 11/42 blocks have <12 L3+ cards and
  are mathematically unable to pass 80% precision at >=25% coverage; 21/42
  have L3+ rate <30%. Median transport pass rate among issued cards is 56.8%
  (range 24.0–87.5%); transport is held-out behavior not directly observed by
  gate-free working-only features. Even public working-gate proxy W=1 selects
  only 2/42 clean blocks at >=80% precision and >=25% coverage.
- **Tiny calibration sets / threshold instability:** inner OOF has only ~36–48
  cards and often few positives; isotonic and nested precision-threshold
  calibration overfit or collapse (nested fallback 81.4% of folds).
- **Multiplicity / post-hoc selection:** 25 scores x 6 policies x 2 CV modes
  were evaluated; exploratory single-feature scans, adaptive feature selection
  and post-hoc rank-average sets were inspected after seeing results and are
  selection-biased. Even the best post-hoc adaptive result (12/42, 10/21
  eligible) remains below the pre-specified 50% eligible bar and fails key
  datasets.
- **Gate circularity:** W and working gate diagnostics overlap L4 gates and
  correlate with specificity; W top25_pooled passes 9/42 (6 eligible) partly
  for circular reasons and still fails Computers/Semg/Proximal and L4.
- **Class/seed imbalance:** e.g., ProximalTW/extra_trees/mixed SC6 selects zero
  cards from classes 4–5 (small classes); DPAG/extra_trees/short7 SC4 selected
  class0 hits 0/2 only in WG; seed-level precision heterogeneity is large.
- **Old blocks leakage:** 15 old blocks lack working target selection; their
  stored cards show up to 6/15 passes vs 3/15 with pretransport_card; not
  primary evidence. LODO has dataset/base-rate shift and is secondary.
- **No new extraction/model calls** were performed; all results rely on saved
  60-card/block feature artifacts and one frozen feature set/model-family set.

## 9. Decision

No simple policy generalizes broadly enough to justify freezing a one-shot
TEST recipe or burning an unburned TEST split. The best simple pre-specified
score is `SC6_rankavg` (equal-weight training-ECDF rank average of six
working-only independent features), with either label-free top-25% batch
selection or target-TRAIN empirical-coverage threshold + top-up; it reaches
80% L3+ precision at >=25% coverage in both LOSO and WG on 8/42 clean blocks
(8/21 eligible = 38.1%), includes all MPAG blocks, ProximalTW/extra_trees/mixed
and Computers/logreg_flat/mixed, but fails SemgHandSubjectCh2, Computers MLP,
DPAG, MPOC, DPOC and L4+ selectivity. `SC4_C0.03 + empq25_topup` is the best
simple policy for DPAG/MPAG (9/42 both, 7/21 eligible, 4/12 fresh blocks) but
fails the other datasets. No frozen model artifact or TEST protocol draft is
produced; targeted per-dataset recipes would require independent validation
and were not selected by the pre-specified broad-generalization criterion.
