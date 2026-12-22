# Strictly pre-verification selective policy — exploratory TRAIN-only summary (22 Dec 2026)

Deliverables in this directory: `protocol.md` (feature classification + 8
pre-specified scores, written before scoring), `report.json` (full per-block /
per-set results), `run_preverification.py` (reproducible runner),
`summary.md` (this file). **No official TEST was read; only saved TRAIN-only
feature artifacts were used. No existing repository file was modified.**

## 1. Feature classification outcome

Every one of the 56 stored `features` keys plus row-level `baseline_W` and
`working_gate_diagnostics` was classified from `beaconxai/explainer.py` and
`run_dev.py::extract_independent_features`:

- **Strictly pre-verification (Group A, allowed): 36/56.** Before-edit
  probabilities (`p_target_before`, `entropy_before`, `p_max_before`, ...),
  pre-audit search counts (`n_working_candidates`, `audited_fraction`, ...),
  candidate working-margin distribution (`cand_margin_std`, ...), and
  working/donor context (`dist_work_ratio_target_pool`,
  `donor_p_target_work_mean`, ...).
- **Gate-conditioned / post-verification (Group B, excluded): 20/56.**
  All `*_after`/`delta_*` (computed on the gate-selected mask splice), all
  selected-candidate margin derivatives (`selected_min_target_margin_working`,
  `cand_margin_sel_gap_max`, ...), and all selected-candidate geometry
  (`total_samples`, **`interval_len_frac`**, ...).
  - `cand_margin_sel_gap_max` is indeed gate-derived via `_select_candidate`.
  - **`interval_len_frac` was excluded** despite being an example in the task
    prompt: `card.intervals` is chosen by `_select_candidate` keyed first on
    `specificity_calibrated_ranking`, `seam_working_pass`, `minimal`,
    `noise_ranking_both_flip` (`explainer.py:627-637,857`), so its geometry is
    conditioned on working audit gates.
- **Row-level gate-derived (Group C, excluded):** `baseline_W`
  (`working_confidence` = mean of 4 working gates), `g_spec_rank`,
  `g_seam_work`, `g_minimal`, `g_noise_rank_count` (present in the 42-block
  files only). `lg_*`, `g_*`, `frac_cand_*`, `mean_cand_*`, `*held*` are not
  stored in these files but are classified gate-derived/excluded by rule.
- **Residual selection-level circularity (important):** every stored card comes
  from `explain_best_target(selection="working")`, which ranks target classes by
  `(issued, W, target_probability_after, target_probability_before, -target_class)`.
  Thus all stored rows—even Group A features—are conditioned on working-gate
  `W` at the target-choice step. Group A is strictly pre-verification only at
  the feature-computation level; this cannot be undone from saved rows.

## 2. Pre-specified family and headline result

8 fixed scores over Group A only (7 rank-average blends + 1 L2 logistic on 5
features trained on training-fold L3+); see `protocol.md` §3. Honest cross-fit:
42 blocks k=15 (`top25_pooled`, LOSO & WG), MTW dev per 120-card set k=30
(5-fold LOSO & WG; leave-one-set-out robustness).

| Score (Group A only) | 42 blocks BOTH passes (eligible /21) | mean L3 prec. all L/W | MTW dev LOSO / WG hits /90 | dev sets pass >=80% | dev L4 prec. |
|---|---|---|---|---|---|
| **PV4 rankavg(disttp, cand_margin_std, donor_p_target_work_mean)** | **12/42 (12/21 = 57.1%)** | 0.570 / 0.559 | **84/90 / 84/90 (93.3%)** | **3/3** | 0.700 |
| PV3 rankavg(disttp, p_target_before) | 8/42 (6/21 = 28.6%) | 0.543 / 0.537 | 87/90 / 87/90 (96.7%) | 3/3 | 0.778 |
| PV2 rankavg(disttp, cand_margin_std) | 10/42 (10/21 = 47.6%) | 0.562 / 0.551 | 86/90 / 86/90 (95.6%) | 3/3 | 0.700 |
| PV1 rankavg(disttp, donor_p_target_work_mean) | 10/42 (10/21 = 47.6%) | 0.560 / 0.559 | 85/90 / 85/90 (94.4%) | 3/3 | 0.744 |
| PV5 rankavg(4 features incl. entropy) | 10/42 (9/21 = 42.9%) | 0.532 / 0.525 | 84/90 / 82/90 | 3/3 | 0.778 |
| PV8 rankavg(disttp, p_target_before, donor) | 8/42 (8/21 = 38.1%) | 0.559 / 0.556 | 85/90 / 85/90 | 3/3 | 0.778 |
| PV7 logistic5_L3 | 8/42 (8/21 = 38.1%) | 0.457 / 0.457 | 76/90 / 81/90 | 2/3 / 3/3 | 0.600 |
| PV6 rankavg(p_target_before, entropy) | 4/42 (2/21 = 9.5%) | 0.459 / 0.465 | 45/90 / 44/90 | 0/3 | 0.333 |

### Comparators (same harness; all republished numbers reproduced exactly)

| Comparator | 42 blocks BOTH pass (eligible /21) | mean L3 L/W | MTW dev LOSO/WG | dev L4 prec. |
|---|---|---|---|---|
| H4 (`decomp_T_W`, uses W + after/selected features) | 14/42 (12/21 = 57.1%) | 0.567 / 0.570 | 89/90 / 89/90 (98.9%) | 0.989 |
| H1 (`rankavg(W, disttp)`) | 15/42 (12/21 = 57.1%) | 0.606 / 0.603 | 84/90 / 84/90 | 0.933 |
| SC6 (after + interval geometry + W-free) | 8/42 (8/21 = 38.1%) | 0.510 / 0.505 | 86/90 / 84/90 | 0.800 / 0.778 |
| W alone (gate composite) | 9/42 (6/21 = 28.6%) | 0.575 / 0.575 | 73/90 / 73/90 (81.1%) | 0.811 |
| shortest interval | 3/42 (3/21 = 14.3%) | 0.471 / 0.471 | 64/90 / 64/90 | 0.300 |

PV4 dev per set (both LOSO and WG): 30/30, 25/30 (83.3%), 29/30 = 84/90
(Wilson 95% [86.2%, 96.9%]); all three sets >=80% in both modes. H4 pooled
Wilson [94.0%, 99.8%]. PV4 reaches the **same 12 eligible blocks** as H4 in
both modes (12/21 = 57.1% >= 50%); H4 has 2 extra all-block passes (14 vs 12),
higher dev precision (89/90 vs 84/90) and far higher L4 selectivity
(42-block eligible L4 pass 3 vs 1; dev L4 89/90 vs 63/90). Secondary
`top25_seed` is much weaker for all (PV4 6/21; H4 4/21).

## 3. Does any policy clear >=80% on MTW dev AND >=50% eligible blocks?

**Yes — PV4 (`rankavg(dist_work_ratio_target_pool, cand_margin_std,
donor_p_target_work_mean)`)**:
- MTW dev: 84/90 = 93.3% (both LOSO and WG; leave-one-set-out also 84/90),
  all 3/3 sets >= 80% (30/30, 25/30, 29/30).
- 42 blocks: 12/21 eligible blocks pass in both modes = 57.1% (>= 50%); 12/42
  all blocks; spans 4 datasets, 3 models, both configs.

Caveat: PV3 has higher dev precision (87/90) but only 6/21 eligible blocks
(28.6%); PV1/PV2 have 3/3 dev sets pass but 10/21 (47.6%) eligible blocks.
PV4 is the only pre-specified score meeting both criteria simultaneously.

## 4. Honest caveats

1. **Exploratory, not confirmatory.** 42 blocks and MTW dev were already used
   to select H1–H5/SC6/H4/model; our 8 scores are a small pre-specified family
   but orientations were informed by saved TRAIN-only diagnostics. Selection
   bias is real; no fresh data/test validation.
2. **Tiny n.** 42 blocks (21 eligible), 3 dev sets / 90 selected cards; pooled
   dev Wilson CI is wide (PV4 [86.2%, 96.9%]); per-block precision is discrete
   (12/15 = 80% threshold).
3. **Residual target-selection circularity.** Group A features are computed
   without audit gates/W, but the target class was chosen using a key that
   contains W and target_probability_after. Any "pre-verification" claim is
   feature-level only; row provenance is working-gate-conditioned.
4. **MTW dev overlap.** The three dev sets share validation windows across
   seeds (va_index overlap 54–56 of ~75–79 per pair; each window up to 8×), so
   within-set WG folds are not fully window-disjoint; LOSO folds are
   seed-disjoint but reuse windows across seeds.
5. **L4+ selectivity is not solved** by pre-verification features: PV4 dev L4
   precision 0.700 vs H4 0.989; 42-block eligible L4 pass 1/21 vs H4 3/21.
   The circularity gap is largest for L4/S5, confirming reviewer F1/E2.
6. **`interval_len_frac`** (suggested example) is excluded as gate-conditioned
   selected geometry; a sensitivity check using it would reintroduce
   gate-selection dependence and is not part of the pre-specified family.
7. **No TEST touched.** MiddlePhalanxTW TEST was burned in the earlier
   confirmatory run and is not read here; no aeon dataset was loaded.
