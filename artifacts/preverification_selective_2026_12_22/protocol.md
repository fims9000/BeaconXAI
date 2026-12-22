# Strictly pre-verification selective policy — exploratory TRAIN-only protocol (22 Dec 2026)

Status: **pre-specified before any new scoring.** This file was written after
reading `beaconxai/explainer.py`, `artifacts/next_clean_candidate_2026_12_19/run_dev.py`
(`extract_independent_features`), the existing saved TRAIN-only feature
artifacts, and the existing `selective_v3` report, but **before** running any
new score on any dataset. Only saved TRAIN-only feature JSON artifacts are
used; `aeon` is never imported and no official TEST array/file is read. No
existing repository file is modified; no git commit. All new outputs live under
`artifacts/preverification_selective_2026_12_22/`.

Motivation: independent review
`artifacts/review_mtw_positive_2026_12_22.md` (F1) and erratum
`artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md` (E2)
showed that `W` is the mean of four working audit gates and that H4
(`average_rank01(P(transport_pass)) + average_rank01(W)`) plus candidate
selection are post-verification gate composites. This study asks whether a
policy using **only strictly pre-verification features** can retain selective
L3+ precision, and quantifies the circularity gap vs H4/SC6/W.

## 1. Data and labels (fixed, unchanged)

- **42 clean blocks** loaded via
  `artifacts/selective_v3_2026_12_22/analyze_v3.py::load_clean_blocks`
  (30 files in `artifacts/next_clean_candidate_2026_12_19/features/` + 24 in
  `artifacts/replication_candidate_2026_12_19/features/`, 12 duplicate block
  keys collapsed -> 42 unique; all `target_selection="working"`,
  `candidate_selection="length_balanced"`, `official_test_arrays_read=false`,
  `loader_rejects_non_train=true`). 60 cards/block, 2520 cards, 1765 issued,
  782 L3+, 427 L4+. 21/42 blocks eligible (L3+ rate >= 30%).
- **MiddlePhalanxTW dev**: 360 cards from the three TRAIN-only feature files
  `artifacts/mtw_candidate_2026_12_22/features/middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120*.json`
  (3 independent 5-seed sets, 120 cards each: seeds 20262101..05,
  20262106..10, 20262111..15; 6 classes x 4 cards/class/seed; `official_test_arrays_read=false`).
  Issued 318/360; L3+ 231/360 (64.2%); L4+ 178/360 (49.4%); L5+ 59/360
  (16.4%). Dev seeds/windows were used for earlier model/policy selection; no
  official TEST is touched.
- Labels: `issued = labels.issued`; `L3+ = labels.L3 = issued & gates.transport_pass & gates.specificity_calibrated`;
  `L4+ = labels.L4 = strong_except_delay`; `L5+ = labels.L5 = strong_with_delay`.
  Labels/gates are evaluation outcomes only (except the H4 comparator, whose
  training target is training-fold `gates.transport_pass`, as in the original
  H4 definition).

## 2. Feature provenance classification (every stored feature)

Provenance read from `beaconxai/explainer.py` (`explain` lines 655-969,
`_audit_selected` 435-616, `_select_candidate` 618-637, `explain_best_target`
1034-1102, `_working_gate_diagnostics` via `run_dev.py` 372-392) and
`run_dev.py::extract_independent_features` lines 211-369.

Rule: **strictly pre-verification** = the feature's own computation does not
read any held-out transport result, `specificity_calibrated` /
`specificity_calibrated_ranking`, seam, noise, minimal or delay audit gate,
any selected-candidate attribute chosen by those gates, or `W`
(`working_confidence`). Everything else is gate-derived / post-verification and
is excluded from all new scores.

### 2.1 Strictly pre-verification (Group A — allowed)

Computed from (a) model probabilities on the original window before any edit
(`probabilities_before`, line 655), (b) working-donor search/margins before
audit (lines 741-762, 816-848), or (c) donor-bank context derived from
`ex.X_train`/`ex.y_idx`/`ex.train_prob` and the working donor ids.

- Before-edit probabilities (7): `p_max_before`, `p_second_before`,
  `margin_top1_top2_before`, `entropy_before`, `p_target_before`,
  `target_rank_before`, `target_margin_before`.
- Candidate search counts (7): `n_candidate_masks`, `n_working_candidates`,
  `n_audited_candidates`, `frac_working_masks`, `audited_fraction`,
  `log1p_n_working_candidates`, `log1p_n_audited_candidates`.
  (`n_audited_candidates` is the pre-audit budget-capped count of masks sent
  to audit, not a gate outcome.)
- Candidate working-margin distribution, all audited candidates before gate
  selection (5): `cand_margin_mean`, `cand_margin_median`, `cand_margin_max`,
  `cand_margin_min`, `cand_margin_std`.
- Donor/working context (17): `dist_bank_mean`, `dist_work_mean`,
  `dist_work_min`, `dist_work_max`, `dist_target_pool_mean`,
  `dist_work_ratio_bank`, `dist_work_ratio_target_pool`,
  `donor_p_target_work_mean`, `donor_p_target_work_min`, `donor_accuracy`,
  `n_classes`, `donor_bank_size`, `target_class_donor_count`,
  `target_class_pool_size`, `target_pool_frac_correct`, `class_prior_target`,
  `working_donors_n`.

Total Group A = 36 of 56 `features` keys.

### 2.2 Gate-conditioned / post-verification (Group B — excluded)

- Probabilities/deltas computed on the **selected** mask splice
  (`probabilities_after`, line 907-911; selected mask comes from
  `_select_candidate`), only defined on issued cards (9):
  `p_max_after`, `p_second_after`, `margin_top1_top2_after`, `entropy_after`,
  `p_target_after`, `target_margin_after`, `delta_p_target`,
  `delta_target_margin`, `delta_entropy`.
- Selected-candidate margin derivatives (4): `selected_min_target_margin_working`,
  `cand_margin_sel_quantile`, `cand_margin_sel_gap_max`,
  `selected_margin_is_cand_max` (depend on the gate-ranked selected candidate;
  note `cand_margin_sel_gap_max` is gate-derived via selection).
- Selected-candidate geometry (7): `total_samples`, `interval_len_frac`,
  `n_intervals`, `interval_start_frac`, `interval_center_frac`,
  `interval_center_offset`, `touches_edge`. **Important:** `interval_len_frac`
  was listed as a possible example in the task prompt, but `card.intervals` is
  the candidate chosen by `_select_candidate` key
  `(specificity_calibrated_ranking, seam_working_pass, minimal,
  noise_ranking_both_flip, min_target_margin_working, -total_samples)`
  (`explainer.py:627-637,857`), so its geometry is conditioned on working
  audit-gate outcomes. It is therefore excluded from strictly pre-verification
  scores (a sensitivity note, not a score in the family, is allowed in the
  report).

Group B = 20 of 56 `features` keys. 36 + 20 = 56.

### 2.3 Row-level / gate-derived fields (Group C — excluded)

- `baseline_W` (= `working_confidence`, mean of
  `specificity_calibrated_ranking`, `seam_working_pass`, `minimal`,
  `min(noise_ranking_both_flip/4,1)`; `explainer.py:901-906`) — excluded.
- `working_gate_diagnostics` (present only in the 42-block files; 1765 issued
  rows): `working_confidence`, `g_spec_rank`, `g_seam_work`, `g_minimal`,
  `g_noise_rank_count` — gate-derived, excluded.
- `gates`, `labels`, `failure_reason`, `specificity`, `audit`, `level` —
  verification outcomes, not features; used only as evaluation labels.
- Top-level `target_probability_before` / `target_probability_after` duplicate
  feature values; `*_after` excluded with Group B.
- Gate-derived families present in other artifacts but **not** in these stored
  files (excluded by rule if ever present): `lg_*` (direct gate/label flags),
  `g_*` (gate outcomes/rates), `frac_cand_*` / `mean_cand_*` (fractions/means
  of candidate gate passes), and `*held*` features (held-out-donor context).

### 2.4 Residual selection-level circularity (unavoidable in stored rows)

Every stored card was produced by `explain_best_target(..., selection="working")`
(`run_dev.py:481` and MTW runner), which ranks alternative target classes by
`(issued, working_confidence W, target_probability_after,
target_probability_before, -target_class)` (`explainer.py:1077-1090`). Thus the
*choice of target* (and therefore the stored row's before-probability values)
is itself conditioned on the working-gate composite `W` and the gate-selected
after-probability. Group A features are strictly pre-verification only at the
**feature-computation level**; at the row level no stored feature is fully
independent of working-gate-conditioned target selection. This cannot be
undone from the saved artifacts without re-running cards from raw TRAIN data
(forbidden here). It is a major caveat for interpreting any "pre-verification"
policy on these artifacts.

## 3. Pre-specified score family (8 fixed scores, Group A only)

Rank-average scores use training-fold ECDF percentiles computed on issued
training rows only, equal weights, pre-specified signs (orientation informed by
saved TRAIN-only diagnostics in
`artifacts/selective_v3_2026_12_22/feature_diagnostics.json` and theory;
orientation selection is not blind and is disclosed). One L2 logistic uses
features standardized with training-fold medians/z-scores.

| # | Name | Kind | Features (sign) |
|---|------|------|-----------------|
| 1 | `PV1_rankavg_disttp_donor` | rankavg | `dist_work_ratio_target_pool` (+), `donor_p_target_work_mean` (+) |
| 2 | `PV2_rankavg_disttp_candstd` | rankavg | `dist_work_ratio_target_pool` (+), `cand_margin_std` (+) |
| 3 | `PV3_rankavg_disttp_ptbefore` | rankavg | `dist_work_ratio_target_pool` (+), `p_target_before` (-) |
| 4 | `PV4_rankavg_disttp_candstd_donor` | rankavg | `dist_work_ratio_target_pool` (+), `cand_margin_std` (+), `donor_p_target_work_mean` (+) |
| 5 | `PV5_rankavg_disttp_candstd_ptbefore_entropy` | rankavg | `dist_work_ratio_target_pool` (+), `cand_margin_std` (+), `p_target_before` (-), `entropy_before` (-) |
| 6 | `PV6_rankavg_ptbefore_entropy` | rankavg | `p_target_before` (-), `entropy_before` (-) |
| 7 | `PV7_logistic_pre5_L3` | logistic | L2 logistic (`C=0.1, lbfgs, max_iter=2000, random_state=0`) on 5 features `p_target_before`, `entropy_before`, `cand_margin_std`, `dist_work_ratio_target_pool`, `donor_p_target_work_mean`; fitted on issued training-fold rows, target = training-fold `L3+` |
| 8 | `PV8_rankavg_disttp_ptbefore_donor` | rankavg | `dist_work_ratio_target_pool` (+), `p_target_before` (-), `donor_p_target_work_mean` (+) |

No score uses W, `*_after`, selected-margin, selected geometry, `g_*`/`lg_*`/
`frac_cand_*`, or any gate label at scoring time. PV7 uses training-fold labels
only (as any supervised policy does); no validation/test fold label is used.

## 4. Comparators (existing definitions, same harness)

Recomputed with identical cross-fit logic from the same TRAIN-only files:
- `H4_decomp_T_W`: in-fold L2 logistic P(transport_pass) on
  `selected_min_target_margin_working`, `margin_top1_top2_after`,
  `p_target_after`, `cand_margin_std`, `dist_work_ratio_target_pool`
  (training-fold target = `gates.transport_pass`), score =
  `average_rank01(P(T)) + average_rank01(W)`.
- `SC6_rankavg`: `p_target_after` (+), `margin_top1_top2_after` (+),
  `interval_len_frac` (-), `dist_work_ratio_bank` (+),
  `donor_p_target_work_mean` (+), `target_pool_frac_correct` (+).
- `W_single`: rank of `baseline_W` (issued else -1).
- `H1_rankavg_W_disttp`: `W` (+), `dist_work_ratio_target_pool` (+).
- `shortest_interval`: formula `-total_samples` (shortest selected interval).

## 5. Evaluation and decision rules

### 42 clean blocks
- Same as `selective_v3`: primary policy `top25_pooled` (select top
  `ceil(0.25*60)=15` issued cards per block by outer-OOF score), honest outer
  cross-fit **LOSO** (GroupKFold 5 grouped by seed) and **WG** (grouped by
  `va_index`); score transforms/logistic fitted on outer-train issued rows
  only. Secondary: `top25_seed` (top 3 per seed).
- Per-block pass: L3 precision >= 0.80 (>=12/15) and coverage >= 0.25
  (15/60). Report pass counts, eligible-block pass counts (eligible = L3+ rate
  >= 30%, n=21), both-mode (LOSO & WG) counts and mean L3 precision, plus L4
  precision/pass, Wilson 95% CIs optional.

### MiddlePhalanxTW dev (three 120-card sets)
- Per set, honest 5-fold cross-fit grouped by `seed` (LOSO) and by `va_index`
  (WG), fitting ECDF refs / logistic on outer-train issued rows of that set;
  assemble OOF scores for all 120 rows; select top `ceil(0.25*120)=30` issued
  cards. Report hits/30, precision, pass (>=0.80) per set and summed
  "89/90-style" total hits/90 and mean precision, both modes. Also report
  leave-one-set-out (3-fold grouped by file) as robustness. L4 precision too.
- "Clears >=80% on MTW dev" = L3 precision >= 0.80 on **all three** dev sets
  in both LOSO and WG (with the pooled 89/90 precision also >= 0.80); looser
  counts (sets passing / mean) reported.
- "Clears >=50% eligible blocks" = both-mode eligible pass >= 11/21.

### Caveats to carry into report
- 42 blocks and MTW dev were already used to select H1-H5/SC6/H4/model, so this
  is exploratory, not confirmatory; selection bias is real.
- Tiny n (42 blocks, 21 eligible, 3 dev sets / 90 selections); Wilson CIs wide.
- MTW dev sets share validation windows across seeds (va_index overlap 54-56
  of ~75-79 per pair; each window appears up to 8 times), so WG folds inside a
  120-card set are not fully clean; LOSO folds are seed-disjoint but reuse
  windows across seeds.
- Residual target-selection circularity (Section 2.4) and the fact that labels
  L3+/L4+ are themselves gate composites (unavoidable: they are the evaluation
  outcomes). Any "pre-verification" claim is about feature inputs, not about
  conditional independence from working-gate-based target selection.
