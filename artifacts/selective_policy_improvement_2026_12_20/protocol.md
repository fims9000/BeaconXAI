# Selective confidence policy improvement — protocol (20 Dec 2026)

Status: exploratory development on **official TRAIN only**; no aeon
`split="test"` array is requested or loaded anywhere in this directory. All
inputs are the saved TRAIN-only feature JSON artifacts listed below. Existing
repository files are not modified; no commit or push; all new files live under
`artifacts/selective_policy_improvement_2026_12_20/`.

Environment: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.

## 1. Question

Can ONE simple, pre-specifiable selective-confidence policy (working-only
score + calibration/threshold rule, with any coefficients/threshold learned
only on target-TRAIN training folds) reach **>= 80% L3+ precision at >= 25%
coverage** on multiple clean TRAIN blocks across datasets and model families
under honest leave-one-seed-out (LOSO) and window-grouped (WG) cross-fitting?
In particular, can it fix the broad replication failure of the existing
12-feature SC-core logistic + isotonic threshold 0.50 + top-up recipe
(0/24 blocks passed both CV schemes) and the Computers logreg/MLP selective
weakness (~66% precision at >=25% coverage)?

## 2. Data

### Primary clean blocks (42 unique blocks)

- `artifacts/next_clean_candidate_2026_12_19/features/*.json` — 30 blocks
  (5 datasets x 3 models x 2 configs), 60 cards/block, explicit
  `target_selection="working"`, `candidate_selection="length_balanced"`,
  `lengths`/`budget` frozen.
- `artifacts/replication_candidate_2026_12_19/features/*.json` — 24 blocks.
  Twelve blocks duplicate next-clean block keys (Computers and
  ProximalPhalanxTW); for every duplicate the 60 rows are identical on
  features, labels, gates, baseline_W, target and seed/window keys (only
  per-card wall seconds, wall_seconds and protocol path differ). Duplicates
  are collapsed preferring the next-clean file, leaving **12 new clean
  blocks** (DistalPhalanxOutlineAgeGroup, SemgHandSubjectCh2 x 3 models x 2
  configs).
- Primary set: **42 unique clean working-only blocks** across 7 datasets:
  Computers, MiddlePhalanxOutlineAgeGroup (MPAG), MiddlePhalanxOutlineCorrect,
  DistalPhalanxOutlineCorrect, ProximalPhalanxTW, DistalPhalanxOutlineAgeGroup,
  SemgHandSubjectCh2.
- Stored rows include per-card labels (`issued`, `L3`, `L4`, `L5`, `level`,
  `failure_reason`), gates, baseline `W`, 56 independent working-only
  features (some after-features are null only on unissued cards; no missing
  values on issued cards), and working-gate diagnostics
  (`g_spec_rank`, `g_seam_work`, `g_minimal`, `g_noise_rank_count`,
  `working_confidence`). `va_index` is the original TRAIN window index used
  by BEACON's splitter; it is the group key for window-grouped CV.

### Historical leakage blocks (15, sensitivity only)

- `artifacts/selective_calibration_2026_12_19/features/*.json` — 15 old
  blocks (ElectricDevices, Wafer, LargeKitchenAppliances, RefrigerationDevices,
  ScreenType; 5 seeds x 12 cards). These lack `target_selection` /
  `candidate_selection` and the primary card's target was selected by
  `explain_best_target` using `verification_level` (includes transport), i.e.
  **target-selection leakage**. They are NEVER included in primary pass rates
  or policy selection. They are analyzed separately: (a) marked leakage as
  stored, and (b) sensitivity using the stored explicit `pretransport_card`
  (working-only target key, 98 features incl. W/gate proxies; config uses
  legacy candidate selection). Both are reported separately in the report.

### Labels

- **L3+** = `labels.L3` = issued and transport_pass and specificity_calibrated
  (stored in feature files; verified = issued & gates transport_pass &
  specificity_calibrated on clean blocks).
- **L4+** = `labels.L4` = strong_except_delay (issued & transport &
  specificity & minimal & seam_pass & noise_stable). L4+ is secondary.
- Pass definition (primary): selected count > 0, `L3 precision >= 0.80` and
  `coverage = selected / 60 >= 0.25`, i.e. >= 15 selected and >= 80% hits.
  Note that blocks with < 12 L3+ cards are mathematically unable to pass at
  >=25% coverage; we report overall pass rate, pass rate among blocks with
  L3+ rate >= 30% (the replication validity gate), and note feasibility.
- Unissued cards are never selectable (score = -inf/not selected); coverage
  denominator is all 60 cards. Wilson 95% intervals are marginal.

## 3. Honest cross-fitting

No held-out labels of the target outer fold are used for score fitting,
calibration, threshold selection, or normalization.

1. **LOSO** (primary): outer `GroupKFold(n_splits=5)` grouped by `seed`
   (each outer test fold = one seed's 12 cards). For each outer fold, fit
   score/transform on issued rows of the other 4 seeds; inner calibration
   folds = leave-one-seed-out within those 4 seeds.
2. **Window-grouped (WG)** (primary, stricter): outer
   `GroupKFold(n_splits=5)` grouped by `va_index` (original TRAIN window), so
   the same official-TRAIN window never appears in outer train and outer test.
   Inner calibration folds = `GroupKFold(n_splits=min(4,#groups))` grouped by
   `va_index` within outer-train only.
3. **LODO** (secondary transportability): hold out an entire dataset; fit
   score model on issued rows from all other datasets' blocks; calibration
   thresholds from other datasets only (nested leave-one-other-dataset-out for
   logistic models where possible). For unfitted formula scores, ranking is
   unchanged but threshold rules are calibrated on other datasets. This tests
   cross-dataset base-rate/feature shift.

All splits are deterministic (sklearn GroupKFold, no shuffling). For each
outer fold we store audit info (sizes, train/test group overlap = none,
train positives, chosen q/threshold). Logistic models: median impute + z-score
fitted on inner/outer training issued rows only, drop zero-variance columns,
L2 `LogisticRegression(C, max_iter=2000, solver="lbfgs", random_state=0)`;
if training has one class, return that class rate constant. Formula scores are
fixed transformations applied per card (no training). Rank-average score uses
empirical CDFs from training-fold issued rows only.

## 4. Candidate scores (pre-specified family)

All primary independent features are working-only and exclude held-out,
transport, delay, and final-label gates. `W` is included as the existing
working confidence baseline with an explicit gate-circularity caveat (W
aggregates working-only gate diagnostics that overlap the L4 gates and
correlate with specificity).

### A. Unfitted single scores / formula scores

Orientation is pre-specified from feature definition (higher score = more
selective confidence):

- `W` (existing working confidence; circularity caveat)
- `p_target_after` (+)
- `margin_top1_top2_after` (+)
- `entropy_after` (-)
- `interval_len_frac` (-)
- `dist_work_ratio_bank` (+)
- `dist_work_ratio_target_pool` (+)
- `donor_p_target_work_mean` (+)
- `target_pool_frac_correct` (+)
- `cand_margin_mean` (+)
- `selected_min_target_margin_working` (+)

Secondary **circular gate-proxy diagnostics** (working-only, not proposed as
gate-free): `g_spec_rank`, `g_seam_work`, `g_minimal`, `g_noise_rank_count`.

### B. Fixed small L2 logistic scores (fit in-fold on issued rows only)

- `SC12_C0.03` — existing 12 SC-core features, C=0.03 (baseline score).
- `SC12_C0.3` — same, C=0.3 (regularization sensitivity).
- `SC6_C0.03` — `p_target_after`, `margin_top1_top2_after`,
  `interval_len_frac`, `dist_work_ratio_bank`,
  `donor_p_target_work_mean`, `target_pool_frac_correct`.
- `SC4_C0.03` — `margin_top1_top2_after`, `interval_len_frac`,
  `dist_work_ratio_bank`, `donor_p_target_work_mean`.
- `SC4_after_C0.03` — `p_target_after`, `margin_top1_top2_after`,
  `entropy_after`, `interval_len_frac`.
- `SCfull_C0.01` and `SCfull_C0.1` — all 56 independent working-only
  features with strong L2 regularization (upper-bound/complexity reference,
  not a "simple" recipe).
- `W_plus_SC4_C0.03` — SC4 + W (circularity diagnostic).
- `GateComponents_C0.03` — logistic on 4 working gate diagnostics (circular
  diagnostic only).
- `SC6_rankavg` — equal-weight average of training-fold empirical-CDF
  percentiles of the 6 oriented SC6 features (rank-based, no coefficients).

All additional scores inspected after results (if any) are reported as
**post-hoc exploratory** and not treated as pre-specified evidence.

## 5. Calibration / threshold policies evaluated per score

For each block and cross-fit mode (LOSO, WG; LODO secondary) evaluate:

1. `top25_pooled` — select top `ceil(0.25*60)=15` issued outer-OOF cards by
   score (fixed-coverage batch rule; label-free).
2. `top25_seed` — within each held-out seed's 12 cards select top
   `ceil(0.25*12)=3` issued cards by score (seed-stratified fixed coverage;
   label-free). If a seed has <3 issued, take all issued (coverage may fall).
3. `iso_tau05_topup` — per outer fold fit isotonic regression on inner-OOF
   issued scores vs training L3 labels; map outer scores to calibrated
   probabilities; select issued cards with p >= 0.50; if fewer than 15, top up
   by calibrated score among remaining issued cards to 15 (if >15, keep all).
   This is the existing style threshold+top-up rule with honest inner
   calibration.
4. `empq25_topup` — per outer fold choose tau as the score threshold selecting
   the top 25% of inner-OOF training cards (label-free target-TRAIN empirical
   coverage calibration; unissued = -inf); apply tau to outer issued scores;
   if fewer than 15 selected, top up by score among issued to 15.
5. `nested_prec_q` — per outer fold, using inner-OOF scores/labels and inner
   fold batches, choose the largest per-batch coverage quantile q in
   `{1/12,...,12/12}` whose inner point L3 precision is >= 0.80; fallback
   q=0.25 if none qualifies. Apply top `ceil(q * n_outer_fold)` issued cards
   per outer fold and pool. (Honest nested coverage-policy analog of the
   amendment-A1 rule.)

For completeness we also record raw threshold-0.50 selection without top-up
for the isotonic-calibrated scores (`iso_tau05_raw`, diagnostic only) and
score ranking AUC/AP among issued cards where defined.

## 6. Aggregation, decision rule, deliverables

- Per-block pass table for every score x policy x mode; pass rates overall,
  among L3+ >=30% blocks, and by dataset/model/config; Wilson CI per block;
  L4+ secondary pass metrics.
- Primary cross-fit pass requires the same score+policy to pass in BOTH LOSO
  and WG. LODO reported separately.
- A **genuinely improved generalizing policy** is pre-specified here as:
  a single fixed score+calibration/threshold recipe that passes >= 50% of
  L3+>=30% clean blocks in both LOSO and WG, includes passes in at least two
  datasets and two model families, and improves materially over the frozen
  SC12 recipe (LOSO/WG pass counts). If this is met, fit and freeze a recipe
  per target dataset/model on all official TRAIN cards and draft (not execute)
  a one-shot TEST protocol for an unburned dataset/model. If not met, report
  an honest negative/mixed result identifying the best simple score, pass
  counts, and failure modes.
- Deliverables under `artifacts/selective_policy_improvement_2026_12_20/`:
  `protocol.md`, `analyze_policy.py`, `report.json`, `summary.md`,
  per-block pass table (CSV/JSON), optional frozen recipe + TEST protocol
  draft, logs.
- Honest limitations (also reported): only 60 cards/block from ~36-43 unique
  TRAIN windows reused across 5 split seeds; small calibration sets (inner OOF
  ~36-48 cards, few positives); many blocks have low L3+ base rate or low
  transportation; class imbalance/seed heterogeneity; cross-fitted TRAIN
  estimates optimistic and post-hoc policy comparison across many candidates
  inflates pass counts; W/gate proxies circular; old blocks leakage-marked;
  no new feature extraction or model calls; official TEST never accessed.
