# Expanded fresh unburned dataset search: protocol (22 Dec 2026)

Status: exploratory development on official **TRAIN only**; written before
running any screening/card evaluation in this directory. Official TEST arrays
are never requested or loaded. The only aeon dataset entry point is
`aeon.datasets.load_classification(name=..., split="train", ...)` through a
strict guard that rejects any `split != "train"` **before** calling the
underlying loader; the guard is also monkeypatched onto
`aeon.datasets.load_classification` and any already-imported repository module
reference, and a self-test proves forbidden splits are rejected with zero
underlying calls. Existing repository files are not modified; all new files
live under `artifacts/expanded_fresh_search_2026_12_22/`; no commit/push.

## 1. Candidate metadata filter and unburned check

Source: public metadata table from `aeon.datasets.get_dataset_meta_data()`
(aeon 1.5.0, 190 datasets; no TEST arrays read). Filter:

- `TrainSize >= 200` first; relaxed to `TrainSize >= 150` only because the
  stricter threshold leaves only two zero-mention datasets.
- public `TestSize / NumberClasses >= 20`;
- `2 <= NumberClasses <= 6`;
- `Channels <= 4`;
- `40 <= Length <= 1200`.

Whole-repository unburned check (excluding `.venv`, `.git`, and this new
directory so the check reflects the pre-existing repository baseline):
case-insensitive byte scan of every repository file for the dataset name,
plus extracted text from all `.docx` archives; plus `artifacts/burned_tests.md`
and every JSON report containing `official_test_arrays_read: true`. A dataset
is eligible only if it has **zero** mentions anywhere in the pre-existing
repository and is absent from all burned/test-opened report metadata.

Funnel:

| Stage | n |
|---|---:|
| aeon metadata rows | 190 |
| pass metadata filter with `TrainSize >= 200` | 33 |
| pass metadata filter with `TrainSize >= 150` | 37 |
| zero mentions in pre-existing repo / burned check | **5** |

Only five datasets pass both the requested metadata filter and the strict
zero-mention unburned check. All five are screened (the brief's "up to ~20"
is capped by the actual eligible pool; no mentioned/known dataset is
substituted).

| Dataset | Train | Public Test | Test/class | T | K | C | Type | TRAIN class counts (aeon labels) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Haptics | 155 | 308 | 61.6 | 1092 | 5 | 1 | MOTION | 1:18, 2:34, 3:34, 4:36, 5:33 |
| PowerCons | 180 | 180 | 90.0 | 144 | 2 | 1 | DEVICE | 1:90, 2:90 |
| WormsTwoClass | 181 | 77 | 38.5 | 900 | 2 | 1 | MOTION | 1:76, 2:105 |
| MiddlePhalanxTW | 399 | 154 | 25.7 | 80 | 6 | 1 | IMAGE | 3:57, 4:84, 5:43, 6:30, 7:25, 8:160 |
| DistalPhalanxTW | 400 | 139 | 23.2 | 80 | 6 | 1 | IMAGE | 3:29, 4:28, 5:82, 6:30, 7:18, 8:213 |

TRAIN class counts were verified by loading official TRAIN only before card
screening. Caveats: `MiddlePhalanxTW` and `DistalPhalanxTW` belong to the
bone-age image family related to previously used phalanx tasks (their own
official TEST splits are unburned, disclosed); `Haptics` and
`WormsTwoClass` have the smallest official TRAIN sizes (155/181) and strong
class imbalance; `PowerCons` is the cleanest balanced univariate binary
candidate with moderate T=144. No stock/used UCR names already in the repo
are reused.

Metadata-excluded examples among filtered rows: all other 32 filtered rows
have >=1 mention in pre-existing repository files (including prior fresh
search candidate lists); datasets with `Length=0` variable-length UEA
metadata, `TrainSize < 150`, public `TestSize/NumberClasses < 20`,
`NumberClasses > 6`, or `Channels > 4` are excluded by the requested filter.

## 2. Frozen donor-isolated TRAIN screening protocol

Reuses the frozen `artifacts/next_clean_candidate_2026_12_19/run_dev.py`
feature extraction, model factories, config lengths, split convention and
`analyze_selective.py` SC-core/SC-full cross-fit evaluation (imported, not
edited).

- Seeds: screening seed `20262101`; promising blocks advance to
  `20262101..20262105` (5 seeds, 60 card pairs/block; screening seed included
  as seed 1, disclosed).
- Per seed: stratified 70/30 official TRAIN -> `tr`/`va`
  (`random_state=seed`); stratified 70/30 of `tr` -> disjoint `fit_idx`
  (model fitting only) / `donor_idx` (BeaconExplainer donor bank/calibration
  only, `random_state=seed+1`); overlap check asserted.
- Cases: `scripts.run_counterfactual_card_audit._select_cases(va, y, K,
  limit=12)` -> 12 validation positions per seed.
- Models (frozen factories):
  - `logreg_flat`: `SklearnWindowAdapter(LogisticRegression(C=1.0,
    max_iter=500, random_state=0), scale=True)`
  - `mlp_flat`: `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
    max_iter=80, early_stopping=True, random_state=0), scale=True)`
- Config `mixed_b25`: lengths = union of `short7=(5,7,9,12,16,20,24)` and
  adaptive fractions `(0.05,0.08,0.11,0.16,0.22,0.30)` of `T` rounded and
  clipped to `[2, floor(0.35*T)]` (frozen `T=720` special case retained in
  code but not triggered by these five datasets); `budget=25`, `n_random=100`,
  `specificity_threshold=0.10`, `selector="ranked_cal"`, `max_intervals=1`,
  `beam_width=15`, `max_changed_fraction=0.35`, explicit
  `candidate_selection="length_balanced"`, per-case
  `config.seed = split_seed + validation_position`, explicit leak-free
  `explain_best_target(window, source_id=vpos, selection="working")`.
  `target_selection="working"` is primary. A fixed second-best target variant
  is only permitted as a targeted diagnostic if working-only selection fails
  to produce usable cards; it is not part of the primary screen (and if used
  would be reported separately). No legacy verified selection.

## 3. Screen and decision rule

1-seed × 12 cases per dataset × 2 models = 10 blocks (120 cards). Endpoints:
issued rate, L3+ valid portable (`issued & transport_pass &
specificity_calibrated`), L4+ `strong_except_delay`, L5+ `strong_with_delay`,
L0-L5 distribution, failure reasons, per-class counts, validation/donor
accuracy, mean model calls and seconds/card, wall runtime.

Promising 1-seed combo advances to the 5-seed 60-card dev if:
- leak-free L3+ or L4+ >= 4/12 (33.3%) **and** either top-25% selective
  precision (seed-stratified k=ceil(0.25*12)=3) >= 2/3 or W=1 precision >= 2/3
  at coverage >= 25% (>=3 selected); **or**
- near-miss: >= 3/12 L3+/L4+ with >= 80% selective precision on >= 2 selected.

If a combo is costly (>~2 s/card or long wall time), the screen may be
stopped early or use fewer cases, and that truncation is recorded. For any
promising dataset, rerun the same block(s) with seeds `20262101..20262105`
(5-seed, 60-card dev), save features and compute the frozen SC-core/SC-full
leave-one-seed-out and window-grouped cross-fit selective metrics plus
seed-stratified top-25% metrics (existing `analyze_selective.py` logic).
Pre-specified development gate for drafting a frozen one-shot TEST protocol:
L3+ rate >= 30% (18/60) and a selective policy with cross-fitted/top-25%
precision >= 80% at coverage >= 25%, >=3/5 held-out seeds with per-seed
precision >= 2/3 (or >=80% threshold stability), and hits from >=2 true
classes. Otherwise report negative/near-miss and do not force a TEST.

This search never opens official TEST. Any later clean one-shot TEST requires
a separate frozen protocol committed before opening TEST; none is opened
here.

## 4. Honesty notes

Seeds reuse the same official TRAIN windows; 5-seed blocks are not independent
datasets and cross-fit estimates remain optimistic versus a fresh TEST.
Wilson intervals are marginal. Working-only target selection avoids held-out
verification leakage, but working confidence W contains working-gate proxies;
the cross-fit selective models exclude W/gate/held-out fields via SC-core and
SC-full independent features. Small per-class TRAIN counts (e.g., Haptics
class 1=18, DistalPhalanxTW class 7=18) make donor pools and splits fragile.
No TEST arrays (including cache TEST files that may exist as download side
effects) are read.
