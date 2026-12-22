# Sleep TRAIN-only subsample screen protocol (22 Dec 2026)

Exploratory, bounded screen of the remaining unburned dataset `Sleep`
(aeon `tsc_zenodo` key 15526565; metadata TrainSize 478,785, TestSize 90,315,
T=178, 5 classes, C=1). Official TRAIN only; strict guard rejects any split
!= exact `"train"` before the underlying aeon loader is called. No official
TEST array is requested or read. New files only under this directory; no
existing file modified; no git commit.

## Scope and hard constraints

- Split: only `load_classification(name="Sleep", split="train")` through the
  guarded loader copied from `artifacts/expanded_fresh_search5_2026_12_22`
  (`train_only_common.py`). Guard self-test must record
  `official_test_arrays_read: false` and zero underlying calls for forbidden
  splits.
- If the official TRAIN download/load fails or times out, record the exact
  error in `train_load_error.json` and stop; do not work around by loading
  TEST.
- Because full TRAIN (478,785 windows) is impractical for screening, a fixed
  deterministic stratified subsample is taken from official TRAIN with
  `sklearn.model_selection.train_test_split(..., train_size=3000,
  stratify=y, random_state=20262101)`, sorted by original index. Exact
  official n, subsample n, and per-class counts are saved in
  `dataset_preflight.json` and `subsample_indices.json`. Full TRAIN is NOT
  used for screening/dev; any conclusion is subsample-limited.

## Screen (1 seed x 12 cases)

- Config: frozen `mixed_b25` lengths via `run_dev.config_lengths(T, ...)`
  (`T=178`), derived from frozen `artifacts/next_clean_candidate_2026_12_19/run_dev.py`.
- `candidate_selection="length_balanced"`, `selection="working"`, budget 25,
  n_random 100, specificity_threshold 0.10, selector `ranked_cal`,
  max_intervals 1, beam_width 15, max_changed_fraction 0.35.
- Seed 20262101; 12 validation cases selected by frozen `audit._select_cases`.
- Models: `logreg_flat` first. If L3+ is not clearly weak, also run
  `extra_trees_current12` (runtime permitting; if too slow, record).
- Report issued / L3 / L4 / L5 / validation accuracy / donor accuracy / wall
  time.
- Strong-signal criterion for dev: (L3+ >= 5/12 AND L4+ >= 3/12) OR
  L3+ >= 8/12.

## Dev and fixed selective policies (only if screen strong)

- 5 seeds 20262101..20262105 x 12 cases = 60 cards, same subsample/config.
- Evaluate fixed selective policies H1/H4/H5/SC6/W/shortest-interval using
  `artifacts/selective_v3_2026_12_22/analyze_v3.py` helpers (adapted driver
  in this directory), primary top-25% pooled, LOSO and window-grouped modes.
- Mark subsample caveat and that full TRAIN was not used; a full-TRAIN or
  larger pre-specified subsample protocol would be required before any TEST.
