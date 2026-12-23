# TSC missing-metadata feasibility screen 5 (22 Dec 2026): Tools + PhoneHeartbeatSound

Exploratory official **TRAIN only**. All new artifacts are under
`artifacts/tsc_missing_metadata_screen5_2026_12_22/`; no existing file was
modified and no git commit was made. No split other than `"train"` was
requested or read through the guarded aeon loader; no official TEST array was
requested/read (`official_test_arrays_read: false`). Note: the aeon Zenodo
downloader materializes sibling record files in the shared cache as a known
download side effect (as recorded in `zenodo_train_header_audit.json`); only
TRAIN arrays were passed to any loader/parser. No TEST array was requested,
read, or inspected.

## Scope

Two remaining unburned, univariate, moderate-size `tsc_zenodo` keys from
`artifacts/tsc_missing_metadata_screen_2026_12_22/zenodo_train_header_audit.json`
(Tools: T=2926, 5 classes, TRAIN ~9 MB; PhoneHeartbeatSound: T=3053, 5 classes,
TRAIN ~15 MB). Optional `DREAMERA`/`DREAMERV` were not attempted: each TRAIN
`.ts` is ~5.19 GB (record total ~6.28 GB) and multivariate (`univariate=false`),
so loader/size is not reasonable (recorded in `prefilter_skips.json`).

## Strict TRAIN-only guard

Copied from `artifacts/tsc_missing_metadata_screen3_2026_12_22/run_search.py` +
`train_only_common.py`. The guard wraps `aeon.datasets.load_classification`
(and already-imported repository aliases) and raises `ValueError` for ANY
split != exact `"train"` BEFORE calling the underlying loader. Self-tests are
written to `loader_guard_self_test.json`.

## Frozen long-series rectifier (TRAIN, and same for TEST if ever frozen)

Because both datasets have equal-length univariate series with T > 1500, a
documented fixed **right-zero-pad / right-truncate rectifier at T_cap=1500** is
frozen for TRAIN loads:

- Equal-length T <= T_cap: unchanged (no padding).
- Equal-length T > T_cap: right-truncate to the first 1500 samples (no padding).
- Unequal-length (general case supported): right zero-pad shorter series,
  truncate series > T_cap; target length min(max_T, T_cap).

Original T min/max and resulting shape are recorded in
`screen/dataset_preflight.json`. **The identical T_cap=1500 rectifier must be
used for TEST if a one-shot frozen test is ever attempted.** Caveat: truncation
discards the tail (~49% of Tools and ~51% of PhoneHeartbeatSound series) and
no re-normalisation is applied; this is a fixed preprocessing choice, not a
claim of invariance.

## Screen and escalation

1 seed (`20262101`) x 12 validation cases, models `logreg_flat` and
`extra_trees_current12`, config `mixed_b25` with T=1500 adaptive lengths
`[5, 7, 9, 12, 16, 20, 24, 75, 120, 165, 240, 330, 450]`,
`candidate_selection="length_balanced"`, `target_selection="working"`.
Donor-isolated 70/30 + 70/30 TRAIN splits from the frozen
`artifacts/next_clean_candidate_2026_12_19/run_dev.py`. Loads: at most two
attempts, skipped if failed/timeout/huge memory (none failed).

Escalate to 5-seed dev (`20262101..20262105`, 12 cases/seed) only if a block
is strong on screen: L3+ >=5/12 and L4+ >=3/12, or L3+ >=8/12. For strong
dev blocks, evaluate fixed policies SC6/H4/H1/H5/W/shortest/PV4 via
`artifacts/selective_v3_2026_12_22/analyze_v3.py` helpers, optionally add two
more 5-seed sets with `artifacts/expanded_fresh_search3_2026_12_22/run_dev_120.py`.
