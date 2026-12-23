# TSC missing-metadata feasibility screen 4 (22 Dec 2026)

Exploratory official TRAIN only. Strict guard copied from
`artifacts/tsc_missing_metadata_screen3_2026_12_22/run_search.py` +
`train_only_common.py`: rejects any split != "train" before the underlying
aeon loader is called; no official TEST arrays requested/read
(`official_test_arrays_read: false`). New files are written only under
`artifacts/tsc_missing_metadata_screen4_2026_12_22/`; no existing file is
modified and no TEST split is opened.

## Scope

Four unattempted small/medium `tsc_zenodo` keys from
`zenodo_train_header_audit.json`: `AutomotiveRoadTrials` (T=300, binary),
`AppliancesEnergy_disc` (T=144, binary), `SPHERE-WUS` (T=214, binary),
`UIPRMD-SSS-C` (T=66, binary). TRAIN files ~2-8 MB compressed. Loads are
guarded official TRAIN only, at most two attempts per dataset. A dataset with
>9 channels or >50 MB train is recorded and skipped rather than screened; if
official TRAIN n>5000, a documented stratified 1500-window TRAIN subsample
(seed 20262100) is used and flagged. Equal-length TRAIN passes through
unchanged; ragged data (none expected) would use right zero-pad/truncate to
T_cap = min(max_T, 1500) as in screen3.

## Screen, dev, policies

Screen: 1 seed (`20262101`) x 12 validation cases, models `logreg_flat` and
`extra_trees_current12`, config `mixed_b25`, working target selection,
length_balanced candidate selection (frozen donor-isolated splits from
`artifacts/next_clean_candidate_2026_12_19/run_dev.py`). Escalate to 5-seed
dev (`20262101..20262105`) only if strong: L3+ >=5/12 and L4+ >=3/12, or
L3+ >=8/12 (per block, any model). If strong dev and time permits, add two
more 5-seed sets via `artifacts/expanded_fresh_search3_2026_12_22/run_dev_120.py`
(`--cases-per-class 6`, `--seed-start 20262106/20262111`).

Evaluate fixed selective policies SC6/H4/H1/H5/W/shortest/PV4 on dev feature
JSONs with `artifacts/selective_v3_2026_12_22/analyze_v3.py` helpers through
`analyze_dev_policies.py`. No TEST opened; no freeze in this task.
