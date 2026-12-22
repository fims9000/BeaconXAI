# TSC missing-metadata sibling screen: FloodModeling2_disc / FloodModeling3_disc (22 Dec 2026)

Exploratory official TRAIN only. Strict TRAIN-only guard copied from
`artifacts/tsc_missing_metadata_screen_2026_12_22/` (`train_only_common.py` +
`run_search.py`): any split != "train" is rejected BEFORE the underlying aeon
loader is called; no `split="test"` array is ever requested/read
(`official_test_arrays_read: false` in every artifact; injected-fake and real
guard self-tests must show zero underlying calls for forbidden splits). New
files are written only under `artifacts/tsc_missing_metadata_screen2_2026_12_22/`;
no existing file is modified and no git commit is made.

## Scope and family-overlap disclosure

Both keys are unburned `tsc_zenodo` keys per
`artifacts/tsc_missing_metadata_screen_2026_12_22/audit_108.json` and
`remaining_unburned.json` (not in test-usage audit / burned_tests.md, zero
pre-existing name hits). They are **sibling variants of FloodModeling1_disc**
(same `FloodModeling*Discrete` family; univariate, T=266, binary labels
0.0/1.0, same Zenodo record series). FloodModeling1_disc has already been
screened/dev'd (TRAIN-only) and a frozen one-shot TEST protocol drafted in
`artifacts/confirmatory_flood_sc6_test_protocol_2026-12-22.md` (TEST not
opened by this run). Any positive result here is NOT independent of that
family and must be disclosed as within-family replication/overlap, not a novel
independent dataset family.

## Screen

1 seed (`20262101`) x 12 validation cases, models `logreg_flat` and
`extra_trees_current12`, config `mixed_b25` (lengths = union of short7 and
adaptive6 from frozen `artifacts/next_clean_candidate_2026_12_19/run_dev.py`;
budget 25, n_random 100, specificity 0.10, ranked_cal, length_balanced,
working target selection, donor-isolated 70/30 + 70/30 TRAIN splits; same as
the prior screen). Zenodo at most initial attempt + 2 retries on timeout;
record preflight shape/T/C/classes/class counts/load time, skip if failed.
If official TRAIN n>5000, a documented stratified 1500-window TRAIN subsample
(seed 20262100) is used and flagged.

Strong screen rule: L3+ >= 5/12 and L4+ >= 3/12, or L3+ >= 8/12 (per block,
any model).

## Dev (only strong screen blocks)

`extra_trees_current12` / `mixed_b25` with three independent 5-seed x 12-case
sets (cases-per-class 6 -> 60 cards each for 2 classes):
- set1: seeds 20262101-20262105, tag none;
- set2: seeds 20262106-20262110, tag `s20262106`;
- set3: seeds 20262111-20262115, tag `s20262111`.
Generator: `artifacts/expanded_fresh_search3_2026_12_22/run_dev_120.py`
(strict guard, `--cases-per-class 6`, `--seed-start`, `--tag`, writes
`<outdir>/features/`). If logreg is also strong, optionally dev it too.

## Fixed selective policies

Evaluate SC6, H4, H1, H5, W, shortest-interval, PV4 with helpers imported from
`artifacts/selective_v3_2026_12_22/analyze_v3.py` exactly as in
`artifacts/tsc_missing_metadata_screen_2026_12_22/analyze_dev_policies.py` /
`flood_dev_policy_extra.json` (PV4 spec from
`artifacts/preverification_selective_2026_12_22/run_preverification.py`:
rankavg of `dist_work_ratio_target_pool`, `cand_margin_std`,
`donor_p_target_work_mean`, signs +,+,+). No aeon needed for analysis.
