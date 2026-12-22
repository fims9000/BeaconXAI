# Fresh search 8 summary (22 Dec 2026)

## Methodology

Official TRAIN-only screening of unburned, unscreened loader-valid candidates
from `artifacts/candidate_expansion_audit_2026_12_22.md` sections 3-4.
`run_search.py` and `train_only_common.py` were copied/adapted from search5;
the strict guard rejects any split other than exact `"train"` before the
underlying aeon loader is called. All downloads succeeded on the first attempt
(no Zenodo retries needed, no load failures). No dataset from
`burned_tests/` or the audit TEST list was loaded. No existing file was
modified; new files are only under this directory; no commit.

- Screen: 1 seed (20262101) x 12 cases, frozen `mixed_b25` lengths,
  `length_balanced`, working target selection, budget 25 / n_random 100 /
  specificity 0.10 / ranked_cal.
- Models: `logreg_flat` for all four primary datasets and the three optional
  family variants; `extra_trees_current12` also run for all four primary
  datasets and the CricketY/Z variants (only EOGVerticalSignal skipped ET
  after logreg was clearly weak).
- Strong-signal criterion: L3+ >= 5/12 AND L4+ >= 3/12, or L3+ >= 8/12.
- Only CricketX (logreg: L3 5, L4 5) met the criterion among independent
  candidates, triggering 5-seed x 12-case dev. Optional non-independent
  CricketZ also met it on logreg and was dev-checked for family behavior only.

## Guard self-test

`loader_guard_self_test.json`: `official_test_arrays_read: false`;
injected fake-loader self-test `ok: true` (all forbidden splits rejected,
0 underlying calls); real guard self-test `ok: true`,
`zero_underlying_calls_for_test: true`. Every feature JSON also records
`official_test_arrays_read: false` and `loader_rejects_non_train: true`.

## Screen results (1 seed x 12 cases, `mixed_b25`)

| Dataset | Model | Issued | L3 | L4 | L5 | Val acc | Donor acc | Wall s | Result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| CricketX | logreg_flat | 11 | 5 | 5 | 0 | 0.325 | 0.305 | 12.6 | strong -> dev |
| CricketX | extra_trees_current12 | 12 | 4 | 3 | 0 | 0.538 | 0.561 | 70.8 | weak (L3<5) |
| Ham | logreg_flat | 9 | 2 | 2 | 0 | 0.848 | 0.739 | 2.1 | weak |
| Ham | extra_trees_current12 | 10 | 5 | 2 | 1 | 0.545 | 0.696 | 8.7 | weak (L4<3) |
| UWaveGestureLibraryAll | logreg_flat | 12 | 4 | 1 | 0 | 0.814 | 0.836 | 27.9 | weak |
| UWaveGestureLibraryAll | extra_trees_current12 | 12 | 1 | 0 | 0 | 0.379 | 0.429 | 76.5 | weak |
| EOGHorizontalSignal | logreg_flat | 12 | 4 | 0 | 0 | 0.541 | 0.513 | 91.0 | weak |
| EOGHorizontalSignal | extra_trees_current12 | 12 | 1 | 0 | 0 | 0.679 | 0.697 | 118.1 | weak |
| CricketY (non-independent) | logreg_flat | 12 | 4 | 3 | 0 | 0.299 | 0.280 | 15.0 | weak |
| CricketY (non-independent) | extra_trees_current12 | 12 | 2 | 2 | 0 | 0.496 | 0.512 | 54.9 | weak |
| CricketZ (non-independent) | logreg_flat | 12 | 5 | 4 | 0 | 0.359 | 0.280 | 14.2 | strong screen -> dev (family only) |
| CricketZ (non-independent) | extra_trees_current12 | 12 | 2 | 2 | 0 | 0.496 | 0.500 | 65.2 | weak |
| EOGVerticalSignal (non-independent) | logreg_flat | 12 | 1 | 0 | 0 | 0.523 | 0.487 | 80.8 | weak; ET not run |

## Dev results (5 seeds x 12 cases = 60 cards, official TRAIN only)

| Dataset | Model | Issued | L3 | L4 | L5 | Val acc | Donor acc | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CricketX | logreg_flat | 59/60 | 14 (23.3%) | 12 (20.0%) | 0 | 0.296 | 0.310 | 63.0 |
| CricketZ (non-independent) | logreg_flat | 59/60 | 12 (20.0%) | 11 (18.3%) | 0 | 0.340 | 0.256 | 65.7 |

### Fixed selective policies (top-25% pooled, 15 selected; LOSO / window-grouped)

Using `artifacts/selective_v3_2026_12_22/analyze_v3.py` helpers
(`eval_score_mode`, `SCORE_SPECS`; `shortest_interval` = formula
`-total_samples`) via `analyze_dev_policies.py`. Values are L3+ hits/precision;
no policy reaches the 0.80 precision / 0.25 coverage pass bar.

| Policy | CricketX LOSO | CricketX WG | CricketZ LOSO | CricketZ WG |
|---|---|---|---|---|
| H1_rankavg_W_disttp | 7/15 = 46.7% | 7/15 = 46.7% | 4/15 = 26.7% | 4/15 = 26.7% |
| H4_decomp_T_W | 8/15 = 53.3% | 7/15 = 46.7% | 5/15 = 33.3% | 4/15 = 26.7% |
| H5_rankavg_W_disttp_gapmax | 7/15 = 46.7% | 7/15 = 46.7% | 4/15 = 26.7% | 3/15 = 20.0% |
| SC6_rankavg | 6/15 = 40.0% | 6/15 = 40.0% | 5/15 = 33.3% | 6/15 = 40.0% |
| W_single | 7/15 = 46.7% | 7/15 = 46.7% | 5/15 = 33.3% | 5/15 = 33.3% |
| shortest_interval | 5/15 = 33.3% | 5/15 = 33.3% | 6/15 = 40.0% | 6/15 = 40.0% |

Full policy details are in `dev_policy_report.json`. L4+ precision tracks L3+
closely on CricketX (best H4 8/15 = 53.3%); L5+ is 0/60. Dev L3+ rate is below
the 0.30 eligibility threshold on both blocks (23.3%, 20.0%), and model
validation accuracy is near 12-class chance (~8-27%, mean ~30%), indicating
weak learner validity.

## Conclusion

No dataset+model from this search shows a stable selective signal (best dev
top-25% L3+ precision 53.3% on CricketX, far below 80%; no policy passes).
CricketX, Ham, UWaveGestureLibraryAll, and EOGHorizontalSignal are all weak;
the Cricket family variants are non-independent and their screen signal did
not survive dev. No freeze/TEST protocol is warranted for any of them. Sleep
was not run (huge 478,785 TRAIN; would require a documented stratified
subsample screen and has unverified class skew). After this search, no
tractable independent unburned candidate remains from the audit list; the
pool is exhausted unless a pre-specified Sleep subsample protocol is created.
