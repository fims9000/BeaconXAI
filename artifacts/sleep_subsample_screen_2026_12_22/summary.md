# Sleep TRAIN-only screen/dev summary (22 Dec 2026)

## Guard and data provenance

- Strict TRAIN-only guard copied unchanged from
  `artifacts/expanded_fresh_search5_2026_12_22/train_only_common.py`; guard
  self-test `loader_guard_self_test.json`: `official_test_arrays_read: false`,
  injected fake-loader self-test `ok: true` with
  `underlying_calls_for_forbidden_splits: 0`, real guard self-test `ok: true`,
  `zero_underlying_calls_for_test: true`. Every feature JSON records
  `official_test_arrays_read: false` and `loader_rejects_non_train: true`.
- No `split="test"` call was made and no TEST array was loaded/parsed.
  Implementation note: aeon's Zenodo downloader fetches all files in record
  15526565 (`Sleep_TRAIN.ts` and `Sleep_TEST.ts`) into the cache on first
  download; only `Sleep_TRAIN.ts` was parsed/loaded by the guarded TRAIN call.
- Loaded official TRAIN: `n=2,394`, shape `T=178, C=1`, classes
  `["0","1","2","3","4"]`, counts `{0:269, 1:161, 2:1107, 3:346, 4:511}`
  (imbalanced: class 2 = 46.2%, class 1 = 6.7%). Load 3.62 s cold, 0.06 s warm.
- **Metadata discrepancy:** aeon metadata/audit reports TrainSize=478,785 and
  TestSize=90,315, but the actual Zenodo `Sleep_TRAIN.ts` (4.35 MB) contains
  2,394 official TRAIN windows. Because 2,394 < requested subsample 3,000, no
  subsampling occurred: **full official TRAIN was used**, not a subsample.
  Sleep is therefore tractable full-size, contrary to the audit's
  "impractical full-size" note. See `dataset_preflight.json` and
  `subsample_indices.json` (identity indices 0..2393).

## Screen (1 seed 20262101 x 12 cases, `mixed_b25`, budget 25)

| Model | Issued | L3 | L4 | L5 | Val acc | Donor acc | Wall s | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| logreg_flat | 8 | 2 | 2 | 1 | 0.412 | 0.394 | 2.6 | weak |
| extra_trees_current12 | 12 | 8 | 3 | 2 | 0.573 | 0.602 | 12.3 | strong -> dev |

`extra_trees_current12` met the strong criterion (`L3 >= 8/12`, and also
`L3 >= 5/12 and L4 >= 3/12`), so 5-seed dev was run for it.

## Dev (5 seeds x 12 = 60 cards, official TRAIN only)

| Model | Issued | L3 | L4 | L5 | Val acc (mean) | Donor acc (mean) | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| extra_trees_current12 | 52/60 | 12 (20.0%) | 5 (8.3%) | 3 (5.0%) | 0.584 | 0.586 | 66.9 |

Per seed: n_fit=1172, n_donor=503, n_val=719; val acc 0.573-0.593, donor
acc 0.555-0.608. L3+ rate 20% is below the 30% eligibility rate.

### Fixed selective policies (top-25% pooled = 15 selected, LOSO / WG)

| Policy | L3 hits /15 | L3 precision | L4 hits /15 | Pass |
|---|---:|---:|---:|---|
| H1_rankavg_W_disttp | 2 | 13.3% | 2 | no |
| H4_decomp_T_W | 3 | 20.0% | 3 | no |
| H5_rankavg_W_disttp_gapmax | 2 | 13.3% | 1 | no |
| SC6_rankavg | 3 (WG 2) | 20.0% (WG 13.3%) | 0 | no |
| W_single | 4 | 26.7% | 4 | no |
| shortest_interval | 4 | 26.7% | 0 | no |

Full details in `dev_policy_report.json`. No policy approaches the 0.80
precision / 0.25 coverage pass bar (best 4/15 = 26.7%).

## Conclusion

Sleep is **not** infeasible: the actual official TRAIN split is only 2,394
windows and was used in full (no subsample). However, the full-TRAIN dev
signal is weak (L3 12/60 = 20%, L4 5/60 = 8.3%, no selective policy passes;
best top-25% L3 precision 26.7%). Sleep does **not** merit a clean TEST /
freeze protocol now. Any future audit should correct the metadata
TrainSize/TestSize discrepancy; no subsample protocol is needed.
