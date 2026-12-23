# TSC missing-metadata screen 4 (22 Dec 2026): remaining small/medium tsc_zenodo keys

Exploratory official **TRAIN only**. All new artifacts are under
`artifacts/tsc_missing_metadata_screen4_2026_12_22/`; no existing file was
modified and no git commit was made. No split other than `"train"` was
requested or read from the guarded aeon loader. Every feature JSON has
`official_test_arrays_read: false`, `loader_rejects_non_train: true`, and
`target_selection: "working"`. As in screen3, the aeon Zenodo downloader
materializes both TRAIN and TEST files in the shared cache as a download side
effect; only TRAIN arrays were passed to the loader/parser.

## Guard self-test (`loader_guard_self_test.json`)

| Check | Result |
|---|---|
| Guard installed on `aeon.datasets.load_classification` + repo aliases | yes (4 aliases patched) |
| Injected fake loader: forbidden splits rejected | test, TEST, validation, val, "", None |
| Underlying calls for forbidden splits | **0** |
| Allowed `split="train"` call forced/recorded | 1, split="train" |
| Real guard self-test (`own wrapper` + global aeon entry) | both reject `split="test"` with ValueError |
| Underlying calls before/after forbidden real self-test | 1 / 1 (**zero** calls) |
| `zero_underlying_calls_for_test` | **true** |
| `official_test_arrays_read` | **false** |

Guard and loader are strict copies from
`artifacts/tsc_missing_metadata_screen3_2026_12_22/` (`train_only_common.py`
unchanged; `run_search.py` CANDIDATES adapted and a >9-channel skip added).
No ragged data were encountered, so no padding/truncation was applied.

## Preflight (guarded official TRAIN only, max 2 attempts each)

| Dataset | T | C | n_train (used) | Classes (counts) | Load s | Status |
|---|---:|---:|---:|---|---:|---|
| AutomotiveRoadTrials | 300 | 8 | 153 (153) | fault 32, normal 121 | 2.64 | ok; equal-length, screened |
| AppliancesEnergy_disc | 144 | 24 | 95 (95) | 0.0: 64, 1.0: 31 | 2.99 | **skipped: C=24 > 9** |
| SPHERE-WUS | 214 | 45 | 44 (44) | 0: 15, 1: 29 | 5.15 | **skipped: C=45 > 9** |
| UIPRMD-SSS-C | 66 | 66 | 90 (90) | 0: 45, 1: 45 | 4.43 | **skipped: C=66 > 9** |

All four headers were `univariate: false`; channel counts are not in
`zenodo_train_header_audit.json`, so the guarded TRAIN load was needed to
record C. All TRAIN files are 2-8 MB (<50 MB); none needed subsampling. The
three skipped sets were not screened (no feature extraction, no dev).
`preflight_only.py` is the preflight driver; `screen/dataset_preflight.json`
holds the machine-readable record.

## Screen (1 seed 20262101 x 12 cases, mixed_b25, length_balanced, working)

| Dataset | Model | Issued | L3 | L4 | L5 | Val acc | Donor acc | Strong? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| AutomotiveRoadTrials | logreg_flat | 2 | 1 | 0 | 0 | 0.826 | 0.727 | no |
| AutomotiveRoadTrials | extra_trees_current12 | 0 | 0 | 0 | 0 | 0.870 | 0.848 | no |

Strong rule: L3+ >=5/12 and L4+ >=3/12, or L3+ >=8/12. Neither block is
strong (best L3+ = 1/12), so **no 5-seed dev, no extra seed sets, and no
fixed-policy evaluation were run**; dev and policy tables are therefore
empty by protocol.

## Conclusion

None of the four candidates merits a frozen TEST run. Three
(`AppliancesEnergy_disc`, `SPHERE-WUS`, `UIPRMD-SSS-C`) exceed the 9-channel
cap (24, 45, 66 channels) and were recorded and skipped. The only feasible
dataset, `AutomotiveRoadTrials` (T=300, C=8, n=153, class imbalance
32/121), failed the screen escalation rule on both models (logreg issued only
2/12 cards with L3=1, L4=0; ET issued 0/12), despite decent base accuracy
(0.826/0.870 val). No TEST split was opened and no candidate is proposed for
freezing.
