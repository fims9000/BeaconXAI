# TSC missing-metadata screen 6 (22-23 Dec 2026): six remaining tsc_zenodo keys

Exploratory official **TRAIN only**. All new artifacts are under
`artifacts/tsc_missing_metadata_screen6_2026_12_22/`; no existing file was
modified and no git commit was made. No split other than `"train"` was
requested or read through the guarded aeon loader; every preflight record and
guard report has `official_test_arrays_read: false`. As in screens 3-5, the
aeon Zenodo downloader materializes the sibling `*_TEST.ts` file in the shared
cache as a download side effect; those files were never requested, opened,
parsed, or inspected. Record/file sizes for prefiltering came from the public
Zenodo record API (metadata only) on 2026-12-23.

## Guard status (`loader_guard_self_test.json`)

| Check | Result |
|---|---|
| Guard installed on `aeon.datasets.load_classification` + 4 repo aliases | yes |
| Injected fake loader: forbidden splits rejected | `test`, `TEST`, `validation`, `val`, `""`, `None` |
| Underlying calls for forbidden splits | **0** |
| Allowed `split="train"` call forced/recorded | 1, split `"train"` |
| Real guard self-test (own wrapper + global aeon entry) | both reject `split="test"` with `ValueError` |
| Underlying calls before/after forbidden real self-test | 1 -> 1 (**zero** calls) |
| `zero_underlying_calls_for_test` | **true** |
| `official_test_arrays_read` | **false** |

Both `preflight_only.py` and `run_search.py --stage screen` printed
`GUARD_SELF_TEST_OK: true`; `run_search.py --stage screen` exited 0. The guard
is the strict copy of `train_only_common.py` from screen3.

## Preflight (max 2 attempts; prefilter from Zenodo API metadata first)

| Dataset | TRAIN file bytes | T | C | n TRAIN (used) | Classes (TRAIN counts) | Load s | Status / exact reason |
|---|---:|---:|---:|---:|---|---:|---|
| IRDS-SAR | 24,240,292 | 76 | **75** | 218 (218) | `1`: 209, `2`: 9 | 8.94 | **skipped: C=75 > 12** (and >9) |
| KINECAL-3WFV | 18,006,006 | 257 | **75** | 48 (48) | `0`: 43, `1`: 5 | 10.39 | **skipped: C=75 > 12** (and >9) |
| S2Agri-17 | zip 27,880,132,210 | — | — | — | — | — | **skipped before load:** no base TRAIN `.ts`, only `S2Agri-17.zip` 27.88 GB > 50 MB; loader would download full archive then fail looking for base TRAIN/TEST `.ts` |
| S2Agri-34 | zip 27,887,172,459 | — | — | — | — | — | **skipped before load:** no base TRAIN `.ts`, only `S2Agri-34.zip` 27.89 GB > 50 MB; loader would download full archive then fail looking for base TRAIN/TEST `.ts` |
| Skoda | TRAIN 775,803,285 | — | — | — | — | — | **skipped before load:** TRAIN `.ts` ~775.8 MB > 50 MB preflight cap |
| UIPRMD-SL-C | 13,039,105 | 85 | **66** | 122 (122) | `0`: 61, `1`: 61 | 5.75 | **skipped: C=66 > 12** (and >9) |

All three loaded sets succeeded on the **first** attempt (no retries; no load
errors/timeouts this time), were equal-length (`equalLength true`,
`@missing False`), and passed through the frozen `T_cap=1500` rectifier
unchanged (all T <= 1500; no padding/truncation, no n>5000 subsample). Their
TRAIN headers confirm `@univariate false` with `@dimension` 75 / 75 / 66; the
loaded C matches the header exactly (`preflight.log`,
`screen/dataset_preflight.json`, `prefilter_skips.json`).

## Screen, dev, policies

**Not run: no feasible dataset.** All six keys are infeasible under the
strict rule: three exceed the channel cap (`C=75, 75, 66 > 12`; also >9) and
three were prefiltered as missing/huge TRAIN (>50 MB, two ~27.9 GB archives).
Because no key satisfies `C<=9`, no 1-seed screen blocks exist
(`screen_summary.json`: `blocks: []`, `strong_blocks: []`; no feature JSONs).
Consequently the 5-seed dev, the optional two extra 5-seed sets
(`run_dev_120.py`), and fixed-policy evaluation (SC6/H4/H1/H5/W/shortest/PV4)
were not triggered and not run; there is no `dev/` output or
`dev_policy_report.json` for this directory.

## Conclusion

**No candidate merits a frozen TEST run.** Every remaining key from the
screen6 audit is excluded: `IRDS-SAR`, `KINECAL-3WFV`, and `UIPRMD-SL-C` are
multivariate with 75, 75, and 66 channels (>12 cap, discovered only by the
guarded TRAIN preflight load since their headers timed out in the audit),
while `S2Agri-17`/`S2Agri-34` have no base TRAIN `.ts` and only ~27.9 GB zip
archives, and `Skoda` has a ~775.8 MB TRAIN file (>50 MB cap). No TEST split
was opened and no freeze was performed.
