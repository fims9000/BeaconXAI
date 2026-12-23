# TSC missing-metadata feasibility screen 5 (22 Dec 2026): Tools + PhoneHeartbeatSound

Exploratory official **TRAIN only**. New artifacts are only under
`artifacts/tsc_missing_metadata_screen5_2026_12_22/`; no existing file was
modified and no git commit was made. No split other than `"train"` was
requested through the guarded aeon loader and no TEST array was passed to any
loader/parser (`official_test_arrays_read: false` in every feature JSON and
guard report). Note the known aeon Zenodo downloader side effect: sibling
`*_TEST.ts` files exist in the shared cache after download, but they were
never requested, opened, parsed, or inspected by this task.

## Guard status (`loader_guard_self_test.json`)

| Check | Result |
|---|---|
| Guard installed on `aeon.datasets.load_classification` + repo aliases | yes |
| Injected fake loader: forbidden splits rejected | `test`, `TEST`, `validation`, `val`, `""`, `None` |
| Underlying calls for forbidden splits | **0** |
| Allowed `split="train"` call forced/recorded | 1, split `"train"` |
| Real guard self-test (own wrapper + global aeon entry) | both reject `split="test"` with `ValueError` |
| Underlying calls before/after forbidden real self-test | 1 -> 1 (**zero** calls) |
| `official_test_arrays_read` | **false** |

Both screen invocations printed `GUARD_SELF_TEST_OK: true` before any TRAIN
load. The guard is the strict copy from
`artifacts/tsc_missing_metadata_screen3_2026_12_22/{run_search.py,train_only_common.py}`.

## Preprocessing caveat (frozen long-series rectifier)

Both datasets are equal-length univariate with original T > 1500. The frozen
TRAIN rectifier is **right-zero-pad / right-truncate at T_cap=1500**:

- Equal-length T <= 1500: unchanged, no padding.
- Equal-length T > 1500: right-truncate to the first 1500 samples (no padding).
- Unequal-length (general case supported): right zero-pad shorter series and
  truncate > T_cap; target `min(max_T, T_cap)`.

For both datasets here this meant **right-truncation only** (no zero-padding):
~49% of each Tools series and ~51% of each PhoneHeartbeatSound series was
discarded; no re-normalisation was applied. **The identical T_cap=1500
rectifier must be used for TEST if a one-shot frozen test is ever attempted.**
The source arrays were equal-length rectangular official TRAIN arrays; only
this fixed truncation changed T. Resulting T=1500 gives frozen `mixed_b25`
lengths `[5, 7, 9, 12, 16, 20, 24, 75, 120, 165, 240, 330, 450]`.

## Preflight (guarded official TRAIN, 1 attempt each; both `status=ok`)

| Dataset | Original T min/median/max | Resulting shape (n,T,C) | n TRAIN used | Classes (TRAIN counts) | Rectifier | Load s |
|---|---:|---|---:|---|---|---:|
| Tools | 2926 / 2926 / 2926 | (310, 1500, 1) | 310 | chainsaw 81, drill 99, hammer 69, horn 17, sword 44 | right-truncate >1500; no pad | 6.78 |
| PhoneHeartbeatSound | 3053 / 3053 / 3053 | (424, 1500, 1) | 424 | artifact 29, extrahls 27, extrastole 29, murmur 88, normal 251 | right-truncate >1500; no pad | 10.08 |

No subsample was needed (`n<=5000`). No load failed or timed out.

Optional `DREAMERA`/`DREAMERV` were **not attempted**: per
`zenodo_train_header_audit.json`, each TRAIN `.ts` is ~5.19 GB (record total
~6.28 GB) and multivariate (`univariate=false`), so loader/size is not
reasonable; recorded in `prefilter_skips.json`.

## Screen (1 seed 20262101 x 12 cases, mixed_b25, length_balanced, working)

| Dataset | Model | Issued | L3 | L4 | L5 | Val acc | Donor acc | Strong? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Tools | extra_trees_current12 | 11 | 0 | 0 | 0 | 0.753 | 0.621 | no |
| Tools | logreg_flat | 11 | 3 | 0 | 0 | 0.194 | 0.167 | no |
| PhoneHeartbeatSound | extra_trees_current12 | 9 | 0 | 0 | 0 | 0.633 | 0.663 | no |
| PhoneHeartbeatSound | logreg_flat | 12 | 1 | 1 | 0 | 0.406 | 0.315 | no |

Strong rule: L3+ >=5/12 and L4+ >=3/12, or L3+ >=8/12. **No block meets it**
(max L3 = 3/12, max L4 = 1/12).

### Screen sampling caveat and class-conditional view

The inherited `audit._select_cases` picks one case per true class then fills in
validation order; because original TRAIN rows are ordered by class, the 12-case
screen contains **8 class-0 cases and 1 of each other class** for both datasets
(Tools class 0 = chainsaw; PhoneHeartbeatSound class 0 = minority artifact,
29/424). Class-conditional screen L3:

- Tools / logreg: chainsaw 2/8, drill 1/1, other classes 0/1 each; L4 0.
- Tools / ET: all 0.
- PhoneHeartbeatSound / logreg: normal (class 4) 1/1 has both L3 and L4; all
  other classes 0; note class 4 had only one sampled case.
- PhoneHeartbeatSound / ET: all 0.

Thus the screen is dominated by class 0 and has low per-class power. Even
reading class-conditionally, no block shows broad verification support.

## Dev and policy results

Not triggered: no block met the strong rule, so the pre-registered 5-seed dev
(`20262101..20262105`) and fixed selective policies
(SC6/H4/H1/H5/W/shortest/PV4 via
`artifacts/selective_v3_2026_12_22/analyze_v3.py`) were **not run**. The
optional two extra 5-seed sets (`run_dev_120.py`) were also not run. No
`dev/` feature files or `dev_policy_report.json` exist for this directory.

## Conclusion

Neither `Tools` nor `PhoneHeartbeatSound` merits escalation to a frozen
one-shot TEST protocol from this TRAIN-only screen. Tools `extra_trees_current12`
has reasonable validation accuracy (0.753) but zero L3/L4 verification, while
`logreg_flat` is near chance (val 0.194 / donor 0.167) with 3/12 L3 and no L4.
PhoneHeartbeatSound has no L3/L4 for ET (val 0.633 / donor 0.663) and only one
L3/L4 case for logreg (val 0.406 / donor 0.315). Both are further subject to
the T_cap=1500 right-truncation preprocessing caveat and the class-imbalanced
12-case screen sampling; a balanced 5-seed dev was intentionally not triggered
per protocol. `DREAMERA`/`DREAMERV` were skipped on size/multivariate grounds.
No TEST was opened and no freeze was performed.
