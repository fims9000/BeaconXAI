# TSC missing-metadata screen 3 (22 Dec 2026): Asphalt*_Uni + AconityMINIPrinterLarge

Exploratory official **TRAIN only**. All new artifacts are under
`artifacts/tsc_missing_metadata_screen3_2026_12_22/`; no existing file was
modified and no git commit was made. No split other than `"train"` was
requested or read from the guarded aeon loader. Every feature JSON has
`official_test_arrays_read: false` and `target_selection: "working"`.
Note: the aeon Zenodo downloader materializes both TRAIN and TEST files in
the shared cache as a known download side effect (as already noted in
`zenodo_train_header_audit.json`); only TRAIN arrays were passed to any
loader/parser. No TEST array was requested, read, or inspected.

## Guard self-test (`loader_guard_self_test.json`)

| Check | Result |
|---|---|
| Guard installed on `aeon.datasets.load_classification` + repo aliases | yes |
| Injected fake loader: forbidden splits rejected | test, TEST, validation, val, "", None |
| Underlying calls for forbidden splits | **0** |
| Allowed `split="train"` call forced/recorded | 1, split="train" |
| Real guard self-test (`own wrapper` + global aeon entry) | both reject `split="test"` with ValueError |
| Underlying calls before/after forbidden real self-test | 1 / 1 (**zero** calls) |
| `official_test_arrays_read` | **false** |

The guard is the strict copy from `tsc_missing_metadata_screen_2026_12_22`
(`run_search.py` + `train_only_common.py`). `run_dev_120.py` was invoked via
a new-dir launcher (`launch_dev_120_ragged.py`) that adds the same train-only
guard plus the ragged TRAIN rectifier below; its own forbidden-test probe
printed `{"guard_rejection": "forbidden split 'test'..."}` in both extra runs.
No download ultimately failed; the initial Asphalt loads failed only because
the frozen rectangular loader rejects unequal-length TRAIN series.

## Preflight (official TRAIN only)

| Dataset | T | C | n_train (used) | Classes (counts) | Notes |
|---|---:|---:|---:|---|---|
| AsphaltObstaclesUni | 736 | 1 | 390 (390) | raised_crosswalk 80, raised_markers 93, speed_bump 106, vertical_patch 111 | ragged; orig T min/median/max 111/277/736; T_cap=736 |
| AsphaltRegularityUni | 1500 | 1 | 751 (751) | deteriorated 370, regular 381 | ragged; orig T min/median/max 95/335/4201; T_cap=1500 |
| AsphaltPavementTypeUni | 1500 | 1 | 1055 (1055) | cobblestone 263, dirt 384, flexible 408 | ragged; orig T min/median/max 96/413/1543; T_cap=1500 |
| AconityMINIPrinterLarge | 300 | 1 | 2403 (2403) | 0: 1585, 1: 818 | equal-length; rectangular loader unchanged |

All four headers were univariate, so none was skipped for channels/size.
The three Asphalt TRAIN sets have `equalLength=false`; because the frozen
pipeline requires a rectangular `(n, T, C)` array, TRAIN series were right
zero-padded to `T_cap = min(max_T, 1500)` and series longer than `T_cap`
truncated (Regularity max 4201; Pavement max 1543). Zero is the natural
baseline (signals are mean-zero: means ~0, std 1.7-3.1). No n>5000 subsample
was needed. Raw ragged length stats: `asphalt_ragged_stats.json`.

## Screen (1 seed 20262101 x 12 cases, mixed_b25, length_balanced)

| Dataset | Model | Issued | L3 | L4 | L5 | Val acc | Donor acc | Strong? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| AconityMINIPrinterLarge | ET | 8 | 4 | 3 | 0 | 0.796 | 0.800 | no |
| AconityMINIPrinterLarge | logreg | 11 | 3 | 3 | 1 | 0.761 | 0.778 | no |
| AsphaltObstaclesUni | ET | 12 | 4 | 1 | 1 | 0.718 | 0.780 | no |
| AsphaltObstaclesUni | logreg | 12 | 4 | 4 | 1 | 0.342 | 0.366 | no |
| **AsphaltPavementTypeUni** | **ET** | 12 | **6** | **5** | 2 | 0.874 | 0.910 | **yes** |
| **AsphaltPavementTypeUni** | **logreg** | 12 | **7** | **6** | 0 | 0.473 | 0.495 | **yes** |
| **AsphaltRegularityUni** | **ET** | 11 | **6** | **4** | 0 | 0.987 | 0.994 | **yes** |
| **AsphaltRegularityUni** | **logreg** | 12 | **6** | **6** | 4 | 0.602 | 0.633 | **yes** |

Strong rule: L3+ >=5/12 and L4+ >=3/12, or L3+ >=8/12. ET =
`extra_trees_current12`, logreg = `logreg_flat`.

## Dev (5 seeds 20262101-20262105 x 12 cases = 60 cards each, TRAIN only)

| Dataset / model | Issued | L3 (rate) | L4 | L5 | Val acc | Donor acc |
|---|---:|---:|---:|---:|---:|---:|
| AsphaltRegularityUni / logreg | 55/60 | 33 (55.0%) | 30 | 7 | 0.629 | 0.628 |
| AsphaltRegularityUni / ET | 47/60 | 32 (53.3%) | 25 | 1 | 0.981 | 0.977 |
| AsphaltPavementTypeUni / logreg | 60/60 | 29 (48.3%) | 21 | 3 | 0.488 | 0.485 |
| AsphaltPavementTypeUni / ET | 59/60 | 28 (46.7%) | 25 | 3 | 0.871 | 0.895 |

Fixed selective policies (`top25_pooled`, 15 selected/60 cards; L3 hits
LOSO / WG) on the first dev set:

| Dataset / model | SC6 | H4 | H1 | H5 | W | shortest | PV4 |
|---|---|---|---|---|---|---|---|
| Regularity / ET | 10/15, 10/15 | 14/15, 13/15 | 14/15, 14/15 | 14/15, 14/15 | 13/15, 13/15 | 13/15, 13/15 | 13/15, 13/15 |
| Regularity / logreg | 11/15, 10/15 | 10/15, 11/15 | 11/15, 11/15 | 9/15, 10/15 | 8/15, 8/15 | 10/15, 10/15 | 10/15, 11/15 |
| Pavement / ET | 12/15, 10/15 | 10/15, 10/15 | 12/15, 12/15 | 14/15, 13/15 | 12/15, 12/15 | 7/15, 7/15 | 10/15, 10/15 |
| Pavement / logreg | 8/15, 9/15 | 11/15, 11/15 | 10/15, 10/15 | 7/15, 7/15 | 7/15, 7/15 | 7/15, 7/15 | 8/15, 8/15 |

Because the two ET blocks showed strong first-set dev policies, two extra
5-seed sets were run with `run_dev_120.py` (`--cases-per-class 6`,
`--seed-start 20262106/20262111`, tags `s20262106`/`s20262111`) for those two
ET blocks. For binary Regularity each extra set is 60 cards; for 3-class
Pavement each extra set is 90 cards (18/seed). Policy selection for pooled /
90-card sets uses `k = ceil(0.25*n)` (15 / 23 / 45 / 60).

### Three-set pooled (TRAIN only): `extra_policy_report.json`

| Block | Sets base L3 | Pooled L3 base | SC6 | H4 | H1 | H5 | W | shortest | PV4 |
|---|---|---:|---|---|---|---|---|---|---|
| **Regularity / ET** | 32/60, 24/60, 33/60 | 89/180 = 49.4% | 36/45 (80.0%) | 40/45 (88.9%) | 41/45 (91.1%) | 41/45 (91.1%) | 29/45 (64.4%) | 30/45 (66.7%) | 38/45 (84.4%) |
| Pavement / ET | 28/60, 40/90, 46/90 | 114/240 = 47.5% | 41/60 (68.3%) | 41/60 (68.3%) | 44/60 (73.3%) | 47/60 (78.3%) | 40/60 (66.7%) | 25/60 (41.7%) | 42/60 (70.0%) |

(L3 precision shown; LOSO = WG for all listed points; Regularity H4 WG =
39/45 = 86.7%, PV4 WG = 39/45 = 86.7%.) L4 precision for Regularity pooled:
SC6 36/45 = 80.0%, H4 40/45 = 88.9%, H1/H5 41/45 = 91.1%, PV4 31/45 = 68.9%.
Per-set Regularity H5: 14/15, 13/15, 15/15; SC6: 10/15, 12/15, 14/15;
PV4: 13/15, 14/15, 13/15. Per-set Pavement H5: 14/15, 13/23 (56.5%),
21/23 (91.3%); SC6: 12/15, 12/23 (52.2%), 19/23 (82.6%); PV4: 10/15,
12/23 (52.2%), 19/23 (82.6%).

## Conclusion

- **Yes: `AsphaltRegularityUni` / `extra_trees_current12` / `mixed_b25` merits
  a frozen one-shot TEST protocol.** It is strong on screen (6 L3 / 4 L4),
  stable on 5-seed dev (53.3% L3 overall), and across three independent seed
  sets fixed policies reach 80-91% L3+/L4+ precision: H1/H5 41/45 = 91.1%,
  H4 88.9%, PV4 84.4-86.7%, SC6 80.0%, versus 64-67% for W and shortest-interval
  comparators. Caveats to disclose: Asphalt* T_cap=1500 right zero-pad/truncate
  preprocessing (unequal-length source); H1/H4/H5 and partially SC6 use W or
  gate/post-edit-conditioned features (same circularity caveat as MTW/Flood);
  PV4 (no W) is the cleanest non-W comparator at ~84-87% L3 but only 69-73% L4.
- `AsphaltPavementTypeUni` is **not recommended**: pooled 3-set policies are
  ≤78.3% L3 and unstable (set2 52-57% for SC6/PV4/H5). Neither logreg block
  is strong on policies (max 11/15).
- `AsphaltObstaclesUni` and `AconityMINIPrinterLarge` fail the screen rule;
  no dev/TEST.
- No TEST was opened and no freeze was performed in this task.
