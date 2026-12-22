# Candidate expansion audit: remaining accessible unburned datasets (2026-12-22)

Read-only metadata/repository audit. No aeon dataset arrays were loaded and no
official TEST split was requested or read. The only new file is this audit.

## 1. Scope and method

Exclusion sources (pre-existing repository evidence):

- `artifacts/test_usage_audit_2026_12_22.md` — 36 datasets with prior official
  TEST access (`lines 5, 7-46`).
- `artifacts/burned_tests.md` — burned registry; adds `MiddlePhalanxTW` to the
  36 (`lines 9-19, 21-37`), giving 37 burned/prior-TEST names in total.
- All repository TRAIN-only search/evaluation work:
  - `artifacts/fresh_dataset_search_2026_12_19/{protocol,summary}.md`
  - `artifacts/expanded_fresh_search*_2026_12_22/{protocol,summary}.md`
  - `artifacts/*_candidate_2026_12_22/protocol.md`
  - `artifacts/replication_candidate_2026_12_19/{protocol,summary}.md`
  - `artifacts/next_clean_candidate_2026_12_19/`, `artifacts/audit_benchmark_2026_12_19/`
  - confirmed TRAIN-only names in `artifacts/test_usage_audit_2026_12_22.md:59-75`.
- `README.md` and `docs/beacon_2026/OVERVIEW_ru.md` were checked for status and
  candidate-exhaustion statements (e.g. `OVERVIEW_ru.md:331-338`).
- aeon 1.5.0 installed in `.venv`: `get_dataset_meta_data()` (190 rows) and
  `aeon.datasets.tsc_datasets.tsc_zenodo` (278 keys). `load_classification`
  validates names against `tsc_zenodo` (`aeon/datasets/_data_loaders.py:1250,
  1624-1627`).

Relaxed metadata filter used here:

- `TrainSize >= 80`
- `24 <= Length <= 1500`
- `2 <= NumberClasses <= 12`
- `Channels <= 9`
- `TestSize / NumberClasses >= 10`

A dataset is listed as remaining only if it is (i) not among the 36 prior-TEST
sets, (ii) not in `burned_tests.md`, (iii) not in any repository TRAIN-only
screening/evaluation path, and (iv) present in `tsc_zenodo` keys.

## 2. Exclusion accounting

| Stage | n |
|---|---:|
| aeon `get_dataset_meta_data()` rows | 190 |
| pass relaxed metadata filter | 73 |
| in `tsc_zenodo` keys (loader-valid) | 67 |
| excluded: prior-TEST/burned | 24 |
| excluded: already TRAIN-only screened/evaluated | 35 |
| **remaining** | **8** |

Funnel details:

- `tsc_zenodo` has 278 keys, of which 108 have no row in
  `get_dataset_meta_data()` and 170 overlap the 190 metadata rows. Twenty
  metadata rows are absent from `tsc_zenodo`; six of those pass the relaxed
  filter: `CardiacArrhythmia`, `Epilepsy2`, `InsectSound`, `MixedShapes`,
  `NerveDamage`, `WalkingSittingStanding`. They are not loader-accessible via
  `load_classification` in aeon 1.5.0 (several were already attempted and
  failed in searches 4/6 or fresh search 19).
- Of the 73 metadata-passing rows, those 6 are excluded as not in
  `tsc_zenodo`; the remaining 67 split into 24 burned/prior-TEST and 35
  already-screened.

The 24 burned/prior-TEST datasets inside the 67 loadable rows are:
`Computers`, `DistalPhalanxOutlineAgeGroup`, `ECG5000`, `ElectricDevices`,
`Epilepsy`, `FordA`, `FordB`, `FreezerRegularTrain`, `LargeKitchenAppliances`,
`MiddlePhalanxOutlineAgeGroup`, `MiddlePhalanxTW`, `Plane`, `PowerCons`,
`ProximalPhalanxOutlineAgeGroup`, `ProximalPhalanxTW`, `RacketSports`,
`SelfRegulationSCP1`, `SelfRegulationSCP2`, `Strawberry`, `SyntheticControl`,
`Trace`, `TwoPatterns`, `UWaveGestureLibrary`, `Wafer`.
This is 23 from the 36 prior-TEST audit plus `MiddlePhalanxTW` from
`burned_tests.md:19`. The other 13 of the 36 fail the relaxed metadata filter
(example reasons: `BasicMotions` TrainSize=40, `PenDigits` Length=8,
`FingerMovements` C=28, `Heartbeat` C=61, `LSST` K=14, `EthanolConcentration`
Length=1751, `CharacterTrajectories` Length=0 and K=20, etc.) and are not in
the loadable 67.

The 35 already-screened/evaluated loadable datasets are:
- fresh search 19: `Blink`, `ChlorineConcentration`, `DistalPhalanxOutlineCorrect`,
  `Earthquakes`, `ElectricDeviceDetection`, `MiddlePhalanxOutlineCorrect`,
  `SharePriceIncrease`, `StarLightCurves`, `Yoga` (`fresh_dataset_search_2026_12_19/summary.md:24-44, 162-165`);
- expanded search 1: `DistalPhalanxTW`, `Haptics`, `WormsTwoClass`
  (`expanded_fresh_search_2026_12_22/summary.md:15-23`);
- expanded search 2: `Fish`, `MedicalImages`, `SemgHandGenderCh2`,
  `UWaveGestureLibraryX`, `UWaveGestureLibraryY`, `UWaveGestureLibraryZ`
  (`expanded_fresh_search2_2026_12_22/protocol.md:7-12`);
- expanded searches 3/5/7: `OSULeaf`, `PhalangesOutlinesCorrect`,
  `ProximalPhalanxOutlineCorrect`, `SmallKitchenAppliances`,
  `SemgHandMovementCh2` (`expanded_fresh_search3_2026_12_22/protocol.md:7-14`;
  `expanded_fresh_search5_2026_12_22/summary.md:6-14`;
  `expanded_fresh_search7_2026_12_22/summary.md:9-23`);
- expanded searches 4/7: `ACSF1`, `Colposcopy`, `ECG200`, `GunPointAgeSpan`,
  `GunPointMaleVersusFemale`, `GunPointOldVersusYoung`, `MelbournePedestrian`,
  `MixedShapesSmallTrain`, `Worms` (`expanded_fresh_search4_2026_12_22/summary.md:8-21`);
- replication candidate 19: `SemgHandSubjectCh2`
  (`replication_candidate_2026_12_19/protocol.md:32-37`);
- confirmed TRAIN-only pre-existing: `ScreenType`, `RefrigerationDevices`
  (`test_usage_audit_2026_12_22.md:68-69`).

## 3. Remaining datasets (8)

All eight names below were checked directly against `tsc_zenodo` keys; all are
present, so no metadata-vs-loader name mismatch applies to the listed eight.
Class-balance notes are based on public metadata averages only (no TRAIN arrays
were loaded); actual per-class skew was not verified.

| Dataset | Train | Test | Test/class | T | K | C | `tsc_zenodo` key | Zero-mention? | Suitability note |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| CricketX | 390 | 390 | 32.5 | 300 | 12 | 1 | 11186304 | yes (0) | Near-balanced 12-class axis series (~32.5 TRAIN/class); T=300 moderate; 390 TRAIN is workable but 12 classes thins per-class donor pools (~6/class after 70/30 splits). |
| CricketY | 390 | 390 | 32.5 | 300 | 12 | 1 | 11186320 | yes (0) | Same family/metadata as CricketX; near-balanced; not independent of CricketX screening. |
| CricketZ | 390 | 390 | 32.5 | 300 | 12 | 1 | 11186333 | yes (0) | Same family/metadata as CricketX; near-balanced; not independent of CricketX screening. |
| EOGHorizontalSignal | 362 | 362 | 30.2 | 1250 | 12 | 1 | 11190930 | yes (0) | Near-balanced 12-class EOG (~30.2 TRAIN/class); T=1250 long raises cost; thin per-class donor pools after splits. |
| EOGVerticalSignal | 362 | 362 | 30.2 | 1250 | 12 | 1 | 11190951 | yes (0) | Same family/metadata as EOGHorizontalSignal; near-balanced; long T; not independent of horizontal signal. |
| Ham | 109 | 105 | 52.5 | 431 | 2 | 1 | 11197526 | yes* (0 whole-name text/code/JSON) | Binary, average 54.5 TRAIN/class but actual skew unverified; small 109 TRAIN gives only ~53 fit / ~23 donor total after splits (~11/class) and fragile donor pools; T=431 moderate. |
| Sleep | 478785 (metadata; actual loaded TRAIN = 2,394 — see note) | 90315 | 18063.0 | 178 | 5 | 1 | 15526565 | no (metadata-excluded mention only) | 5 classes, T=178. **Erratum after load:** Zenodo `Sleep_TRAIN.ts` actually contains 2,394 official TRAIN windows (T=178, counts 269/161/1107/346/511), not 478,785; it is tractable full-size and was screened in `artifacts/sleep_subsample_screen_2026_12_22/` (ET dev L3+ 12/60 = 20%, no selective policy passes). |
| UWaveGestureLibraryAll | 896 | 3582 | 447.8 | 945 | 8 | 1 | 11198366 | no (1 explicit non-use mention) | 8 classes with ~112 TRAIN/class (near-balanced); 896 TRAIN gives the best fit/donor headroom of the eight; T=945 long; family overlap with burned `UWaveGestureLibrary` and screened X/Y/Z, but this key itself is unburned. |

\* `Ham` has no whole-name mention in repository text/code/JSON. Naive
byte-substring hits are from `Hamdi`, `Hamming`, and a binary PNG false
positive, not the dataset. `Sleep` mentions are in
`fresh_dataset_search_2026_12_19/{protocol,summary}.md` as metadata-excluded
too large, `expanded_fresh_search_2026_12_22/metadata_unburned.json`, and an
unrelated Sleep-EDF preprocessing script (`scripts/preprocess_sleep_edf.py`).
`UWaveGestureLibraryAll` has one mention:
`artifacts/beacon_uwave_pairwise_adaptive_results_2026-11-22.md:9`, explicitly
distinguishing it from the used UWaveGestureLibrary.

## 4. Suggested shortlist order for future TRAIN-only screening (all 8 available)

No already-screened candidate remains. If TRAIN-only screening capacity is
available, the following order is a metadata/feasibility ranking only; none of
these has been screened or TEST-opened:

1. **CricketX** — zero mention, moderate T=300, 390 TRAIN, near-balanced, but
   12 classes (~6 donor/class after splits) is the main risk.
2. **Ham** — zero mention, binary T=431, cheapest separate-family candidate;
   small 109 TRAIN is the main risk.
3. **UWaveGestureLibraryAll** — best train size (896, ~112/class), 8 classes,
   T=945; family overlap with used/screened UWave variants.
4. **EOGHorizontalSignal** — zero mention, near-balanced, 362 TRAIN, but
   T=1250 is long/costly.
5. **CricketY** — only after CricketX; same family, not an independent test.
6. **EOGVerticalSignal** — only after EOGHorizontalSignal; same family.
7. **CricketZ** — third axis variant, lowest incremental value.
8. **Sleep** — only as a planned subsample screen; full 478,785 TRAIN is
   impractical and class skew is unverified.

## 5. Metadata vs loader mismatch and gaps

- Loader/membership mismatch: the six metadata-passing names absent from
  `tsc_zenodo` (`CardiacArrhythmia`, `Epilepsy2`, `InsectSound`, `MixedShapes`,
  `NerveDamage`, `WalkingSittingStanding`) cannot be loaded through aeon 1.5.0
  `load_classification`; this matches earlier failed loaders in search 4/6 and
  fresh search 19 (`expanded_fresh_search4_2026_12_22/summary.md:17`;
  `expanded_fresh_search6_2026_12_22/summary.md:3-7`;
  `fresh_dataset_search_2026_12_19/summary.md:44`).
- 108 `tsc_zenodo` keys have no entry in `get_dataset_meta_data()`, so they
  could not be tested against the metadata filter; they are an unresolved gap,
  not additional verified candidates.
- `Length == 0` variable-length metadata rows (e.g. UEA sets) fail the relaxed
  T filter and are outside this audit's 73-row metadata pool.
- The 36 prior-TEST audit names and `burned_tests.md` additions were treated as
  burned; no prior-TEST report or burned row mentions any of the eight listed
  datasets.

## 6. Conclusion

Under the relaxed filter, **exactly eight loadable, unburned, unscreened aeon
1.5 classification datasets remain**: `CricketX`, `CricketY`, `CricketZ`,
`EOGHorizontalSignal`, `EOGVerticalSignal`, `Ham`, `Sleep`, and
`UWaveGestureLibraryAll`. All eight are present in `tsc_zenodo`; no metadata
name mismatch affects them. Six have zero whole-name repository mentions
(`CricketX/Y/Z`, `EOGHorizontalSignal/EOGVerticalSignal`, `Ham`); `Sleep` and
`UWaveGestureLibraryAll` are mentioned only as non-screened/metadata-excluded
context. No previously screened candidate from searches 1-7 or the candidate
directories remains eligible. The best first TRAIN-only screens are
`CricketX` and `Ham`, with `UWaveGestureLibraryAll` as the larger-train
alternative; all eight remain unburned and require a frozen protocol before any
future TEST access.
