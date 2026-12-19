# Fresh unburned dataset search for leak-free BEACON cards (19 Dec 2026)

Status: exploratory development on official TRAIN only; written before
running any fresh-dataset screen. Official TEST arrays are never requested
or loaded (`split="train"` only). Existing files are not modified; all new
files live under `artifacts/fresh_dataset_search_2026_12_19/`.

## Motivation and leak-free target rule

The corrected `BeaconExplainer.explain_best_target` defaults to and is
explicitly called here with `selection="working"`: alternative target cards
are ranked only by working-donor evidence observable before held-out
verification, `(issued, W, target_probability_after,
target_probability_before, -target_class)`. Held-out transport/seam/final
gates are verification outcomes only and are never used to choose a target.
This removes the post-transport target-selection channel identified in
`artifacts/selective_calibration_2026_12_19/summary.md`.

## BURNED/used check

Official TEST datasets already opened or used for BEACON experiments in this
repository (see `artifacts/burned_tests.md` and JSON report keys) are excluded:
ElectricDevices, Wafer, LargeKitchenAppliances, ProximalPhalanxOutlineAgeGroup,
ECG5000, SelfRegulationSCP1/2, FingerMovements, Plane, LSST,
ArticularyWordRecognition, Handwriting, RefrigerationDevices, ScreenType,
SmallKitchenAppliances, OSULeaf, SemgHandMovementCh2, PhalangesOutlinesCorrect,
ProximalPhalanxOutlineCorrect, FreezerRegularTrain, FordA/FordB, Strawberry,
UCI HAR, PAMAP2, WISDM, EthanolConcentration, Cricket, JapaneseVowels,
Epilepsy, NATOPS, UWaveGestureLibrary/PenDigits, RacketSports, TwoPatterns,
Libras, Heartbeat, HandMovementDirection, SpokenArabicDigits,
CharacterTrajectories.

Fresh candidate metadata was obtained from the public aeon metadata table
(`aeon.datasets.get_dataset_meta_data()`,
https://timeseriesclassification.com/aeon-toolkit/metadata.csv) without
opening TEST arrays. Case-insensitive whole-name grep across all repository
text/code/JSON files (excluding `.venv`, `.git`) returned **zero** mentions
for each shortlisted dataset below. Selection filter: TrainSize >= 200,
60 <= Length <= 1200, 2 <= NumberClasses <= 6, public TestSize/NumClasses >= 20
(public metadata only).

### Primary shortlist (screened first)

| Dataset | Train | Public Test | Test/class | T | Classes | C | Rationale |
|---|---:|---:|---:|---:|---:|---:|---|
| Computers | 250 | 250 | 125.0 | 720 | 2 | 1 | Same UCR DEVICE family as successful ScreenType/LargeKitchen; binary, fresh TEST; T=720. |
| ElectricDeviceDetection | 623 | 3767 | 1883.5 | 256 | 2 | 1 | Sensor/device domain, ample train and public test; T=256 fits primary + adaptive lengths; distinct from burned ElectricDevices. |
| StarLightCurves | 1000 | 8236 | 2745.3 | 1024 | 3 | 1 | Large train, healthy public test; T=1024 requires adaptive lengths; classic sensor benchmark. |
| Yoga | 300 | 3000 | 1500.0 | 426 | 2 | 1 | Binary image-outline series, healthy test; T=426 adaptive lengths. |
| Earthquakes | 322 | 139 | 69.5 | 512 | 2 | 1 | Sensor binary with moderate train and >=20 public test/class; T=512 adaptive lengths. |
| ChlorineConcentration | 467 | 3840 | 1280.0 | 166 | 3 | 1 | Simulated 3-class sensor-like series, ample test, T=166. |
| SyntheticControl | 300 | 300 | 50.0 | 60 | 6 | 1 | 6 classes (5 alternative targets, stricter leakage test), T=60, 50 public test/class. |
| SharePriceIncrease | 965 | 965 | 482.5 | 60 | 2 | 1 | Financial binary, T=60, large train/test; distinct domain. |

### Secondary shortlist (screened only if needed / time permits)

| Dataset | Train | Public Test | Test/class | T | Classes | C | Rationale |
|---|---:|---:|---:|---:|---:|---:|---|
| Blink | 500 | 450 | 225.0 | 510 | 2 | 4 | 4-channel EEG binary; T=510; public test 225/class. |
| MixedShapes | 500 | 2425 | 485.0 | 1024 | 5 | 1 | 5-class image outlines, T=1024, healthy test; more expensive (4 target alternatives). |
| MiddlePhalanxOutlineCorrect | 600 | 291 | 145.5 | 80 | 2 | 1 | Fresh bone-age task/split; T=80; related family to used PPOC/PPAG (disclosed). |
| DistalPhalanxOutlineCorrect | 600 | 276 | 138.0 | 80 | 2 | 1 | Fresh bone-age task/split; T=80; related family (disclosed). |
| MiddlePhalanxOutlineAgeGroup | 400 | 154 | 51.3 | 80 | 3 | 1 | Fresh bone-age 3-class task; T=80; related family (disclosed). |
| ProximalPhalanxTW | 400 | 205 | 34.2 | 80 | 6 | 1 | Fresh 6-class bone-age task; T=80; related family (disclosed). |

### Metadata-excluded examples

HandOutlines (T=2709 >1200, expensive), InlineSkate (train 100 <200, 7 classes,
T=1882), ItalyPowerDemand (train 67, T=24), Sleep (train 478785, too large),
EMOPain (public test 50/3=16.7 <20 per class), FaceDetection/MindReading
(144/204 channels), Heartbeat/SelfRegulationSCP1/2 (already used/burned),
WalkingSittingStanding & MotionSenseHAR (HAR-domain similarity to used
UCI HAR/PAMAP2/WISDM; tertiary, not screened initially).

## Screens (1 seed, donor-isolated, official TRAIN only)

- Split seed `20262101`: stratified 70/30 official TRAIN -> `tr`/`va`;
  stratified 70/30 of `tr` with seed `20262102` -> disjoint `fit_idx` (model
  fitting only) and `donor_idx` (BeaconExplainer donor bank/calibration only).
- 12 validation cases via `audit._select_cases(va, y, n_classes, limit=12)`.
- Models: `extra_trees_current12` (`FeatureExtraTrees(300, seed=20261219)` on
  12 window features), `logreg_flat` (`SklearnWindowAdapter(LogisticRegression(
  C=1.0, max_iter=500, random_state=0), scale=True)`), `mlp_flat`
  (`SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,), max_iter=80,
  early_stopping=True, random_state=0), scale=True)`).
- Primary config: `lengths=(5,7,9,12,16,20,24)`, `budget=25`, `n_random=100`,
  `specificity_threshold=0.10`, `selector="ranked_cal"`, `max_intervals=1`,
  `beam_width=15`, `max_changed_fraction=0.35`; per-case seed `split_seed +
  validation_position`; explicit `explain_best_target(..., selection="working")`.
- Adaptive configs for T > 200 only if initial screen shows signal:
  `adaptive6` = fractions `(0.05,0.08,0.11,0.16,0.22,0.30)` of T rounded,
  clipped to `[2, floor(0.35*T)]`; `mixed` = union of adaptive6 and short7.
- Endpoints per block: issued rate, L0-L5 distribution, valid portable L3+
  (`issued & transport_pass & specificity_calibrated`), L4+
  `strong_except_delay`, L5+ `strong_with_delay`, pooled top-25% selective
  precision (k=ceil(0.25*n)) and W thresholds {0.5,0.75,1.0} for L3+/L4+/L5+,
  AP for L3+/L4+, per-class counts, validation/donor accuracy, failure-reason
  counts, mean model calls and seconds/card. Runtime bounded by per-dataset
  commands; report saved after each block.

## Decision rule

"Promising" 1-seed combo: leak-free L3+ or L4+ >= 4/12 (33%) and either
top-25% selective precision >= 2/3 on a >=3-card selection or W=1 precision
>=2/3 at coverage >=25% (>=3 selected); or close (>=3/12 L3+/L4+ with
>=80% selective precision on >=2 selected). Promising combos advance to
5 seeds (`20262101..20262105`, 60 pairs; seed 20262101 is the screening seed,
disclosed) with the same donor-isolated splits and explicit working-only
selection. Strong development target: L3+ or L4+ >=30-50% and selective
top-25% or W=1 >=80% at coverage >=25%. Only after a TRAIN-only candidate
passes would a separate frozen one-shot protocol be drafted for untouched
official TEST; this search never opens TEST.

## Amendment A1 (post-screen follow-up, 19 Dec 2026)

After the initial 1-seed screen, SyntheticControl (T=60) logreg_flat showed a
strong signal (L3+ 7/12, L4+ 7/12, top-25% 3/3), so the scale-adaptive/mixed
length grids (`adaptive6_b25`, `mixed_b25`) and budget-50 `short7_b50` were
also screened as targeted follow-up despite T<=200, disclosed as
post-screen exploratory. Computers (T=720) was screened with `adaptive6_b25`
and `mixed_b25` as planned after its promising short7 screen. MixedShapes
metadata had no aeon 1.5 Zenodo entry and could not be screened. All final
5-seed confirmations use seeds `20262101..20262105` (screening seed included
as seed 1, disclosed); no official TEST split was loaded.
