# TSC missing-metadata feasibility screen (22 Dec 2026)

Exploratory official TRAIN only. Strict guard rejects any split != "train"
before the underlying aeon loader is called; no official TEST arrays are
requested/read (`official_test_arrays_read: false`). New files are written
only under `artifacts/tsc_missing_metadata_screen_2026_12_22/`. No existing
repository file is modified and no TEST split is opened.

## Scope

The 108 keys in `aeon.datasets.tsc_datasets.tsc_zenodo` without a row in
`get_dataset_meta_data()` (`artifacts/candidate_expansion_audit_2026_12_22.md`)
were checked against `artifacts/test_usage_audit_2026_12_22.md`,
`artifacts/burned_tests.md`, and exact whole-name grep of pre-existing
repository files (excluding `.venv`, `.git`, and new 22 Dec 2026 artifact
directories). `PAMAP2` and `WISDM` are excluded as pre-existing used/evaluated
datasets (TRAIN/other preprocessing studies; not never-used). `EmoPain` is
only a metadata-excluded mention in fresh search 19 and is flagged, not
burned. `Tools` has one prose false positive ("study tools").

## Pre-selection metadata (TRAIN-only Zenodo file headers / file sizes)

Metadata came from Zenodo record file listings and the TRAIN `.ts` headers
(read-only HEAD/range requests; no TEST file requested). 101/108 headers were
parsed (7 timeouts/no TRAIN `.ts` key). Candidates were selected with
preference for univariate / 2-6 channels, T<=1500, K<=12, moderate TRAIN, and
small download size. Excluded as clearly infeasible before load:
`ShortIntervalTask` (TRAIN 4.1GB, T=2750), `LongIntervalTask` (TRAIN 7.0GB,
T=4750), `FeedbackButton` (TRAIN 885MB), `MatchingPennies` (TRAIN 996MB,
T=10000), `SitStand` (TRAIN 1.55GB), `Tools` (T=2926), `PhoneHeartbeatSound`
(T=3053), `MixedShapesSmallTrain`-like huge UEA sets, high-channel datasets
(`Alzheimers`, `SPHERE-WUS`, `IRDS-*`, `UIPRMD-*`, `KINECAL-*`, `KERAAL-*`,
`UCDHE-*`, etc.), and `WISDM2` (same used WISDM family; 264MB). `LowCost`
(~13 channels) and the Bone sets (~8 channels) exceed the preferred 2-6
channels but are in the requested example list and have feasible sizes.

Attempted (10): InsectWingbeatSound, BoneIntensitiesAgeGroup,
BoneProbAgeGroup, MixedShapesRegularTrain, AconityMINIPrinterSmall,
Covid3Month_disc, EpilepticSeizures, FloodModeling1_disc, ButtonPress,
LowCost. Each is attempted with one guarded official TRAIN load (at most one
retry on timeout/connection error). If a download is very large or fails, the
failure is recorded and the dataset skipped. If official TRAIN n>5000, a
documented stratified 1500-window TRAIN subsample (seed 20262100) is used and
flagged in every artifact.

## Screen and escalation

1 seed (`20262101`) x 12 validation cases, models `logreg_flat` and
`extra_trees_current12`, config `mixed_b25` (`lengths` = union of short7 and
adaptive6 from the frozen `artifacts/next_clean_candidate_2026_12_19/run_dev.py`;
budget 25, n_random 100, specificity 0.10, ranked_cal, length_balanced,
working target selection, donor-isolated 70/30 + 70/30 TRAIN splits).
Escalate a candidate to 5-seed dev (`20262101..20262105`) only if a screen is
strong: L3+ >=5/12 and L4+ >=3/12, or L3+ >=8/12 (per block, any model).
Selective policies H1/H4/H5/SC6/W/shortest are then evaluated with a local
copy of `artifacts/selective_v3_2026_12_22/analyze_v3.py` (same score/policy
definitions) pointed at this directory's feature JSONs; no existing file is
modified.
