# TSC missing-metadata feasibility screen 6 (22-23 Dec 2026)

Exploratory official **TRAIN only**. New files are written only under
`artifacts/tsc_missing_metadata_screen6_2026_12_22/`; no existing file is
modified and no git commit is made. The strict train-only guard is copied
unchanged from `artifacts/tsc_missing_metadata_screen3_2026_12_22/train_only_common.py`
(rejects any split != `"train"` before the underlying aeon loader is called;
guard self-test must pass with 0 underlying calls for forbidden splits). No
`split="test"` array is requested, read, parsed, or inspected by this task
(`official_test_arrays_read: false`). Note the known aeon Zenodo downloader
side effect (also in screens 3/4/5): downloading a record may materialize its
`*_TEST.ts` sibling in the shared cache; it is never opened or read here.

## Scope

Six remaining untried unburned `tsc_zenodo` keys from the screen6 audit whose
TRAIN headers had errors/timeouts in `zenodo_train_header_audit.json`:
`IRDS-SAR`, `KINECAL-3WFV`, `S2Agri-17`, `S2Agri-34`, `Skoda`, `UIPRMD-SL-C`.
Record/file sizes were checked first via the public Zenodo record API
(metadata only, no arrays) on 2026-12-23; the exact file lists/sizes are saved
in `prefilter_skips.json`.

Preflight rules:

- Skip before load if the TRAIN file is > 50 MB, or the record has no TRAIN
  `.ts` and only a >50 MB archived zip (the aeon loader would download the
  whole record and then fail looking for base TRAIN/TEST `.ts` files).
- Otherwise guard-load official TRAIN with at most 2 attempts (5 s retry
  sleep); skip on load error/timeout.
- A frozen `T_cap=1500` rectifier is applied when needed: equal-length
  T <= 1500 unchanged; T > 1500 right-truncated; unequal-length right
  zero-padded/truncated to `min(max_T, 1500)`. If official TRAIN n > 5000 a
  documented stratified 1500-window TRAIN subsample (seed 20262100) is used
  and flagged.
- Skip screening if channel count C > 9 (task allows C<=9, hard stop >12).

## Screen, dev, policies

Screen: 1 seed (`20262101`) x 12 validation cases per feasible dataset, models
`logreg_flat` and `extra_trees_current12`, config `mixed_b25`, working target
selection, length_balanced candidate selection (frozen donor-isolated splits
from `artifacts/next_clean_candidate_2026_12_19/run_dev.py`). Escalate to
5-seed dev (`20262101..20262105`) only if a block is strong:
L3+ >= 5/12 and L4+ >= 3/12, or L3+ >= 8/12. If strong dev and time permits,
add two extra 5-seed sets via
`artifacts/expanded_fresh_search3_2026_12_22/run_dev_120.py`
(`--cases-per-class 6`, `--seed-start 20262106/20262111`, `--tag`).

Evaluate fixed selective policies SC6/H4/H1/H5/W/shortest/PV4 on saved
TRAIN-only dev feature JSONs with `artifacts/selective_v3_2026_12_22/analyze_v3.py`
helpers through `analyze_dev_policies.py` (and `analyze_extra_policies.py` if
extra sets are run). No TEST is opened; no freeze is performed in this task.
