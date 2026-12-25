# External data scout 4 — PhysioNet gait / tremor / ERP candidates (2026-12-25)

Read-only metadata scout. Checked 2026-12-25: PhysioNet database index, dataset pages, README/RECORDS/file_description/SHA256SUMS and `.hea` headers (metadata only; no full signal loaded, no TEST opened). **VERIFIED** = page + header/README + DOI read; **PARTIAL** = arrays, balance, per-window signal not recomputed. Repo grep (excl. `.git`, `.venv`) for all names below: 0 hits; none appears in the 108-key aeon screen (`tsc_missing_metadata_screen_2026_12_22/audit_108.json`, `remaining_unburned.json`).

## (1) Source matrix

| Candidate | Link / DOI / licence | Subjects; channels; fs; T; size | Classes | Univariate | Status |
|---|---|---|---|---|---|
| **Tremor Database (`tremordb`)** | https://physionet.org/content/tremordb/1.0.0/ ; 10.13026/C2D097 ; ODC-BY 1.0 | 16 PD subjects (8 HAT, 8 LAT); **1 signal** (laser index-finger rest-tremor velocity); 100 Hz; ~60 s/record (6.0–7.7k samples); 101 records, 3.5 MB | 8 DBS/medication conditions (`ren/ref/ron/rof/r15of/r30of/r45of/r60of`; HAT 37, LAT 64) | **Yes, raw single channel** | **VERIFIED metadata / PARTIAL arrays** |
| **Gait in Neurodegenerative Disease (`gaitndd`)** | https://physionet.org/content/gaitndd/1.0.0/ ; 10.13026/C27G6C ; ODC-BY 1.0 | 64 records = 64 subjects (ALS 13, Huntington 20, Parkinson 15, control 16); 2 channels (`left-foot`, `right-foot` FSR force) @300 Hz; 90,000 samples = 300 s; 17.9 MB (+ derived stride `.ts`) | 4 (from record name) | **Yes, pick one foot channel** | **VERIFIED metadata (`als1 2 300 90000`) / PARTIAL arrays** |
| **ERP-based BCI (`erpbci`)** | https://physionet.org/content/erpbci/1.0.0/ ; 10.13026/C2101S ; ODC-BY 1.0 | 12 subjects (`s01–s12`); 64 EEG + 4 EOG + 2 earlobes; 2048 Hz; 20 runs/subject (~30 s); events every 150 ms; 2.2 GB (zip 1.7 GB) | 2 (target vs non-target flash) | **Yes, derived one EEG channel** | **VERIFIED metadata / PARTIAL arrays** |

**Checked and rejected (page metadata only):** `siena-scalp-eeg` (10.13026/5d4a-j060, 14 patients, 20.3 GB), `hmc-sleep-staging` (10.13026/t79q-fr32, 151 PSG, 15.7 GB), `semg` (10.13026/grdj-qx06, 31 subjects, 427 MB, labels unclear), `grabmyo` (10.13026/89dm-f662, 43 subjects, 9.4 GB), `gait-maturation-db` (10.13026/C2H014, 50 children, stride-interval series only), `inipdmsa` (10.13026/bn1x-my19, tabular CSVs only). All ODC-BY 1.0, all 0 repo hits.

## (2) Already known

`gaitpdb` (16 force channels) was rejected in scout 1; `eegmmidb`/`chbmit` as EEG-family/secondary; Sleep-EDF appears only in an unrelated preprocessing script. All candidates are established public PhysioNet databases; finding them extends our external-test set, not a new benchmark.

## (3) Honest gap / NOT novelty

Gap remains an unburned, subject-disjoint, strongly locally separable set within T≈80–300. None has an official subject-disjoint split; all need our frozen split, window and class subset. Not novelty: dataset choice, channel derivation, windowing, split, ET/logreg, gate, BEACON protocol. tremor/gait conditions are experiment states, not diagnoses; gaitndd and rejected gaitpdb share a lab lineage (Hausdorff) — possible partial subject overlap must be disclosed. erpbci overlaps burned EEG family.

## (4) Top 0–3 (estimates; no model run)

1. **tremordb — best fit.** Raw univariate 100 Hz, T=200 = 2 s, 16 subjects (e.g. 10/3/3), 3.5 MB; DBS-on (`ren/ref`) vs DBS-off (`ron/rof/r15–60of`) should be strongly separable locally (tremor amplitude/4–6 Hz band). Blockers: unequal records per subject/condition (HAT/LAT tables 37/64), repeated within-subject windows, HAT/LAT amplitude confound, condition naming must be frozen before loading.
2. **gaitndd — second.** Raw 2-channel 300 Hz, one-foot channel, T=300 = 1 s, 64 subjects/4 classes, 17.9 MB, clean filenames. Blockers: within-window class signal likely moderate (stride timing/variability more than waveform shape), 4-class imbalance, possible same-lab overlap with gaitpdb.
3. **erpbci — conditional third.** 12 subjects, epoch 0–800 ms at 2048 Hz → resample ×1/8–1/10 gives T≈164–205; strong P300; subject split 8/2/2. Blockers: 2.2 GB, annotation/epoch extraction, target:non-target ≈1:5–1:11 imbalance, EEG family already burned.

## (5) Limits / next step

Metadata-only: sample counts, class purity, amplitude separation not recomputed; `erpbci` record listing and `tremordb` per-condition counts come from docs, not recount. Scope: PhysioNet index plus targeted names; not exhaustive. Next: coordinator picks one (prefer tremordb), freezes channel/condition subset/window/split and a TRAIN accuracy gate before download, preflights TRAIN only, records TEST opening in `artifacts/burned_tests.md`.
