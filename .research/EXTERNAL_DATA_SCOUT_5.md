# External data scout 5 — PhysioNet PSG-apnea, sleep-wearable, stress-wearable candidates (2026-12-25)

Read-only metadata scout: PhysioNet content index (308 slugs) plus legacy pages; dataset pages, file listings, tables, EDF header and annotation/first-line samples only. No signals loaded, no TEST opened, only this file written. **VERIFIED** = page + DOI resolves + header/format read; **PARTIAL** = arrays, balance, signal strength not recomputed. Repo grep (excl. `.git`, `.venv`) for all names/DOIs: 0 hits; none in the 108-key aeon screen.

## (1) Source matrix

| Candidate | Link / DOI / licence | Subjects; channels; fs; T; size | Task/classes; local mechanism | Status |
|---|---|---|---|---|
| **UCD Sleep Apnea DB (`ucddb`)** | https://physionet.org/content/ucddb/1.0.0/ ; 10.13026/C26C7D ; ODC-BY 1.0 | 25 subjects (overnight PSG); 14 EDF signals: EOG×2/EMG 64 Hz, C3A2/C4A1/ECG 128 Hz, SpO2, Flow, ribcage, abdo, Sound, BodyPos, Pulse, Sum 8 Hz (parsed `ucddb002.rec`: 14 signals, 1-s records, 22 470 records); 757.4 MB zip / 1.3 GB | Apnea/hypopnea vs normal breathing from airflow (Flow): T=80–200 = 10–25 s at 8 Hz; `_respevt.txt` (time, type e.g. HYP-C, duration; ucddb002 = 127 lines), `_stage.txt` 0–7. Mechanism: airflow amplitude/cessation. | **VERIFIED metadata/header/annotation format / PARTIAL arrays, events** |
| **Sleep-accel** | https://physionet.org/content/sleep-accel/1.0.0/ ; 10.13026/hmhs-py35 ; ODC-BY 1.0 | 31 subjects; 31 motion (3-axis acc), 31 HR, 31 labels; 50 Hz (median step 0.02001 s); labels 30-s epochs, stage 0–5 (wake=0, N1=1, N2=2, N3=3, REM=5); 550.1 MB zip / 2.2 GB | Wake vs sleep / NREM vs REM; epoch label = 1500 samples → 7–18 windows of T=200 share one label (clustered). Mechanism: wrist movement. | **VERIFIED metadata/fs/label format / PARTIAL distribution** |
| **Wearable-device-dataset** | https://physionet.org/content/wearable-device-dataset/1.0.1/ ; 10.13026/he0v-tf17 ; ODC-BY 1.0 | 36 stress / 30 aerobic / 31 anaerobic volunteers; Empatica E4: BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz, ACC 32 Hz, IBI/HR; 69.7 MB zip / 247.4 MB | Baseline vs Stroop/TMCT (8 protocol segments; `Stress_Level_v1/v2` 0–9 ratings; `tags` mark boundaries). T=80–200: 20–50 s at 4 Hz, 1.25–3.1 s at 64 Hz. Mechanism: sympathetic arousal (EDA/BVP). | **VERIFIED page/tables / PARTIAL tags, fs, balance** |

**Checked, not top 3 (metadata only):** `respiratory-oximetry-apnoea` (10.13026/s45r-k263, CC BY 4.0; 20 subjects; 37.5 MB; 10/20-s breath-hold vs normal; inline pressure ~365 Hz; pressure≈0 during breath-hold = trivial shortcut, PPG lag → weak local). `fetalheartsounddata` (10.13026/9vvw-cx05, ODC-BY; 60 subjects; 128.3 MB; 2 kHz wav; per-subject FHR/clinical CSV only, no within-record labels; 40–100 ms windows). `multimodal-gait-dataset` (10.13026/r0ea-7161, CC BY 4.0; 59 healthy; 4.5 GB; 3 treadmill speeds; force plate 1000 Hz, IMU 60 Hz, EMG, EEG 300 Hz; heavy, class = speed state). `consumer-grade-wearables` (10.13026/5f6t-b637, ODbL 1.0; 24 subjects; 179.2 MB; baseline vs Stroop; same family as #3). `bidsleep-dataset` (10.13026/rees-1092, ODC-BY; 47 subjects ×3–7 nights; 5.9 GB). `emgdb` (10.13026/C24S3D; 5.1 MB; 3 records only → reject). Restricted/DUA: `scai-sci-gait`, `cerebral-palsy-timed-stairs`, `hand-kinematics-semg`, `cps-dataset-sleep`, `dreamt`, `eeg-gaba-anesthesia`; PADS smartwatch 10.13026/m0w9-zx22 is CC BY-NC-SA; `hd-semg` 142.8 GB; `scg-rhc` 7.9 GB. `gaitndd`/`erpbci` already in scout 4; `tremordb` and UCI 481 failed val gate.

## (2) Already known

All three are established PhysioNet databases; `ucddb` is a legacy page absent from the current content index but live and DOI-resolving. Finding them extends our external-test set, not a new benchmark. UCDDB is a different cohort (Dublin PSG) from burned Apnea-ECG (Marburg, ECG) but shares the apnea domain — disclose; sleep-accel adds a new sleep domain; stress-wearable a new wearable domain.

## (3) Honest gap / NOT novelty

No candidate has an official subject-disjoint split; UCDDB event windows and sleep-accel epoch windows are cluster-correlated; stress is an experimental state, not a diagnosis. All need our frozen channel/class subset, window and split. Not novelty: dataset choice, channel derivation, windowing, subject split, ET/logreg, gate/policy, BEACON protocol.

## (4) Limits / uncertainties

Metadata only: arrays, class counts, signal strength not computed. UCDDB per-subject event counts and stage balance unverified; sleep-accel label distribution not counted; wearable tags and V1/V2 differences unparsed. Scope: PhysioNet index + targeted legacy slugs, not exhaustive.

## (5) Next step

Coordinator picks one (prefer **ucddb**: Flow 8 Hz, T=160–200, APN-O vs normal), freezes class subset/window/split and a TRAIN accuracy gate before download, preflights TRAIN only, stops on gate failure, records any TEST opening in `artifacts/burned_tests.md`. Sleep-accel (T=200, wake vs sleep) is backup.
