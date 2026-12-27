# External data scout 8 — PhysioNet Challenges 2018–2025 (2026-12-27)

Read-only metadata scout. No arrays loaded; no TEST opened; only this file written. Checked PhysioNet challenge index, pages/DOI/licence/file listings, sleep-edfx, capslpdb, eegmmidb, chbmit, i-care; web search for 2023/2025. **VERIFIED** = page + licence + DOI + listing; **PARTIAL** = arrays/counts/signal strength not recomputed. Repo grep (names/DOIs, excl. `.git/.venv`) = 0 hits outside scouts; only unused `scripts/preprocess_sleep_edf.py` exists (no NPZ/report); aeon `Sleep` is a different dataset.

## (1) Matrix

| Candidate | Ref / DOI / licence | Data; fs; T; size | Task/label; mechanism | Unburned status |
|---|---|---|---|---|
| **CinC 2018 Sleep Arousal** | Ghassemi 2018, CinC, doi:10.22489/CinC.2018.049; https://physionet.org/content/challenge-2018/1.0.0/ ; 10.13026/6phb-r450; ODC-BY 1.0 | 1,985 subjects (994 train/989 test); EEG/EOG/EMG/EKG/SaO2 @200 Hz; sample-wise `+1/0/-1`; T=200=1 s; `.mat` 133.8 MB/subject, `arousal.mat` 0.46 MB; train ≈135 GB | Non-apnea arousal vs non-arousal; transient EEG/EMG/autonomic change; true local labels; single-channel derivable (EEG/EMG/EKG) | 0 repo hits; **VERIFIED metadata/listing / PARTIAL arrays** |
| **CinC 2022 Heart Murmur (PCG)** | Reyna 2023, PLOS Digit Health; https://physionet.org/content/challenge-2022/1.0.0/ ; 10.13026/t49p-5v35; CC BY 4.0 | 1,568 patients (942 labelled public train, 3,163 recordings; val/test hidden); 4,000 Hz WAV; 1.3 GB | Murmur present/absent/unknown + outcome; patient-level labels; no per-window labels; T=80–300 at 4 kHz = 20–75 ms, or resample 500 Hz →160–600 ms; systolic murmur | 0 hits; **VERIFIED metadata/listing / PARTIAL arrays** |
| **Sleep-EDF Expanded** | Kemp; https://physionet.org/content/sleep-edfx/1.0.0/ ; 10.13026/C2X676; ODC-BY 1.0 | 197 PSGs (SC 153, ST 44), subject/record IDs in filenames; EEG/EOG/EMG @100 Hz; 30-s hypnogram W/R/1/2/3/4; 8.1 GB | Sleep stage from epoch label; T=200=2 s; 15 windows/epoch share label (cluster); slow waves/spindles | script only, unused; **VERIFIED page/DOI/listing / PARTIAL arrays** |
| **CAP Sleep** (alternate) | Terzano/Parrino; https://physionet.org/content/capslpdb/1.0.0/ ; 10.13026/C2VC79; ODC-BY 1.0 | 108 PSGs (16 healthy, 92 pathology); 3+ EEG, EOG, EMG, respiration, ECG; fs 100–512 Hz mixed; .edf + .st/.txt local CAP/sleep annotations; T=200 | CAP phase A vs B / sleep; local annotations but mixed fs and custom parsing; size not checked | 0 hits; **VERIFIED metadata / PARTIAL** |

**Checked, not candidates:** Challenge 2019 = tabular sepsis (no raw signal); 2020/2021/2025 = 12-lead ECG (PTB-XL/CinC sources; burned family); 2023 I-CARE = 1,020 patients, 19-ch EEG, ~3.9 TB, PhysioNet files removed, now BDSP credentialed DUA → **BLOCKED**; 2024 = ECG images/PTB-XL, 85 GB, ECG family. `eegmmidb`/`chbmit` already scout 1 (CHB-MIT 42.6 GB practical BLOCKED); ICBHI respiratory sound not PhysioNet, licence unclear.

## (2) What is already known

All are established public resources, not new benchmarks. Cohorts differ from burned data: Challenge 2018 is MGH PSG (not burned Apnea-ECG/Marburg or MIT-BIH); Challenge 2022 is a Brazilian pediatric cohort; Sleep-EDF is Dutch. Challenge 2018 has sample-level local labels; 2022 is a new PCG modality; Sleep-EDF/CAP extend the sleep domain (overlap with scout-5 sleep-accel/UCDDB, neither burned). The 2020/2021/2025 challenges overlap PTB-XL and are rejected.

## (3) Honest gap / NOT novelty

No candidate gives an official public subject-disjoint TEST with per-window labels: Challenge 2018 test annotations are withheld; 2022 publishes only labels for 60% of patients and patient-level labels; Sleep-EDF has 30-s epoch labels and no official split; CAP needs custom annotation parsing. Challenge 2018 is closest to "local class signal", but is 135 GB (subset via per-subject URLs is feasible). Not novelty: dataset choice, single-channel derivation, windowing, subject split, ET/logreg, gate/policy, BEACON protocol; sample-level annotation itself is not new.

## (4) Limits / uncertainties

Metadata only: class counts, balance, per-window signal strength not measured; no arrays loaded. Scope targeted, not an exhaustive PhysioNet census. Challenge 2023/2025 details came via search, not direct page fetch; CAP fs/size from secondary descriptions.

## (5) Next step

Prefer **Challenge 2018** (e.g. 80–100 subjects via per-subject URLs, TRAIN-only; T=200; one EEG/EMG channel; freeze subject-disjoint split and accuracy gate before download). Backups: **Challenge 2022** (1.3 GB, patient-level caveat) or **Sleep-EDF** (T=200, epoch-label caveat). Record any TEST opening in `artifacts/burned_tests.md`.
