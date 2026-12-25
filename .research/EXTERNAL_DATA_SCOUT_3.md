# External data scout 3 — UCI candidates (2026-12-25)

Read-only metadata/API scout; no zip/arrays loaded, no TEST opened; only this file created. Checked 2026-12-25: UCI API (`/api/dataset?id=`), dataset page license/description, DOI resolver. **VERIFIED** = name/DOI/license/description from API+page and DOI resolves; **PARTIAL** = arrays/sample counts/fs/label purity unverified. Repo grep (excluding `.venv`), burned/test audit and 108-key screen: no hit for six names/DOIs below. Task ids were stale: 252=Climate Crashes, 150=Connectionist Bench, 298=Bach Choral Harmony, 276=social media; actual ids below.

## (1) Source matrix

| Candidate (UCI id) | DOI / license (page) | n; subjects/records; fs; T; classes | Form; repo status | Status |
|---|---|---|---|---|
| **EMG Data for Gestures (481)** | 10.24432/C5ZP5C; CC BY 4.0 | 36 subject folders (01..36), 2 series each; 6–7 static gestures, 3 s on/3 s pause; ~40–50k rows/file; MYO 8-ch, nominal 200 Hz (page omits fs); classes 0 unmarked, 1 rest, 2–7 gestures (7 not all subjects) | Raw 8-ch → derived 1-ch; no repo/burned hit; EMG family overlaps SemgHand/UCI 313 (different cohort) | **VERIFIED metadata / PARTIAL arrays** |
| **Daily and Sports Activities (256)** | 10.24432/C5C59F; CC BY 4.0 | 9,120 files = 19 activities × 8 subjects (p1..p8) × 60 segments; 25 Hz; each file 125 rows × 45 axes; T=125 (5 s); 19 classes → subset | Raw 45-ch → derived 1 axis; no repo/burned hit; activity family overlaps HAR/287 (different cohort) | **VERIFIED metadata / PARTIAL arrays** |
| **Localization Data for Person Activity (196)** | 10.24432/C57G8X; CC BY 4.0 | 164,860 rows; 5 people (A–E) × 4 tags × 5 scenario runs; 4 tags × x,y,z; 11 activities; 25 sequences; fs/T undocumented | Positions → derived 1 coordinate/speed; no repo/burned hit; only 5 subjects | **VERIFIED metadata / PARTIAL arrays** |
| Body Postures PUC-Rio (250) | 10.24432/C54W37; page License says CC BY 4.0 (legacy summary says BY-SA — discrepancy) | 165,632 rows; 4 subjects; 5 classes; 4 tri-axial accelerometers | 12-ch → derived 1-ch; only 4 subjects, imbalance | **PARTIAL / weak** |
| Gesture Phase Segmentation (302) | 10.24432/C5Z32C; CC BY 4.0 | 9,900 rows; 7 videos; 50 extracted features; 3 gesture phases | Precomputed features, not raw univariate; boundary labels | **VERIFIED / reject** |
| Ambient Sensor Activity (506) | 10.24432/C5D60P; CC BY 4.0 | 13.96M rows; multiple homes/residents; event-based PIR/door/light; 30-event sliding features; many activities | Event stream, no fixed fs; multivariate/tabular | **VERIFIED / reject** |

DOI resolver redirects to UCI pages for 481, 196, 256, 302, 250, 506 (HTTP 200). UCI API `license` is null; license read from page License block. 481 page confirms folder names `EMG_data_for_gestures-master/30/...`; 256 confirms a01–a19/p1–p8/s01–s60 and 125 rows/file; 196 confirms 25 sequences/4 tags.

## (2) Already known

All six are established public UCI benchmarks; finding them is a dataset extension, not a new benchmark. Repo has not used/burned 481, 256, 196, 250, 302, 506 (0 name/DOI hits); none in the 108-key aeon screen. UCI HAR/HAPT, 287, 313, SemgHand* and UCR/UEA sets are used/burned and excluded. None has an official split; ours must be frozen before TEST.

## (3) Honest gap / NOT novelty

No candidate is truly raw univariate, many-subject, short-window: 481/256/196/250 are multivariate raw sources needing declared single-channel derivation; 302 is precomputed features; 506 is event data. 481 has the best subject pool (36) but shares EMG modality/family with used SemgHand and UCI 313 (different cohort; disclose). 256 has only 8 subjects (thin subject-disjoint arms) and overlaps HAR/287 activity domain. 196 has 5 subjects and repeated scenarios (near-duplicate risk). Not novelty: datasets, derived-channel choice, windowing, subject split, ET/logreg, gate/policy, BEACON protocol.

## (4) Top 0–3 (estimates only; no model run)

1. **UCI 481 EMG Data for Gestures — highest feasibility.** 36 subject IDs, 3-s gestures, strong local EMG bursts, 6 gestures; freeze 2–6 class subset and one channel, T=80–300 (at ~200 Hz: 0.4–1.5 s). Plausible val accuracy ≥0.75 (unmeasured), especially rest/fist vs gestures. Blockers: 8-ch→1-ch; fs/class counts unverified; reject 3-s pauses; cross-subject amplitude/electrode variation; EMG family overlap; subject/trial clustering.
2. **UCI 256 Daily and Sports Activities — medium-high.** Exact T=125, 60 windows/class/subject; 8 subjects permit 4/1/1/2 split; derived axis; strong gross-activity contrast. Blockers: only 8 subjects; 19-class subset must be frozen; 25 Hz; within-activity correlation; activity-family overlap.
3. **UCI 196 Localization — conditional/medium.** 11 activities, 4 tags, 5 subjects, rich transitions; derived coordinate/speed. Blockers: only 5 subjects (thin arms); irregular/undocumented sampling and variable T; 5 repeated scenarios → near-duplicate leakage; explicit boundary rule needed.

## (5) Limits / next step

Metadata-only: sample rates, class counts, label purity, missing values, subject-file identity and per-window signal strength unverified; no TEST read. Targeted UCI search, not exhaustive OpenML/PhysioNet. Next: coordinator selects at most one (prefer 481), freezes split/subset/window/channel and G1 (val accuracy ≥0.75) before download, preflights TRAIN only, STOPs on gate failure, and records any TEST opening in `artifacts/burned_tests.md`.
