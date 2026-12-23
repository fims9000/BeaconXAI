# External univariate TSC data scout (2026-12-23)

Read-only scout. No dataset arrays were imported/downloaded; no official TEST split
was opened; no existing file was edited; no commit. Only new file: this report.
All counts/licences below are from public metadata/papers, not from loading arrays.

## 1. Scope, sources, and limits

Checked text/source side:
- Repository exclusion evidence: `artifacts/burned_tests.md`,
  `artifacts/test_usage_audit_2026_12_22.md`,
  `artifacts/candidate_expansion_audit_2026_12_22.md`,
  `artifacts/tsc_missing_metadata_screen*` (screens 1–6), and
  `artifacts/expanded_fresh_search*` (searches 1–7). These define the 36/37 prior-TEST
  names, 35 TRAIN-only screened aeon names, and 108 non-metadata `tsc_zenodo` keys.
- Installed aeon 1.5.0 metadata only (`aeon/datasets/tsc_datasets.py`,
  `monster_loader.py`): `monster` list exists in code/loader, but its names are **not**
  in `tsc_zenodo` and were not part of the 108-key screens. `LakeIce`, etc. therefore
  were not previously screened/screened-out by the repository.
- External web (metadata/paper pages only): timeseriesclassification.com; aeon main
  dataset lists; Zenodo records 11206358 (Bakeoff Redux 2024), 18641021 (Imbalanced
  2025), 18300287 (Unequal synthetic 2026); MONSTER Hugging Face cards + DMLR/arXiv
  2502.15122; PhysioNet pages for mitdb, challenge-2017, apnea-ecg, ptb-xl, eegmmidb,
  chbmit, gaitpdb; Paderborn KAt and CWRU bearing pages; OpenML terms; UCI/OpenML
  search spot-checks.

Not a systematic census. UCR/TSML checks show no new equal-length univariate release
beyond UCR-128, 30 Redux datasets (already in aeon keys/screens), derived Imbalanced
2025 and synthetic Unequal 2026. OpenML/UCI were spot-checked, not crawled; any
unlisted OpenML/UCI candidate is an unquantified residual gap.

## 2. Candidate table

Status: VERIFIED = page/licence/DOI checked directly; PARTIAL = key metadata or
counts from secondary paper/secondary page, not recomputed; BLOCKED = fails a
constraint or provenance/licence not usable. Repo status checked by whole-name grep
(excluding `.venv`/`.git`) and against the audit/burned/108-key lists.

| Name | Source / URL / DOI | Licence | Domain | n_train / n_test | Classes | Univariate? | Repo burned/used | Eligibility notes | Status |
|---|---|---|---|---|---|---|---|---|---|
| **MIT-BIH Arrhythmia (AAMI/de Chazal DS1–DS2)** | https://physionet.org/content/mitdb/1.0.0/ ; DOI 10.13026/C2F305 ; de Chazal et al. 2004 split | ODC-BY 1.0 | ECG beats | 22 records / 22 records; ~50.5k / ~49.2k beats vs published ~51k/49k; DS2 approx N 44.2k, S 1.8k, V 3.2k, F 388 (secondary counts vary slightly) | 4 (N,S,V,F; paced/Q excluded) | Derived single lead (MLII; original 2-lead; 44 non-paced records) | None (0 hits; `arrhythmia` hits are CardiacArrhythmia) | Standard community record-disjoint split; beats need R-peak segmentation (~260 samples); heavy imbalance; cap 20/class → n=80, min F≈388≫5. Caveat: records 201/202 same subject cross split | PARTIAL |
| **PhysioNet/CinC Challenge 2017 AF** | https://physionet.org/content/challenge-2017/1.0.0/ ; DOI 10.13026/d3hm-sf11 | ODC-BY 1.0 | single-lead ECG rhythm | 8,528 public labelled records (3,658 official test hidden/unlabelled); counts ~N 5,154 / AF 771 / Other 2,557 / Noisy 46 | 4 (3 usable: N/A/O; Noisy tiny) | Yes (single lead, 300 Hz, 9–61 s) | None (0 hits) | No public official test → must freeze own record-level split; variable length → crop/resample to fixed T; no patient IDs (duplicate-user leakage unknown); 3-class cap 20/class possible | PARTIAL |
| **PhysioNet Apnea-ECG** | https://physionet.org/content/apnea-ecg/1.0.0/ ; DOI 10.13026/C23W2R | ODC-BY 1.0 | single-lead ECG, sleep apnea | 35 labelled records (a01–a20,b01–b05,c01–c10); 35 unlabelled test records; ~16.7k labelled 1-min windows (apnea ~38.5%); 583 MB all / ~290 MB labelled | 2 (A/N per minute) | Yes (single lead, 100 Hz, 401–587 min) | None (0 hits) | Need own record-level split (e.g. 20/15 records); per-minute T=6000 → resample/crop; within-record windows correlated; minute label is at minute start (documented label noise) | PARTIAL |
| **PTB-XL (single-lead view)** | https://physionet.org/content/ptb-xl/1.0.3/ ; DOI 10.13026/kfzx-aw45 ; Sci Data 10.1038/s41597-020-0495-6 | CC BY 4.0 | 12-lead clinical ECG | 21,799 records (18,869 patients); official folds 1–8 train 17,418, fold 9 val 2,183, fold 10 test 2,198; 5 superclass counts NORM 9,514 / MI 5,469 / STTC 5,235 / CD 4,898 / HYP 2,649 (multi-label) | 5 superclasses (multi-label, overlapping) | No (12-lead; single-lead is derived) | None (0 hits) | Clean official patient-disjoint test fold, but requires single-lead choice and label simplification (single-label subset/one-vs-rest). Derived-univariate caveat | VERIFIED metadata; PARTIAL eligibility |
| **LakeIce (MONSTER)** | https://huggingface.co/datasets/monster-monash/LakeIce ; PANGAEA DOI 10.1594/PANGAEA.947789 ; arXiv 2502.15122 | CC BY 4.0 | satellite SAR ice/land | 129,280 total; 5 predefined stratified random CV folds; per-fold test ≈25.9k (20%, inferred; exact counts not verified) | 3 (bedfast ice, floating ice, land) | Yes (T=161, daily) | None (0 hits); not in tsc_zenodo; in aeon 1.5 `monster` list/loader | T=161 and n huge; easy cap 20/class; **but folds split pixels randomly → likely spatial autocorrelation/leakage between train/test**; class counts unverified | PARTIAL |
| WhaleSounds (MONSTER) | https://huggingface.co/datasets/monster-monash/WhaleSounds ; arXiv 2502.15122 | CC BY 4.0 | underwater audio | 105,163 total; 5 folds | 8 | Yes (T=2,500) | None (0 hits) | 8 classes >6; T=2,500 >1,500 cap; 3.57 GB; needs truncation/resampling and class reduction | VERIFIED metadata; BLOCKED on criteria |
| FruitFlies (MONSTER) | https://huggingface.co/datasets/monster-monash/FruitFlies ; arXiv 2502.15122 | **Other** (not a verified permissive licence) | insect audio | 34,518 total; 5 folds | 3 | Yes (T=5,000) | None (0 hits) | Licence "other" → blocker; T=5,000; 3 GB; UCR-donated provenance needs licence clarification | PARTIAL; BLOCKED licence/size |
| MosquitoSound (MONSTER) | https://huggingface.co/datasets/monster-monash/MosquitoSound ; arXiv 2502.15122 | Card says Public Domain (field "other") | insect audio | 279,566 total; 5 folds | 6 species (card table typo says 1) | Yes (T=3,750) | None (0 hits) | 18.3 GB; 279k series; T=3,750; class count typo; heavy resampling/subsample needed | PARTIAL; BLOCKED size/T |
| CornellWhaleChallenge (MONSTER) | https://huggingface.co/datasets/monster-monash/CornellWhaleChallenge ; arXiv 2502.15122 | **Other ("Cornell")** | whale audio | 30,000 total; 5 folds | 2 | Yes (T=4,000) | None (0 hits) | Licence not permissive-verified; T=4,000; UCR abridged version exists (family overlap); truncation risk | BLOCKED licence |
| InsectSound (MONSTER) | https://huggingface.co/datasets/monster-monash/InsectSound ; arXiv 2502.15122 | Public Domain per card (field "other") | insect audio | 50,000 total (metadata screen mentioned 25k TRAIN); 5 folds | 10 | Yes (T=600) | Attempted via aeon metadata in fresh search 6; failed because absent from `tsc_zenodo`; not TEST-burned | T=600 good, but 10 classes >6; MONSTER/HF loader could make it accessible; would need class subset or >6-class protocol | PARTIAL; criteria mismatch |
| AudioMNIST-DS (MONSTER) | https://huggingface.co/datasets/monster-monash/AudioMNIST-DS ; arXiv 2502.15122 | MIT | spoken digits audio | 30,000 total; speaker-grouped folds | 10 | Yes (T=4,000) | None (0 hits) | 10 classes; T=4,000; speaker-grouped split is a plus; too long/classes>6 | PARTIAL; criteria mismatch |
| Traffic / Pedestrian (MONSTER) | https://huggingface.co/monster-monash ; arXiv 2502.15122 | CC BY 4.0 | counts | Traffic 1,460,968×24; Pedestrian 189,621×24 | 7 / 82 | Yes | None (0 hits) | Classes >6; very large; T=24 very short | BLOCKED criteria |
| EEGBCI (single-channel view) | https://physionet.org/content/eegmmidb/1.0.0/ ; DOI 10.13026/C28G6P | ODC-BY 1.0 | EEG motor imagery | 109 subjects; ~? trials (not counted); 64 channels, 160 Hz, 14 runs | 4 (left/right fist; both fists/feet) | No (64-ch; single-channel derived) | None (0 hits); EEG family heavily burned (SelfRegulationSCP1/2 etc.) | Requires epoching + derived univariate + subject-disjoint split; family overlap with burned EEG sets; secondary only | VERIFIED licence/DOI; PARTIAL eligibility |
| CHB-MIT Scalp EEG (single-channel view) | https://physionet.org/content/chbmit/1.0.0/ ; DOI 10.13026/C2K01R | ODC-BY 1.0 | EEG seizure | 23 subjects; 686 h; 198 seizures; up to 23 ch, 256 Hz | 2 (seizure/non) | No (multichannel; single-channel derived) | None (0 hits); EEG family partially burned | Huge download; seizure events rare; window extraction + subject split; high preprocessing risk | VERIFIED licence/DOI; BLOCKED practical size/rarity |
| Gait in Parkinson's Disease | https://physionet.org/content/gaitpdb/1.0.0/ ; DOI 10.13026/C24H3N | ODC-BY 1.0 | gait force sensors | 166 subjects (93 PD / 73 control); 16 sensors (8/foot) | 2 | No (multichannel force sensor arrays; stride segmentation) | None (0 hits) | Not univariate; stride segmentation; derived channel required | VERIFIED licence/DOI; BLOCKED univariate |
| CWRU Bearing / Paderborn Bearing | https://engineering.case.edu/bearingdatacenter ; https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter | CWRU: no explicit licence found; Paderborn: CC BY-NC 4.0 | vibration | CWRU many files; Paderborn 32 bearings | 3–4 | Mostly single-axis vibration possible | None (0 hits) | CWRU licence unclear; Paderborn NC; domain attractive but licence criterion fails | BLOCKED licence |

Other checked-but-not-recommended MONSTER univariate names: `AudioMNIST` (T=47,998, 10 classes, MIT),
`WhaleSounds` (above), `TimeSen2Crop` (9-channel, 16 classes, 14.9 GB, removed from MONSTER benchmark),
`S2Agri*` (multivariate/large, already skipped in screen 6), `Skoda/PAMAP2/...` (already in the
108-key screen list and multivariate).

## 3. What is already known / not new

- Re-running aeon UCR-128, Redux-30, eeg2026, rehab_pile or the 108-key set adds no new
  unburned univariate candidate: these are screened or burned under the repository evidence.
- The only non-exhausted part of the installed aeon distribution is the MONSTER collection
  (`aeon/datasets/monster_loader.py`; names absent from `tsc_zenodo`); however MONSTER is
  itself a recognisable public benchmark, not a new dataset, and its univariate subsets are
  mostly too long/too many-class except `LakeIce`.
- `MIT-BIH Arrhythmia`, `CinC 2017 AF`, `Apnea-ECG`, `PTB-XL`, `EEGBCI` and `CHB-MIT` are
  established public benchmarks in their own literatures. Finding them here is an external
  **dataset** extension for this repository, not a new benchmark contribution.

## 4. Top 0–3 recommendations (for future one-shot TEST consideration)

Feasibility follows the repository criteria: criterion 1 L3+ ≥30% TEST with exact binomial
p<0.05 vs p0=0.20 (n=60 needs 18/60, p≈0.043; n=80 needs 23/80, p≈0.039; n=100 needs
28/100, p≈0.034; p-values assume independent cases); criterion 2 selective L3+ ≥80% at
coverage ≥25%; abort if any class has <5 TEST windows. No candidate was run, so all are
estimates, not observed effects.

1. **MIT-BIH Arrhythmia (AAMI, de Chazal DS1/DS2) — highest feasibility for a clean
   record-disjoint TEST.** Open ODC-BY; ~100 MB; standard 22-record train / 22-record test
   split; huge per-class TEST supply (minority F≈388) so a frozen cap (e.g. 20/class, n=80)
   easily meets the per-class ≥5 rule and criterion-1 power (24/80 gives p≈0.022). Requires
   pre-specified MLII single-lead beat extraction and AAMI mapping; remove/exclude one of
   records 201/202 to make the split strictly subject-disjoint, and exclude paced records.
   Class imbalance is train-side only if balanced sampling/capping is frozen. Estimated
   criterion-2 feasibility moderate–high (easy N vs V/S morphology at high coverage), but
   unmeasured on BEACON cards.
2. **PhysioNet/CinC Challenge 2017 single-lead AF — best truly univariate AF external set.**
   Open ODC-BY; 8,528 labelled public records; no hidden test access. Freeze a record-level
   train/test split before any model/card work; use 3 classes (N/A/O; noisy n=46 too small and
   excluded), cap 20/class (n=60, 18/60 needed, p≈0.043). Preprocessing is the main cost:
   variable 9–61 s → fixed-length crop/resample; no patient IDs, so duplicate-user leakage is
   unquantified. Estimated criterion-2 feasibility moderate (ECG rhythm heterogeneity).
3. **PhysioNet Apnea-ECG — a clean truly univariate binary alternative with good class
   balance.** Open ODC-BY; only 35 labelled records; split record-wise (e.g. 20/15) and
   extract per-minute ECG windows (16.7k labelled minutes; apnea ≈38.5%). Binary cap 30/class
   gives n=60 (18/60 p≈0.043) and ample per-class windows. Costs: 1-min T=6000 needs
   resampling/cropping, minute labels are at minute start (documented label noise), and
   windows within a record are correlated. Estimated criterion-2 feasibility moderate.

Conditional alternates (not top 3):
- **LakeIce** (MONSTER): computationally easiest (T=161, 3 classes, CC BY 4.0, 5 predefined
  folds, 129k windows), but official folds are random pixel splits with likely spatial
  leakage; only use if a lake/region-grouped split can be reconstructed from PANGAEA
  coordinates (not in the HF release), otherwise it cannot be a clean one-shot TEST.
- **PTB-XL fold 10**: clean official patient-disjoint test (2,198 records, CC BY 4.0) but
  original 12-lead and multi-label; only usable as a explicitly declared single-lead,
  single-label derived task.
- **EEGBCI / CHB-MIT**: open, but derived single-channel and family overlap with already
  burned EEG datasets; not recommended while cleaner options exist.

## 5. Blockers, limitations, uncertainties

- Licence/access: MIT-BIH, Challenge 2017, Apnea-ECG, PTB-XL, EEGBCI, CHB-MIT are open
  (ODC-BY 1.0 or CC BY 4.0), no credentials. CWRU has no explicit licence at source;
  Paderborn is CC BY-NC 4.0; FruitFlies/CornellWhale/FruitFlies cards are "other";
  MosquitoSound/InsectSound have conflicting "Public Domain"/"other" labels; treat these as
  blocked until a permissive licence is confirmed in writing.
- "Official TEST" mismatch: Challenge 2017, Apnea-ECG and MIT-BIH do not have a single
  public official TEST set; Challenge 2017's private 3,658 test labels are unavailable,
  Apnea-ECG's 35 withheld records unlabelled, and MIT-BIH uses a literature-standard split.
  Any use requires a pre-registered split/frozen selection; do not call it an official test.
- Dependence: exact binomial p-values assume independent TEST cases. Beat/minute/pixel
  windows within a record/subject/lake are dependent; even with per-class caps, p-values
  may be anti-conservative. Prefer record-disjoint splits and report clustering sensitivity;
  this is a protocol-level blocker for LakeIce's random pixel folds.
- Label quality/imbalance: MIT-BIH F≈388 test beats and Q/paced complication; Challenge 2017
  Noisy=46 and multi-source label noise; Apnea-ECG minute-boundary label noise; PTB-XL
  multi-label superclass overlap. These affect whether class 2–6 and ≥5/class rules survive
  a frozen selection.
- Unverified: exact class counts/fold sizes for LakeIce; exact MIT-BIH per-class DS2 counts
  differ slightly across secondary papers (44,241/1,837/3,220/388 vs 44,179/1,834/3,216/388);
  Challenge/Apnea counts are from secondary pages/docs, not recomputed. No array was opened.
- Residual scope gap: no exhaustive OpenML/UCI/OSF/Kaggle/GitHub census; licence-unclear
  mirrors and domain archives (e.g., bearing datasets) were excluded conservatively.
- Relationship to existing families: ECG candidates are new source data but same broad
  modality as burned `ECG5000` (BIDMC chf07; not MIT-BIH) and other ECG/UCR sets; disclose
  this. EEG-derived candidates overlap the burned EEG family and are deprioritised.

## 6. Suggested next step (no TEST yet)

If the coordinator wants a single new external test, order a TRAIN-only preflight for
MIT-BIH Arrhythmia first: verify record-level split lists, MLII availability, AAMI beat
extraction, and class counts with a loader guard; then freeze a protocol with 20/class TEST
cap and consider excluding record 202 (same subject as 201). In parallel, keep Challenge
2017 as the truly univariate fallback and LakeIce only if a group-respecting split can be
reconstructed. No candidate should advance to TEST without a frozen split, licence record,
and pre-registered dependence handling.
