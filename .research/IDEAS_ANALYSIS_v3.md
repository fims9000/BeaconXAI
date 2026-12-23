# IDEAS_ANALYSIS_v3 — Idea Analyst triage of Dreamer v3 (checked 2026-12-23)

Status: independent read-only triage. This new file is the only file written; no existing file edited; no commit; no TEST arrays, `aeon`, or dataset was loaded; no experiment was run. Repo artifacts carry dates 24–25 Dec 2026 while the session date is 23 Dec 2026 (same clock discrepancy as in v2); checks below were done on the files as they exist now.

Inputs read: `.research/ROLES.md`, `IDEA_ANALYZER_BRIEF.md`, `IDEAS_v3.md`, `STATE.md`, `CLAIMS.md`, `EXTERNAL_DATA_SCOUT.md`, `IDEAS_ANALYSIS_v2.md`, `artifacts/external_mitbih_2026_12_25/POSTMORTEM_EXPLORATORY.md`, and read-only inspection of `beaconxai/explainer.py`, `artifacts/external_mitbih_2026_12_25/{ds1_dataset_meta.json,ds1_split.json,ds1_dataset.npz keys,run_mitbih_protocol.py,train_preflight_result.json,policy_fit_result.json}`, `artifacts/external_apnea_2026_12_25/{apnea_train_dataset_meta.json,apnea_train_split.json,apnea_train_dataset.npz keys,run_apnea_protocol.py,train_preflight_result.json,policy_fit_result.json}`, `artifacts/external_mitbih_protocol_2026_12_25/protocol.md`, `artifacts/external_apnea_protocol_2026_12_25/PROTOCOL_DRAFT.md`, `artifacts/burned_tests.md`, plus two primary web checks (PhysioNet PTB-XL page; Crossref for shapelets/ROCKET).

## 1. Bottom line

Dreamer v3 is better grounded than v2: it correctly attributes the two external negatives to card construction (short first-fit masks, weak base model) and to the absence of a gate-blind pre-verification feature, and it correctly refuses to re-test burned TESTs. But **the central mechanism claims do not survive inspection of the saved splits and of `explainer.py`**:

1. **The saved MIT-BIH TRAIN split is window-random, not record-disjoint.** `fit_idx`, `donor_idx`, `va` all contain windows from all 22 DS1 records. That is why TRAIN `va` looks far healthier than burned DS2 TEST: policy-fit rows 47/186 L3+ = **25.3%** (preflight 2/8 = 25%) versus 9/80 = **11.25%** on DS2. Any Phase 0 that compares mechanisms on the existing `va` arm will measure within-record transport, not cross-record transport; a GO there is optimistically biased and is not a sound basis for opening a new external TEST.
2. **A record-disjoint 4-class Phase 0 is not available on saved DS1.** Rare-class donor support is concentrated in single records: donor-bank F windows 79/87 from record 208 (5 records total), S windows 48/105 from 209, V 34/105 from 208. Full DS1 F beats 372/414 from 208. Only N/V (or binary N vs abnormal) can be made record-disjoint with meaningful power; S/F cross-record transport is essentially untestable within DS1.
3. **CV-TRANSPORT as written is tautological.** In the frozen protocol, working donors are the first 2 nearest correct-target donors and **a card exists only if both working donors flip**. Therefore "fraction of working target-class donors that flip" is identically 1 for every issued card, and a K-fold over the 2 working donors yields pseudo-transport ≡ 1. Only a reformulation over *unused* donor-bank windows (excluding held-out gate donors and the working pair) is non-trivial, and on MIT-BIH window-split that bank shares records with `va`; on Apnea the class-A donor bank has 0 windows in donor record c05 (a09:77, a10:23) and the base model val accuracy is 0.530 — both fatal for a clean record-fold signal.
4. **TWO-SEGMENT is already implemented.** `explainer.py` already supports `max_intervals>=2` (beam pairs of working-success masks, disjointness, total-length cap) and a component-wise `minimal` gate (remove each component separately). This is not new code and overlaps the already-tried multi-interval/coalescing ablations.
5. **PTB-XL is genuinely unburned** (0 hits in `burned_tests.md` or any protocol/runner; only scout/idea text mentions it), and its primary metadata is real (DOI 10.13026/kfzx-aw45, CC BY 4.0, folds 1–8 train / 9 val / 10 test, patient-respecting `strat_fold` — checked today). It is the best external candidate in principle, but it is derived single-lead/single-label from 12-lead multi-label ECG, shares the burned ECG modality family, and its no-burn gate (`val L3+ ≥0.35`) is a high bar that no clinical external arm has come close to so far.

**Verdict:** **CONDITIONAL — do not open PTB-XL; do not run the Phase 0 as Dreamer specified it.** The current paper can be finalized without any of this. If the Director insists on one bounded exploratory step, allow only a corrected, single-endpoint, record-disjoint Phase 0 on saved TRAIN (design in §7; ~2–4 CPU-h, no download, no burn), with CC-CARD (interval proposal only, donors unchanged) as the sole mechanism. CV-TRANSPORT as written, TWO-SEGMENT, and PTB-XL-now are rejected. My prior for an eventual both-criteria external positive is **≈0.05–0.10** (criterion-1-only ≈0.10–0.15), well below Dreamer's 0.18.

## 2. Literature / mechanism matrix

Status: `VERIFIED` = primary metadata checked today; `PARTIAL` = from frozen repo/v2 checks, DOI not re-resolved today; `BLOCKED` = not accessible. This was a targeted check, not a systematic review; absence of an exact match is not a priority claim.

| Source | Identifier | Task / mechanism | Relation to v3 | Status / check (2026-12-23) |
|---|---|---|---|---|
| Ye & Keogh 2009, Time series shapelets | https://doi.org/10.1145/1557019.1557122 | Class-discriminative subsequence discovery | CC-CARD's `D(a,L)` interval search is a two-class shapelet-style contrast; not new in general | **VERIFIED** (Crossref title/authors/year/pages) |
| Dempster, Petitjean, Webb 2020, ROCKET | https://doi.org/10.1007/s10618-020-00701-z | Random convolutional kernels; class-discriminative interval/feature selection is standard TSC | Confirms class-contrastive interval ranking is an established TSC primitive, not a new mechanism | **VERIFIED** (Crossref title/authors/year) |
| Delaney et al. 2021, Native Guide | https://doi.org/10.1007/978-3-030-86957-1_3 | Instance-based interval CF via training-set subsequence donors | Closest interval/donor CF; not verification gates | **PARTIAL** (from frozen paper refs/v2; not re-resolved) |
| Bahri et al. 2024, DiscoX | https://doi.org/10.1007/s10618-024-01028-9 | Discord-based interval CF for TS classification | Interval CF family; not donor transport/selective issuance | **PARTIAL** (v2 Crossref check) |
| Li et al. 2026, CF Bake-Off | https://doi.org/10.1007/s10994-026-07056-4 | Evaluation of 16 CF methods on UCR | Validity/proximity/sparsity/plausibility; no donor-transport gate calibration | **PARTIAL** (v2 Crossref check) |
| Höllig et al. 2023, XTSC-Bench | https://arxiv.org/abs/2310.14957 | TS explainer benchmark with synthetic GT | Synthetic GT benchmarks exist; not relevant to v3 | **PARTIAL** (v2 arXiv check) |
| REX (Stradiotti et al.) | https://arxiv.org/abs/2507.12900 | Learning to reject low-quality attribution explanations | Closest selective-explanation work; post-hoc, not pre-search | **PARTIAL** (v2 arXiv check) |
| PTB-XL v1.0.3 (Wagner et al. 2020/2022) | https://doi.org/10.13026/kfzx-aw45 ; Sci Data https://doi.org/10.1038/s41597-020-0495-6 | 12-lead clinical ECG; 21,799 records; patient-respecting 10-fold; CC BY 4.0 | Rank-3 external candidate; unburned in repo | **VERIFIED** metadata (PhysioNet page today: DOIs, CC BY 4.0, folds 1–8/9/10, 500 Hz & 100 Hz). Fold sizes/label counts (from scout) **PARTIAL** |
| MIT-BIH Arrhythmia / Apnea-ECG | DOI 10.13026/C2F305 ; 10.13026/C23W2R ; de Chazal 2004 split | Saved TRAIN sources for Phase 0 | Already used; TEST burned | **PARTIAL** for DOI/licence (scout); **VERIFIED** locally for saved split content (read today) |

## 3. What is already known (and what is not novelty)

- Interval/subsequence counterfactuals via real training-window donors are established (Native Guide, DiscoX, CEI, CF Bake-Off). BEACON's contribution is the donor-isolated verification card/gate protocol, not interval CF.
- Class-discriminative subsequence/interval selection (shapelets, random intervals/kernels) is a 15-year-old TSC primitive. A "class-contrastive interval statistic" is **not** a novel mechanism; at most its use as a gate-blind *proposal* stage for BEACON cards is a new combination.
- Medoid/nearest-real-fragment donors sit next to mean-prototype donors (already tried, 0/60 strong endpoint). Mean prototype itself was rejected; the real-medoid variant avoids the synthetic operator but changes donor semantics.
- Bidirectional/reverse intervention consistency is a standard symmetry/fairness intuition for counterfactuals; no verified primary source was found showing it as a distinct verification mechanism for TS cards, but absence is not evidence of priority. Treat REV-CARD novelty as low–moderate and unconfirmed.
- Multi-interval masks and component-wise minimality already exist in `explainer.py`; coalescing, boundary refinement, motif intervals and local multiscale masks were already ablated.
- Selective prediction/reject-option, conformal/Mondrian/CRC and pre-search G0 triage have already been measured here and failed (exchangeability/vacuity, LODO 0/8, top-25% precision loss).
- Saved-artifact LODO/gate-blind audits are circular because the L3+ label is a deterministic conjunction of the same gates; re-scoring cannot create a new positive.

## 4. Fact-check of the evidence base Dreamer relies on

Verified today from saved files (read-only):

- **MIT-BIH burned TEST:** L3+ 9/80 = 11.25%; issued 77; failure reasons transport 40, non_specific 28, noise 8, no_working_interval 3, seam 1; 54/80 masks length ≤5; target==true 28/80; classifier val accuracy 0.746. Postmortem associations are post-hoc and exploratory (correctly labelled so).
- **MIT-BIH saved TRAIN split:** `fit_idx` 937, `donor_idx` 402, `va` 575 windows; **all 22 records appear in every arm**. `va` L3+ from policy-fit rows = 47/186 = 25.3%; preflight 8 cards, 2 L3+ = 25%. Do not present `va` as an estimate of cross-record transport.
- **MIT-BIH donor-bank record concentration:** N 105/22 records; S 105/9 records (209:48, 201:17, 223:10, 118:8, 207:8, 220:8, rest ≤3); V 105/13 records (208:34, 223:15, 106:13, 203:13, 119:11, 201:6, rest ≤3); F 87/5 records (208:79, 223:5, 124/201/205:1 each). Full DS1 F windows 414/10 records, 372 in 208. Cross-record S/F donor transport within DS1 is not identifiable.
- **Apnea saved TRAIN:** record-disjoint `fit` 600 (14 records) / `donor` 200 (a09:85, a10:60, c05:55) / `va` 200 (a11,a12,b03). Donor bank 100/class; class A donors: a09:77, a10:23, c05:0; class N: a09:8, a10:37, c05:55. Val accuracy 0.530, fit accuracy 1.0 (overfit). TEST L3+ 7/60 = 11.67%.
- **`explainer.py` semantics:** `_donor_indices` picks correct-target donors (≥4, else all target donors) ranked by MSE to x; protocol sets working = first 2, held-out = next 2; `explain` requires both working donors to flip (`first_pass` on working[0], then `working_success` on working[1]). `max_intervals>=2` expands pairs from `working_success` within `beam_width=15` and `max_changed_fraction`; `minimal` tests each component removed individually. `first_fit` and `pre_edit_saliency` selectors are gate-blind; target rule is pre-edit second-most-probable class.
- **PTB-XL:** zero hits in `burned_tests.md`, protocols, runners, reports; only scout/idea mentions. Not burned, not downloaded. Official metadata verified today; fold/label counts and download size remain PARTIAL (scout).

## 5. Idea-by-idea triage

Scores 1–5 (5 best); Drift 1=low, 5=high. Prior = subjective probability of a publishable positive result under the corrected design.

| Idea | Align | Ground | Novelty | Feas | Falsif | Q1 | Drift | Prior (Phase 0 GO / external both) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| CC-CARD (proposal only) | 5 | 4 | 2.5 | 4 | 4 | 3.5 | 2 | 0.25–0.30 / 0.10–0.15 | **KEEP, conditional, redesign required** |
| CV-TRANSPORT | 4 | 2 | 2 | 3 | 2 | 3 | 2 | ≤0.20 / ~0.10 | **REJECT as written** (reformulate only as secondary) |
| PTB-XL fold 10 | 5 | 4 | 2 | 2.5 | 4 | 3.5 | 3 | gate-clear ~0.20–0.30; conditional fold-10 criterion-1 ~0.30 | **CONDITIONAL, only after validated mechanism + no-burn gate** |
| REV-CARD | 4 | 2.5 | 3 | 3.5 | 3 | 3 | 2 | ~0.20 / ~0.08 | **CONDITIONAL/LOW (park)** |
| TWO-SEGMENT | 4 | 2 | 1.5 | 3 | 3 | 2.5 | 2 | ~0.15 / ~0.05 | **REJECT** (already implemented/tried; fold into CC only if needed) |
| Dreamer R1–R10 | — | — | — | — | — | — | — | — | **AGREE with rejection** |

### 5.1 CC-CARD — keep as the only Phase 0 candidate, but scope it down

**Grounding.** Reasonable but post-hoc: the ≤5-sample first-fit masks and transport/non-specific failures are real; "class-discriminative intervals would transport better" is a plausible, testable diagnosis, not an established result. It was inspired by burned TEST post-mortems and therefore can only be exploratory until replicated on fresh data.

**Mechanism vs already tried.** `D(a,L)` is a standardized two-class mean difference over fit windows, i.e. a shapelet/class-contrastive interval score; not new in TSC. It differs from pre-edit saliency (model-local, restricted to audited candidates) and from mean-prototype/k-consensus donors. However the full Dreamer proposal mixes two changes: (i) proposal by top-K `D` intervals with NMS, and (ii) choosing a medoid real-fragment donor from the target-class donor bank. (ii) is adjacent to mean-prototype (already failed) and **changes the donor-selection gate semantics** (working/held-out donors are currently nearest correct-target donors to x). For a clean, minimal, comparable test I recommend **dropping (ii) in Phase 0** and keeping the frozen working/held-out donor rule and all gates unchanged; only the mask proposal/selection changes.

**Feasibility and exact minimal implementation.**
- Compute `D(a,L)` on `fit` windows from the saved arrays only. Use the frozen relative length grid (e.g. 5 lengths, `int(round(frac*T))`, min 3 samples), all starts with step 1, cumulative sums for means/vars; trivial cost at T=260/1500 and ≤937/600 fit windows. Use fit *labels* for class B and fit *predicted* class for class A (or restrict to fit windows where `pred==true` to avoid mixing); state which in the protocol.
- Top-K (e.g. K=8) non-overlapping intervals via NMS; restrict the candidate-mask pool to these intervals (and optionally their frozen length grid), then let the existing working-flip feasibility, `first_fit` geometry selector, and all L0–L5 gates run unchanged. The only library change needed is an optional `proposal_intervals` input to candidate generation in `BeaconConfig`/`explain` (default `None` preserves all existing behaviour); without it, a wrapper would have to call private `_eval_masks`/`_audit_selected`, which is fragile. Add invariance tests (gate permutation invariance of selected mask; no use of held-out donors/gates in `D`).
- Keep `logreg_flat` and the frozen target rule. Do **not** switch to `current12` or another model in the same Phase 0; a model change is a second confound.
- Cost: ≤2–4 CPU-h, no download, no `aeon`. Not a compute barrier.

**Leakage/circularity risks.**
- `D(a,L)` uses fit labels/predictions only; there is no held-out gate or test-label feedback, so it is gate-blind in the relevant sense. But on saved MIT-BIH, fit/donor/val share records: `D` will pick record-specific morphology, and val transport will be inflated. Must re-split by record (see §7).
- On Apnea, fit accuracy is 1.0 and donor accuracy 0.56; class contrast on fit windows is overfit-filtered and likely dominated by patient-specific waveform. `D` may look strong on fit/val while carrying no class signal; the base-model adequacy precondition must fail-exclude Apnea from triggering GO.
- If `D` is used *both* to propose the mask and as the selective score whose AUROC is reported on the same val cards, the AUROC is still out-of-sample with respect to val labels, but it is not independent of construction; report it as descriptive and require a separate top-25% precision check. Do not reuse `D` as if it were an independent verifier.

**Falsifiability/pass rules.** Dreamer's rule is too permissive: OR across two endpoints × two datasets, "other dataset non-negative" point estimate, record-cluster bootstrap on 3 Apnea records (degenerate), and a 10 pp L3+ gain evaluated on an optimistic window-split arm. Corrected rule in §7.

**Q1 value/drift.** If it works on a record-disjoint arm and transfers, it gives a constructive mechanism + external positive: high value. If it fails, it is a construction-level scope result, still publishable as part of the audit. Drift risk low–medium (same line, same datasets). Novelty must be stated as "combination for BEACON card proposal", not "class-contrastive intervals are new".

### 5.2 CV-TRANSPORT — reject as written; only a reformulation is salvageable

- **Tautology (fatal as written).** Working donors = 2 nearest correct-target donors; a card is only issued if both flip. Therefore `pseudo_transport` over the working pool is 1 for every issued card; K-fold by donor record over 2 donors gives 1 or 2 folds whose individual values were the construction condition. It cannot rank L3+ and its AUROC is undefined/collapsed.
- **Reformulation (if kept as secondary).** Define pseudo-held-out donors as donor-bank windows *not* among working[0:2] and *not* among held-out[2:4], grouped by `record_ids`; leave-record-out across donor-bank records; for each fold evaluate a frozen mask on one/aggregate held-out donor window. On Apnea only 2 donor records contain class-A donors (a09, a10), so K=2 for target A; on MIT-BIH window-split, donor-bank windows share records with `va`, so pseudo-transport is still same-record/optimistic. A record-disjoint MIT-BIH split makes F/S donor banks nearly single-record. Honest conclusion: this feature is untestable cleanly on the saved external TRAIN artifacts; as a selective score it is just "does the mask also flip other target donors", a natural but weak generalization signal.
- **Falsifiability/prior.** Top-25% precision improvement ≥+10 pp with CI lower >0 and AUROC ≥0.70 on an arm with 6–10 val records is underpowered; with 3 Apnea records the CI is not credible. Prior ≤0.20 Phase 0, ~0.10 external criterion-2. **Reject**; do not implement unless CC-CARD Phase 0 passes and a clean donor-record split exists.

### 5.3 PTB-XL fold 10 — conditional, not next

- **Burn/usage check:** not burned, not used in the repo (grep for ptb-xl/PTB-XL/ptbxl/kfzx finds only scout/idea text; `burned_tests.md` has no PTB-XL row). Verified primary metadata today: PhysioNet PTB-XL v1.0.3, DOI 10.13026/kfzx-aw45, CC BY 4.0, 21,799 records; 500 Hz and 100 Hz releases; recommended patient-respecting `strat_fold` with folds 1–8 train, 9 val, 10 test; folds 9–10 had human review (higher label quality). Fold sizes and superclass counts from the scout (17,418/2,183/2,198; NORM 9,514 / MI 5,469 / STTC 5,235 / CD 4,898 / HYP 2,649) remain **PARTIAL** until computed from `ptbxl_database.csv`.
- **Feasibility:** 12-lead → derived single lead (must freeze lead, e.g. II, and 100 Hz version); multi-label → must freeze a binary task (e.g. NORM vs any abnormal, or single-label subset) before any fold-9/10 analysis; 10 s at 100 Hz gives T=1000, within the existing protocol cap; fit/donor/val must be rebuilt from folds 1–8 on a patient/record-disjoint split (plenty of records); fold 9 only for the no-burn preflight; fold 10 untouched. Download ~1.7–2.9 GB (scout, unverified here); compute ~2–6 CPU-h cap.
- **Base model adequacy:** `logreg_flat` on 1000 raw samples, binary NORM vs abnormal, patient-disjoint fold 9: plausible but untested (0.75 accuracy is a reasonable but non-trivial bar; MIT-BIH 4-class cross-record card accuracy was ~45–75%, Apnea 0.530). `current12` features on 1000 samples are a new feature/model choice and would need a separate pre-registered arm; do not switch models after seeing fold 9 unless the selection rule is pre-registered.
- **Leakage/tuning risks:** choosing among label rules, leads, models, mask grids or thresholds on fold 9 is development tuning; fold 10 remains held out, but the number of tried configurations must be pre-registered or the fold-10 result must be labelled exploratory. Public PTB-XL literature makes fold 10 familiar; no fold-10 waveforms/labels may be read before freeze. Do not open fold 10 if the no-burn gate fails; if it fails, PTB-XL stays unburned and the experiment is a no-op.
- **No-burn gate:** fold-9 accuracy ≥0.75, val L3+ ≥0.35, transport among issued ≥0.65. Given that the best optimistic external TRAIN `va` L3+ here is 25% (window-split) and Apnea is 14%, requiring ≥0.35 on patient-disjoint PTB-XL will reject most simple pipelines; that is protective, but it also means the honest chance of ever reaching fold 10 is ~0.20–0.30. I would additionally require the frozen *baseline* (non-CC) arm to clear it if the mechanism is CC-CARD; otherwise a weak baseline pass could be attributed to the mechanism. Also a hard guard that no `records100/records500` fold-10 files are read (row `strat_fold==10` or `filename_lr` containing fold 10) until the lock is committed.
- **Q1/drift:** a positive on fold 10 would directly remove the "external replication failed twice" limitation, but it is derived single-lead binary ECG, same broad modality as burned ECG5000/MIT-BIH/Apnea; must be disclosed as dataset/protocol extension, not a new modality. Prior: gate-clear ~0.20–0.30; conditional criterion-1 PASS ~0.30; both criteria conditional ~0.10–0.15; overall route after Phase 0 GO ≈0.03–0.05. Only worth it after Phase 0.

### 5.4 REV-CARD — park

- Mechanism is internally consistent and cheap (reverse splice on fit/donor windows only), but it is not motivated by the post-mortem (no directional failure evidence); it is a model-relative symmetry heuristic.
- **Tautology risk:** forward flip A→B requires a B-like fragment; reverse flip B→A on a B-donor window with an A fragment is nearly the same class-separability condition measured with the same model and splice operator. `R(I)` may just rank effect-size/margin strength, and since cards already require both working donors to flip, the filter may mostly remove low-margin cards rather than add independent information. It also risks being a *pre-gate* that lowers coverage rather than improving transport.
- Feasibility: needs class-A donors on the fit/donor bank; class scarcity (F) and record-shared MIT-BIH splits apply. Cost ~1–2 CPU-h. Falsifiability suffers the same tiny-cluster problems. Prior ~0.20 Phase 0, ~0.08 external. **Park**; test only as a secondary score if a clean Phase 0 exists.

### 5.5 TWO-SEGMENT — reject

- Already supported: `max_intervals>=2`, beam pairs, disjointness, total cap, component-wise `minimal`. The only new element is class-contrastive pair proposal, which is a small extension of CC-CARD and overlaps motif/coalescing/multi-interval ablations; novelty is low.
- Pair search multiplies candidates (up to 105 pairs from beam 15) and model calls; minimality semantics for pairs (each component individually necessary) is already defined but produces a stricter, more easily failed gate — more cards may be `not_minimal`. No evidence that two segments fix transport. Prior ~0.15 Phase 0, ~0.05 external. **Reject** as standalone; allow only as a pre-registered secondary arm inside CC-CARD if the interval proposal finds two distinct high-`D` regions, otherwise skip.

### 5.6 Rejected list R1–R10

Agree with all ten. R1 circular gate-derived labels; R2 conformal/Mondrian/CRC already fail exchangeability/vacuity; R3 k-consensus already run (Computers k=4 TEST negative); R4 mean-prototype already failed; R5 pre-edit saliency + fixed min length already run on Apnea (val acc 0.530); R6 KAN/fuzzy/neural/foundation scorer is bandwagon with no independent label; R7 equal-budget SOTA/human is out of scope and not a mechanism; R8 GT-BEACON rerun is bench-unusable; R9 new external with unchanged pipeline would burn another dataset for the same 11–12% L3+; R10 weakened transport is goalpost-moving. No new drift/gimmick ideas to add beyond noting that "bidirectional consistency" and "class contrast" are the only plausible-sounding but unverified novelty claims left, and both are components of older TSC/CF practice.

## 6. Honest gap and what is NOT novelty

**Gap (unchanged):** there is still no independent, gate-untouched criterion showing that BEACON's verification gates certify recovery of class-defining evidence rather than flip robustness; no real external replication; no formal selective guarantee; and now specifically no *record-disjoint* external TRAIN evidence that any construction change improves cross-record transport. PTB-XL fold 10 would test the last point once the mechanism has a signal.

**NOT novelty:** class-contrastive/shapelet interval statistics; ROCKET/interval-feature selection; medoid/mean-prototype donors; k-donor consensus; saliency/occlusion scoring; reversibility/invertibility of counterfactuals as an intuition; two-interval masks; conformal/CRC selective guarantees; synthetic GT benchmarks; KAN/fuzzy/neural surrogates; ensemble/TTA/SHAP/occlusion components; another subgroup/threshold audit; "first" or "nobody studied" claims.

## 7. Recommended exact next executable Phase 0 (only if Director overrides finalization)

**Decision requested:** Director either (A) finalize the current evaluation-protocol/audit paper now (recommended), or (B) authorize one bounded exploratory Phase 0 as below. No PTB-XL download/open without a Phase 0 GO. No TEST.

**B.1 Scope and data (no burn, no export).** New dir `artifacts/cc_card_phase0_2026_12_26/` (or Director-chosen name). Read only `artifacts/external_mitbih_2026_12_25/ds1_dataset.npz` + `ds1_split.json` and `artifacts/external_apnea_2026_12_25/apnea_train_dataset.npz` + `apnea_train_split.json`; assert `official_test_arrays_read=false`; no `aeon`, no network; protocol SHA-256 committed before any card scoring.

**B.2 Fix the split first (critical).** Re-derive a **record-disjoint** internal split from saved arrays:
- MIT-BIH primary: collapse to binary **N vs V** (or pre-register N vs (S,V,F) if 4-class model is preferred; do not let target class be F/S without ≥2 donor records). Partition the 22 records into fit / donor / val records (e.g. 12/5/5, stratified by N/V counts) before any model/card evaluation; assert pairwise record disjointness and record-disjoint donor bank. Train the same `logreg_flat` on fit records only. Report the baseline val L3+; expect it to be below the old 25%, which is the point.
- Apnea: keep the existing record-disjoint fit/donor/val split, but mark it **diagnostic only** because val accuracy 0.530 is below the base-model adequacy bar (≥0.70). Do not let Apnea trigger GO; it can only falsify/qualify (if CC-CARD is worse there too, note it).
- If MIT-BIH record-disjoint val has <4 records or <60 val windows per arm after freezing, declare the arm underpowered and **KILL before scoring** rather than falling back to the window-split `va`.

**B.3 Mechanisms (single primary, no multiplicity).**
- Primary: CC-CARD interval proposal only. Compute `D(a,L)` on fit windows; top-8 NMS intervals over a frozen 5-length relative grid; add optional `proposal_intervals` to candidate generation in `beaconxai/explainer.py` (default unchanged); keep working/held-out donors, target rule, `first_fit`/saliency selection, and all L0–L5 gates identical to the frozen baseline. Compare CC-CARD vs the identical baseline pipeline (same split, model, donors, gates) on the record-disjoint val arm. Do **not** include medoid donors, CV-transport, REV-CARD or two segments in Phase 0; they stay parked.
- The same masks can produce `D`-based selective scores as a secondary, but since `D` is used in construction, report them only as descriptive diagnostics.

**B.4 Metrics and pass rule (single primary endpoint).**
- Pre-register n_val cards (e.g. up to 20/class or all val windows after cap), the baseline config, and one primary endpoint: **transport-pass rate among issued cards** (or, if Director prefers, L3+ rate among all val cards — choose one and freeze it).
- **GO** iff on MIT-BIH record-disjoint val: the primary endpoint improves by ≥+15 pp (transport) or ≥+10 pp (L3+) with a 95% CI lower bound >0 using a paired permutation/McNemar test over cards plus record-blocked sensitivity (report every val record separately; no record-cluster bootstrap with ≤5 clusters), **and** Apnea diagnostic does not show a statistically clear degradation (point estimate not below baseline by >10 pp), **and** CC-CARD retains ≥0.5 of baseline issued coverage. Require the baseline model's record-disjoint val accuracy ≥0.70; if the baseline fails this precondition, report NEGATIVE/underpowered and do not open any external dataset.
- **Secondary (non-gating):** AUROC of `D`-based score for L3+; it would need ≥0.70 to justify carrying a selective policy to PTB-XL.
- **KILL** otherwise: stop external experiments and finalize the audit paper. No second iteration on the same saved data.

**B.5 Only if GO:** freeze the winning variant and run PTB-XL preflight per §5.3 (download and folds 1–8/9 only; pre-registered lead/task/patient-disjoint fit/donor/val split; fold-10 guard; no-burn gate fold-9 accuracy ≥0.75, val L3+ ≥0.35, transport among issued ≥0.65). If the gate fails, PTB-XL remains unburned and the line closes. If it clears, freeze code/SHA and open fold 10 one-shot with the original two criteria; burn; report; no retry.

**Compute/time cap:** Phase 0 ≤4 CPU-h, 2 working days, no GPU, no download; Reviewer read-only audit; Data Steward locks protocol and artifacts; no CLAIMS status beyond EXPLORATORY/NEGATIVE without clean confirmatory evidence.

## 8. Limits of this review

- Read-only triage; no experiments, no arrays beyond the saved `.npz` key lists and split/record counts (which I did read read-only to verify splits and class support), no TEST/`aeon`/dataset loading. All numbers quoted are from saved JSON/report files or computed read-only from saved split indices.
- Literature check was targeted (PhysioNet PTB-XL page, two Crossref checks, and v2's earlier checks), not systematic; some entries are PARTIAL and no field-wide priority claim is made. The PTB-XL fold sizes/label counts and download size are from the scout and remain PARTIAL until recomputed from the official database CSV.
- Priors are subjective; pass-rule power was not simulated. The recommendation not to run PTB-XL without Phase 0 is a risk judgment based on the two external negatives, the record-overlap fact in saved MIT-BIH, and the near-chance Apnea model.
- PTB-XL metadata was verified on the PhysioNet v1.0.3 page; nothing in this review implies PTB-XL has been downloaded or that fold 10 has been read.

## 9. Next step

**Default: STOP/finalize** (agree with Idea Analyst v2) — the paper's evidence is complete and defensible; no new TEST. **If Director overrides:** run only B.1–B.4 (CC-CARD interval proposal on a record-disjoint MIT-BIH N/V arm, Apnea diagnostic only), with the single pre-registered endpoint and hard KILL; PTB-XL remains untouched unless that bar is cleared. CV-TRANSPORT (as written), TWO-SEGMENT, REV-CARD and PTB-XL-now are rejected/parked.
