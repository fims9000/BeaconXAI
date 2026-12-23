# IDEAS_v3 — Dreamer / Inventor (23 Dec 2026)

Status: proposal only, new file. No existing file edited; no commit; no TEST/aeon/data array loaded; no dataset imported. Inputs read: `.research/STATE.md`, `.research/CLAIMS.md`, `.research/IDEAS_v2.md`, `.research/IDEAS_ANALYSIS_v2.md`, `.research/EXTERNAL_DATA_SCOUT.md`, `docs/beacon_2026/paper_draft_en.md`, `artifacts/external_mitbih_2026_12_25/POSTMORTEM_EXPLORATORY.md`, `artifacts/external_mitbih_2026_12_25/test_report.json`, `artifacts/external_apnea_2026_12_25/test_report.json`, `artifacts/external_apnea_2026_12_25/TRAIN_PREFLIGHT_REPORT.md`, `artifacts/external_mitbih_protocol_2026_12_25/protocol.md`, `artifacts/external_mitbih_2026_12_25/ds1_dataset_meta.json`, `artifacts/external_apnea_2026_12_25/train_preflight_result.json`, `artifacts/gt_bench_2026_12_25/summary.md`, and the summaries/metadata of the prior card-construction ablations (`multidonor_consensus_2026_12_20`, `card_prototype_donor_2026_12_19`, `card_motif_intervals_2026_12_19`, `card_design_ablation_2026_12_18`, `card_coalesce_ablation_2026_12_18`). No new literature reference is asserted; citations are only the paper's existing refs 1–17. Sponsor retains submission/authorship/external-communication authority.

## 0. Bottom line

The external negatives are not explained by the gates being unlucky; they are explained by **card construction and base-model adequacy**:

- MIT-BIH: L3+ 9/80 = 11.25%, transport pass 37/80, specificity pass 34/80; 54/80 cards had mask length ≤5 samples (first-fit shortest-first), and `target` was the pre-edit second-best class (target==true 28/80). Post-mortem: target correctness was not positively associated with L3+.
- Apnea-ECG: L3+ 7/60 = 11.67%, transport pass 17/50 among issued, specificity pass 34/50; the pre-registered base classifier had validation accuracy **0.530** (near chance), so working-donor flips are mostly local noise and do not transport.
- Criterion 1 needs L3+ ≥30% of all TEST cases (p<0.05 vs p0=0.20; e.g. ≥24/80 or ≥18/60). Criterion 2 needs ≥80% selective L3+ at ≥25% coverage; with n=80 this requires ≥16 L3+ in 20 selected cards, so the overall L3+ supply must already be well above 20%.
- Saved-artifact LODO/gate-blind audits failed because the label is gate-derived and the 4–6 stored pre-verification features do not rank L3+. GT-BEACON failed its bench-validity guards (F1/F3) and had weak novelty. Multi-donor k=4 consensus, mean-prototype donors, motif/multiscale/boundary masks, pre-edit saliency + 10% min length (Apnea), and coalescing have already been tried; they are not new ideas.

A new positive therefore needs: (i) a gate-blind card-construction mechanism that improves **transport and specificity**, not just mask length or working flip; (ii) a base model that is not near chance on the target domain; (iii) a pre-verification selective score beyond the stored PV4/G0 features; and (iv) an **unburned external dataset** with a clean split (PTB-XL official folds 1–8/9/10 is the best scout candidate; CinC 2017 AF is backup).

Recommended route: a bounded TRAIN-only Phase 0 on the saved external TRAIN artifacts (MIT-BIH DS1 and Apnea TRAIN) testing the two mechanisms below; only if Phase 0 clears a pre-registered go/no-go bar, freeze a one-shot PTB-XL fold-10 protocol. If Phase 0 fails, stop external experiments and finalize the audit paper. Honest overall prior of a new **both-criteria** external positive: **≈0.18** (range 0.12–0.25); prior of a criterion-1-positive / partial external positive: **≈0.35**.

## 1. What the last-line evidence rules out

- Re-scoring the 42 saved blocks / 24 dev files cannot create a new positive: the official level label is a conjunction of the same gates used in ranking; the primary circularity contrast was Δ = −0.003 (CI crosses 0).
- Conformal/Mondrian/CRC variants are blocked: exchangeability fails, folds are empty/vacuous, tiers demote cards.
- More KAN/fuzzy/neural/surrogate/SOTA/human/causal claims are out of line and add no independent label.
- Re-running GT-BEACON is not a "real" positive, and its own guards rejected F1/F3; synthetic PASS could not rescue external validity.
- Reopening MIT-BIH DS2 or Apnea TEST records is forbidden; they are burned.
- Simple construction variants already tested: k=4 donor consensus (Computers k=4 TEST negative; pooled TRAIN L3+ not improved enough), mean-prototype donor (0/60 strong endpoint), motif intervals, local multiscale, boundary refinement, coalescing, and Apnea's `pre_edit_saliency` + `min_mask_fraction=0.10`.

## 2. Considered and rejected

| # | Idea | Why rejected |
|---|---|---|
| R1 | Another subgroup/threshold audit on saved artifacts | Gate-derived label; compounds post-hoc selection; no new positive |
| R2 | Conformal / Mondrian / weighted CP / LTT re-derivation | Already measured exchangeability/vacuity failure; not a mechanism |
| R3 | k=4 or m-of-k working-donor consensus as the headline | Already run; Computers k=4 TEST negative and pooled TRAIN L3+ only +12/300 vs k=2; novelty low |
| R4 | Mean-prototype donors | Already tested (0/60 strong endpooint); synthetic mean donor changes the intervention operator |
| R5 | Pre-edit saliency + fixed min length alone | Already run on Apnea and failed with a near-chance model; not new |
| R6 | KAN / fuzzy / neural surrogate / foundation scorer | Bandwagon, no new label, tiny n, drift |
| R7 | Equal-budget SOTA baselines or human evaluation | Out of scope/compute; not a mechanism; explicit no-claim |
| R8 | Re-run synthetic GT-BEACON | Bench unusable in first run; weak novelty; Sponsor wants real positive |
| R9 | New external TEST with unchanged pipeline | Would only re-test known 11–12% L3+ policies and burn another dataset |
| R10 | Weakened transport definition (1/2 donors or local same-record donors) | Moving goalposts; not an honest external-transport claim |

## 3. Ranked top-5 ideas

### Rank 1 — CC-CARD: class-contrastive interval + real-fragment donor construction

**Core hypothesis and mechanism.** Existing cards are proposed from intervals that happen to flip the two nearest working target donors, then selected by first_fit/saliency/W. This selects interventions that are only *locally* flipping, not *class-discriminative*. Replace the proposal stage with a gate-blind, class-level contrastive search using only fit/donor windows:

1. From the fit split (model never trained on donor bank), for each candidate interval length `L` in the frozen grid (relative grid `{0.05,0.10,0.15,0.20,0.30}·T`, clipped to the protocol's existing lengths) and each start `a`, compute a class-contrastive statistic between fit windows of the target class B and fit windows of the predicted class A on `[a,a+L)`:
   `D(a,L) = |mean_B(a,L) − mean_A(a,L)| / sqrt(var_B(a,L) + var_A(a,L) + eps)`.
2. Propose the top-K intervals by `D` (with non-maximum suppression so intervals are distinct), instead of searching every grid point blindly.
3. For each proposed interval, choose a **real** donor fragment from the donor bank of class B: the target-class donor whose fragment on `[a,a+L)` is closest to the class-B fit median/mean fragment (medoid fragment; not a synthetic mean window, so the real-fragment operator is preserved). Keep the existing two working / two held-out donor split and all existing L0–L5 gates unchanged as outcomes.
4. Optionally select the final card among audited candidates by the frozen `D(a,L)`-based score rather than first_fit; this score is gate-blind and can also feed the selective policy.

**Relation to last-line results.** Directly attacks the two dominant external failure modes: transport_failed (40/80 MIT-BIH, 33/50 Apnea issued) and non_specific (28 MIT-BIH/10 Apnea), which are symptoms of intervals/donors that are not class-discriminative. Unlike k-consensus, it does not require all working donors to flip; it changes *where* and *with which real fragment* the counterfactual acts, using class-conditional statistics from the fit split only. It does not touch held-out transport/specificity gates, so the gates remain independent outcomes.

**Why it should produce a positive.** If external cards fail because first_fit picks incidental 5-sample flips (MIT-BIH) or because pre_edit_saliency is model-local and restricted to audited candidates (Apnea), a class-level contrastive interval + medoid real donor should i) cover the class-defining morphology (transport), ii) avoid donor-specific artifacts (specificity), and iii) provide a strong gate-blind pre-verification score `D` for selective ranking. It is implementable without new data and can raise both transport and specificity simultaneously.

**Minimal first experiment (TRAIN-only, no TEST, no aeon, no dataset loading by Dreamer).** New dir `artifacts/cc_card_train_2026_12_26/`:
- `protocol.md` SHA-256 frozen before any card is scored: defines `D(a,L)`, interval grid, top-K/NMS, medoid-fragment rule, target rule (pre-edit second-best, unchanged), baseline configs, both datasets, seeds, pass rule.
- `run_cc_card_train.py` loads only saved TRAIN artifacts: `artifacts/external_mitbih_2026_12_25/ds1_dataset.npz` + `ds1_split.json` and `artifacts/external_apnea_2026_12_25/apnea_train_dataset.npz` + `apnea_train_split.json` (TRAIN records only; assert no TEST path). Uses the saved models/configs (MIT-BIH `logreg_flat` T=260; Apnea `logreg_flat` T=1500, plus a secondary fixed `current12`-style feature model only if pre-registered before scoring). No `aeon` import, no network, no TEST arrays.
- `report.json`, `summary.md`, `run.log`; deterministic seeds; Data Steward locks protocol SHA; Reviewer read-only audit.
- Compare CC-card (same target rule/split/model) against the frozen external-protocol baseline on the TRAIN validation arms: baseline MIT-BIH = `first_fit` over mixed_b25 with length grid; baseline Apnea = `pre_edit_saliency` + `min_mask_fraction=0.10`. Do not tune after seeing the val outcomes.

**Falsifiable decision rule.**
- *Phase 0 (TRAIN-only; primary):* on each dataset, compare held-out gates on TRAIN val windows (cluster bootstrap by record, 10k reps, fixed seed). **GO** if in ≥1 dataset the transport-pass rate among issued rises by ≥+15 pp with 95% CI lower >0 **or** the L3+ rate among all val windows rises by ≥+10 pp with 95% CI lower >0, and the point estimate in the other dataset is non-negative. **KILL** otherwise (no external TEST opened).
- *Secondary (selective):* report AUROC of `D` (and combined `D` + existing pre-edit features) for L3+ in each dataset; require AUROC ≥0.70 in ≥1 dataset for the selective path to be eligible for Phase 1.
- *Future external TEST (if Phase 0 GO):* freeze a new protocol on an unburned dataset and require the original two criteria: criterion 1 L3+ ≥30% of all TEST cases (one-sided exact binomial p<0.05 vs p0=0.20); criterion 2 selective L3+ ≥80% at ≥25% coverage. If only criterion 1 passes, report that as the honest partial positive; no retry.

**Expected Q1 contribution.** *Novelty:* a class-contrastive proposal + medoid-real-fragment construction for counterfactual interval cards (not mean-prototype, not saliency, not k-consensus); hedged to "within the inspected line", to be confirmed by a Librarian check against shapelet/class-discriminative subsequence work. *Rigor:* proposal uses only fit/donor data, held-out gates remain independent outcomes; record-cluster CIs; pre-registered one-shot. *Relevance:* if it works externally, it turns the paper's negative external story into a constructive mechanism + external positive; if it fails, it gives the paper a precise construction-level scope result (not another audit).

**Risks / compute / why now / prior.** Risks: class-mean contrast can be dominated by amplitude/phase and may still pick fragile intervals; medoid fragment may be less effective than an extreme donor fragment; using fit-split class statistics could overfit small classes; val improvement may not transfer to PTB-XL; Apnea's weak base model remains a ceiling unless the fixed feature model is allowed and pre-registered. Compute: ≤2–4 CPU-hours on saved TRAIN artifacts, no GPU, no download. Why now: post-mortems identify construction as the dominant failure; this is the cheapest non-circular test. **Prior: 0.30 for eventually passing both external criteria (if combined with CV policy), 0.50 for clearing the TRAIN-only Phase 0 GO bar.**

**What is NOT novelty.** Saliency/occlusion attribution itself; class-conditional statistics in shapelets/motif methods in general; prototype-mean donors; k=4 consensus; any conformal guarantee; SOTA/human/causal validity.

---

### Rank 2 — CV-TRANSPORT: record-held-out donor cross-validation as a gate-blind selective score

**Core hypothesis and mechanism.** The gate lacks a pre-verification signal for transport. During construction, use only the working target-class donor pool, **excluding the two held-out gate donors and the wrong-class gate donors**, and evaluate candidate masks under leave-record-out (or leave-donor-out if records are unavailable) pseudo-held-out folds. For a card mask `M` and a working target donor pool `W` split into K folds by donor record:
- `pseudo_transport(M) = (1/K) Σ_k 1{argmax f(splice(x, d_{k}, M)) = target}` for one donor `d_k` from each fold (or the fraction of all working target-class donors that flip);
- also record `min_margin` across working donors and target probability before/after.
Hypothesis: columns that transport across independent working donor records are much more likely to pass the true held-out transport gate, because they capture class-level rather than donor-pair evidence; a simple frozen logistic/rank policy on `pseudo_transport` + existing pre-edit features (and optionally CC-card `D`) will achieve higher top-25% precision than PV4/G0-style policies.

**Relation to last-line results.** Saved-artifact gate-blind policies (PV4, G0) failed LODO and external because their features did not encode donor transport; `W` and gate-conditioned features were circular. This is a new *gate-blind* pre-verification feature computed from working donors only, with held-out gate donors strictly disjoint. It is not conformal and does not use stored labels; it builds the missing bridge between construction-time evidence and held-out transport.

**Why it should produce a positive.** In external protocols, transport is the dominant failure; if pseudo-transport correlates with held-out transport (a strong mechanism hypothesis), then selection at 25% coverage can concentrate L3+ cards, raising criterion 2. It also helps criterion 1 indirectly if used for construction/issuance (but keep construction gate-blind; use it only for selective ranking, or pre-register both variants).

**Minimal first experiment (TRAIN-only).** New dir `artifacts/cv_transport_train_2026_12_26/`:
- `protocol.md` frozen before scoring: defines donor-record folds, K, feature vector (pseudo_transport, margin, pre-edit features), policy family (rank by pseudo_transport; logistic fitted on TRAIN only with cross-fitting), and metrics.
- `run_cv_transport_train.py` uses only saved external TRAIN artifacts; fits policy on fit/donor records, evaluates on val records within TRAIN. For MIT-BIH DS1, donor records are available; for Apnea TRAIN, only 3 donor records, so use leave-one-record-out over donor records (3 folds) and disclose the low K. If a dataset has <2 donor records, mark that arm ineligible rather than pooling windows across records.
- No TEST, no aeon; deterministic seeds; report + summary.

**Falsifiable decision rule.**
- *Phase 0:* On each eligible dataset, compare top-25% L3+ precision of the CV-transport policy vs the saved/protocol pre-verification baseline (PV4-style 4-feature policy where available; else pre-edit rankavg). **GO** if in ≥1 dataset the top-25% precision improves by ≥+10 pp with record-cluster bootstrap 95% CI lower >0, and `pseudo_transport` AUROC for L3+ ≥0.70; the other dataset must be non-negative. **KILL** otherwise.
- *Future external TEST:* freeze the CV-transport policy before TEST; criterion 2 requires selective L3+ ≥80% at ≥25% coverage (with criterion 1 unchanged). A criterion-2 pass alone at ≥25% coverage is a publishable selective-issuance positive; both criteria = strong positive.

**Expected Q1 contribution.** *Novelty:* a donor-record cross-validation pre-verification score for counterfactual interval cards (not conformal; not k-consensus construction; not PV4 features); *Rigor:* strict donor disjointness, cross-fitted policy, record-cluster CIs; *Relevance:* directly addresses the paper's central negative: no gate-blind prospective policy transfers. If it works, it is the first gate-blind selective policy with external evidence in this line.

**Risks / compute / why now / prior.** Risks: pseudo-transport may be tautologically close to the working flip check and may not predict *held-out* transport; Apnea has only 3 donor records; donor supply may be insufficient for 4 classes in MIT-BIH small classes; if model is weak the feature still fails. Compute: ~1–3 CPU-hours on TRAIN artifacts. Why now: it is the missing pre-verification feature implied by the transport failure and can be combined with Rank 1 at little extra cost. **Prior: 0.25 for eventual external criterion-2 pass; 0.45 for Phase 0 GO.**

**What is NOT novelty.** Conformal/CRC selective guarantees; general reject-option/learning-to-reject; k-consensus construction; a new neural ranker; human trust.

---

### Rank 3 — PTB-XL fold-10 validated-model-first external protocol

**Core hypothesis and mechanism.** External failure was partly a data-regime failure: Apnea's base model was near chance and MIT-BIH used raw flattened logistic regression with first-fit masks. Use an unburned external dataset with a clean official patient-disjoint split and a class signal that is localized in time: PTB-XL (single-lead view; fold 10 official test; folds 1–8 train; fold 9 validation), binary task pre-registered as NORM vs abnormal (or NORM vs MI; exact label rule frozen before any fold-10 read), T = 1000 at 100 Hz (10 s), per-window z-score. Base model: a fixed, non-neural feature model (`current12`-style features + ExtraTrees/logistic) or the existing `logreg_flat`, chosen **only** by fold 9 validation accuracy (pre-registered threshold ≥0.75) before freezing. Card construction: CC-card (Rank 1) or frozen saliency + length-calibrated grid; selective policy: CV-transport (Rank 2) if Phase 0 passes, else pre-edit features. Crucially, add a **no-burn TRAIN gate**: do not open fold 10 unless fold-9 val accuracy ≥0.75, val L3+ ≥0.35, and transport-pass among issued ≥0.65; otherwise kill before burning the dataset.

**Relation to last-line results.** Uses the same BEACON card/gate definitions and donor isolation, but changes the data regime where transfer is plausible (patient-disjoint official test + strong localized ECG morphology + adequate model). Addresses the paper's limitation "external replication 0/24" and the two external negatives' weak-model/short-mask causes. It does not modify level definitions and is honest about derived single-lead/multi-label simplification and ECG family overlap.

**Why it should produce a positive.** PTB-XL has abundant labelled records, official patient-disjoint folds, and a strong binary normal-vs-abnormal ECG signal; ET/logistic on current12-style features should clear 0.75 accuracy, unlike Apnea's 0.530. With CC-card/calibrated construction, L3+ can plausibly exceed 30%, and fold-9-fitted selective policy can aim at criterion 2. Even a criterion-1-only PASS is a first external positive and a publishable result.

**Minimal first experiment / implementation.** TRAIN-only Phase 0 on PTB-XL folds 1–8/9 is a new-data preparatory run, not TEST: new dir `artifacts/ptbxl_protocol_2026_12_26/` with a download split guard, `protocol.md` (label rule, lead choice, T, normalization, model/feature set, folds, no-burn gate, criteria), `run_ptbxl_preflight.py` (folds 1–8 fit/donor; fold 9 validation only), lock manifest. Only if the no-burn gate clears, commit protocol/code/SHA and open fold 10 one-shot; burn row; no tuning. Backup if PTB-XL provenance/licence/compute is blocked: CinC 2017 AF with a frozen record-level split (same no-burn gate), but do not use both unless pre-registered with multiplicity correction.

**Falsifiable decision rule.** *Preflight:* GO to fold 10 only if fold-9 accuracy ≥0.75, val L3+ ≥0.35, transport among issued ≥0.65; otherwise no fold-10 read. *Confirmatory:* criterion 1 L3+ ≥30% of fold-10 TEST cases with one-sided exact binomial p<0.05 vs p0=0.20; criterion 2 selective L3+ ≥80% at ≥25% coverage. Both = strong positive; criterion 1 only = honest partial external positive; neither = NEGATIVE and no retry.

**Expected Q1 contribution.** *Novelty:* mostly empirical/protocol (first clean external positive for BEACON cards + length/contrastive construction); *Rigor:* official patient-disjoint fold 10, frozen split/model/preflight gate, cluster-aware reporting; *Relevance:* directly removes the external-validity limitation. **Not novelty:** PTB-XL itself, single-lead derivation, ECG deep models, SOTA.

**Risks / compute / why now / prior.** Risks: PTB-XL is 12-lead and multi-label, so single-lead binary is a derived task; ECG is the same broad modality as burned ECG5000/MIT-BIH; 10 s windows and global current12 features may not yield localized evidence; donor transport across patients may remain hard; 1.7–3 GB download; no-burn gate may fail (then no burn, good). Compute: download + feature extraction + 100–200 val cards ≈ 2–6 CPU-h; cap 8 CPU-h. Why now: the only unburned external candidate with an official patient-disjoint test fold and plausible strong base model. **Prior: 0.30 criterion-1 PASS; 0.18 both criteria (if paired with Rank 1/2).**

---

### Rank 4 — REV-CARD: bidirectional (reversibility) construction consistency

**Core hypothesis and mechanism.** A card `x (predicted A) -> target B` via interval `I` and target-class donor fragment is more likely to be spurious if the reverse intervention cannot recover A. For each candidate interval `I` and a class-B fit/donor window `y`, replace `I` in `y` with a real class-A donor fragment (nearest source-class donor, chosen by Euclidean distance on the window or interval) and check whether the model now predicts A (or the margin toward A increases). Define `R(I) = fraction of reverse pairs that flip back`, computed with fit/donor windows only, never held-out gate donors. Use `R(I)` as a **construction filter/ranker** (prefer intervals with high forward working support and high reverse support), not as an extra gate on L3+ (so it does not mechanically lower L3+). Hypothesis: reversibility selects class-defining morphology, raising held-out transport and specificity while keeping the same gate definitions.

**Relation to last-line results.** Extends the verification idea to a new *bidirectional* consistency mechanism inside the last line; unlike occlusion necessity (model-relative one-sided), reversibility tests both directions and uses real fragments. It is gate-blind for the held-out gates and can be tested on the same TRAIN val arms as Rank 1. It is a genuine new candidate mechanism, not a re-slice of saved labels.

**Why it should produce a positive.** If forward-only cards overfit donor direction, symmetric consistency filters them; class-defining intervals should flip in both directions. It may reduce non-specificity (wrong-class donor flips) by requiring the interval to distinguish A from B in both directions. It also yields a pre-verification score `R(I)` for selective ranking.

**Minimal first experiment.** New dir `artifacts/rev_card_train_2026_12_26/`; `protocol.md` frozen; `run_rev_card_train.py` on saved external TRAIN artifacts (same MIT-BIH DS1/Apnea TRAIN val arms); computes reverse pairs from fit/donor windows only; compares REV-filtered construction vs baseline under identical gates; reports coverage, transport, specificity, L3+, and `R(I)` AUROC. No TEST/aeon.

**Falsifiable decision rule.** *Phase 0:* require reverse-consistent cards to retain ≥20% issued coverage, and either transport-pass among issued +≥15 pp with cluster CI lower >0 or L3+ +≥10 pp with CI lower >0 in ≥1 dataset (other non-negative). If reverse-consistent construction selects <10% of issued cards or fails both, **KILL**. *Future external TEST:* same criteria as Rank 1; both-criteria pass is the positive.

**Expected Q1 contribution.** *Novelty:* bidirectional/reversibility consistency for counterfactual interval cards; *Rigor:* both directions computed on disjoint fit/donor pools, gates remain outcomes; *Relevance:* adds a new verification/construction mechanism to the BEACON protocol rather than another audit. **Risks / compute / prior.** Reverse intervention may be infeasible with the donor bank or may mirror forward flips tautologically; extra model calls; may select too few cards. Compute ~2–4 CPU-h. **Prior: 0.18 for external both-criteria pass; 0.35 for Phase 0 GO.** Not novelty: general counterfactual invertibility in optimization; occlusion necessity; conformal.

---

### Rank 5 — TWO-SEGMENT cards for distributed class evidence

**Core hypothesis and mechanism.** External ECG/Apnea class evidence may be distributed across more than one temporal segment (e.g., two ECG morphology segments or two parts of a minute); a single contiguous interval is forced to trade off length (transport) against specificity. Allow up to two disjoint intervals, proposed from the top-K class-contrastive/saliency intervals (K frozen; total length cap and separation ≥1 sample), with existing `minimal` gate extended unchanged for multi-component masks (each component necessary). Construction remains gate-blind (proposal from fit/donor statistics/model saliency), all gates remain outcomes.

**Relation to last-line results.** Reuses the existing multi-component support but changes the proposal mechanism and tests it on the external TRAIN arms; prior multi-interval coalescing/boundary work did not test class-contrastive pair proposals on external data. It is not a rehash of saved-artifact policy re-scoring.

**Why it should produce a positive.** Two short class-discriminative segments can capture more class evidence than one short segment while avoiding a long non-specific interval, potentially raising transport without losing specificity; if the minimality gate selects only necessary components, the card remains interpretable.

**Minimal first experiment.** New dir `artifacts/two_segment_train_2026_12_26/`; freeze top-K pair proposal and caps; run on saved MIT-BIH DS1/Apnea TRAIN val with the same baselines; report L3+/transport/specificity and model-call cost; no TEST/aeon.

**Falsifiable decision rule.** *Phase 0:* GO if in ≥1 dataset transport-pass among issued +≥15 pp or L3+ +≥10 pp with cluster CI lower >0, with model calls ≤ protocol cap and issued coverage ≥0.5 of baseline; else KILL. *Future external TEST:* both original criteria. **Risks / compute / prior.** Pair search can explode cost; minimality/testing complexity; two-segment cards may be harder to interpret; gains may be negligible. Compute ~2–5 CPU-h. **Prior: 0.15 for external both-criteria pass; 0.35 for Phase 0 GO.** Not novelty: multi-interval masks in general; coalescing ablation; motif intervals.

## 4. Comparison

| Rank | Idea | Align | Ground | Novelty | Feas (TRAIN) | Falsifiability | Q1 if positive | Drift risk | Prior (external both criteria) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | CC-CARD class-contrastive interval + medoid real donor | 5 | 5 | 4 | 5 | 5 | 4 | 2 | 0.30* |
| 2 | CV-TRANSPORT record-held-out donor CV selective score | 5 | 5 | 4 | 4 | 5 | 4 | 2 | 0.25* |
| 3 | PTB-XL fold-10 validated-model-first protocol | 5 | 4 | 3 | 3 | 5 | 4 | 2 | 0.18 |
| 4 | REV-CARD bidirectional consistency construction | 5 | 4 | 4 | 4 | 4 | 3.5 | 2 | 0.18 |
| 5 | TWO-SEGMENT class-contrastive cards | 4 | 4 | 3 | 4 | 4 | 3 | 2 | 0.15 |

*If Rank 1 or Rank 2 is paired with Rank 3/backup external dataset, these are the per-mechanism chances of eventually clearing both external criteria; the combined plan prior is ≈0.18–0.22. Phase 0 GO priors are higher (0.45–0.50) and are the honest decision-relevant numbers for the next step.

## 5. Recommended executable plan (one plan)

**Phase 0 — bounded TRAIN-only test of the two construction/selection mechanisms (no TEST, no aeon, no new download).**
1. Director approves one new artifact directory `artifacts/cc_transport_train_2026_12_26/`; Scientist writes `protocol.md` (defines CC-card `D(a,L)`, interval grid, K/NMS, medoid real-fragment rule, CV-transport donor-record folds, target rule, both baselines, both saved TRAIN datasets, seeds, cluster bootstrap, go/no-go). SHA-256 recorded before any card is scored.
2. Engineer implements `run_cc_card_train.py` + `run_cv_transport_train.py` (or one orchestrator), using **only** `artifacts/external_mitbih_2026_12_25/ds1_dataset.npz` + split and `artifacts/external_apnea_2026_12_25/apnea_train_dataset.npz` + split (TRAIN arms only; assert no TEST paths; `official_test_arrays_read=false`). No `aeon` import; no `config_locked` edits; deterministic seeds; cap 4 CPU-hours and 2 working days.
3. Evaluate on the saved TRAIN val arms: MIT-BIH DS1 val and Apnea TRAIN val. Baselines are the exact frozen external-protocol card pipelines, same models/targets/splits. Report transport, specificity, L3+, L4+, failure reasons, mask lengths, model calls, `D`/`pseudo_transport` AUROC and top-25% L3+ precision, with record-cluster bootstrap 95% CIs.
4. Reviewer read-only consistency/leakage pass; Data Steward confirms only TRAIN artifacts and protocol SHA; no TEST burn, no CLAIMS status change beyond EXPLORATORY/NEGATIVE.
5. **Go/no-go:** GO only if (CC-card or CV-transport) meets its Phase 0 rule above in ≥1 dataset with non-negative other dataset; otherwise KILL. On KILL: stop external experiments and finalize the current audit paper (no second iteration, no new TEST). On GO: freeze the winning construction + selective policy; choose one external dataset by pre-registered preference (PTB-XL fold 10 first; CinC 2017 AF backup only if PTB-XL is blocked by data/licence) and run the validated-model no-burn preflight before opening its TEST. One-shot TEST, both original criteria; burn; report.

**Expected value.** This plan costs ~2–4 CPU-hours and no external data download in Phase 0; it either produces a genuine external-positive route with a strong mechanism (CC-card and/or CV-transport) or a clean construction-level negative that closes the external line honestly. It does not reopen burned MIT-BIH/Apnea TESTs, does not re-run GT-BEACON, and does not rely on circular saved-artifact labels.

## 6. Limits of this proposal

Read-only; Dreamer ran no experiment and loaded no arrays; all numbers are from saved reports/metadata. Feasibility claims about the saved `.npz` TRAIN artifacts, donor record labels, and model/config reuse are based on metadata/protocol files and must be confirmed by the Engineer before lock. Prior probabilities are subjective and not evidence. No new references are claimed; any class-contrastive/shapelet novelty check is delegated to the Librarian. No submission/authorship/funding/external-communication decision is made here (Sponsor only).
