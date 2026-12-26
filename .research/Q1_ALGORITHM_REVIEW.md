# Q1 algorithm/protocol review: why BEACON-XAI does not yield clean positives

**Verdict.** v2 buys criterion 1 by redefining the endpoint with a gate selected on fold 9; criterion 2 fails partly from an implementation convention (PTB-XL) and partly from a weak policy (CinC). Most remaining failure modes are definitional/estimation, not search.

## 1. Facts (read-only)

- PTB-XL fold 10 (T=80, n=200, 189 patients/191 records): issued 153; transport among issued 120/153=.784; specificity 138/153=.902; L3+^pool 105/200=.525 (p=2.3e-24); L4+^pool 78; L5+^pool 12. Criterion 2: top-50 of all cards = 3 issued, 3 hits, .06.
- CinC 2017 (n=200, 158 records): issued 173; transport .763; specificity .832; L3+^pool .515 (p=4.3e-23); L4+ 67; L5+ 9. Criterion 2: top-50 all issued, 33/50=.66 (cluster CI .52–.78).
- Fold-9 val: 2/2 gate L3+ .285, transport .444; pooled 4/8 L3+ .555, transport .808. k=2..8 L3+ = .640,.625,.555,.470,.340,.205,.100.
- PTB flip counts among issued: 0:7, 1:4, 2:11, 3:11, 4:18, 5:28, 6:22, 7:22, 8:30; L3+ 0,0,0,0,17,27,20,21,20.
- Re-scoring the frozen PTB policy on burned data with unissued=−∞: 42/50=.84; margin-only 40/50=.80.

## 2. Logical/design flaws

- **F1. Gate v2 is a val-fitted endpoint.** k=4 came from a fold-9 sweep (k=2..8); fold 9 also supplied model/feature context and policy fitting. Criterion-1 p-values (2e-24, 4e-23) ignore that selection; p0=.20 is arbitrary while the selected gate yields .555 on val. Criterion 1 has almost no discriminating power; PTB and CinC are two uses of one selected gate in one modality, not two confirmations.
- **F2. "Held-out" transport is nearest-neighbour transport.** The pooled set is `pool[2:10]` of `_donor_indices`, ordered by MSE to the query among *correctly predicted* target donors (explainer.py L352-360). It measures a local donor cluster, not the target population; m=8 is correlated (only ≥2 *records*, not ≥2 patients, is enforced). The 2/2→4/8 gain is mostly correlation/relaxation, not portability. `pool[2:4]` is reused in seam/delay, so transport and L4+/L5+ share donor evidence.
- **F3. Binary wrong-class control is vacuous.** `_wrong_groups` (L362-372) loops over classes not in {pred,target}; for 2 classes it returns []; `wrong_any` is always False. On PTB/CinC/MIT/Apnea half of specificity does not exist. Specificity = random-interval calibration on the two search donors only (not held-out) with a loose ≤10/100 cut.
- **F4. target=1−pred removes target selection only for binary.** v1 positives used `explain_best_target(selection="working")` (multiple targets, ranked by working W), i.e. multiplicity over targets; binary cannot benefit. The positive/external contrast is partly a target-rule difference.
- **F5. ranked_cal/length_balanced is gate-conditioned construction.** The key (L653-661) is (spec_rank, seam_work, minimal, noise_count, margin, −samples): all working-donor quantities; `noise_ranking_both_flip` duplicates `noise_both_flip` (L612-613); `minimal` is always True when `max_intervals=1`. It maximises working margin over 25 candidates (winner's curse) and never selects for unseen-donor robustness.
- **F6. Criterion 2 is mis-specified.** "Top K=⌈.25n⌉ of all cards, all must be issued" entangles issuance ranking and validity ranking; an unissued card is a miss. The PTB failure is only the finite `-1.0` convention (unissued outranked issued logits <−1.0); with −∞ the frozen policy gives 42/50=.84. At K=50 a true-80% policy passes only ~58% of the time (.75→.26, .85→.88): a coin flip, not a test.
- **F7. Policy features are search-conditioned.** `log1p_n_working_candidates` is a working-gate success count; `interval_len_frac`, `dist_work_ratio_bank`, `donor_p_target_work_mean`, `target_pool_frac_correct` exist only after search/selection. Not held-out leakage, but not "pre-edit". The PTB logistic fits 7 near-collinear features on 151 val rows with balanced weights; CinC's val accuracy was already removed by an after-val amendment.
- **F8. L3+/L4+/L5+ are monotone gate composites.** L4+ = L3+∧minimal∧seam∧noise; minimal is vacuous (max_intervals=1), seam uses W+pool[2:4], noise/delay use W only. L4+/L5+ cannot evidence portability; their "precision" is tautological.
- **F9. Dependence.** Cards are beats, not records: 200 beats from 189 patients (PTB) and 158 records (CinC), 103/91 clusters carry L3+. Exact binomial over beats is anti-conservative. CinC has no patient IDs; the "≥2 records" rule does not imply ≥2 patients.
- **F10. Construct mismatch.** A T=80 beat with 12 global summary/FFT features is explained against record/rhythm-level labels; the card certifies model sensitivity, not the diagnosis. L3+ is decoupled from accuracy (own audit) and p0=.20 has no baseline.

## 3. Algorithm v3

Splits patient-disjoint: F fit, D donor, C calibration, T test; no C→T reuse.

1. **Transport (population).** W = 2 nearest target donors (search only). V = 8 donors sampled (seeded) from D_t\W with ≤1 beat/patient and ≥4 patients; no correctness filter, no nearest sort. τ=1/8·Σ_j 1[argmax f(splice(x,d_j))=t]; pass iff τ≥0.5. Freeze m=8,k=4 before T.
2. **Specificity (held-out, content-aware).** R=100 random same-geometry masks on V; pass iff one-sided 95% Clopper–Pearson upper bound ≤0.10 (≤3/100). Wrong-content: binary uses the 2 nearest **pred-class** donors and requires not both flip to t; multiclass the same for each c∉{pred,t}. Spec = R_pass∧C_pass.
3. **Target.** t = second-highest probability (binary: 1−pred); no working-target selection.
4. **Candidate selection.** Pre-register: among masks flipping on W with seam ok, take the shortest length with working random rate ≤0.10, tie by earliest start. No margin/noise ranking; budget=25.
5. **Levels.** L3+ = issued∧τ_pass∧Spec. L4+ = L3+∧seam(V)∧noise(V)∧delay(V) (drop minimal unless max_intervals≥2). L5+ optional. Non-search gates use V.
6. **Criterion 2.** A={issued}, K=⌈.25n⌉; require |A|≥K. Score s_i pre-edit only; a fitted policy needs ≥400 rows, ≤3 features, nested CV. Q=top-K of A; pass iff hits/K≥0.80. Unissued=−∞ (unit test: max unissued < min issued). Require K≥120 (n≥480) for 80% power at p0=.70 vs p1=.80, or pre-register non-inferiority precision>.70.
7. **Primary analysis.** Patient-cluster (record if unavailable) weighted rate and CI; binomial secondary. Report all datasets tried; no retry.

## 4. Falsification

- H1: L3+<0.30 or exact p≥.05 vs fixed p0=.20 → refuted. H2: hits/K<0.80 or |A|<K → refuted. No policy/threshold substitution after T.
- A gate chosen on C makes T a *selected-gate replication*: report as such and adjust multiplicity, or confirm on a new domain.
- Negative controls: random-mask policy, label-permuted score, wrong-content splice must not pass; unissued=−∞ guard.

## 5. Rank by expected chance of full PASS (fresh dataset, honest v3)

1. **Criterion-2 universe + −∞ guard + K≥120**: highest; removes the 47-unissued PTB failure and stabilises the 50-card coin flip.
2. **Pre-edit-only policy** (margin/p_target_before): PTB .80, CinC .66; moderate, sign-sensitive.
3. **Fixed target (second-highest)**: removes multiclass multiplicity; low-moderate.
4. **Patient-stratified V transport**: honest but lowers L3+ (nearest-8 are optimistic); may fail criterion 1—required for a clean positive.
5. **Binary wrong-content + held-out specificity**: tightens L3+; honest, lower chance.
6. **Held-out L4+/L5+, drop vacuous minimality**: descriptive only.
7. **Patient-cluster primary analysis**: no point change; reduces anti-conservative p-values.

## 6. Risks / counterexamples

- Uniform-V transport may fall to ~.3–.4 (the nearest eight may be the only donors that flip); v3 may then give an honest negative. Estimate on TRAIN/fold 9 only before locking.
- Margin ρ=+.21 (PTB) and +.20 (CinC) among issued, but precision differs by 14 pp; a new domain may flip it.
- K≥120 needs n≥480 with patient IDs; CinC lacks patient IDs and PTB folds 9–10 are burned. New data are required.
- Any k sweep re-introduces selection; pool[2:10] patients may repeat (donor_records=ecg_id) without patient stratification.
- Global-feature/beat-label mismatch caps L3+ regardless of gate; fix model/representation (local beat features, longer windows) or narrow the claim to model sensitivity.

## 7. Needs from human

Approve v3 protocol, new patient-disjoint dataset (n≥480, non-burned, preferably non-ECG), whether to report the PTB −∞ re-score as exploratory only, and whether v1/v2 positives stay exploratory-selected results or are downgraded.
