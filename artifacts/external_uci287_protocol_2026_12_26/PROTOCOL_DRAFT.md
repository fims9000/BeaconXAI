# Pre-registered protocol DRAFT (not frozen): external UCI 287 chest-accelerometer test of BEACON cards

Status: **DRAFT, not frozen; no data read** (public UCI API metadata only). UCI 287 unburned (0 hits in `burned_tests.md`, protocols, reports). No aeon/model fit.

## 1. PLAN

**Question / reason.** On a derived external binary activity task (UCI 287, DOI 10.24432/C56P5J, CC BY 4.0, 15 participants, 52 Hz, 3 axes), do standard BEACON cards reach (1) L3+ >= 30% of held-out TEST windows and (2) selective L3+ >= 80% at coverage >= 25% using a gate-blind, pre-edit policy fitted on TRAIN validation only? Prior external one-shots failed (L3+ 11.25%, 11.67%); UCI 287 adds a new physical modality (chest accelerometry), strong localized gait signal (`Standing` vs `Walking`), 15 subjects for a subject-disjoint split, and **no official split** (ours must be built; disclosed).

**Unit / targets.** One non-overlapping 2 s window (`T=104`, `C=3`, z-scored per channel) is a case; participant is the cluster. theta = P(L3+ | TEST), n <= 60 (cap 30/class); pi = P(L3+ | top `ceil(0.25 n)` issued cards by frozen policy score), coverage = `ceil(0.25 n)/n`. Wilson 95% CI; one-sided exact binomial vs p0 = 0.20; subject-clustered bootstrap.

**Hypotheses.** H1: `extra_trees_current12` + short card config gives L3+ >= 30% (p<0.05 vs p0=0.20). Mechanism: 5-24 sample masks (0.10-0.46 s) cover localized gait bursts, avoiding 1-sample flips that fail transport. H2: pre-edit features rank L3+ cards above base rate (top-25% precision >= 80%). Alternatives: leakage (guarded by subject-disjoint split, label-permutation); hits in few subjects; gate-conditioned ordering inflating selectivity (criterion 2 is gate-blind). H1 refuted if L3+ < 30%, p >= 0.05, or failures dominated by `transport_failed`/`non_specific`; H2 refuted if random top-25% matches/exceeds the policy.

**Requirements.** R1 freeze labels, windowing, normalisation, split, caps, seeds, model, `BeaconConfig`, policy, gates, criteria; R2 no TEST-subject read pre-lock; R3 TRAIN subjects only for fit/donor/val (val = gate + policy fit); R4 subject-disjoint, no re-split; R5 gate-blind target/masks/policy features; R6 one-shot TEST, no tuning; R7 human approvals.

**Assumptions.** A1 metadata VERIFIED: 15 participants, 7 activities, 52 Hz, uncalibrated tri-axial CSV (`seq,x,y,z,label`), no official split; balances unknown (PARTIAL), computed at preflight from TRAIN only. A2 labels: 1 computer, 2 mixed, 3 Standing, 4 Walking, 5 stairs, 6 walking+talking, 7 talking; per-window label is CSV `label`. A3 `extra_trees_current12`/`logreg_flat` run on `[104,3]` via existing adapters. A4 z-scoring removes orientation/gravity magnitude (disclosed). A5 exact binomial assumes independence; clustering violates it — bootstrap reported, decision stays on pre-registered criteria. A6 stems assumed `1`..`15` (verify from zip listing only before preflight).

**Facts.** F1 UCI 287 new to repo (0 name/DOI hits); adjacent UCI HAR (id 240) already used — source-dataset extension, **not** new modality. F2 frozen `BeaconConfig` defaults: `lengths=(5,7,9,12,16,20,24),budget=25,n_random=100,specificity_threshold=0.10,taper=2,noise_std_fraction=0.10,noise_repeats=5,delay_fraction=0.10,max_changed_fraction=0.35,max_intervals=1,beam_width=15,selector="ranked_cal",candidate_selection="length_balanced"`. F3 L3+ = issued & transport_pass & specificity_calibrated; L4+/L5+ secondary. F4 no gate-blind policy has transferred externally; MTW/MPAG positives used gate-conditioned construction.

### Math object
- Subjects S (|S|=15), disjoint partition S_fit⊔S_donor⊔S_val⊔S_test (6/4/2/3); X_s∈R^{N_s×T×C}, y_s∈{0,1}^{N_s} (0=Standing label 3, 1=Walking label 4; others discarded), T=104, C=3, N_s=floor(run/104) per same-label run.
- Normalisation per window: x_{i,c,t} → (x-mean_c)/max(std_c,1e-8), i window, c ∈ {x,y,z}, t ∈ {0..103}. E1 exclusions: non-finite, length <104, `std_c<=1e-12` all channels, label not in {3,4}; E2: labels 1,2,5,6,7 excluded.
- Card: target τ = 1 - argmax p(x); mask M=[a,a+L), a ∈ {0..T-L}, L ∈ {5,7,9,12,16,20,24} (24<0.35T); donor x_d from donor bank (correct-target donors); x'=splice(x,x_d,M). Gates: transport_pass, specificity_calibrated (100 random same-length intervals, flip ≤0.10), minimal, seam, noise, delay.
- Estimands: theta=n^{-1}Σ_i 1[L3+_i]; pi=|{i∈Q:L3+_i}|/|Q|, Q=top ceil(0.25n) issued scores. Within-subject dependence inflates Var(theta) vs binomial (exact p anti-conservative); cluster bootstrap (10,000 resamples), ICC, leave-one-subject-out reported.
- Extremes: arm <5/class aborts; near-constant windows excluded; constant val scores trigger fallback. Counterexample: `ranked_cal`/`length_balanced` are gate-conditioned, cannot serve criterion 2 (criterion 1 unaffected).

## 2. Data, split, model, card

- **Activities:** class 0=`3 Standing`, class 1=`4 Walking`, chosen from metadata only (pure postures, strong localized gait signal; excludes mixed label 2, stairs/talking).
- **Windowing:** per contiguous same-label run, non-overlapping `T=104` windows (stride 104), remainder dropped; no filtering.
- **Subject split (explicit, label-blind, salt `2026122701`):** rank all 15 stems by `sha256("2026122701:"+stem)`; ranks 1-6 fit, 7-10 donor, 11-12 val, 13-15 TEST. Expected stems `1..15` → fit `{12,4,1,10,8,2}`, donor `{3,9,6,5}`, val `{7,13}`, TEST `{11,15,14}`. If stems differ, same rule on actual stems, recorded before any CSV content read. **TEST stems never opened until SHA lock.**
- **Caps (rng):** sorted by subject/window; fit ≤800/class (2026122701+c), donor ≤300/class (2026122702+c), val ≤100/class (2026122703+c), TEST ≤30/class (2026122704+c). Case seed 2026122706+ci; random comparator 2026122707; bootstrap 2026122710; label-permutation 2026122705.
- **Model:** primary `extra_trees_current12`=`FeatureExtraTrees(300,seed=20261219)` on `time_series_window_features(x,n_fft_bands=4)` (36 features), fit only; descriptive baseline `logreg_flat`. Gate G1: val accuracy ≥0.75, else STOP (TEST unread, no retry).
- **BeaconConfig (frozen):** defaults above; `min_mask_fraction=0.0`; explicit `explain(x,target=1-pred,source_id=ci)`; `explain_best_target` forbidden. `ranked_cal`/`length_balanced` gate-conditioning disclosed (criterion 1 unaffected; not used for criterion 2).
- **Gate-blind policy (co-primary):** pre-edit features `p_target_before,margin_top1_top2_before,log1p_n_working_candidates,interval_len_frac,dist_work_ratio_bank,donor_p_target_work_mean,target_pool_frac_correct` (binary collinearity of first two disclosed). StandardScaler+LogisticRegression(C=0.03,class_weight="balanced",random_state=0) on all TRAIN-val cards (≤200), label L3+; drop missing; fallback rank-average over first three features if <40 rows or <10 pos/neg. Score TEST (refused=-1), select top `ceil(0.25n)` issued. **Gate-conditioned W top-25% arm is descriptive only; no substitution if gate-blind fails.**

## 3. Gate, criteria, decision

**No-burn gate on TRAIN val (all required):** G1 accuracy ≥0.75; G2 val L3+ ≥0.35; G3 transport ≥0.65 among issued, issued ≥20, issued fraction ≥0.50. Preflight: ≥5/class in fit/donor/val. Any fail → STOP, TRAIN-only report, TEST unread, no re-split.

**Co-primary (TEST, n sampled):**
1. L3+ count/n ≥0.30 and one-sided exact binomial p<0.05 vs p0=0.20 (n=60 needs k≥18, p=0.043).
2. Gate-blind policy selects ≥`ceil(0.25n)` issued (15/60) and precision ≥0.80 (≥12/15 at n=60).

**Decision:** PASS=both; PARTIAL=criterion 1 only; FAIL=otherwise; ABORT (burned, 0 cards)=class <5 TEST windows, subject overlap, SHA/guard violation, execution failure. No tuning after first TEST read.

**Controls:** loader guard rejects TEST-subject path/row pre-lock (synthetic test); label-permutation fit (~0.50 val); random top-25% negative control; random-interval flip ≈0.10 positive control; invariance tests; no TEST-derived features pre-lock.

**Fairness/evidence:** subject-disjoint fit/donor/val/TEST; donors never fit; val never fit/donor; gate-blind target/masks; pre-edit policy; no TEST tuning. Levels: fixture ≠ TRAIN fit/donor ≠ TRAIN val ≠ frozen TEST ≠ deployment.

## 4. Feasibility, lock, risks, prior

**Download/compute:** one UCI zip (15 CSVs, ≤~100 MB; SHA-256 recorded); preflight parses 12 TRAIN CSVs only; ≤60 TEST windows post-lock. ≤1600 fit, ≤600 donor, ≤200 val windows; 260 cards ≈1-3 CPU-h, <4 GB RAM, cap 8 CPU-h, no GPU.

**SHA-lock checklist (pre-TEST):** protocol; config JSON (labels,T/C,z-score,split ranks,caps,seeds,BeaconConfig,policy,fallback,criteria); model+val report; policy; loader/runner+guard tests; zip; burn-log row; git clean commit. Data Steward updates `config_locked`; Librarian STATE/CLAIMS/SOURCES.

**Risks/counterexamples:** low gate probability → likely stop; hash split may leave thin val/donor arm (abort, no re-split); z-scoring removes orientation/gravity, degenerate windows excluded; unequal per-subject class coverage; 2 s windows hold 2-4 steps, phase varies; clustering inflates p; hits in ≤2 subjects falsify subject generalisation; gate-conditioned construction affects criterion 1 selection (disclosed); UCI HAR familiarity; parse/compute failure.

**Honest prior:** P(gate) ~0.25-0.35; conditional P(criterion 1) ~0.35, P(criterion 2) ~0.20, P(both) ~0.08-0.15; overall positive ~0.03-0.05.

**Not novelty:** UCI 287, windowing/split engineering, IMU activity recognition, BEACON card/gate protocol, short-length config, ET/logreg, selective calibration. At most: first frozen external subject-disjoint BEACON test on a new accelerometer dataset with a gate-blind policy and an honest result.

**Human decisions:** authorise download+compute; approve split/caps, subset, z-score, G1-G3/criteria; name Data Steward (SHA lock) and Reviewer; approve one-shot TEST open + burn-log row; confirm no-retry.
