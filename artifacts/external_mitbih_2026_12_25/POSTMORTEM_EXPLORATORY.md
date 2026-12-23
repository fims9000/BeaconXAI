# MIT-BIH external one-shot TEST — exploratory post-mortem (burned TEST, not confirmatory)

Status: post-hoc exploratory analysis of the already burned TEST (`test_report.json`); cannot support confirmatory claims and must not be used to tune a claim on this TEST. No data re-opened, no tuning, no new TEST.

## Headline failure
- Decision **FAIL** both criteria: criterion 1 L3+ 9/80 = 11.25% (p=0.987, Wilson 6.0–20.0%); criterion 2 selective 5/20 = 25.0% at 25% coverage.
- issued 77/80; levels: L1=40, L2=28, L3=9, L0=3, L4+=0, L5+=0.
- failure reasons: `transport_failed` 40, `non_specific` 28, `noise_failed` 8, `no_working_interval` 3, `seam_failed` 1.
- gate pass rates: transport 37/80, specificity 34/80, minimal 77/80, seam 70/80, noise 21/80, delay 16/80.
- classifier: val accuracy 0.746; on TEST 80 cards, predicted==true 36/80, target==true 28/80 (target = pre-edit second-most-probable class).
- record-clustered bootstrap: L3+ 3.5–15.5%, selective 6.7–39.1%; hits concentrated in 4 of 16 records (213:4, 222:2, 232:2, 200:1).

## Mechanism diagnosis (exploratory)
- **Mask geometry:** `selector="first_fit"` over `gate_blind_length` picked mostly the shortest 5-sample masks: interval length min 0, median 5, max 78; 54/80 cards had length ≤5. Those short masks flip working donors but fail held-out transport/specificity (length ≤5: L3+ 6/54, transport 28/54, specificity 17/54). They are too weak to be transportable/specific; non-specificity and transport are the dominant failure modes.
- **Target/tree signal:** target==true 28/80 and pred==true 36/80; L3+ 2/28 when target==true vs 7/52 otherwise; predicted==true 2/36 vs 7/44 otherwise. With this weak gate-blind card construction, target correctness is not positively associated with L3+.
- **Pre-edit features:** correlations with L3+ are near zero (`p_target_before` −0.03, `margin_top1_top2_before` 0.03, `dist_work_ratio_target_pool` 0.23, `donor_p_target_work_mean` 0.14); the 4-feature logistic policy selects only 5/20 L3+ (random 3/20, rankavg 4/20, W top-25% 5/20).
- **Interpretation:** the failure is mostly card construction (too-short first-fit masks / weak target rule), not only classifier accuracy; the external biomedical domain also differs from the aeon benchmarks (beat morphology, donor transfer across records).

## Ranked post-hoc hypotheses for a NEW frozen protocol + NEW external TEST (not confirmatory)
1. **Pre-edit saliency/gradient-guided mask proposal** (gate-blind): propose interval positions/lengths from pre-edit model gradients/occlusion sensitivity on the original window, then run existing held-out verification gates as outcomes only. Hypothesized to avoid trivial 5-sample masks. Needs implementation + invariance audit.
2. **Enforce a minimum informative mask length / mask-length prior** (pre-specified relative to T, e.g., ≥10% T) instead of `first_fit` shortest-first, while keeping geometry-only selection; may reduce trivial-flip cards.
3. **Alternative target rule using pre-edit probability/second-best with margin floor** or excluding targets with tiny probability (e.g., target p_before ≥ threshold) — purely pre-edit, fitted on TRAIN only.
4. **Model/domain check**: try a stronger/unregularized model or longer beat context; verify TRAIN validation accuracy and card issuance before freezing.
5. **Second external domain** (Apnea-ECG) with a pre-registered protocol: test whether the diagnosis generalizes; choose mask mechanism (e.g., saliency-guided or minimum-length variant) before any TEST. All changes must be fitted/selected on TRAIN only and SHAs frozen; any TEST is one-shot and burned. Because hypotheses were informed by this burned MIT-BIH TEST, they are exploratory until replicated on a fresh external split.
