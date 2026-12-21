# Local time-series substrate exploratory study (20 Dec 2026)

Status: exploratory development on official **TRAIN only**. Official TEST
arrays are never requested or loaded. Existing files are not modified; no
commit or push; all new files live under
`artifacts/local_substrate_2026_12_20/`.

## 1. Question

Can a locally-sensitive time-series model substrate (a `predict_proba`
wrapper on raw `[N,T,C]` windows) improve **both** classification accuracy and
BEACON verified-card validity/selectivity on hard `T=720` datasets, relative
to:

- `extra_trees_current12`: `FeatureExtraTrees(300, seed=20261219)` on the
  existing 12 global window features (high accuracy, weak local interval
  counterfactual validity on weak datasets), and
- flat `logreg_flat` / `mlp_flat`: `SklearnWindowAdapter` on raw flattened
  windows (locally sensitive, low accuracy on `T=720`).

Substrates are pure black-box wrappers implementing `predict_proba([N,T,C])`
and `classes_`; BEACON itself is unchanged.

## 2. Datasets and splits

- Primary: **Computers** (official TRAIN n=250, T=720, C=1, K=2).
- Secondary: **RefrigerationDevices** (official TRAIN n=375, T=720, C=1, K=3)
  and **ScreenType** (official TRAIN n=375, T=720, C=1, K=3) if time permits.
- Strict loader calls `load_classification(name=..., split="train",
  extract_path=...)` only and asserts the requested split is `"train"`
  before calling aeon. No TEST split is requested anywhere.
- Seeds: `20262101..20262105` (same seeds as
  `replication_candidate_2026_12_19` for Computers continuity).
  Per seed: stratified 70/30 official TRAIN -> `tr`/`va`
  (`random_state=seed`); stratified 70/30 of `tr` -> disjoint `fit_idx`
  (model fitting only) and `donor_idx` (BeaconExplainer donor bank only,
  unseen by model; `random_state=seed+1`); 12 validation cases via
  `scripts.run_counterfactual_card_audit._select_cases(va, y, K, limit=12)`;
  per-case explainer seed `split_seed + validation_position`.

## 3. BEACON configuration (frozen, leak-free)

`BeaconConfig`: budget=25, n_random=100, specificity_threshold=0.10,
selector=`ranked_cal`, max_intervals=1, beam_width=15,
max_changed_fraction=0.35, explicit
`candidate_selection="length_balanced"`, and explicit
`explain_best_target(window, source_id=vpos, selection="working")`.
Length configs for T=720:
- `short7_b25`: `(5, 7, 9, 12, 16, 20, 24)`.
- `mixed_b25`: union with adaptive fractions
  `(0.05, 0.08, 0.11, 0.16, 0.22, 0.30)` clipped to `[2, floor(0.35*T)]`
  -> `(5, 7, 9, 12, 16, 20, 24, 36, 58, 79, 115, 158, 216)`.

## 4. Candidate substrates (frozen families)

Local-segment features split T into K contiguous bins (bin boundaries
`round(linspace(0,T,K+1))`). Per-bin summaries: mean, std, min, max, rms,
normalized linear slope, q25, q75, mean absolute first difference, plus
optional 4-band log FFT band powers computed on the bin segment. Global
features are either the existing 12 global window features (`global12`) or
5 simple global stats (mean, std, min, max, rms).

Frozen candidate wrappers:
1. `et_local_k12_f4`: K=12 local features only + ExtraTreesClassifier(300,
   max_features="sqrt", min_samples_leaf=1, random_state=20261219,
   n_jobs=-1), no scaler.
2. `et_local_k8_f4`: same with K=8.
3. `et_mix_k4_f4`: global12 concatenated with K=4 local features + ET(300).
4. `et_mix_k8_f4`: global12 + K=8 local + ET(300).
5. `et_mix_k12_f4`: global12 + K=12 local + ET(300).
6. `logreg_local_k12_f4`: K=12 local features + StandardScaler +
   LogisticRegression(C=1.0, max_iter=500, random_state=0).
7. `logreg_mix_k4_f4`: global12 + K=4 local + scaler + LogReg(C=1.0).
8. `logreg_mix_k8_f4`: global12 + K=8 local + scaler + LogReg(C=1.0).
9. `mlp_mix_k4_f4`: global12 + K=4 local + scaler + MLPClassifier((64,),
   max_iter=80, early_stopping=True, random_state=0).
10. `multirocket_k1000_logreg`: aeon `MultiRocket(n_kernels=1000,
    random_state=0, n_jobs=-1)` on `[N,C,T]` + StandardScaler +
    LogisticRegression(C=1.0, max_iter=1000, random_state=0); wrapper
    transposes local windows, fits only on `fit_idx`.
11. `multirocket_k500_logreg`: same with 500 kernels.
12. `minirocket_k2000_logreg`: aeon `MiniRocket(n_kernels=2000,
    random_state=0, n_jobs=-1)` + scaler + LogReg(C=1.0).

Pre-screen disclosure: quick TRAIN-only accuracy probes (same seeds, no
BEACON cards) were run inline before this protocol to choose these feature
variants and kernel counts; local/rich feature choices (K, FFT bands) and
Rocket kernel counts were selected from those accuracy probes. All BEACON
card results below are exploratory and screened, not confirmatory.

## 5. Baselines and comparison

- Computers 5-seed baselines from `replication_candidate_2026_12_19`
  (`short7_b25`, `mixed_b25`, same seeds `20262101..20262105`, same split
  and donor-isolated protocol, explicit `selection="working"` and
  `candidate_selection="length_balanced"`): reused directly from
  `artifacts/replication_candidate_2026_12_19/report.json`.
- RefrigerationDevices / ScreenType existing 5-seed baselines from
  `weak_t720_exploration_2026_12_19` (different seeds `20261259..63` /
  `20261284..88`, pre-fix default flags) used only as context. To obtain
  apples-to-apples paired comparisons, baseline models (`extra_trees_current12`,
  `logreg_flat`, `mlp_flat`) are also run in this study on the same
  `20262101..20262105` seeds and explicit fixed config where budget allows.

## 6. Screening / promotion and endpoints

1. One-seed screen (seed 20262101, 12 cards) on Computers and
   RefrigerationDevices with `mixed_b25` for candidate substrates; top
   promising candidates are then screened with `short7_b25`.
2. Promotion to 5 seeds (60 cards/block) if a 1-seed candidate shows
   L3+ >= 3/12, or L4+ >= 2/12, or issued >= 4/12 with L3+ >= 2/12, or is the
   best-accuracy substrate per dataset. Also promote at least one clearly
   locally-sensitive candidate (LogReg/MLP local/mix or Rocket linear) for a
   direct validity/accuracy trade-off test.
3. Endpoints: val/donor accuracy, issued, L3+ (issued + transport_pass +
   specificity_calibrated), L4+ (`strong_except_delay`), L5+
   (`strong_with_delay`), Wilson 95% CIs, L0-L5 distribution, failure
   reasons, selective `W>=1` (and 0.5/0.75) and top-25% coverage by W,
   AP of W for L3+/L4+, mean model calls/card, seconds/card, fit seconds.
4. Secondary selective evaluation: working-only pre-verification features
   extracted from each card (probabilities/margins before/after, target
   margins, working min margin, interval length fraction, n_intervals,
   working candidate counts; explicitly excluding W and all held-out gate
   indicators) are evaluated with cross-fitted L2 logistic policies:
   leave-one-seed-out (LOSO) and window-grouped GroupKFold by original TRAIN
   window index, each reporting top-25% precision for L3+/L4+ on the 60
   cards; simple W-based policies are reported alongside. No hyperparameter
   tuning on validation labels beyond fixed C=0.1.
5. Decision: report honestly whether a substrate improves both accuracy and
   validity/selectivity over baselines, or only one axis. If promising, save
   adapter code and draft a clean unburned TEST protocol; TEST is never
   opened here; if not, record a negative result.

## 7. Leakage / honesty notes

Seeds reuse overlapping official TRAIN windows across splits, so development
estimates remain optimistic; Wilson CIs treat cards as marginal. Model
selection uses TRAIN validation/cards only; official TEST is never loaded.
