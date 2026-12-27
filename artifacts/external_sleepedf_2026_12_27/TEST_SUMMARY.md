# Sleep-EDF Expanded subset TEST one-shot (arch4) — 2026-12-27

**Decision: PARTIAL (criterion 1 nominal met, criterion 2 failed). TEST BURNED; do not reuse for tuning.**

## Frozen setup
- Authorized by Sponsor; burn row appended before any TEST byte; `LOCK_MANIFEST.json` + authorized `BURN_MANIFEST.json`; 6 TEST records/6 subjects, 12 files, 298,222,546 bytes SHA-verified; frozen model reproduced 200/200 val predictions before TEST scoring.
- Preprocessing/model unchanged: EEG Fpz-Cz, 100->25 Hz T=750, per-epoch z-score; extra_trees_current12; arch4 working-panel 6>=3/6, pooled m=8/k=4, fixed fallback; fixed margin policy.
- Sampling: TEST 100/class (seed 2026122804) -> n=200 (100 Wake/100 Sleep) across 6 subjects; 0 fallback; 0 wrapper exceptions.

## TEST metrics (n=200)
- Balanced accuracy **0.720** (micro 0.720; Wake 0.700, Sleep 0.740).
- Issued **174/200 = 0.870**.
- **Criterion 1:** L3+^pool **120/200 = 0.600**, exact one-sided p=4.63e-35 vs 0.20 -> **met** (nominal epoch-level); cluster guard (>=3/6 subjects, top share <=0.5) = True; subjects with hits 6, top share 0.217.
- **Criterion 2:** fixed margin policy top-25% K=50, all K issued=True, L3+^pool hits **24/50 = 0.480** (<0.80) -> **failed**.
- Transport among issued 130/174 = 0.747; specificity among issued 162/174 = 0.931; L4+ 71, L5+ 21.
- Failure reasons: {'delay_failed': 50, 'full_verified': 21, 'no_working_interval': 26, 'noise_failed': 44, 'non_specific': 10, 'seam_failed': 5, 'transport_failed': 44}.
- Per-subject L3+ hits: SC409=25/34, SC410=16/33, SC433=16/33, SC435=26/34, SC438=22/34, SC446=15/32.
- Random policy control: all-val mean 0.600 (p95 0.700), issued-only mean 0.689 (p95 0.780).
- Subject-cluster bootstrap (6 clusters, B=2000, seed 2026122810): L3+ rate 95% CI [0.5076142131979695, 0.696078431372549]; accuracy CI [0.6534653465346535, 0.7889447236180904]; fixed-policy precision CI [0.3398333333333334, 0.6862745098039216].

## Interpretation / limits
- The frozen selective margin policy failed on this corpus (48% precision), and on TEST it scored below random all-val mean (60%) and below random issued-only mean (69%). Across PTB-XL fold10 (6%), CinC 2017 (66%) and Sleep-EDF (48%), criterion 2 has failed in every independent external one-shot test; the architecture/preprocessing cannot claim selective validity.
- Criterion 1 is nominal epoch-level and met with strong marginal rate (60%), but epochs are clustered in 6 subjects; the cluster guard is met descriptively (all 6 subjects contribute hits; top share 22%). This is evidence for local counterfactual transport on Sleep-EDF, not clinical validity.
- No tuning, retry, or secondary selection after TEST read. TEST data are burned.
