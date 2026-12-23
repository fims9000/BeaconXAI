# Pre-specified protocol — PTB-XL beat-level variant diagnostic (fold 9, EXPLORATORY)

**Status:** exploratory fold-9 diagnostic; selection/evaluation on fold 9 only; NOT confirmatory. Fold 10 never read/downloaded/listed. Folds 1–9 only via frozen arms (`artifacts/external_ptbxl_2026_12_26/frozen_arms.json`) and cached `/tmp/opencode/ptbxl` records100 signals (SHA-256 verified against `download_manifest.json`).

## Fixed constants

- Frozen arms: fit (6000 beats, 3000/class, folds 1–8), donor (1000, 500/500, folds 1–8), val (200, 100/100, fold 9), patient-disjoint. Caps per class 3000/500/100; sampling seeds 2026122601/02/03 per class, identical to `artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py`.
- R-peak detector: full-record Lead II z-scored (population std); `scipy.signal.find_peaks(distance=30, prominence=0.8)`; interior peaks only. Same detector for all variants.
- Beat window: R-peak centered `[p - T/2, p + T/2)`, per-beat z-score `(x - mean) / max(std, 1e-8)` (population std); label = record-level NORM (0) vs abnormal (1).
- Explainer/cards (only if val acc >= 0.70): standard `beaconxai.explainer.BeaconExplainer`, same config as beat diagnostic: lengths `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, n_random 100, specificity_threshold 0.10, taper 2, noise_std_fraction 0.10, noise_repeats 5, delay_fraction 0.10, max_changed_fraction 0.35, max_intervals 1, beam_width 15, min_mask_fraction 0.0, selector `ranked_cal`, candidate_selection `length_balanced`, case seed `2026122606+ci`, target `1-pred`. Config NOT tuned per variant.
- Card runtime cap: 600 s per variant (`--card-time-cap-s`); partial runs reported honestly.

## Pre-specified variants (max 3, all reported)

- **A** `t80_logreg_flat`: `ptbxl_models.make_model("logreg_flat")` (StandardScaler + LogisticRegression(C=1.0, max_iter=500, random_state=0)) on the same T=80 beats as `artifacts/ptbxl_beat_diag_2026_12_26/`.
- **B** `t80_et_current12_plus_anfis`: `ExtraTreesClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=1, random_state=20261219)` on `time_series_window_features(X, n_fft_bands=4)` concatenated with `beaconxai.models._anfis_features(X)` (exact feature code from `artifacts/ptbxl_mlp_diag_2026_12_26/run_rich_et_cards.py`), on the same T=80 beats.
- **C** `t120_<best of A/B>`: T=120 samples (1.2 s at 100 Hz), `[p-60, p+60)`, same R-peak detector, same frozen arms/caps/seeds/sampling algorithm (interior rule `p-60 >= 0 and p+60 <= 1000`). Model/features = whichever of A or B had the higher fold-9 val accuracy on T=80 (tie -> B), fixed before C is run.

## Stage gate (candidate for a NEW frozen protocol before one-shot fold-10)

All must hold on fold-9 cards: val accuracy >= 0.75, L3+ >= 0.35, transport among issued >= 0.50 (target 0.65), specificity among issued >= 0.85, issued fraction >= 0.50. Otherwise honest negative. No tuning after fold 10; fold 10 untouched.

## Outputs

Writes only inside `artifacts/ptbxl_beat_variants_diag_2026_12_26/`: `run_beat_variants.py`, `report_beat_variants.json`, `REPORT_BEAT_VARIANTS.md`, `cases_<variant>.json.gz` (only for variants whose cards ran), `RUN_LOG.md`, `RUN_META.json`, `run_stdout.log`, `PROTOCOL.md`.
