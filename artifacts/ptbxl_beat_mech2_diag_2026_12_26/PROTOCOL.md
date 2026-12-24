# Protocol — PTB-XL beat-level mechanical variants A/B/C (EXPLORATORY)

**Written before the full run** (2026-12-24). Scope: folds 1–9 ONLY; fold 10
never read/downloaded/listed; cached `/tmp/opencode/ptbxl` data, frozen arms
`artifacts/external_ptbxl_2026_12_26/frozen_arms.json`, and read-only helper
functions from `artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py`.
Writes only into `artifacts/ptbxl_beat_mech2_diag_2026_12_26/`. No edits to
frozen artifacts, `.research`, or `beaconxai/explainer.py`; no commit; no aeon.

## Question

Can purely mechanical config/window variants raise fold-9 beat-level card
transport / L3+ above the T=80 ET current12 baseline
(val 0.750, issued 151/200=0.755, L3+ 57/200=0.285, L4+ 44, L5+ 5,
transport 67/151=0.444, specificity 140/151=0.927) while keeping specificity?

## Fixed setup

- Beat extraction / R-peak detector / per-beat z-score / frozen patient-disjoint
  arms / caps 3000-500-100 / seeds 2026122601/02/03 / model
  `extra_trees_current12` / case seed `2026122606+ci` / target `1-pred` /
  BeaconExplainer identical to the baseline diagnostic.
- Base config: budget 25, n_random 100, specificity_threshold 0.10, taper 2,
  noise_std_fraction 0.10, noise_repeats 5, delay_fraction 0.10,
  max_changed_fraction 0.35, beam_width 15, min_mask_fraction 0.0,
  selector `ranked_cal`, candidate_selection `length_balanced`, lengths
  `(4,5,6,7,9,12,13,16,18,20,24)`.

## Variants (single mechanical change each)

- **A** — T=80, lengths extended to 28: `(4,5,6,7,9,12,13,16,18,20,24,26,28)`
  (max allowed by frac 0.35 × 80 = 28), budget 40, max_intervals 1.
- **B** — T=80, unchanged lengths/budget 25/frac 0.35, max_intervals=2
  (explainer beam expansion to two disjoint intervals over top-15 single
  working masks; total mask length ≤ 28).
- **C** — T=120 re-extracted windows `[p-60, p+60)` around the same detector
  R-peaks (interior peaks only), ET current12 refit on sampled T=120 fit beats,
  lengths scaled 1.5× and rounded: `(6,8,9,11,14,18,20,24,27,30,36)`,
  budget 25, frac 0.35, max_intervals 1.

Cards are run only if a dataset's fold-9 val accuracy ≥ 0.70 (baseline rule).
T=80 datasets A/B share one extraction/model refit; reproducibility vs the
baseline `cases_beat_diag.json.gz` (pred/y/records/probs) is checked first.

## Metrics and stage gate (fold-9 val, 200 beats, 100/class)

Report: val acc, issued/200, L3+/L4+/L5+, transport and specificity among
issued, failure reasons, mask lengths/intervals, wall time. Candidate for a
new frozen protocol only if issued ≥ 0.50 AND L3+ ≥ 0.35 (or ≥ 0.30) AND
transport ≥ 0.50–0.65 AND specificity ≥ 0.85; otherwise honest negative.
Exploratory single-fold diagnostic; NOT confirmatory.
