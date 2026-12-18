# Graded verification and selective card audit protocol (19 Dec 2026)

Motivation: binary `strong` (all gates) is rare and hides partial evidence.
This protocol changes the evaluation target to a **graded verification level**
plus **selective risk/coverage** using only working-donor evidence for
selection. Only official TRAIN arrays; official TEST is never loaded.
Post-hoc exploratory, not confirmatory.

## Paired methods and data

Compare frozen `motif-interval` cards vs frozen calibrated `current12` bin
cards (`run_card_calibrated.py`, N=100 random interval controls, random flip
rate <=0.10) on the **same split pairs** across 11 TRAIN datasets (660 pairs):
- ElectricDevices main (`seeds 20261219…23`) and replication (`24…28`);
- Phalanges (`39…43`);
- PPOC (`54…58`), Refrigeration (`59…63`), OSULeaf (`64…68`), PPAG (`69…73`);
- LargeKitchen (`74…78`), SmallKitchen (`79…83`), ScreenType (`84…88`),
  SemgHandMovementCh2 (`89…93`).
Motif reports already exist; calibrated baseline is run on the same seeds for
the 8 datasets lacking a same-seed baseline (main/rep/Phalanges reuse existing
calibrated reports). No TEST.

## Graded levels (hierarchical, 0–5)

For each pair and selector (`ranked_cal` primary; `first_fit` secondary):
- L0: refusal (not issued);
- L1: issued (flips both working donors);
- L2: + held-out transport PASS;
- L3: + calibrated specificity PASS (wrong-class clear, random flip rate
  <=0.10);
- L4: + minimality, seam q99/range, noise stability (equals
  `strong_except_delay`);
- L5: + delay unchanged (`strong_with_delay`).
Report level distribution, mean level per pair (0–5), and paired
motif-vs-baseline differences with bootstrap 95% CI (2000 pair resamples,
seed 20261219) and exact Wilcoxon signed-rank p-value where available.

## Selective issuance / risk-coverage

Working-only confidence for the selected card (no held-out/delay features):
`W = mean([specificity_calibrated_ranking, seam_working_pass, minimal,
min(noise_ranking_both_flip/4, 1)])` in [0,1]. Report:
- issued coverage (COV = selected / 60), precision (P = L4+ strong /
  selected), and recall (R = L4+ strong / 60) at thresholds
  `W >= {0.5, 0.75, 1.0}` and without abstention (all issued);
- average precision (PR-AUC) of W for predicting L4+ among issued pairs and
  L5+ among issued pairs;
- failure-mode counts (first failed gate in L1→L4→L5) for issued cards.
Compare motif vs calibrated baseline on same datasets; report pooled and
per-dataset metrics and paired bootstrap CI for strong/mean-level differences.

Outputs under `artifacts/card_graded_selective_2026_12_19/`.
