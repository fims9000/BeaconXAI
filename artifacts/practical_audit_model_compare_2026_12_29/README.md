# Practical batch-audit model comparison — 20 windows (TRAIN/validation demo, 29 Dec 2026)

Same Sleep-EDF fit pool, same audit positions 12–31, baseline BeaconExplainer v1 (2 donors, 2/2), budget 10, n_random 20; window-level split, not subject-disjoint, not a confirmatory evaluation and not a selective-issuance claim.

| Model | Issued | L0 | L1 | L2 | L3 | L4 | L5 | mean s/window | main failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| extra_trees_current12 | 6/20=0.30 | 14 | 5 | 0 | 0 | 1 | 0 | 0.42 | no_working_interval 14, transport_failed 5 |
| logreg_flat | 13/20=0.65 | 7 | 5 | 3 | 1 | 2 | 2 | 0.14 | no_working_interval 7, transport_failed 5, non_specific 3 |
| mlp_flat | 8/20=0.40 | 12 | 6 | 1 | 1 | 0 | 0 | 0.13 | no_working_interval 12, transport_failed 6 |

Observation for pilot design: the card pipeline's refusal/issuance rate depends strongly on the model; a practical pilot must name the model in advance and not compare models after looking at the cards. The lower refusal for `logreg_flat` is not evidence of better explanations—only more issued cards, some of which failed specificity/transport.

Command template:
```bash
python scripts/beacon_explain.py audit --train-npz artifacts/external_sleepedf_2026_12_27/dataset/fit.npz \
  --model <model> --limit 20 --start-index 12 --budget 10 --n-random 20 \
  --out-dir artifacts/practical_audit_model_compare_2026_12_29/<model>
```
