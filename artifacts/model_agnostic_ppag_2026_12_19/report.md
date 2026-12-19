# Model-agnostic donor-isolated benchmark (proximal_phalanx_outline_age_group TRAIN)

Protocol: `artifacts/ppag_model_agnostic_protocol_2026-12-19.md`. Exploratory, TEST not read.

| Model | Val acc | Issued | L3+ valid portable | L4+ strong | L5+ delay | W=1 L3+ | Top25% L3+ | W=1 L4+ | Top25% L4+ |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| extra_trees_current12 | 0.838 | 54/60 (90.0%) | 37/60 (61.7%) | 35/60 (58.3%) | 11/60 (18.3%) | 0.972 @ 0.600 | 0.933 @ 0.250 | 0.972 @ 0.600 | 0.933 @ 0.250 |
| logreg_flat | 0.808 | 48/60 (80.0%) | 26/60 (43.3%) | 14/60 (23.3%) | 9/60 (15.0%) | 0.875 @ 0.267 | 0.867 @ 0.250 | 0.875 @ 0.267 | 0.867 @ 0.250 |
| mlp_flat | 0.725 | 48/60 (80.0%) | 32/60 (53.3%) | 5/60 (8.3%) | 0/60 (0.0%) | 1.000 @ 0.083 | 0.800 @ 0.250 | 1.000 @ 0.083 | 0.333 @ 0.250 |

L3+ = issued + transport_pass on unseen held-out donors + specificity_calibrated (wrong-class controls absent, random interval flip rate <= 0.10, N=100). L4+ = strong_except_delay adds minimal, seam and noise gates. L5+ = strong_with_delay adds delay unchanged. W=1 is the working-only confidence threshold; Top25% selects k=15 of 60 pairs by W descending (unissued W=-1). Model configs are frozen in the protocol; 5 split seeds reuse the same official TRAIN pool, so no confirmatory inference is claimed.
