# Root cause: external transport/L3+ failure vs original aeon positives

Scope: read-only recalculation from saved JSON reports (`confirmatory_*_test_2026_12_22`, `external_mitbih_2026_12_25`, `external_apnea_2026_12_25`, `external_ptbxl_2026_12_26`, `ptbxl_standard_diag_2026_12_26`, `cc_card_phase0_2026_12_25`). No raw data/TEST arrays loaded, no source edits. L3+ = issued ∧ transport_pass ∧ specificity_calibrated (as in `explainer.py`); transport/specificity conditional on issued.

## Recalculated metrics

| dataset | T | n (classes) | model val/donor acc | target; selector | donor | issued | trans/iss | spec/iss | L3+ | L4+/L5+ |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| MPAG (+) | 80 | 60 (3) | ET12 .758/.767 | working; ranked_cal/LB | 84 | 44/60 | .73 | .93 | .48 [.36,.61] | 15/10 |
| MTW/H4 (+) | 80 | 128 (6) | ET12 .592/.631 | working; ranked_cal/LB | 84 | 115/128 | .77 | .93 | .65 [.56,.73] | 56/20 |
| Flood1/SC6 (+) | 266 | 80 (2) | ET12 .951/.869 | working; ranked_cal/LB | 99 | 72/80 | .69 | .97 | .60 [.49,.70] | 46/13 |
| Flood3/SC6 (+) | 266 | 80 (2) | ET12 .899/.944 | working; ranked_cal/LB | 90 | 72/80 | .57 | .94 | .48 [.37,.58] | 34/2 |
| SyntheticControl | 60 | 120 (6) | logreg .867/.921 | working; margin_top | 63 | 104/120 | .71 | .58 | .50 | 57/5 |
| Computers/k4 | 720 | 60 (2) | logreg .467/.340 | 2nd-best; ranked_cal/LB | 53 | 55/60 | .89 | .84 | .68 | 38/8 |
| DPAG/H1 | 80 | 55 (3) | logreg .800/.726 | working; ranked_cal/LB | 84 | 48/55 | .65 | .88 | .46 | 12/5 |
| PowerCons | 144 | 120 (2) | logreg .870/1.0 | working; ranked_cal/LB | 38 | 113/120 | .82 | .76 | .57 | 63/30 |
| Asphalt/PV4 | var | 80 (2) | ET12 .987/.994 | working; ranked_cal/LB | 158 | 74/80 | .49 | .87 | .34 | 24/7 |
| Flood2/SC6 | 266 | 55 (2) | ET12 .971/.939 | working; ranked_cal/LB | 98 | 28/55 | .43 | .96 | .22 | 12/1 |
| **MIT-BIH** | 260 | 80 (4) | logreg .746/.766 | gate-blind; first_fit | 402 | 77/80 | .48 [.37,.59] | .44 [.34,.55] | .11 [.06,.20] | 0/0 |
| **Apnea** | 1500 | 60 (2) | logreg .530/.560 | gate-blind; saliency≥10%T | 200 | 50/60 | .34 [.22,.48] | .68 | .12 [.06,.22] | 3/2 |
| **PTB-XL fold9** | 1000 | 200 (2) | ET12 .710/.695 | gate-blind 1-pred; ranked_cal/LB | 1000 | 145/200 | .27 [.20,.35] | .87 | .15 [.11,.21] | 24/6 |
| PTB-XL first_fit | 1000 | 200 | same | gate-blind; first_fit | 1000 | 145/200 | .15 | .94 | .11 | 6/2 |
| PTB-XL preflight | 1000 | 200 | same | gate-blind; CC proposals | 1000 | 54/200 | .37 | .41 | .02 | 1/0 |
| CC-CARD DS1 val | 260 | 258/7rec | logreg .826/.679 | gate-blind; first_fit | 817 | 171/258 | .49 | .98 | .31 | 24/15 |

Checks: every L3+ equals issued∧transport∧spec. PTB preflight (.02) vs diag (.15) differ only by explainer/candidate config; standard `ranked_cal` raised transport vs `first_fit` (paired +27 vs +10, p=.008) and L3+ (+21 vs +12, p=.16). CC-CARD arm issued .17, transport .73, L3+ .05 (kill). MIT masks ≤5 (51/77): spec .33 vs .65 longer (p=.014), transport .55 vs .35 (p=.15). Apnea L=150: transport .38 vs .23 longer (p=.50).

## Ranked causes

1. **Mask scale vs T/model receptive scale.** Positives use masks ~9–25%T (median 16/80, 20/80, 24–29/266). MIT first_fit picks ~2%T: transport moderate, specificity collapses. Apnea/PTB T=1000–1500 with global-feature models need 10–30%T masks; transport falls as masks lengthen (Flood3 .74 short vs .36 long; Flood2 .63 vs .17; PTB first_fit .15 overall). A local edit must flip a global model on held-out donors without becoming a whole-window copy.
2. **Working-donor-conditioned target/selection vs gate-blind external rules.** All aeon positives use `selection="working"` plus ranked_cal/LB; MIT/Apnea use gate-blind second-probable + first_fit; PTB/CC target is gate-blind. Within PTB, selector change alone raised transport .15→.27 (p=.008). Not sufficient: Computers gate-blind reaches transport .89; SyntheticControl working fails specificity .58.
3. **Model/donor generalization and feature type.** Apnea is a clear model failure: raw 1500-dim logreg fit 1.00, val .53, donor .56 → transport .34. MIT raw 260-dim val .746; PTB ET12 .71/.695 → .27. Accuracy does not order outcomes (Computers .47/.34→.89; MTW .59/.63→.77; PTB .71→.27). Raw vs 12 summary/FFT features is confounded with T. Sufficient in Apnea, contributory elsewhere.
4. **Specificity/transport trade-off + non-local labels.** MIT spec .44 (28/77 non-specific), Synthetic .58: random-flip gate is fragile when flips are easy. Apnea/PTB labels are global (minute/10-s diagnosis); MIT is inter-patient morphology. Near-boundary targets flip more: PTB p_before>median transport .38 vs .16; Apnea >.2 vs ≤.2 .54 vs .27.
5. **Regime/class/candidate-pool effects.** Flood2 fails at issuance .51 and class 0 (0/40 L3+ vs class 1 12/15); MIT target V transport 3/18 vs F 12/17; PTB proposal restriction/CC-CARD cut coverage. PTB/Apnea/MIT are balanced, so imbalance is not the external cause.

## Confirmed / refuted

Confirmed: external failure is multi-gate. PTB transport fails 106/145 issued; Apnea 33/50; MIT 40/77 transport plus 34/77 spec. Positives' transport .57–.77 is itself near the .65 bar (wide CIs). Predicted correctness is unrelated to transport (PTB .25 vs .31; MIT .46 vs .50; MPAG .73 vs .73), refuting "better classification → transport".

Refuted as sole causes: short masks (Apnea has none, fails), accuracy (Computers/MTW), imbalance/binary-vs-multiclass (PTB/Apnea balanced; Computers passes crit1), CC-CARD pruning (L3+ .31→.05), target==true (positive targets mostly !=true).

## Limitations

Few datasets, one burned TEST per external domain, PTB fold-9 reused for selection (not confirmatory; fold 10 untouched); target/selector/T/model/donor split vary together, so effects are not separately identified. Record-clustered CIs are wide (16/15/7 records). Treat ranking as hypothesis-generating.

## Next cheap changes (fold-9/DS1/TRAIN only, ~5–10 CPU-min)

A. **Donor-robust mask selection + 5–20%T band.** Rank gate-blind candidates by minimum working margin/cross-donor agreement over ≥4 working donors from ≥2 records; held-out donors from separate records. Test: PTB fold-9 ranked_cal variant (~1 min; baseline 58 s) and DS1 val (seconds). Stop unless transport|issued ≥.50, issued ≥.50, spec ≥.85 (max 2 variants).
B. **Model/feature + alignment.** ET12 or block-feature ET on cached Apnea TRAIN and DS1 val; PTB fold-9 R-peak/localized or shorter-window segment features. Stop if Apnea val <.65, PTB val <.75, or L3+ <.20.
C. **Target-rule ablation on PTB fold-9** (working vs 1-pred, ~2 min). Stop unless transport or L3+ improves ≥+.10. If it helps, narrow the claim to working-donor-conditioned target selection; otherwise reject target rule as cause.
