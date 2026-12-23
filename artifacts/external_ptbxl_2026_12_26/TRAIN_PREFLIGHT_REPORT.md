# PTB-XL folds-1-9 TRAIN/validation preflight report

**Outcome:** `NEGATIVE/underpowered folds-1-9-only; no fold-10 read`
**No-burn gate:** FAIL (fold 9 only; fold 10 never read/downloaded).

## Gate conditions

| condition | value | pass |
|---|---|---|
| G1_selected_val_acc_ge_0.75 | 0.71 | False |
| G2_val_L3plus_rate_ge_0.35 | 0.02 | False |
| G3_transport_issued_ge_0.65 | 0.37037037037037035 | False |
| G3_issued_count_ge_20 | 54 | True |
| G3_issued_fraction_ge_0.50 | 0.27 | False |
| preflight_extra_checks | - | True |
| all_200_val_cases_scored | 200 | True |

## Data / preflight checks

- Folds 1-9 metadata rows: 19601 (E1=371, E2=394)
- Sampled arms: fit={'n_records': 6000, 'n_norm': 3000, 'n_abnormal': 3000, 'n_patients': 5578, 'abnormal_share': 0.5, 'E3_excluded': 0}
- donor={'n_records': 1000, 'n_norm': 500, 'n_abnormal': 500, 'n_patients': 977, 'abnormal_share': 0.5, 'E3_excluded': 0}
- val={'n_records': 200, 'n_norm': 100, 'n_abnormal': 100, 'n_patients': 199, 'abnormal_share': 0.5, 'E3_excluded': 0}
- Lead order verified: ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'] (Lead II index 1)
- E3 exclusions: {'fit': 0, 'donor': 0, 'val': 0}
- Official-fold patient overlaps (folds 1-9): []
- Fit/donor/val pairwise patient-disjoint: True

## Model selection (fold-9 accuracy only)

- Selected: **extra_trees_current12**
- logreg_flat: val_acc=0.4700, per_class={'0': 0.46, '1': 0.48}, donor_bank_acc=0.4990, fit=3.22s
- extra_trees_current12: val_acc=0.7100, per_class={'0': 0.81, '1': 0.61}, donor_bank_acc=0.6950, fit=0.36s
- Label-permutation sanity control: val_acc=0.5650

## CC-CARD proposals (fit-only)

- [[799, 849], [896, 946], [206, 256], [116, 166], [299, 449], [749, 799], [586, 636], [521, 571]]
- D values: [0.0548, 0.0416, 0.0411, 0.0346, 0.0303, 0.0286, 0.0234, 0.02]
- proposal artifact SHA-256: `34536cb5050549f4fc4cb92d05bfe13b4845dc9ac5d99b273691e75e8877b78b`

## Fold-9 validation card metrics

- n cases: 200 (NORM=100, abnormal=100)
- L3+: 4/200 = 0.02
- L4+: 1, L5+: 0
- issued: 54/200 = 0.27
- transport among issued: 20/54 = 0.37037037037037035
- specificity among issued: 22/54 = 0.4074074074074074
- failure reasons: {'delay_failed': 1, 'no_working_interval': 146, 'noise_failed': 3, 'non_specific': 16, 'transport_failed': 34}
- mask lengths (issued): {'100': 2, '50': 52}
- L3+ by true class: {'0': {'count': 1, 'n': 100}, '1': {'count': 3, 'n': 100}}
- L3+ stratified pred==true: {'correct_pred': {'L3plus': 2, 'n': 142}, 'wrong_pred': {'L3plus': 2, 'n': 58}}

## Policy (fold-9 fit)

- {'fitted': False, 'reason': 'no-burn gate failed (protocol §6.1 step 5 STOP)'}

## Timings (seconds)

- {'load_prepare_s': 3.34, 'model_fit_s': 3.58, 'proposals_s': 0.09, 'cards_s': 6.86, 'cards_seconds_per_case': 0.034}
- total: 14.7

## Blockers / not done

- NO-BURN GATE FAILED on fold 9 (G1 0.71<0.75; G2 0.02<0.35; G3 transport 20/54=0.370<0.65; G3 issued fraction 54/200=0.27<0.50; issued count 54>=20 passes) -> protocol §6.2 STOP; fold 10 unread
- policy artifact NOT fitted: protocol §6.1 step 5 stops after gate failure
- human sign-off / final protocol freeze before lock (protocol §10)
- final PROTOCOL copy SHA-256 + git commit required by §8.4 (no commit made in this run)
- burn-log row append at TEST open (not performed; fold 10 untouched)
- Reviewer read-only audit of patch/tests/report
- fold-10 metadata/signals never downloaded or read
- model extra_trees pickle (~145 MB) stored in /tmp/opencode/ptbxl/frozen_artifacts with SHA-256 in LOCK_MANIFEST.json rather than in repo

## Notes

- No `aeon` used. Pure-numpy format-16 reader (`ptbxl_io.py`).
- `beaconxai/explainer.py` is restored byte-identical to git HEAD; CC-CARD proposal mask restriction is in the artifact-local `proposal_explainer.ProposalBeaconExplainer` wrapper (protocol §4.3 semantics preserved).
- Fold-10 metadata rows were stripped by streaming filter before any other column use; raw CSV deleted; no fold-10 signal/header downloaded.
- Scope is TRAIN/validation folds 1-9 only; no TEST mode runner executed.

Artifact hashes are in `LOCK_MANIFEST.json` (draft).
