# tremordb TRAIN-only preflight report

**Outcome:** `TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN`  
**No-burn gate:** FAIL (fit/donor/val subjects only; TEST subjects g2,g13,s15 never downloaded or read).

- Model: `extra_trees_current12` (789 fit windows, classes [0, 1])
- Gate: `pooled_transport_m8_k4_v2` (m=8, k=4, >=2 donor records)
- Source: PhysioNet tremordb 1.0.0, https://physionet.org/files/tremordb/1.0.0/; metadata SHA-256 verified against protocol F3; 77 fit/donor/val records downloaded via per-record URLs, every SHA-256 against public SHA256SUMS.txt and every decoded sample count against file_description.txt.
- TEST records downloaded/read: **0** (hard guard rejects TEST subjects {g2, g13, s15}).

## Decoder / format

- ASCII text, one decimal float per line; no header; whitespace/newline terminated.
- Verification: decoded length == SAMPLES in file_description.txt for all 77 fit/donor/val records; all finite; RATE=100.
- Condition `.hea` files are not WFDB headers and were not used; decoder established from fit/donor/val inspection only.
- Normalization: per-record z-score `(x-mean)/max(std_pop,1e-8)`; no per-window z-score; non-overlapping T=200 windows at 100 Hz; tail <200 samples dropped.

## Split and pools

- **fit**: subjects ['g12', 'g9', 's14', 's16', 's7', 's8', 'v5']; records 48; available {'0': 389, '1': 1180}; sampled {'0': 389, '1': 400} (n=789); flatline excluded=0
- **donor**: subjects ['g1', 'g10', 'v4']; records 13; available {'0': 125, '1': 305}; sampled {'0': 40, '1': 40} (n=80); flatline excluded=0
- **val**: subjects ['g11', 's6']; records 16; available {'0': 129, '1': 416}; sampled {'0': 50, '1': 50} (n=100); flatline excluded=0
- Donor bank distinct records by class: ON y=0 4 ['g10ref.let', 'g10ren.let', 'g1ref.let', 'g1ren.let'], OFF y=1 9; donor-bank accuracy 0.6750.

## Gate conditions (pre-registered; G2 default 0.35)

| condition | value | threshold | pass |
|---|---|---|---|
| G1_val_acc_ge_0.75 | 0.6800 | 0.75 | False |
| G2_val_L3plus_ge_0.35 | 0.4400 (44/100) | 0.35 | True |
| G3_transport_issued_ge_0.50 | 0.7632 | 0.5 | True |
| G4_specificity_issued_ge_0.85 | 0.8026 | 0.85 | False |
| G5_issued_count_and_fraction | 76 (0.7600) | >=20 and >=0.50 | True |

- G2 boundary 0.30 descriptive: True (not gating).

## Val metrics (T=200, scaled config)

- val accuracy: 0.6800 (by class {'0': 0.66, '1': 0.7})
- issued: 76/100 = 0.7600
- L3+^pool: 44/100 = 0.4400
- transport among issued: 58/76 = 0.7632
- specificity among issued: 61/76 = 0.8026
- L4+^pool: 41; L5+^pool: 4 (secondary only)
- failure reasons: {'delay_failed': 37, 'full_verified': 4, 'no_working_interval': 24, 'noise_failed': 3, 'non_specific': 14, 'transport_failed': 18}
- mask lengths issued: {'10': 12, '13': 4, '15': 3, '18': 7, '23': 4, '30': 3, '33': 10, '40': 6, '45': 5, '50': 11, '60': 11}
- pooled donor distinct records per issued card: {'3': 19, '4': 24, '5': 15, '6': 13, '7': 5} (min=3)
- per-class: {'0': {'n': 50, 'L3plus': 19, 'issued': 41, 'accuracy': 0.66}, '1': {'n': 50, 'L3plus': 25, 'issued': 35, 'accuracy': 0.7}}
- per-subject: {'g11': {'n': 46, 'issued': 42, 'L3plus': 24, 'accuracy_correct': 29, 'records': ['g11r15of.let', 'g11r30of.let', 'g11r45of.let', 'g11r60of.let', 'g11ref.let', 'g11ren.let', 'g11rof.let', 'g11ron.let'], 'accuracy': 0.6304347826086957}, 's6': {'n': 54, 'issued': 34, 'L3plus': 20, 'accuracy_correct': 39, 'records': ['s6r15of.let', 's6r30of.let', 's6r45of.let', 's6r60of.let', 's6ref.let', 's6ren.let', 's6rof.let', 's6ron.let'], 'accuracy': 0.7222222222222222}}
- per-record: {'g11r15of.let': {'n': 4, 'y': 1, 'subject_id': 'g11', 'condition': 'r15of', 'issued': 4, 'L3plus': 2, 'transport': 3, 'specificity': 3}, 'g11r30of.let': {'n': 2, 'y': 1, 'subject_id': 'g11', 'condition': 'r30of', 'issued': 2, 'L3plus': 2, 'transport': 2, 'specificity': 2}, 'g11r45of.let': {'n': 2, 'y': 1, 'subject_id': 'g11', 'condition': 'r45of', 'issued': 2, 'L3plus': 2, 'transport': 2, 'specificity': 2}, 'g11r60of.let': {'n': 5, 'y': 1, 'subject_id': 'g11', 'condition': 'r60of', 'issued': 5, 'L3plus': 4, 'transport': 4, 'specificity': 5}, 'g11ref.let': {'n': 14, 'y': 0, 'subject_id': 'g11', 'condition': 'ref', 'issued': 13, 'L3plus': 8, 'transport': 10, 'specificity': 11}, 'g11ren.let': {'n': 11, 'y': 0, 'subject_id': 'g11', 'condition': 'ren', 'issued': 10, 'L3plus': 2, 'transport': 7, 'specificity': 4}, 'g11rof.let': {'n': 2, 'y': 1, 'subject_id': 'g11', 'condition': 'rof', 'issued': 1, 'L3plus': 0, 'transport': 0, 'specificity': 1}, 'g11ron.let': {'n': 6, 'y': 1, 'subject_id': 'g11', 'condition': 'ron', 'issued': 5, 'L3plus': 4, 'transport': 4, 'specificity': 5}, 's6r15of.let': {'n': 3, 'y': 1, 'subject_id': 's6', 'condition': 'r15of', 'issued': 0, 'L3plus': 0, 'transport': 0, 'specificity': 0}, 's6r30of.let': {'n': 8, 'y': 1, 'subject_id': 's6', 'condition': 'r30of', 'issued': 7, 'L3plus': 4, 'transport': 4, 'specificity': 7}, 's6r45of.let': {'n': 7, 'y': 1, 'subject_id': 's6', 'condition': 'r45of', 'issued': 5, 'L3plus': 4, 'transport': 4, 'specificity': 5}, 's6r60of.let': {'n': 3, 'y': 1, 'subject_id': 's6', 'condition': 'r60of', 'issued': 2, 'L3plus': 1, 'transport': 1, 'specificity': 2}, 's6ref.let': {'n': 15, 'y': 0, 'subject_id': 's6', 'condition': 'ref', 'issued': 10, 'L3plus': 4, 'transport': 7, 'specificity': 7}, 's6ren.let': {'n': 10, 'y': 0, 'subject_id': 's6', 'condition': 'ren', 'issued': 8, 'L3plus': 5, 'transport': 8, 'specificity': 5}, 's6rof.let': {'n': 3, 'y': 1, 'subject_id': 's6', 'condition': 'rof', 'issued': 1, 'L3plus': 1, 'transport': 1, 'specificity': 1}, 's6ron.let': {'n': 5, 'y': 1, 'subject_id': 's6', 'condition': 'ron', 'issued': 1, 'L3plus': 1, 'transport': 1, 'specificity': 1}}
- per-condition: {'r15of': {'n': 7, 'issued': 4, 'L3plus': 2, 'correct': 5, 'transport': 3, 'specificity': 3, 'accuracy': 0.7142857142857143}, 'r30of': {'n': 10, 'issued': 9, 'L3plus': 6, 'correct': 9, 'transport': 6, 'specificity': 9, 'accuracy': 0.9}, 'r45of': {'n': 9, 'issued': 7, 'L3plus': 6, 'correct': 7, 'transport': 6, 'specificity': 7, 'accuracy': 0.7777777777777778}, 'r60of': {'n': 8, 'issued': 7, 'L3plus': 5, 'correct': 6, 'transport': 5, 'specificity': 7, 'accuracy': 0.75}, 'ref': {'n': 29, 'issued': 23, 'L3plus': 12, 'correct': 19, 'transport': 17, 'specificity': 18, 'accuracy': 0.6551724137931034}, 'ren': {'n': 21, 'issued': 18, 'L3plus': 7, 'correct': 14, 'transport': 15, 'specificity': 9, 'accuracy': 0.6666666666666666}, 'rof': {'n': 5, 'issued': 2, 'L3plus': 1, 'correct': 4, 'transport': 1, 'specificity': 2, 'accuracy': 0.8}, 'ron': {'n': 11, 'issued': 6, 'L3plus': 5, 'correct': 4, 'transport': 5, 'specificity': 6, 'accuracy': 0.36363636363636365}}
- per-range diagnostics: {'0.1': {'n': 46, 'issued': 42, 'L3plus': 24, 'correct': 29, 'transport': 32, 'specificity': 33, 'accuracy': 0.6304347826086957}, '0.2': {'n': 25, 'issued': 18, 'L3plus': 9, 'correct': 18, 'transport': 15, 'specificity': 12, 'accuracy': 0.72}, '0.5': {'n': 5, 'issued': 1, 'L3plus': 1, 'correct': 0, 'transport': 1, 'specificity': 1, 'accuracy': 0.0}, '1.0': {'n': 24, 'issued': 15, 'L3plus': 10, 'correct': 21, 'transport': 10, 'specificity': 15, 'accuracy': 0.875}}
- per-laser: {'0-0.2': {'n': 76, 'issued': 61, 'L3plus': 34, 'correct': 47, 'transport': 48, 'specificity': 46, 'accuracy': 0.618421052631579}, '0-1': {'n': 24, 'issued': 15, 'L3plus': 10, 'correct': 21, 'transport': 10, 'specificity': 15, 'accuracy': 0.875}}
- old 2/2 held-out transport among issued: 0.5526; old L3+ (2/2) rate: 0.3000

## Fixed gate-blind policy (descriptive on val; no tuning)

- rule: `margin_top1_top2_before = p_(1)-p_(2) (binary |2p_1-1|)` if issued else `-inf`; rank desc, ties case_index asc
- K=ceil(0.25 n)=25; selected issued=25; unissued selected=0; hits=16; precision=0.6400; coverage=0.2500; all_K_issued=True
- descriptive criterion2 (all K issued and precision>=0.80): False

## Controls

- chance accuracy 0.50; val accuracy 0.6800
- label-permutation fit control: val accuracy 0.6000 (leakage_suspected_gt_0.75=False)
- donor-bank accuracy: {'overall': 0.675, 'by_class': {'0': 0.75, '1': 0.6}}
- random-policy top-25% control: {'n': 100, 'K': 25, 'B': 10000, 'seed': 2026122907, 'hits_over_K': {'mean': 0.439884, 'std': 0.08640269986522413, 'q025': 0.28, 'q50': 0.44, 'q975': 0.6, 'max': 0.76}, 'hits_counts': {'mean': 10.9971, 'max': 19}}
- random interval specificity (issued): {'n': 76, 'mean': 0.10342105263157894, 'max': 1.0, 'fraction_le_0.10': 0.8026315789473685}

## Timings (seconds)

- {'model_fit_s': 0.195, 'val_cards_s': 53.216, 'permutation_control_s': 0.212, 'total_s': 53.906}

## Blockers / not done / disclosure

- Protocol remains DRAFT; no human approval / FROZEN lock yet.
- No TEST record body was downloaded, parsed, or scored; TEST split {g2,g13,s15} remains unread and unburned.
- No git commit; no edits outside artifacts/external_tremordb_2026_12_26/.
- `.let`/`.rit` files decode cleanly as ASCII one-float-per-line; sample counts match file_description.txt for all 77 TRAIN records. Values are quantized (range-dependent resolution); per-record z-scoring removes gain, not quantisation/noise-floor differences.
- Per-record z-scoring discards absolute amplitude (dominant documented DBS effect), as pre-registered; acquisition range/laser settings are condition-confounded, so a PASS would be condition-state evidence only.
- Independent Reviewer and Hookkeeper sign-off, config lock, burn manifest/row, and one-shot TEST runner are not yet done.
