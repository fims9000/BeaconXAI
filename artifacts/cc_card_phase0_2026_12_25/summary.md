# CC-CARD Phase 0 — TRAIN-only record-disjoint MIT-BIH DS1 (N vs V)

Status: **COMPLETED**  |  Verdict: **KILL**

## Scope and guards
- Protocol SHA-256: `989829e53ab243f7b7592c7a507e60d3e3ca26a4fa4f48383b030251703f3df2`
- Official TEST/DS2 arrays read: `False`
- DS2 files read: `False`
- aeon imported: `False`
- Implementation: `proposal_explainer.ProposalBeaconExplainer` (standalone; `beaconxai/explainer.py` unchanged; see IMPLEMENTATION_NOTE.md)
- Preprocessing check vs frozen DS1 npz: `{'checked': True, 'n_matched_windows': 1000, 'max_abs_diff': 0.0}`

## Record split (disjoint)
- fit (10): `[101, 109, 112, 115, 116, 122, 124, 208, 220, 223]`
- donor (5): `[106, 118, 203, 207, 209]`
- val (7): `[108, 114, 119, 201, 205, 215, 230]`
- overlap checks: `{'fit_donor': [], 'fit_val': [], 'donor_val': [], 'fit_equals_declared': True, 'donor_equals_declared': True, 'val_equals_declared': True}`

Counts:
- fit: 1094 windows ({'N': 600, 'V': 494})
- donor: 817 windows ({'N': 500, 'V': 317})
- val: 258 windows ({'N': 140, 'V': 118})

## Model (logreg_flat, binary N=0 vs V=1)
- fit accuracy: 0.9936
- donor accuracy: 0.6793
- **val accuracy: 0.8256** (gate ≥ 0.7): `True`

## CC-CARD proposal (D(a,L) on fit windows only)
- grid lengths: `[13, 26, 39, 52, 78]`
- K requested / used: 20 / 20
- NMS overlap fraction: 0.5
- intervals: `[{'a': 97, 'b': 110, 'L': 13, 'D': 0.8488232752109367}, {'a': 104, 'b': 117, 'L': 13, 'D': 0.8298320957822957}, {'a': 124, 'b': 137, 'L': 13, 'D': 0.6736497213194351}, {'a': 90, 'b': 103, 'L': 13, 'D': 0.6621806357837938}, {'a': 111, 'b': 124, 'L': 13, 'D': 0.5427026241332212}, {'a': 138, 'b': 151, 'L': 13, 'D': 0.3096077772211392}, {'a': 190, 'b': 203, 'L': 13, 'D': 0.30382261263914756}, {'a': 228, 'b': 241, 'L': 13, 'D': 0.30004803245067907}, {'a': 183, 'b': 196, 'L': 13, 'D': 0.28186480010083603}, {'a': 197, 'b': 210, 'L': 13, 'D': 0.27321773206100497}, {'a': 70, 'b': 83, 'L': 13, 'D': 0.27157780361551265}, {'a': 235, 'b': 248, 'L': 13, 'D': 0.25380988381524594}, {'a': 176, 'b': 189, 'L': 13, 'D': 0.24262259054306773}, {'a': 221, 'b': 234, 'L': 13, 'D': 0.2255658390183483}, {'a': 169, 'b': 182, 'L': 13, 'D': 0.20767312749018713}, {'a': 145, 'b': 158, 'L': 13, 'D': 0.20670121739276406}, {'a': 162, 'b': 175, 'L': 13, 'D': 0.19032202688697406}, {'a': 204, 'b': 217, 'L': 13, 'D': 0.1751049600233414}, {'a': 83, 'b': 96, 'L': 13, 'D': 0.1713634642616882}, {'a': 63, 'b': 76, 'L': 13, 'D': 0.16978819916361723}]`

## Results (val windows, same split/model/donor bank/gates)

| arm | issued | transport among issued | L3+ rate | L4+ | L5+ |
|---|---:|---:|---:|---:|---:|
| baseline | 171/258 (0.663) | 83/171 (0.4853801169590643) | 81/258 (0.314) | 24 | 15 |
| CC-CARD | 44/258 (0.171) | 32/44 (0.7272727272727273) | 13/258 (0.050) | 5 | 1 |

Cluster bootstrap (records resampled, 10k reps):
- Δtransport (CC − baseline): point `0.241892610313663`, 95% CI `[-0.0693602693602694, 0.42967356188822986]`
- ΔL3+ (CC − baseline): point `-0.26356589147286824`, 95% CI `[-0.32170542635658916, -0.2062780269058296]`
- Exact paired McNemar L3+: cc_only=7, baseline_only=75, p=1.7292396771428031e-15
- Secondary D AUROC for L3+: baseline=0.501920438957476, cc_card=0.652605459057072

Per-record:
| record | n | L3 base | L3 CC | ΔL3 | transport base | transport CC |
|---:|---:|---:|---:|---:|---:|---:|
| 108 | 37 | 0.378 | 0.054 | -0.324 | 0.6666666666666666 | 0.5 |
| 114 | 40 | 0.450 | 0.050 | -0.400 | 0.8571428571428571 | 1.0 |
| 119 | 40 | 0.400 | 0.150 | -0.250 | 0.425 | 0.95 |
| 201 | 40 | 0.275 | 0.050 | -0.225 | 0.44 | 0.4 |
| 205 | 40 | 0.275 | 0.000 | -0.275 | 0.39285714285714285 | 0.4 |
| 215 | 40 | 0.175 | 0.025 | -0.150 | 0.38095238095238093 | 0.7142857142857143 |
| 230 | 21 | 0.190 | 0.000 | -0.190 | 0.26666666666666666 | 0.0 |

Failure reasons:
- baseline: `{'delay_failed': 9, 'full_verified': 15, 'no_working_interval': 87, 'noise_failed': 42, 'non_specific': 2, 'seam_failed': 15, 'transport_failed': 88}`
- CC-CARD: `{'delay_failed': 4, 'full_verified': 1, 'no_working_interval': 214, 'noise_failed': 5, 'non_specific': 19, 'seam_failed': 3, 'transport_failed': 12}`

## Verdict
**KILL** — CC issued coverage 0.17054263565891473 < 0.5*base 0.6627906976744186; transport diff=0.241892610313663 CI=(-0.0693602693602694,0.42967356188822986) bar=False (>=+0.15 & CI_low>0); L3+ diff=-0.26356589147286824 CI=(-0.32170542635658916,-0.2062780269058296) bar=False (>=+0.10 & CI_low>0)

Phase 0 diagnostic on 7 val records; record-clustered CI with few clusters is wide and must be read as exploratory, not confirmatory.
