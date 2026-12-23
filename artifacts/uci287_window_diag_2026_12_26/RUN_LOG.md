# RUN_LOG — UCI 287 window-length diagnostic (TRAIN/val-only, 2026-12-26)

## Scope / guards
- Goal: test non-overlapping window length T=80 (A), T=160 (B), and optional
  T=208 on the same subject split fit {1,2,4,8,10,12}, donor {3,5,6,9},
  val {7,13}; TEST subjects {11,14,15} never opened/read (guarded via
  `uci287_io.read_member_guarded`; only stems in the 12 allowed subjects read).
- Reused `uci287_io.window_subject_csv` semantics parameterized by `t_len`
  (`_window_subject_csv_t` in the new script; frozen `uci287_io.py` untouched
  because it hard-codes a (104,3) shape check). Equivalence check at T=104 on
  subject 7: records, exclusions, y, and X exactly equal to frozen
  `window_subject_csv` (`np.array_equal`, max diff 0.0).
- Same caps/seeds per class: fit 800/class (1600), donor 300/class (600),
  val 100/class (200), seeds `CAP_SEED_BASE` 2026122701/02/03 via
  `uci287_io.sample_cap`. Actual arm sizes can fall below caps when the
  window pool is short (reported below; T160 fit class0 pool 714 < 800).
- Model per T: ET `extra_trees_current12` (FeatureExtraTrees, 300 trees,
  seed 20261219, 36 window features via `time_series_window_features`),
  refit on that T's fit arm. Frozen T=104 model artifact not modified.
- BEACON config: config C knobs (`max_changed_fraction=0.50`, `budget=40`,
  `n_random=100`, `specificity_threshold=0.10`, `taper=2`, noise 0.10x5,
  delay 0.10, `max_intervals=1`, `beam_width=15`, `selector=ranked_cal`,
  `candidate_selection=length_balanced`, `min_mask_fraction=0.0`) with
  T-scaled lengths; target = `1 - pred`; per-case seed = `2026122706 + ci`.
- No `explainer.py` edits; no frozen artifacts/.research edits; no aeon; no
  commit; writes confined to `artifacts/uci287_window_diag_2026_12_26/`.
  Temporary worker payloads (inside this dir) were deleted after each variant.

## Environment
- `.venv`; Python 3.11.15; numpy 2.3.5; scikit-learn 1.8.0; scipy 1.17.1.
- Zip SHA-256 verified = `0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed`.
- Val subject windows all 200 unless noted; TEST read list `[]` in results.

## Exact commands
```
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  artifacts/uci287_window_diag_2026_12_26/run_window_diag.py \
  --variants T80,T160,T208 --workers 8
```
Total wall time 30.02s (per variant: T80 7.45s, T160 10.35s, T208 9.65s
card time; window load ~0.5s each; fit ~0.2-0.3s each). An earlier T208-only
run overwrote `results.json`; the full three-variant command above was re-run
as the authoritative artifact.

## Variants and results (all TRAIN/val; TEST unread)

| variant | T | windows fit/donor/val | val acc | issued | L3+ | L4+ | L5+ | transport/issued | spec/issued |
|---|---|---|---|---|---|---|---|---|---|
| ref C | 104 | 1600/600/200 | 0.830 | 126/200 (0.630) | 49 (0.245) | 31 | 13 | 63/126 (0.500) | 111/126 (0.881) |
| A: T80 | 80 | 1600/600/200 | 0.795 | 134/200 (0.670) | 56 (0.280) | 29 | 5 | 68/134 (0.507) | 121/134 (0.903) |
| B: T160 | 160 | 1514/600/200 | 0.780 | 117/200 (0.585) | 40 (0.200) | 28 | 8 | 59/117 (0.504) | 94/117 (0.803) |
| T208 (explor.) | 208 | 1249/546/187 | 0.829 | 105/187 (0.561) | 22 (0.118) | 13 | 3 | 34/105 (0.324) | 82/105 (0.781) |

Lengths:
- A: (4,5,6,7,9,12,13,16,20,24,30,40), effective max_len 40.
- B: (5,7,9,12,16,20,24,30,40,52,64,80), effective max_len 80.
- T208: (10,14,18,24,32,40,48,60,72,88,104), effective max_len 104.

Arm pool caveats: T160 fit class0 pool 714 < cap 800 (fit 714+800=1514);
donor 600 (pool 321/632); val 200 (pool 113/277). T208 pools are short:
fit 547/702 (1249), donor 246/485 -> 546, val 87/212 -> 187 (87<100), so
T208 is exploratory and not cap-matched. T80 pools fully satisfy caps.

Failure reasons (counts over all cases):
- A/T80: nwi 66, transport_failed 66, noise_failed 27, delay_failed 24,
  non_specific 12, full_verified 5.
- B/T160: nwi 83, transport_failed 58, delay_failed 20, non_specific 19,
  noise_failed 12, full_verified 8.
- T208: nwi 82, transport_failed 71, non_specific 12, delay_failed 10,
  noise_failed 9, full_verified 3.
- Ref C/T104: nwi 74, transport_failed 63, delay_failed 18, noise_failed 18,
  non_specific 14, full_verified 13.

Mask lengths (all issued intervals, selected):
- A/T80: 4:6, 5:2, 6:2, 7:12, 9:11, 12:5, 13:5, 16:10, 20:18, 24:15, 30:15, 40:33.
- B/T160: 5:4, 7:9, 9:6, 12:4, 16:9, 20:10, 24:10, 30:6, 40:10, 52:16, 64:13, 80:20.
- T208: 14:2, 18:7, 24:6, 32:14, 40:14, 48:10, 60:10, 72:6, 88:13, 104:23.

Details/proportions:
- A/T80: val acc per class 0.78/0.81; donor acc 0.868; spec Wilson 95% CI
  [0.841, 0.942]; L3+ Wilson 95% CI [0.222, 0.346]; mean flip rate 0.098.
  Gate: issued pass, L3+ FAIL (0.280 < 0.35), transport pass (0.507),
  spec pass (0.903) -> **FAIL**.
- B/T160: val acc per class 0.76/0.80; donor acc 0.855; spec CI [0.722, 0.865];
  L3+ CI [0.150, 0.261]; mean flip rate 0.146. Gate: issued pass, L3+ FAIL
  (0.200 < 0.35), transport pass (0.504), spec FAIL (0.803 < 0.85) -> **FAIL**.
- T208: val acc per class 0.747/0.900; donor acc 0.881; spec CI [0.693, 0.849];
  L3+ CI [0.079, 0.172]. Gate: issued pass (0.561), L3+ FAIL (0.118),
  transport FAIL (0.324), spec FAIL (0.781) -> **FAIL** (also cap-short).
- Reference C/T104: L3+ rate 0.245, transport 0.500, spec 0.881 -> FAIL on L3+.

Subject breakdown (issued / L3+ / transport / spec):
- T80: s7 72/32/35/68 (n=109), s13 62/24/33/53 (n=91).
- T160: s7 59/23/30/48 (n=117), s13 58/17/29/46 (n=83).
- T208: s7 49/10/14/40 (n=105), s13 56/12/20/42 (n=82).

## Verdict
Honest negative. T=80 (A) slightly raises issuance (0.67), L3+ (0.280 vs
0.245), transport (0.507) and specificity (0.903) over T=104 config C but
stays far below the L3+ >= 0.35 stage-gate. T=160 (B) degrades issuance,
L3+, and specificity (0.803); T=208 is worse and cap-short. No variant
clears the stage-gate; no new frozen protocol candidate. TEST remains
unread/burned=0. If any follow-up, the bottleneck is not window length:
`no_working_interval` (66-83/200) and `transport_failed` (58-71 issued)
dominate; base models' val accuracy also drops at T=80/160 (0.795/0.780 vs
0.830).

## Artifacts (this dir only)
- `run_window_diag.py` — SHA-256 `0fd3a489bbb74c88c6c950016d23ed3c3bf0cd40b22e32cb9dc2bc10fc9a1351`
- `results.json` — per-variant metrics, train/arm metadata, stage-gate,
  per-case compact rows, data/subject guards, lengths/mask counts;
  SHA-256 `6c043292bd5b342dea38e5eae8c7fd2d5d18ed62b7973f88e7ba5beba0909a28`
- `RUN_LOG.md` — this file.
