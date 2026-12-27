# Reviewer audit: Sleep-EDF protocol (2026-12-27)

Target: `artifacts/external_sleepedf_protocol_2026_12_27/PROTOCOL_DRAFT.md` (read-only; no edits, no downloads).
Verdict: **not lock-ready** at audit time; TSV sums/SHA match, 40 distinct subjects, no burn row, honest prior.

## P0 raised and disposition (amended 2026-12-27, pre-TEST, no label access)
1. Lock-before-download contradiction (L36-41 vs L147/250) -> split into `PREFLIGHT_LOCK.json` (before preflight bytes) and final `LOCK_MANIFEST.json` (before TEST) + `PROTOCOL_AMENDMENTS.md`; burn manifest only after G1-G5 PASS.
2. Fallback/shortage wrapper RuntimeError -> protocol now requires catch -> `issued=false` in n, extends fallback to distinct-record `pool[wpn:]`, guard-test.
3. Sampling algorithm undefined -> exact sorted + one `default_rng(seed).permutation` + round-robin per-record-cap algorithm locked; small-n binomial note added (n<44 or n=45 at exactly 30% cannot reach p<0.05).
4. "Absolute validity" anti-conservative with 6 clusters -> Criterion 1 relabelled **nominal epoch-level**; cluster-robust reading requires >=3/6 subjects with a hit and no subject >50% of hits, reported both.

## P1/P2 raised and disposition
- PSG/hyp start alignment within 1 s, Decimal onset rounding, EDF+D/non-16-bit STOP, overlap exclusion >0.5 s, bounds logged.
- Seam/delay (`pool[6:8]`/`pool[2:4]`) vs pooled (`pool[6:14]`/`pool[2:10]`) overlap declared inherited from frozen arch4, not independent; pooled uses `_donor_indices`.
- Policy score defined `p_top1-p_top2` (`>=0` asserted, NaN/negative -> issued=false), `hits >= ceil(0.8K)` and all K issued.
- Random control: all-val + issued-only; spectral STOP condition numeric; cluster bootstrap defined as 6 subject draws with replacement + replication of cases; balanced accuracy defined; guard self-test rejects arm/filename/SHA/URL.
- Remaining: worker must implement/verify amendments; human sign-off, Data Steward manifest hash rule, and PREFLIGHT/LOCK manifests still pending.
