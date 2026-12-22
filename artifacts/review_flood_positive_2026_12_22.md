# Independent read-only audit: FloodModeling1_disc SC6 one-shot TEST (22 Dec 2026)

Verdict: **PASS** for the confirmatory result and both frozen co-primary criteria.
No result-changing or protocol-integrity failure found. Non-blocking errata /
disclosure addendum items are listed below (protocol comparator arithmetic,
class-balanced sample composition, report-level disclosure, extra-seed
provenance). No aeon data (TRAIN or TEST) was loaded during this audit; the
only file written is this review.

## Evidence verified

### 1. Hashes, chronology, frozen-before-TEST, preflight, source/reference match
- Working-tree hashes match protocol/report constants exactly:
  - protocol `930ad4abe5cd0320d416b4039183f4040c512e1587d0f889518d7d688c538b80`
  - script `e78aaf4fc54dabcb2aa05e58894b9717de4cf91fb03f664ab13e8f68e85b781a`
  - reference `c85eb73c005bc85a1e637fc70a18c21983f100203facc4ecd6f44255f6a948e0`
  - source features `50db519e...` (primary), `0121dbb7...` (20262106 set), `23fcbdb2...` (20262111 set).
  - `report.json:4,6,10,15,19,23`; protocol `:60-64,104`; script `:34-56`.
- `git show c2615a1:<file>` reproduces the protocol, script, reference, and all
  three source feature hashes (`git_head_before_test` = `c2615a1a621d...`,
  `report.json:30`). `a9ff13a` changes only `report.json` and the burn row;
  protocol/script/reference were not modified after freeze.
- Chronology: commit `c2615a1` committer time 20:23:19 +0300 (17:23:19 UTC);
  `run_started_utc` 17:23:21, `test_opened_utc` 17:23:30, finished 17:24:30
  (`report.json:238,15647-15649`): plausible 11 s commit-to-open gap, 69 s run.
  Script enforces FROZEN marker, output dir empty, reference/source hashes,
  burn-log absence, and clean `git status` before loading TEST (`script:687-718`).
- Preflight: 12 selected validation rows, 0 mismatches, val acc 0.950704,
  donor acc 0.868687, guard calls only `train` (`report.json:201-237`;
  protocol `:97-104`). Semantics match primary dev seed 20262101.
- Independent recomputation from all three TRAIN-only dev files: 162 issued
  rows = 53+53+56; all six sorted reference arrays match exactly; 82 L3, 76 L4,
  12 L5, matching protocol `:23-24` and summary `:62-70`.

### 2. Leakage / unburned dataset / TRAIN-only
- `FloodModeling1_disc` was unburned at freeze: `audit_108.json` row has
  `in_test_usage_audit:false`, `in_burned_tests_md:false`,
  `pre_existing_hit_lines:0`; in `remaining_unburned.json:28`; zero flood hits
  in `test_usage_audit_2026_12_22.md`; no flood row in `burned_tests.md` at
  `c2615a1`; repo-wide grep finds no prior FloodModeling use outside the new
  22 Dec artifacts/scripts.
- Family / discretized-variant disclosure: protocol `:9-16` explicitly states
  `FloodModeling1_disc` is a discretized FloodModeling variant and no
  FloodModeling dataset was previously used/burned. Adequate.
- All three dev feature files have `official_test_arrays_read:false`,
  `loader_rejects_non_train:true`, `target_selection:"working"`, TRAIN
  `n_train_official:471`, `class_counts_train:{0:344,1:127}`, seeds
  20262101-20262115; no TEST fields or labels. SC6 reference builder checks
  `official_test_arrays_read is False` and `target_selection=="working"` and
  pools issued rows only (`build_confirmatory_flood_sc6_reference.py:34-56`).
- Code path: `_load_official_train` rejects non-`train`; guarded loader blocks
  any split != train before the single intentional `_ORIG_LOAD_CLASSIFICATION`
  TEST open (`script:93-120,176-219,682-735`). Features use only working-donor
  splice (`explainer.py:907-911`) and TRAIN donor bank; no TEST labels enter
  model/explainer/SC6 reference.

### 3. Circularity disclosure
- Protocol `:31-38` explicitly discloses that SC6 uses post-edit /
  gate-conditioned features (`p_target_after`, `margin_top1_top2_after`,
  `interval_len_frac`), that `ranked_cal` maximizes the working audit-gate
  tuple, that "leak-free" means no TEST-label leakage / no tuning on TEST (not
  prospective pre-verification selection), and that criterion 2 is
  post-verification/gate-conditioned while criterion 1 is unaffected.
  Disclosure is adequate and unusually candid.
- Code confirms the mechanism: `_select_candidate` ranks candidates by
  `(specificity_calibrated_ranking, seam_working_pass, minimal,
  noise_ranking_both_flip, min_target_margin_working, -total_samples)`
  (`explainer.py:621-639`); selected-mask `p_target_after` / margin are
  computed on the working-donor splice. Among the 20 selected cards, feature
  means are much higher than all issued cards (e.g. `p_target_after` 0.981 vs
  0.888; `margin_top1_top2_after` 0.963 vs 0.777; `interval_len_frac` 0.060
  vs 0.114), confirming that SC6 partially re-encodes gate/verification
  success. Criterion 1 (`_evaluate` and `crit1`, `script:421-543,772-775`) is
  computed over all 80 cards with no SC6 input, so the protocol's statement
  that criterion 1 is unaffected is correct.
- Minor: `report.json` itself has no dedicated caveat field; only the protocol
  (`:31-38`) and the burn-row phrase "gate-conditioned composite selection
  caveat disclosed" (`burned_tests.md:20`) carry it. A reader of `report.json`
  alone sees "complete_confirmatory_one_shot" and `status` without the
  qualification. Recommend an addendum note rather than editing frozen hashes.

### 4. Report arithmetic (all recomputed exactly)
- n=80; 40 class0 / 40 class1 (`report.json:99-116,408-423`); issued 72
  (90.0%); L3+=48 (60.0%); L4+=46 (57.5%); L5+=13 (16.25%).
- Verification levels sum: 8+22+2+2+33+13=80; L3+ = levels 3/4/5 = 2+33+13=48;
  L4+ = 33+13=46; L5+=13. L3+ equals `issued & transport_pass &
  specificity_calibrated` on all 80 rows; L4/L5 match strong flags on all rows.
- Per-class sums: class0 n40 issued34 L3 14 L4 13 L5 10; class1 n40 issued38
  L3 34 L4 33 L5 3; totals 80/72/48/46/13 match `report.json:408-423`.
- Criterion 1: exact one-sided binomial p vs 0.20 = 5.8286e-15 (matches
  `report.json:254,280`); rate 0.60 >= 0.30. Wilson 95% [0.49045, 0.70038]
  matches independent calculation. p vs 0.30 = 2.6613e-08 correct.
- Criterion 2: recomputed SC6 percentiles/scores from frozen reference match
  all issued rows to 1e-12; top-20 score order (no ties) has set-equal
  `selected_case_indices` with 19 L3 hits = 0.950 precision; Wilson
  [0.76387, 0.99112] correct; coverage 20/80 = 0.25 >= 0.25; all selected are
  issued; unissued scores are -1. W baseline top20 L3 hits = 8/20 = 0.40
  matches `report.json:401-407`.
- Sampling: selected indices 80 unique, 40/40; report `test_class_counts`
  151/51 sums to `n_official_test` 202; selected per class caps min(40,count)
  consistent. Failure-reason counts and gate pass counts recomputed and match
  `report.json:302-318`.

## Findings (ordered by severity; none blocks the co-primary result)

1. **LOW — PV4 WG comparator still understated; W typo already corrected in Erratum 1**
   `artifacts/confirmatory_flood_sc6_test_protocol_2026-12-22.md:28` states
   "W 24/45, PV4 33/45". `flood_dev_policy_extra.json` (three sets, 15
   selected each) gives W L3+ = 9+9+9 = **27/45 = 60.0%** in both LOSO and WG
   (W L4+ = 24/45 explains the typo); `summary.md:69` has 27/45. The later
   `artifacts/confirmatory_flood_sc6_test_protocol_erratum_1_2026-12-22.md`
   (commit `86769b7`) already corrects W to 27/45 and keeps the frozen
   protocol byte-identical, so that item is resolved. However PV4 is still
   reported as 33/45 without mode: actual PV4 = **33/45 LOSO, 31/45 WG**
   (`summary.md:68` and the Russian doc repeat 33/45). H4 40/45 and shortest
   34/45 match. Comparators are descriptive only and do not enter TEST
   criteria/selection, so the result is unaffected.
   Fix: add PV4 WG = 31/45 to a short erratum/addendum note (do not edit the
   frozen protocol or hash-referenced report).

2. **LOW — SC6 top-25 class composition still undisclosed**
   Protocol `:80-84` pre-specifies 40/class; `report.json:113-116,408-423`
   discloses public TEST counts 151/51 and per-class outcomes. The Russian doc
   (`docs/beacon_2026/confirmatory_flood_sc6_test_ru.md:94`) now explicitly
   discloses "сильный дисбаланс TEST (151/51 → сэмплирование 40/40)" and the
   Wilson lower bound 76.4% < 80%. Still not stated: SC6 top-25 is **18/20
   class 1** (class1 L3+ 34/40=85%; class0 14/40=35%; selected class0 only 2
   cards, 1 L3 hit), so the 95% precision partly reflects class-1 enrichment
   rather than only gate-conditioned ranking. Headline 60% is also on the
   balanced 40/40 sample, not prevalence-weighted (~47.6% descriptive from
   per-class rates). The protocol's pre-specified balanced sampling is valid;
   this is an interpretation-disclosure gap.
   Fix: add the 18/20 class-1 composition and non-prevalence-weighted caveat
   to an addendum (do not alter frozen protocol/report hashes).

3. **LOW — extra-seed provenance / preflight coverage gap**
   The reference pools 162 issued rows from three files, but preflight
   replayed only 12 primary rows of seed 20262101 (`script:589-636`,
   protocol `:99-104`). The two additional 5-seed files
   (`..._120_s20262106.json`, `..._120_s20262111.json`) have no committed
   generator invocation (summary `:6-9` says "completed manually from saved
   TRAIN-only artifacts"), and their top-level `config` omits
   `taper`, `noise_std_fraction`, `noise_repeats`, `delay_fraction`,
   `per_case_seed`, and `explain_best_target_selection` present in the
   primary file. Their `official_test_arrays_read:false` metadata, hashes,
   row counts, and reference values are internally consistent, so no leakage
   is evidenced; exact reproduction of those 109 issued rows is not
   independently demonstrated.
   Fix: add a provenance note/script if available describing how the two
   extra seed files were produced from TRAIN-only artifacts; acknowledge
   preflight covers primary seed 20262101 only.

4. **LOW — protocol wording ambiguity on selected-index ordering**
   Protocol `:80-82` says "draw ... indices ... sort selected indices".
   Script sorts each class's draw then concatenates class blocks
   (`script:546-565`), so `selected_test_indices` in `report.json:118-199`
   is sorted within each 40-block but not globally; the block order defines
   `case_index` (`script:752-764`) and thus per-case seeds. An alternative
   global sort would shift case indices/seeds and is not what was run.
   Fix: clarify in an addendum that sorting is per-class within the loop and
   concatenation order defines case_index (implementation/report are
   mutually consistent).

## Strengths / residual risk

- Strongest parts: reproducible hashes at freeze commit; clean guard and
  preflight replay; exact reference reconstruction; fully correct report
  arithmetic and p/Wilson values; explicit protocol circularity/leak-free
  qualification; burn row and report preserve the gate-conditioned caveat.
- Not independently re-verified (by design, to avoid opening TEST): the
  seeded sampling indices against actual `y_test`, the public class counts
  151/51, and the card-level computations (would require loading official
  TEST/TRAIN). Relied on script logic + stored report for those; script logic
  for sampling/caps/criteria was reviewed and matches protocol.
- Post-audit commits (after the frozen result): `2ec20c0` adds
  `tests/test_confirmatory_flood_sc6_integrity.py`; `86769b7` adds Erratum 1
  and the Russian doc. They do not modify protocol/script/reference/report
  hashes (frozen artifacts remain byte-identical). Erratum 1's process notes
  (script does not auto-append burn row and does not hard-code protocol SHA)
  are accurate; report/commit chronology and preflight checks still support
  the frozen-before-TEST claim.
