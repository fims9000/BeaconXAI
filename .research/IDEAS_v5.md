# IDEAS_v5 — Dreamer / Inventor (27 Dec 2026)

Proposal only; no other write.

## 0. Bottom line

arch4 fixed the broad bottleneck (dev 13-set: issued 69.5 vs 59.8, L3+^pool 43.0 vs 27.4, transport 71.3 vs 67.4, spec 90.2 vs 75.5, policy 59.0 vs 53.7). Criterion 1 is credible; the binding gap is **criterion 2**: among-issued base is 68.6% (PTB fold 10) / 59.5% (CinC), no admissible pre-edit feature reached the needed AUC (~0.71), and `flip_count` reaches 0.94 but *is* the gate. All five ideas are gate-blind: only pre-gate working votes (pool[:6]), support geometry, donor-record identity, or per-donor control rates; never pool[6:14], W, or L3+ labels.

## 1. Top five

### Rank 1 — Vote-excess selective score (WVS)

- **Hypothesis.** Among issued cards, selected-mask working vote (`vote_sel` 3–6), mean vote over the 25 audited candidates, and `n_vote_ge4` predict L3+^pool: 3/6 is a donor-pair accident, 5–6/6 broad class evidence.
- **Mechanism.** arch4 computes `vote_counts` then keeps only ≥3. Excess votes and pool consensus are pre-gate and donor-disjoint from the pooled gate; they can rank cards where flip_count is circular.
- **Prior gap.** Gate-blind/presearch audits used pre-edit features only; flip_count is gate evidence; reserve used pool[10:18]; NMS reordered masks.
- **Change.** In `arch4_wrapper.explain` keep `vote_by_mask` (from `wp`) and pair votes `qc`; store per-candidate `working_votes`; add case fields `vote_sel`, `vote_pool_mean`, `vote_pool_max`, `n_vote_ge4`, `vote_margin_mean`. `run_arch4.py` adds three vote features; policy = frozen logistic (≤3 features, nested record-grouped CV; unissued hard −inf, unit-tested). Selector, issuance, gates unchanged.
- **Rule (TRAIN/val).** GO if dev 13-set + HARTH val top-25% issued L3+^pool ≥0.78, ≥+15 pp over arch4 margin policy (0.590/0.520), cluster-bootstrap lower >0.65, ΔAUC over margin ≥0.05; KILL if Spearman(`vote_sel`, `flip_count`) >0.90 or ΔAUC <0.03.
- **Bench.** `artifacts/dev_bench_arch5_2026_12_27/`: frozen protocol, arch4 wrapper storing votes, rerun 13 datasets (~8 min) + HARTH val; no TEST.
- **Q1.** Construction-time panel-agreement selective signal; closes the "no admissible post-search gate-blind feature" gap (Q1_ANALYSIS_FAILURE §3).
- **Risks/prior.** Correlation with adjacent pooled donors; small-sample logistic; donor-sparse sets. **Prior 0.35 full PASS / 0.60 GO.**

### Rank 2 — Support-driven adaptive working panel

- **Hypothesis.** Fixed 6/3 is mis-sized (arch4 fallback on 317/1546 cards: TwoPatterns 47, Chlorine 56, SharePrice 139, SyntheticControl 75). An outcome-free ladder on eligible width `n_pool` — `panel = min(6, max(2, n_pool−8))`, `vote = max(2, ceil(panel/2))`, gate = next 8 eligible outside panel — raises issued/L3+ on sparse-donor sets without loosening the gate.
- **Mechanism.** arch4's 14-donor predicate is discontinuous; scaling panel to support keeps 8 disjoint gate donors (panel 4 → 2/4; panel 6 → 3/6).
- **Prior gap.** Fallback threshold fixed; arch2 reserve was far donors; no outcome consulted.
- **Change.** Replace `insufficient_support`/`support_needed` in `arch4_wrapper.explain` with the formula; `n_pool < 10` keeps the 2/2 baseline; pool = `select_pooled_heldout(...)` on remaining eligible; record `panel`, `vote` in `counts`; `working_panel="adaptive"`.
- **Rule.** GO if the four fallback datasets + HARTH val gain ≥+5 pp issued, no L3+^pool loss, and full-bench micro L3+ ≥ arch4; KILL otherwise.
- **Bench.** Same arch5 runner, config-only.
- **Q1.** Coverage robustness across donor-sparse domains.
- **Risks/prior.** More low-vote cards may hurt precision; <10 eligible donors stays limited. **Prior 0.25 / 0.45.**

### Rank 3 — Record-deduplicated, transfer-aware donor geometry

- **Hypothesis.** arch4 counts donor windows, not records: `pool[:6]` may repeat a record and the 8-donor gate enforces only ≥2 distinct records (Q1 review F2/F9). Requiring panel ≤1 donor/record and gate ≤1/record (8 distinct records) removes pseudo-replication and stabilises votes.
- **Mechanism.** Duplicate records inflate both vote and pooled flip count; record-stratified selection makes the 6/8 estimates closer to independent donors.
- **Prior gap.** arch2/arch4 changed panel size/fallback; none enforced record identity; no outcomes or extra data used.
- **Change.** In `arch4_wrapper.explain` build `work_ids` from first 6 eligible record-distinct donors and `held_ids` next 2; override pooled selection in `_audit_selected` to take first 8 record-distinct eligible outside panel; store record counts; fall back to Rank 2/current when records are insufficient.
- **Rule.** GO if dev L3+^pool ≥ arch4, spec|issued ≥0.90, top-25 CI not lower; KILL if issued drops >5 pp or L3+ >3 pp.
- **Bench.** arch5 runner (`donor_records` already stored).
- **Q1.** Validity against correlated-donor inference.
- **Risks/prior.** Lowers issuance on single-record-per-class data; gate still nearest-8, not population. **Prior 0.20 / 0.40.**

### Rank 4 — Specificity-aware per-donor control guard

- **Hypothesis.** The specificity gate uses `all` six working donors, so a mask can pass while flipping random intervals for 1–2 donors. Requiring worst-donor random-flip rate ≤0.10 at construction time raises spec|issued (arch4 90.2%) and L3+.
- **Mechanism.** `control_rates` collapses to an all-donor boolean; per-donor rates expose fragile masks. Used for issuance/ordering, not as a policy feature (avoids spec-label circularity).
- **Prior gap.** Old specificity was a 2-donor mean rate; no per-donor worst case; no threshold tuning.
- **Change.** In `_audit_selected.control_rates` return a per-donor rate matrix; add candidate fields `random_flip_rate_worst_donor`, `spec_robust_working = all(per_donor ≤ cfg.specificity_threshold)`; insert `spec_robust_working` before margin in `_select_candidate`; `specificity_calibrated` gates unchanged.
- **Rule.** GO if dev spec|issued ≥0.95, L3+^pool not lower, issued drop ≤5 pp; KILL otherwise.
- **Bench.** arch5 runner, one selector variant; ablate alone vs Rank 1.
- **Q1.** Per-donor control calibration as a robustness mechanism.
- **Risks/prior.** Over-strictness cuts issuance; interacts with noise ranking. **Prior 0.22 / 0.42.**

### Rank 5 — Leave-one-donor-out (jackknife) vote stability

- **Hypothesis.** A mask passing 3/6 may collapse when one donor is removed. From the same vote matrix compute `jk_min` (minimum leave-one-out votes over 6 five-donor subsets) and `jk_pass_frac` (fraction of subsets with ≥3/5).
- **Mechanism.** Donor-subset stability is distinct from raw vote count; it flags masks supported by exactly three donors.
- **Prior gap.** Not reserve/far donors, not NMS; only re-expresses the pre-gate vote matrix.
- **Change.** In `arch4_wrapper.explain` build the per-mask donor flip matrix from `wp`; store `jk_min`, `jk_pass_frac`; add to selector after `spec_robust_working` and to Rank-1 features; budget and gates unchanged.
- **Rule.** GO if incremental top-25 AUC over Rank 1 ≥0.03 and dev L3+^pool ≥ arch4+3 pp; KILL if redundant.
- **Bench.** arch5 runner.
- **Q1.** Donor-subset stability as a card-level reliability statistic.
- **Risks/prior.** Correlated with `vote_sel`; likely small increment. **Prior 0.18 / 0.38.**

## 2. Dataset

**Properties:** fresh and unburned (no official TEST opened); subject/record-disjoint, ≥30 subjects or ≥16 record-disjoint donors; ≥200 cards (≥480 for K≥120 power); strong local contiguous class contrast; accuracy ≥0.90 (issued/L3+ base must support 80% top-25); ≥6 distinct donor records per class; binary or fixed second-highest target; pre-declared channel.

**Leads (metadata unverified; Scout must verify license/size/fs/split before download):** MotionSense (24 subjects, 6 activities, 50 Hz phone accelerometer; subject-disjoint; HAR-family overlap with used HAR/287, disclose); KUHAR (18 subjects, 13 activities, 50 Hz wrist/chest accelerometer+gyro). Fallback: UCI 760 gait / UCI 278 EMG (small n, format blockers). Avoid: HARTH (val FAIL: L3+ 20.5%, issued 33.5%), UCI 481/tremordb/Daphnet/stress (val FAIL), burned sets.

## 3. Recommendation

**One executable step:** create `artifacts/dev_bench_arch5_2026_12_27/` (frozen `protocol.md`, no TEST), run the arch4 wrapper modified for Rank 1 (vote storage + 3-feature policy with hard −inf and issued-only ranking), Ranks 2–4 secondary, on the existing 13-set + HARTH val bench (~30 CPU-min). GO only if Rank 1 clears its rule in ≥2/3 arms; then Scout preflights MotionSense (primary) and KUHAR (backup) TRAIN-only, and one frozen TEST is opened under pooled v2 + issued-only K≥120 criterion 2. No re-scoring of burned tests; no submission/communication by agents.
