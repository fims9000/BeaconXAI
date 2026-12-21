# Multi-donor working-consensus BEACON search protocol (20 Dec 2026)

Status: exploratory development protocol, written before any model fitting or
card evaluation in this directory. Scope: official **TRAIN only**; no aeon
`split="test"` array is requested or loaded. A strict loader wrapper rejects
any split other than `"train"` before calling aeon, and the train-only loader
guard from `artifacts/competitor_baselines_2026_12_19/run_competitor_baselines.py`
is imported/active. No pre-existing file is modified; no commit/push; all new
files live under `artifacts/multidonor_consensus_2026_12_20/`. Environment:
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.

## Hypothesis

Current `BeaconExplainer` searches single-interval masks that flip the target
class on two working target donors (`pool[:2]`) and verifies transport on two
held-out target donors (`pool[2:4]`). Transport pass among issued cards is a
bottleneck (median 56.8% across clean blocks), which limits L3+ selective
precision. Hypothesis: requiring candidate masks to flip a **working consensus
of k=3 or k=4 target donors** before auditing top candidates will raise
transport pass and specificity/verification yield at some coverage/budget
cost. We test this as a new search mechanism under identical leak-free rules
and a hard per-case model-window budget, against the frozen k=2 baseline.

## Targeted datasets, models, configs

Chosen because they expose different failure modes in prior TRAIN-only
development blocks (disclosed; no TEST opened):

| tag | aeon name | model | config | T | K | prior role |
|---|---|---|---|---:|---:|---|
| MPAG | MiddlePhalanxOutlineAgeGroup | `extra_trees_current12` | `short7_b25` | 80 | 3 | positive clean case (prior best-target L3+ 32/60) |
| COMP-LR | Computers | `logreg_flat` | `mixed_b25` | 720 | 2 | strong validity, selective fail |
| COMP-MLP | Computers | `mlp_flat` | `mixed_b25` | 720 | 2 | strong validity, selective fail |
| PROX-ET | ProximalPhalanxTW | `extra_trees_current12` | `mixed_b25` | 80 | 6 | weak/near-miss, selective mixed |
| DPAG-ET | DistalPhalanxOutlineAgeGroup | `extra_trees_current12` | `short7_b25` | 80 | 3 | near-miss, L4+ weak |

Model factories are frozen from `artifacts/replication_candidate_2026_12_19/run_dev.py`:
- `extra_trees_current12`: `scripts.build_counterfactual_card.FeatureExtraTrees(300, base.SEED=20261219)`.
- `logreg_flat`: `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500, random_state=0), scale=True)`.
- `mlp_flat`: `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,), max_iter=80, early_stopping=True, random_state=0), scale=True)`.

Length configs:
- `short7_b25`: `(5, 7, 9, 12, 16, 20, 24)`.
- `mixed_b25`: union of short7 and adaptive fractions `(0.05, 0.08, 0.11,
  0.16, 0.22, 0.30)` of `T` rounded and clipped to `[2, floor(0.35*T)]`.
  Disclosed explicit prespecified rule: for `T=720`,
  `(5,7,9,12,16,20,24,36,58,79,115,158,216)`; for `T=80`,
  `(4,5,6,7,9,12,13,16,18,20,24)`.

## Splits, cases, leak-free target selection

- Seeds: `20262101..20262105` (same as prior clean TRAIN development blocks).
  Per seed: stratified 70/30 official TRAIN -> `tr`/`va`
  (`random_state=seed`); stratified 70/30 of `tr` -> disjoint `fit_idx`
  (model only) / `donor_idx` (BeaconExplainer donor bank/calibration only,
  never seen by fitted model) with `random_state=seed+1`.
- Cases: `scripts.run_counterfactual_card_audit._select_cases(va, y, K, limit=12)`
  -> 12 validation positions per seed; 60 cards per block at 5 seeds.
- **Fixed second-best target**: `pred = argmax probs_before`; target is the
  second-highest-probability alternative class from the same single
  `probs_before` prediction (ties by stable class order). This is leak-free
  (no held-out verification/donor/gate information) and is identical for all
  k on a given case. Explicitly documented choice permitted by the task
  (`selection="working"` leak-free rule; fixed second-best instead of
  `explain_best_target(selection="working")`). For binary Computers it is the
  only alternative target and therefore identical to the historical binary
  `explain_best_target(selection="working")` block; for multiclass datasets
  it avoids choosing among multiple alternative targets using working
  confidence W (which contains working gate proxies) and keeps a single
  per-case call budget. Caveat: multiclass numbers here are not directly
  identical to archived best-target blocks.
- Explainer config frozen: `BeaconConfig(lengths=config_lengths(T, config),
  budget=25, n_random=100, specificity_threshold=0.10, selector="ranked_cal",
  max_intervals=1, beam_width=15, max_changed_fraction=0.35, taper=2,
  noise_std_fraction=0.10, noise_repeats=5, delay_fraction=0.10,
  candidate_selection="length_balanced")`; per-case
  `config.seed = split_seed + validation_position`.
- Donor selection: `pool = ex._donor_indices(target, x)` exactly as
  `BeaconExplainer` (target-class predicted-correct donors if >=4 otherwise
  all target-class donors, sorted by Euclidean window distance, stable).
  Wrong-class groups `ex._wrong_groups(pred, target, x)` unchanged.

## Consensus-k mechanism (experimental prototype)

Hard rule: held-out transport donors are never used in search, candidate
ordering, target choice, specificity/noise/seam-working/delay controls, or
candidate selection. They are used only by the existing verification gates.

For consensus integer `k in {2,3,4}`:
1. **Donors**: `work_ids = pool[:k]`, `held_ids = pool[k:k+2]`. Require
   `len(pool) >= k+2`; otherwise refuse gracefully (`issued=false`,
   `failure_reason="insufficient_target_donors"`, record pool size). Held-out
   donors are strictly disjoint from working donors. Note: for k>2 this also
   changes which donor windows are held-out (pool[3:5] or pool[4:6] instead of
   pool[2:4]); this is recorded as a caveat.
2. **Candidate grid**: same single-interval mask grid from frozen lengths
   (`2 <= L <= max(2, floor(0.35*T))`), in config length order then start
   order.
3. **Sequential consensus search**: evaluate all grid masks on `work[0]`,
   keep masks predicted as target; then for each next `work[j]`, `j=1..k-1`,
   evaluate only survivors on `work[j]` and keep masks predicted as target.
   Result `working_success` = masks flipping **all k** working donors. For
   k=2 this is exactly the existing two-stage search.
4. **Working margins**: evaluate `working_success` on all k working donors;
   per-candidate margin = minimum target-vs-best-other margin across all k
   working donors (`min_target_margin_working`).
5. **Candidate ordering**: `candidate_selection="length_balanced"`:
   group `working_success` by interval length, sort within length by
   descending minimum working margin (stable mask index tie), round-robin
   across present lengths in config order; take up to `config.budget=25`
   masks (or fewer if the next mask's exact audit cost + 1 exceeds remaining
   budget). Only working-donor margins and interval geometry determine order.
6. **Verification gates / controls (consistent use of all k working donors)**:
   - working windows = all k `work_ids`;
   - transport: held-out `held_ids` (2 donors), requires both target;
   - working margins/minimality: all k working donors;
   - wrong-class controls: unchanged `wrong_groups` (2 donors per wrong class);
   - calibrated random same-geometry specificity controls (N=100 final + N=100
     ranking, exact existing RNG seeds `cfg.seed+1000+len(mask)` and
     `cfg.seed+7000+len(mask)`) and wrong-class specificity: evaluated on all
     k working donors; a random control counts as a flip only if **all k**
     working donors flip to target;
   - seam/range gate: `seam_pass` uses all k working + 2 held-out edits (same
     `_seam_range` definition as existing explainer, now with k+2 edits);
     `seam_working_pass` (used by selector/W) uses all k working edits only;
   - noise stability: 5 repeats, all k working donors must flip; noise stable
     if count >= 4;
   - delay unchanged: shifted source and shifted all k working donors; all k
     must flip; delay equivariance: shifted edits for all k working donors
     must flip (existing formula generalized from 2 to k);
   - `_select_candidate` (`ranked_cal`) and level/failure formulas unchanged;
     working confidence W formula unchanged in form, with its working-gate
     components computed over all k working donors.
   - For k=2 every step above reduces exactly to the existing
     `BeaconExplainer`/diverse-audit behavior (validated against archived
     binary Computers TRAIN blocks where target selection is identical).
7. **Raw flip / card output**: final `probs_after` evaluated on `work_ids[0]`
   splice (as existing); card fields/levels/specificity/audit summaries follow
   existing harness formulas.

## Budget cap and accounting

Hard budget cap per case (model input windows, including initial prediction,
search stages, working margins, shared audit/controls/noise/delay/equivariance,
and final `probs_after`), enforced by `CallBudget` + independent
`CountingModel` counter agreement:
- T<=100 configs (MPAG, PROX-ET, DPAG-ET): **8000 windows/case**.
- T=720 Computers mixed configs: **30000 windows/case**. Rationale frozen
  before screening: the baseline mask grid alone has 8618 masks and the
  historical full-grid length_balanced baseline averaged ~13.6k model calls
  per card (max ~23.9k); an 8000 cap would truncate the k=2 baseline before
  search and break paired comparability. The same cap is used for k=2/3/4
  within each config; actual calls/time are reported.
Budget handling mirrors the frozen harness: reserve `AUDIT_RESERVE=550`
before truncating the grid or a search stage; if a stage would exceed
remaining budget minus reserve, truncate the surviving mask list (recorded in
notes); after margins, admit candidate masks in policy order only if
`exact_audit_call_cost_k(ex, chosen+[mask], wrong_groups, k) + 1 <=
budget.remaining`; record skipped counts/truncations. Audit cost formula is
generalized exactly for k working donors (`controls*k`, working margin*k,
noise repeats*k, delay unchanged*k, delay equivariance*n_cand*k, minimality
*k, held-out 2, wrong-class donors unchanged). If no candidate fits, refuse
`insufficient_budget_for_audit`.

## Screening and finalization rule

- **Screen**: split seed `20262101` only (12 cases x 5 combos = 60 paired
  cases per k), k=2/3/4; output `screening_report.json`. Check budget,
  donor sufficiency, control equality of k=2 on binary Computers blocks, and
  basic L3+/L4+/transport/selective behavior.
- Before the final 5-seed run, write Amendment A1 in this protocol recording
  screening numbers and which k(s)>=3 are carried forward. A k is considered
  promising if on screening it does not collapse coverage (issued or audited
  cards) and improves or matches baseline k=2 on at least one of L3+ count,
  L4+ count, transport pass among issued, or SC6-like top-25% selective
  precision. At least the best-screened k>=3 (if any shows signal) will be
  carried; if none shows signal, record negative result from screen and carry
  the best k>=3 for the full 60-card paired characterization. Screening seed
  `20262101` is included in the final 5 seeds for consistency with prior
  protocols, and per-seed results are reported separately; screening
  disclosure is explicit. No held-out-gate tuning of mechanism parameters:
  k is fixed to {2,3,4}; nothing else is tuned.
- **Final 5-seed run**: seeds `20262101..20262105`, 12 cases/split, 5 combos
  (300 paired cases per k), k=2 baseline + carried k(s); output `report.json`
  (rows, summaries, paired comparisons, per-combo/per-seed, selective
  metrics, diagnostics) and `summary.md`.

## Metrics and honest reporting

Per method k and pooled/per combo: n pairs, issued count/rate, raw flip
count/rate, L3+ (`issued & transport_pass & specificity_calibrated`), L4+
(`strong_except_delay`), L5+ (`strong_with_delay`), level counts, failure
reasons, gate pass rates among issued (transport, specificity, minimal, seam,
noise, delay unchanged; wrong-class any; random flip rate), sparsity/proximity
medians, model calls (mean/median/max, search/audit split), wall seconds,
donor-pool/insufficient-donor diagnostics, search survivor counts and audited
candidate counts/budget skips.

Selective metrics per method and per combo:
- `W` among issued: AP for L3+/L4+, thresholds W>=0.5/0.75/1.0
  (coverage/precision for L3+/L4+), pooled top-25% by W (k=ceil(0.25*n))
  precision L3+/L4+.
- **SC6-like**: exact 6 working-only features `p_target_after`,
  `margin_top1_top2_after`, `interval_len_frac`, `dist_work_ratio_bank`,
  `donor_p_target_work_mean`, `target_pool_frac_correct` (computed on all k
  working donors for working-donor distance/prob features; card `probs_after`
  from work_ids[0] as stored), equal-weight oriented empirical-CDF rank
  average `SC6_rankavg` cross-fitted with leave-one-seed-out (LOSO) and
  window-grouped (WG) GroupKFold, evaluated by top-25%-pooled precision at
  coverage 25% for L3+/L4+ (and seed-stratified top-25% as secondary), with
  pass = precision>=0.80 and coverage>=0.25 per block. Cross-fit uses only
  training-fold issued cards for ECDF percentiles; unissued score -inf.
- Paired comparisons on identical cases: k>=3 vs k=2 overall/per combo/per
  seed with discordant ref-only/method-only counts for issued, raw flip, L3+,
  L4+, L5+, transport-pass among commonly issued, plus exact McNemar p
  (descriptive only). Calls/time ratio vs k=2.

Honesty: exploratory reused official-TRAIN splits; no confirmatory
significance claim; Wilson intervals marginal; target fixed second-best
(not best-target); k changes held-out donor slice as well as working count;
small per-combo n=60; if consensus does not consistently improve transport/
L3+/L4+ and selective precision relative to k=2 under the same budget, record
a negative result and explain why (coverage loss, donor insufficiency, budget
truncation, stricter control/noise gates, unchanged transport, etc.).

## Outputs

All under `artifacts/multidonor_consensus_2026_12_20/`: `protocol.md`,
`run_multidonor_consensus.py` (prototype), optional helper/summary scripts,
`screening_report.json`, `report.json`, `summary.md`, `algorithm_spec.md` (if
appropriate / negative-result notes).

## Amendment A1 (post-screening, before final 5-seed run)

Screening ran split seed `20262101` only: 5 combos x 12 cases = 60 paired
cases per k (180 rows), `screening_report.json`, 132.9 s wall. All rows within
budget, independent counters agreed, loader guard self-test passed (own
wrapper and active aeon monkeypatch both rejected `split="test"`).
No search-stage or grid truncation occurred. Binary Computers k=2 validation
against archived `artifacts/replication_candidate_2026_12_19/features/`
blocks: 24/24 rows checked across logreg/MLP; issued, level, failure_reason,
gates, working_confidence (baseline_W), predicted/target class,
target_probability_after, and candidate counts matched exactly; model_calls
delta was `-1` on all 24 rows (expected: fixed-target path omits
`explain_best_target`'s extra pre-explain `probs_before` call); the only
reported differences were `target_probability_before` absent on our refusal
cards (4 rows), not stored by the prototype.

Screening pooled results (60 cases per k):

| k | issued | raw | L3+ | L4+ | L5+ | transport/issued | specificity/issued | noise/issued | delay/issued | mean calls | max calls | mean s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 45 | 45 | 27 | 13 | 8 | 0.711 | 0.889 | 0.556 | 0.400 | 6249 | 18019 | 0.676 |
| 3 | 40 | 40 | 27 | 15 | 8 | 0.775 | 0.900 | 0.550 | 0.350 | 6743 | 20111 | 0.602 |
| 4 | 37 | 37 | 27 | 15 | 6 | 0.838 | 0.892 | 0.595 | 0.351 | 7374 | 23546 | 0.610 |

Selective screen (L3+): W>=1 precision@coverage: k2 0.619@0.350, k3
0.789@0.317, k4 0.789@0.317. W top-25% pooled: k2 10/15=0.667, k3 12/15=0.800,
k4 13/15=0.867. SC6_rankavg cross-fitted top-25% pooled: LOSO/WG k2
0.800/0.733, k3 0.933/0.933, k4 0.933/0.933. Paired vs k2 (screen only):
k3 L3 27->27 (4/4; p=1.0), L4 13->15 (1/3; p=0.625), issued 45->40 (5/0;
p=0.0625); k4 L3 27->27 (5/5), L4 13->15 (2/4; p=0.687), L5 8->6 (3/1),
issued 45->37 (8/0; p=0.0078). Donor-insufficient refusals: k2 2/60, k3
10/60, k4 14/60 (concentrated in 6-class ProximalPhalanxTW where the fixed
second-best target's correct-donor pool had only 3-4 windows). Budget-skipped
audit candidates: k2 0, k3 0, k4 24 (one ProximalPhalanxTW case audited 19/25
under the 8000 cap).

Pre-specification decision: **carry both k=3 and k=4** into the final 5-seed
comparison alongside k=2 baseline, because both meet the registered promising
criterion (no catastrophic coverage collapse; L4+ +2, transport pass among
issued +6.4/+12.7 pp, SC6_rankavg top-25% precision +13.3 pp, W top-25%
precision +13.3/+20.0 pp). Screening seed `20262101` remains in the final 5
seeds; per-seed and excluding-screen-seed summaries are reported so
screening-seed dependence is visible. No k or mechanism parameter is tuned
further.
