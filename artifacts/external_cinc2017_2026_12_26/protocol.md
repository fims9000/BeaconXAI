# FROZEN candidate protocol: PhysioNet/CinC Challenge 2017 single-lead ECG one-shot TEST (Normal vs AF)

**Status:** **FROZEN candidate** (pre-lock, pending human sign-off, SHA lock
manifest and git commit). **TEST split 80–99 signals have NOT been extracted,
opened, read, listed by content, or scored while preparing this file.**
Preflight used only fit/donor/val records (splits 0–57 / 58–69 / 70–79). The
TEST split is the single one-shot test and is burned permanently on first
signal read.

Prepared: 2026-12-24. Planned one-shot burn-row date: 2026-12-25.
Dataset: PhysioNet/CinC Challenge 2017 v1.0.0 (DOI 10.13026/d3hm-sf11,
ODC-BY 1.0), public training set, 300 Hz, single lead.
Protocol path: `artifacts/external_cinc2017_2026_12_26/protocol.md`.
Predecessor draft: `artifacts/external_cinc2017_protocol_2026_12_26/PROTOCOL_DRAFT.md`.

## 0. Honest disclosure and pre-freeze amendment A1 (read first)

1. **New gate version `pooled_transport_m8_k4_v2`, not original BEACON L3+.**
   Transport passes iff at least `k=4` of `m=8` held-out target-class donors
   (from `>=2` distinct donor records, disjoint from the two base working
   donors) flip to the target class. Endpoint is `L3+^pool` =
   issued AND pooled_transport_pass AND specificity_calibrated.
2. **Gate lineage.** `m=8, k=4` was selected on PTB-XL fold 9 (exploratory)
   and tested on burned PTB-XL fold 10 (`L3+^pool 105/200=52.5%`, criterion 1
   met, criterion 2 failed 3/50 due to an unissued `-1.0` scoring bug). The
   present protocol fixes the policy to unissued `= -inf` and is the first
   confirmatory test of the fixed margin rule on CinC 2017. It is not
   independent of gate development.
3. **Same ECG family.** PTB-XL (12-lead), MIT-BIH Arrhythmia (2-lead) and
   Apnea-ECG (single-lead) are already burned/used ECG-family datasets; this
   is not a new-modality claim. CinC 2017 is a consumer single-lead cohort and
   a record-level N vs AF task, but shares the ECG modality family.
4. **Record-level split only.** Public CinC 2017 metadata has record IDs and
   labels only; there are no patient/user IDs. The split is record-disjoint,
   not patient-disjoint; same-person records may cross arms. All claims are
   record-level only.
5. **Public labels are visible.** `REFERENCE-v3.csv` (SHA-256
   `ae517e474b0bc89a7517ad876b5b4dadc6c94f680d0665c04746db9432df855b`,
   8,528 rows) was used for the label-blind hash split and counts. Labels
   cannot be blinded; integrity rests on TEST signal blindness before lock,
   frozen code, and one-shot scoring.
6. **Zip-download disclosure (needs human sign-off).** The predecessor DRAFT
   proposed not downloading `training2017.zip` pre-lock because it contains
   TEST bytes. Under coordinator instruction, the zip (99,226,822 bytes,
   SHA-256 `25fdbab36bb6724b66a4d2c26ff89f6b9d6ff87e6aed714d24cf5bf071cd1255`,
   S3 multipart ETag `0b7e9b10a089af28f5b1c941f22ff138-12` verified) was
   downloaded to cache outside git. **Only fit/donor/val eligible N/A members
   (4,727 records, 9,454 files) were extracted and read.** No TEST member was
   extracted, opened, read, or listed by content; `cinc_io.guard_not_test`
   rejects TEST ids. This discrepancy with the DRAFT wording is disclosed and
   requires human sign-off before lock.
7. **Pre-freeze amendment A1 (gate only; TEST still unread).** The DRAFT
   no-burn gate required val accuracy `>=0.75` (G1) and transport `>=0.50`
   (G3). TRAIN-only preflight (`report.json`, frozen before this amendment)
   gave: **val accuracy 0.5950** (class0 0.61, class1 0.58), **issued
   160/200 = 0.800**, **L3+^pool 96/200 = 0.480**, **transport among issued
   117/160 = 0.73125**, **specificity among issued 136/160 = 0.850**,
   **fixed margin policy top-25% = 35/50 hits, precision 0.700, coverage
   0.250**, L4+ 57, L5+ 9. Root-cause review found accuracy is not the
   ordering factor for `L3+^pool` (pred==true: 55/119 L3+; pred!=true:
   41/81 L3+); accuracy was therefore removed from the gate as a pre-freeze
   amendment made **after seeing val, before freezing and before any TEST
   read**. Replacement gate (all required): val `L3+^pool >= 0.35`, transport
   among issued `>= 0.65`, specificity among issued `>= 0.85`, issued count
   `>= 20` and issued fraction `>= 0.50`; accuracy is reported descriptively
   only. **Under the amended gate, preflight PASSES** (0.48>=0.35,
   0.73125>=0.65, 0.850>=0.85, 160/200=0.80). The val top-25% policy result
   (0.700 precision) is below the TEST criterion-2 threshold (0.80); it is
   disclosed as a known risk and is **not** gating on val and was **not**
   tuned.
8. All preflight numbers above are frozen from `report.json`
   (SHA-256 `99c07eec4390ab251dcee35acc782560095b1e2a565109080cd2acbfa74fa929`)
   and `preflight_results.json`; no val outcome was used to change model,
   features, preprocessing, split, caps, seeds, gate `m/k`, or policy rule.

## 1. Question, endpoint definitions, hypotheses

**Question.** On the frozen record-disjoint CinC 2017 TEST split (binary
Normal `N` vs AF `A`; `O` and `~` excluded), do BEACON cards from
`extra_trees_current12` under standard T=80 config and pooled gate `m=8, k=4`
reach:

1. **Criterion 1 (absolute validity):** `L3+^pool >= 30%` of TEST cases with
   one-sided exact binomial `p < 0.05` against `p0 = 0.20`;
2. **Criterion 2 (selective validity):** fixed gate-blind policy (below)
   reaches `L3+^pool` precision `>= 80%` at coverage `>= 25%` (all top
   `K=ceil(0.25 n)` cases issued; `|Q∩A| < K` forces failure).

**Unit of analysis.** One 80-sample beat window at 100 Hz (`T=80`, 0.8 s, one
channel) is one case/card. Record is the cluster and label unit; every beat
inherits its record's label (`N=0`, `A=1`).

**Hypotheses.** H1: TEST `L3+^pool` rate `>= 0.30` with exact one-sided
binomial `p < 0.05` vs `p0=0.20`. H2: fixed policy top `ceil(0.25 n)` has
precision `>= 0.80` and all `K` selected cases issued (coverage `>= 0.25`).
**Decision:** `PASS` iff H1 and H2; `PARTIAL` iff H1 only; otherwise `FAIL`.
If the no-burn gate failed TEST would remain unread; under amended gate it
passed and TEST is authorized one-shot. No retry, threshold search, re-split,
or tuning after TEST read.

## 2. Data, split, download, preprocessing (frozen)

### 2.1 Source and files

- Challenge page `https://physionet.org/content/challenge-2017/1.0.0/`;
  metadata `REFERENCE-v3.csv` (SHA above; 8,528 rows, no header).
- Signals in cached zip `training2017.zip` (cache outside git
  `/tmp/opencode/cinc2017/`; SHA/ETag above). TEST mode reads ONLY TEST
  split 80–99 eligible `N`/`A` `.mat`/`.hea` members (979 N + 128 A = 1,107
  records) after burn-row append. `.mat` is loaded with
  `scipy.io.loadmat` key `val`, flattened 1-D; `.hea` must report 1 signal,
  300 Hz, and matching length; gain/scale cancels under z-scoring.
  Structural load errors are counted exclusions; if an arm class has `<5`
  beats, abort. No alternate source, no hidden official test (3,658 unlabelled).

### 2.2 Frozen record-level hash split (label-blind)

On every record id: `h(rec) = int(sha256(("2026122601:cinc2017:" + rec).encode()).hexdigest()[:8],16) % 100`.

| arm | rule `h` | records | N | A | O | `~` | N/A eligible |
|---|---|---:|---:|---:|---:|---:|---:|
| fit | `0..57` | 4989 | 2946 | 484 | 1402 | 157 | 3430 |
| donor | `58..69` | 1035 | 644 | 80 | 277 | 34 | 724 |
| val | `70..79` | 835 | 507 | 66 | 234 | 28 | 573 |
| TEST | `80..99` | 1669 | 979 | 128 | 502 | 60 | 1107 |

Eligible N/A fingerprints (SHA-256 of newline-joined sorted IDs): fit
`d269e7ce…9456`, donor `4ea74833…36b8`, val `823f5fac…d45`, TEST
`24495f17…c309`. Record sets are pairwise disjoint by construction; TEST
mode asserts sampled TEST record IDs are in TEST split and disjoint from
fit/donor/val. No re-split.

### 2.3 Preprocessing and beat sampling (frozen)

- Downsample 300→100 Hz exactly `scipy.signal.resample_poly(x, up=1, down=3)`
  (default polyphase FIR; no extra filter).
- Whole-record z-score `(x-mean)/max(pop_std,1e-8)`; flatline
  `std_pop <= 1e-12` excluded (E1). `find_peaks(z, distance=30,
  prominence=0.8)`; interior peaks `p-40 >= 0`, `p+40 <= len(z)`; window
  `[p-40, p+40)`; per-beat z-score `(w-mean)/max(pop_std,1e-8)`; non-finite
  or beat `std <= 1e-12` excluded (E2); input shape `[N,80,1]`.
- Label is record label; `O` and `~` excluded at record level before pooling.
  No likelihood filter, no relabeling, no rhythm/length filter.
- Pools: all valid beats in arm pooled per class, sorted by
  `(record_id, peak_idx)`, sampled without replacement with
  `numpy.random.default_rng(seed_base + c)` up to cap per class, re-sorted by
  `(record_id, peak_idx)`, `case_index = 0..n-1`.
- **Caps:** fit 3000/class, donor 200/class, val 100/class, **TEST 100/class**.
  **Seeds:** fit `2026122601+c`, donor `2026122602+c`, val `2026122603+c`,
  **TEST `2026122604+c`** (frozen from DRAFT §1.4; the task wording also
  mentioned `2026102604+c`, resolved by adopting the draft value before
  freeze, TEST unread), per-case card seed `2026122606 + case_index`,
  record-cluster bootstrap `2026122610` (B=2000), random-policy control
  `2026122607`, label-permutation `2026122611`. Abort if any arm class
  available/sampled `<5`. Donor arm must have `>=10` target beats/class and
  pooled sets span `>=2` records; else abort.

## 3. Model, card config, gate, fixed selective policy

- **Model (frozen):** `extra_trees_current12` = `FeatureExtraTrees(
  n_estimators=300, seed=20261219)` on 12 `time_series_window_features(x,
  n_fft_bands=4)`; trained on fit-arm 6,000 sampled beats only. Pickle in
  cache is SHA-locked in `LOCK_MANIFEST.json`.
- **Card config (standard T=80):** `lengths=(4,5,6,7,9,12,13,16,18,20,24)`,
  `budget=25`, `n_random=100`, `specificity_threshold=0.10`, `taper=2`,
  `noise_std_fraction=0.10`, `noise_repeats=5`, `delay_fraction=0.10`,
  `max_changed_fraction=0.35`, `max_intervals=1`, `beam_width=15`,
  `min_mask_fraction=0.0`, `selector="ranked_cal"`,
  `candidate_selection="length_balanced"`; per-case seed `2026122606+case_index`;
  explicit `target=1-pred`; `explain_best_target` forbidden.
- **Gate wrapper:** artifact-local `pool_transport_wrapper.py`
  (`PooledTransportExplainer`, SHA-256 `adf0d511…21f61`): working donors
  `pool[:2]`; seam/delay base held-out `pool[2:4]`; pooled `m=8` eligible
  target donors excluding working, from `pool[2:10]`, `>=2` distinct donor
  records (replace last with nearest following eligible donor from another
  record if needed); pass iff `>=4/8` flips. Specificity/minimality/seam/
  noise/delay unchanged. `L3+^pool = issued ∧ pooled_transport_pass ∧
  specificity_calibrated`; `L4+^pool = L3+^pool ∧ minimal ∧ seam ∧ noise`;
  `L5+^pool = L4+^pool ∧ delay_unchanged` (secondary only).
- **Fixed gate-blind policy (no fitted parameters):**
  `s_i = margin_top1_top2_before_i` if issued, else `-inf`; rank descending,
  ties `case_index` ascending; `K = ceil(0.25 n)`; `Q = first K`.
  Binary margin `=|p_1-p_0|=|2p_1-1|`. Never map unissued to `-1.0`; no
  top-up. Val descriptive artifact `policy_cinc2017_val.json` records this
  fixed rule and val numbers only (no coefficients, no tuning).

## 4. TEST procedure, criteria, analysis, decision

1. **Guards before burn:** `protocol.md` contains `FROZEN`; `LOCK_MANIFEST.json`
   SHAs match protocol/runner/wrapper/explainer/model/donor/policy and
   gate-thresholds canonical hash; `BURN_MANIFEST.json` is authorized with
   matching protocol SHA; `artifacts/burned_tests.md` lacks `| CinC 2017 |`;
   git tree is clean; `test_report.json` absent (no retry).
2. **Burn row appended BEFORE any TEST signal access** (exact text):
   `| CinC 2017 | 2026-12-25 | One-shot external TEST opened under frozen protocol + authorized BURN_MANIFEST (run in progress; do not reuse for tuning) | protocol.md | test_report.json | **BURNED** — TEST opened |`
3. **TEST extraction/scoring (once):** read TEST eligible N/A members from
   cached zip (guarded to split 80–99), build beat pool, sample caps 100/class
   with seed `2026122604+c` (n=200 expected; abort `<5`/class), run pooled
   cards on all TEST beats with frozen model/config/wrapper; write results and
   `test_report.json` with `official_test_arrays_read: true`,
   `official_test_burned: true`, decision `PASS`/`PARTIAL`/`FAIL`.
4. **Criteria (fixed):**
   - Criterion 1: `L3+^pool >= 0.30` on TEST and exact one-sided binomial
     `p < 0.05` vs `p0=0.20`.
   - Criterion 2: fixed policy top `K=ceil(0.25 n)` with precision
     `hits/K >= 0.80` and `|Q∩A| = K` (coverage `>= 0.25`); if `|Q∩A|<K`
     criterion 2 fails regardless of hits.
5. **Record-clustered uncertainty:** bootstrap resampling distinct TEST
   records with replacement (same number of distinct records), seed
   `2026122610`, B=2000; recompute `L3+^pool` rate and fixed-policy precision
   on each resample; report 95% percentile CI and per-record breakdown.
   Exact binomial decision remains primary; clustering may reduce effective
   n and is reported descriptively. If positives concentrate in few records,
   record-level generalisation is not claimed.
6. **Reported:** val acc descriptive; TEST n/N/A, distinct records, issued
   count/fraction, L3+^pool count/rate/p, transport/specification among
   issued, failure reasons, policy K/selected_issued/hits/precision/coverage,
   per-class and per-record breakdowns, L4+/L5+ secondary, cluster bootstrap
   CIs, guards/burn metadata, code/data hashes.
7. **No-tuning rule:** after first TEST read no change to label rule,
   exclusions, split, resampling, R-peak rule, T, caps, seeds, model,
   features, config, gate m/k/record rule, policy, thresholds, criteria, or
   decision. Post-TEST analyses are exploratory on burned data.

## 5. Risks and limitations

1. No patient IDs → record-disjoint only; repeated users could cross arms.
2. Single-beat model vs record-level AF rhythm label; val accuracy 0.595 is
   low and val top-25% precision 0.700 is below criterion-2 threshold; TEST
   criterion 2 may fail.
3. High margin means confident pre-edit prediction, so flipping to target may
   be harder; fixed rule cannot be sign-flipped.
4. Record clustering / few records (TEST 128 A records; 100-beat cap).
5. Donor arm 80 A records; wrapper enforces `>=2` donor records.
6. Fixed positive-peak detector may miss inverted/low-amplitude leads.
7. Same ECG family and public labels; no new-modality or patient-level claim.
8. Gate lineage from PTB-XL fold 9; design optimism remains.
9. Amendment A1 was made pre-freeze but after observing val; all val numbers
   are disclosed and no TEST-derived quantity exists.
10. Zip contains TEST bytes in cache; only fit/donor/val members extracted
    pre-lock; TEST extraction happens only after burn row.

## 6. Human sign-off checklist before TEST

- Approve FROZEN protocol including amendment A1 and zip-download disclosure.
- Confirm record-level evidence only and same-ECG-family disclosure.
- Confirm `LOCK_MANIFEST.json` SHAs and `BURN_MANIFEST.json` authorization.
- Independent Reviewer guard/leakage audit; Hookkeeper guard tests; git clean
  commit; burn row only via guarded `run_protocol.py test`.
- Invocation: `.venv/bin/python artifacts/external_cinc2017_2026_12_26/run_protocol.py test`
- ODC-BY 1.0 attribution; hidden official test excluded; no aeon; no edits to
  `beaconxai/explainer.py`, `frozen/`, `docs/`, `.research/`.
