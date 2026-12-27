# Protocol amendments / interpretation log (TRAIN-only preflight)

Artifact: `artifacts/external_sleepedf_2026_12_27/` (no TEST access, no commit).
Protocol draft amended by reviewer after first draft; SHA-256 changed from
`0d28de4aa44031297f32c5e705647e0a6ee05c7a64a4dc2eec2571fad8abce09`
(original draft) to
`d6a99d4575bf8b8e6553e50df46011cbcda69bcd3241ca2424b453b299c3efdc`
(amended `PROTOCOL_DRAFT.md`, sections 2-5).  This preflight follows the amended
draft `d6a99d...` and `SELECTED_RECORDS.tsv` (`94768055...`) unchanged.

## A1. Hypnogram run-length decoding (documented deviation before any PSG parse)

The draft states: keep annotations `Sleep stage W/1/2/3/4/R` with duration
`30.0 s (tolerance 0.5 s)` and exclude non-30 s annotations.  Actual Sleep-EDF
Expanded hypnograms are EDF+ TAL run-length encodings: a stage annotation with
duration `30*k` s covers `k` consecutive 30 s epochs of that stage.  Metadata
inspection of the 34 allowed hypnograms (headers/TAL strings only, no PSG
signal read yet) found **all** stage annotations have durations that are exact
integer multiples of 30 s (1..579 epochs); `Movement time` / `Sleep stage ?`
are excluded by label as specified.  Literal exclusion of `k>1` TALs would
leave only isolated single-30 s runs: fit 202 Wake/880 Sleep, donor 59/203,
val 49/236 epochs - val cannot reach the protocol's 100/class (200 cases)
target, and >99% of each night is discarded.

Implementation: a kept stage TAL of duration `30*k` s is expanded into `k`
consecutive 30 s epochs at `onset + 30*j` (Decimal arithmetic,
`ROUND_HALF_EVEN`).  Each expanded epoch has per-epoch duration `duration/k`,
required to be `30.0 +/- 0.5 s`; TALs that fail (none observed for stage labels)
are counted and excluded.  Overlap rule (>0.5 s vs previously kept annotation,
kept in onset order) is applied to the annotation intervals before expansion.
This preserves the protocol's 30 s epoch/label rules, adds no signal
preprocessing or tuning, and is recorded in `report.json`.  No earlier val run
existed with a different parser; the preflight was not run before this
amendment.

## A2. Exact sampling algorithm (amended section 2)

Implemented verbatim: for each arm and class, eligible epochs sorted by
`(subject code, onset sample)`; fresh `numpy.random.default_rng(seed_arm)` with
fit `2026122801`, donor `2026122802`, val `2026122803`; one
`rng.permutation`; round-robin over records in first-shuffled-epoch appearance
order taking the next unused shuffled epoch while that record has
`< per_record_cap` taken (fit 100, donor 50, val 25) until the arm-class cap
(fit 800, donor 200, val 100) or exhaustion.  No additional RNG calls.  Cases
ordered after sampling by `(manifest arm order, subject code, onset sample)`,
`case_index = 0..n-1`.  Same seed is used for class 0 and class 1 of an arm
(one `default_rng(seed)` per arm/class as specified; no seed offsets).

## A3. TEST guard

Guard rejects (i) `arm == "TEST"`, (ii) TEST record code/subject, (iii) TEST
PSG/hypnogram filename, (iv) TEST SHA-256, plus URL basename guard before any
fetch.  Raw byte sizes are not unique across arms (e.g. 52,131,968 bytes occurs
for TEST SC410 and val SC441), so byte size is recorded as TEST guard evidence
but not used alone as a rejection key.  Guard self-test exercises all four
paths and records evidence in `report.json`/`RUN_LOG.md`.  Guard runs before
every fetch, cache verification and record read; only 34 pairs (68 files,
1,695,916,618 bytes) were ever downloaded/read.

## A4. Wrapper safety (amended section 3)

Frozen `arch4_wrapper.py` and `pool_transport_wrapper.py` are copied
byte-identical from `artifacts/dev_bench_arch4_2026_12_26/` (SHA-256
`4692b1a...` / `adf0d51...`).  In the runner:
- any exception from `explain` (including `select_pooled_heldout` RuntimeError)
  is caught, counted as `issued=false`, kept in denominator `n`, logged and
  classified (`pooled_donor_shortage` vs `wrapper_exception`); no retry/seed
  change;
- fallback held-out panel: working `pool[:2]`; if the contiguous slice
  `pool[2:4]` has <2 donors or <2 distinct donor records, it is extended by
  searching all remaining donors `pool[2:]` for the nearest different-record
  donor, keeping 2 donors from >=2 distinct subjects; if the remaining pool
  still has <2 distinct records or <2 working donors, the card is returned as
  shortage with `issued=false` before search (never an uncaught exception);
- guard-tested with synthetic donor banks and a raising-wrapper stub; evidence
  in `report.json`.

## A5. Policy score and criterion 2

`margin_before` = sorted pre-edit probability difference `p_top1 - p_top2`;
asserted finite and `>= 0` for issued binary cases (violation -> card-level
stop, `issued=false`, counted).  Unissued score `-inf`. Rank descending, tie by
`case_index` ascending, `K = ceil(0.25 n)`; criterion 2 descriptive pass uses
`hits >= ceil(0.8*K)` and all K issued.

## A6. Controls (amended section 5.1)

- Random top-25% control: 10,000 draws, `K = ceil(0.25 n)`, seed `2026122807`,
  same RNG for (a) all val cases then (b) issued val cases only; reports
  hit-rate mean/p95/p99 and count of draws with all K issued.
- Spectral stop condition uses the amended rule: STOP only if
  `median Sleep delta < median Wake delta AND median Sleep theta < median Wake
  theta` (both reversed); alpha direction reported too.
- Balanced accuracy = mean of per-true-class accuracies (val target
  100 Wake / 100 Sleep; equals overall accuracy when balanced).
- Per-subject case shares/hit shares reported.

## A7. Parsing details

- Reject EDF+D/discontiguous (`EDF+D` in reserved) and non-16-bit/truncated
  layouts (file size must equal header offset + records * sum(samples/record) * 2).
- Require PSG and hypnogram record start times within 1 s (all 34 pairs
  aligned to 0.0 s).
- Parse TAL onsets/durations with `decimal.Decimal` strings; sample index
  `int((t*100).to_integral_value(ROUND_HALF_EVEN))`.
- Downstream model/card config, arch4 parameters, gate thresholds unchanged
  from protocol; no tuning, no retry, no TEST.
