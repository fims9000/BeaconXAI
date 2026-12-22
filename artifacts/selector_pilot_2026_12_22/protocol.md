# Post-audit working-only candidate selector pilot protocol (22 Dec 2026)

Status: bounded exploratory pilot, read-only data analysis on four saved
candidate-level BEACON artifacts. Official TEST is never loaded; no aeon
dataset is loaded; no existing repository file is modified; no commit/push.
All new files are under `artifacts/selector_pilot_2026_12_22/`.

## Question

Is there meaningful room to improve the post-audit candidate selector
(currently `BeaconExplainer._select_candidate`, selector `ranked_cal`) using
only working-only candidate fields, without touching held-out gates?

## Inputs (saved reports only; no aeon)

Only these four existing JSON reports are read (SHA-256 recorded in
`report.json`):

1. `artifacts/card_motif_intervals_2026_12_19/report.json` — ElectricDevices
   (`current12:ExtraTrees` per protocol; 60 pairs, 35 issued; single-interval
   candidate schema; budget top-25 working-margin candidates per pair;
   N=100 interval controls with rate threshold 0.10).
2. `artifacts/card_boundary_external_phalanges_2026_12_19/report.json` —
   PhalangesOutlinesCorrect (`current12:ExtraTrees`; 60 pairs, 32 issued;
   local boundary-refinement candidates around original masks; bin and
   interval controls with zero-flip and small `random_tested` (~8–10);
   2 classes, so no wrong-class donor groups; endpoints `bin`, `interval`,
   `robust`, primary endpoint `robust`).
3. `artifacts/card_local_multiscale_2026_12_19/report.json` — ElectricDevices
   `local_multiscale_et` (60 pairs, 28 issued; 10-bin mask candidates, all
   working-success candidates audited; bin30/interval30/dual30 zero-flip
   controls plus calibrated interval-control rate <= 0.10; primary endpoint
   `strong_calibrated`).
4. `artifacts/card_raw_et_2026_12_19/report.json` — ElectricDevices `raw_et`
   (60 pairs, 24 issued; same candidate schema and endpoints as
   local_multiscale).

Each input report already declares `official_test_arrays_read: false`. The
analysis script asserts the same before analysis and does not import aeon.

## Candidate levels and field mapping

Candidate verification levels mirror the frozen graded protocol
(`artifacts/card_graded_selective_2026_12_19/`), restricted to fields present
in each schema:

- **L0**: refusal / no audited candidate;
- **L1**: issued candidate (flips both working donors by construction);
- **L2**: L1 + `transport_pass` (held-out donors);
- **L3**: L2 + final specificity pass (wrong-class clear and random-control
  criterion for the schema/endpoint);
- **L4**: L3 + `minimal` + `seam_pass` + `noise_stable`;
- **L5**: L4 + `delay_pass_unchanged`.

`L3+`, `L4+`, `L5+` mean candidate level >= 3, >= 4, >= 5. A selector's
`Lk+` count is the number of pairs where the selected candidate reaches Lk+
(refusals count as not reaching any level; denominators are reported both as
/60 all pairs and /n_issued). Oracle `Lk+` count is the number of pairs where
at least one audited candidate reaches Lk+; oracle gap is oracle minus
`ranked_cal` count.

Explicit field mapping (also embedded in `report.json`):

- **motif_intervals**: final specificity = `specificity_calibrated`;
  L4 = `strong_except_delay`; L5 = `strong_with_delay`; `minimal` exists and
  is always True; candidates are single intervals (`start`, `end`, `length`);
  no bin30/dual30 fields exist.
- **calibrated (local_multiscale, raw_et)**: primary final specificity =
  `specificity_calibrated` (interval-control random flip rate <= 0.10);
  L4 = `strong_calibrated`; L5 = `strong_calibrated_with_delay`. Candidate
  records additionally contain `specificity_bin30`, `specificity_interval30`,
  `specificity_dual30` and `strong_except_delay_{bin30,interval30,dual30}` /
  `strong_with_delay_{bin30,interval30,dual30}`; these use **zero-flip**
  control criteria (`not any` flip), not the calibrated rate <= 0.10
  criterion. `specificity_interval30` equals `specificity_zero100`;
  `strong_zero100` uses `specificity_zero100`. These alternate endpoints are
  reported as schema sensitivity only and are not silently mixed with the
  calibrated endpoint.
- **boundary_external_phalanges**: endpoint `bin` uses
  `specificity_pass` / `strong_except_delay` / `strong_with_delay`; endpoint
  `interval` uses `specificity_interval_pass` /
  `strong_except_delay_interval` / `strong_with_delay_interval`; endpoint
  `robust` uses both specificity passes /
  `strong_except_delay_robust` / `strong_with_delay_robust` (primary
  endpoint in the source report). All phalanges specificity controls are
  zero-flip with small `random_tested` (~8–10); they are not rate <= 0.10
  calibrated controls. Candidate records include original masks from the
  baseline all-175 audit and local boundary-refined masks.

Additional schema caveats recorded honestly:

- Candidate pools are not comparable across artifacts: motif audits only the
  top-25 working-margin candidates per pair; calibrated local/raw audit all
  working-success 10-bin masks (up to 162 per pair); phalanges audits local
  variants of the two original masks (up to 85 per pair, including originals).
- Only the audited candidate pool is selectable in this pilot; changing the
  pre-audit candidate pool is out of scope.
- Pairs/records are not assumed independent across artifacts (ElectricDevices
  main appears in three artifacts); pooled numbers are descriptive only.
- `wrong_any` in motif/calibrated is evaluated on training wrong-class donor
  groups, not the two held-out target verification donors; phalanges has only
  two classes so `wrong_any` is always False.

## Working-only vs excluded fields

Allowed working-only fields for ranking (implemented in the script's mapped
primitives):

- **specificity_ranking**: `specificity_calibrated_ranking` (motif and
  calibrated; working-donor ranking random controls + wrong-class clear) or
  `specificity_ranking_pass` / `specificity_ranking_interval_pass` /
  their conjunction for phalanges endpoints (working-donor zero-flip ranking
  controls);
- **seam_working**: `seam_working_pass` (working-donor seam/range check);
- **minimal**: `minimal` (working-donor interval deletion check);
- **noise**: `noise_ranking_both_flip` (working-donor ranking noise seeds);
- **margin**: `min_target_margin_working` (minimum target margin over the two
  working donors);
- **length/geometry**: `length` (motif single interval),
  `total_changed_samples`, `mask_size`, `intervals`.

Explicitly excluded from every selector ranking (used only after selection
for evaluation or field-validation):

- `transport_pass` (held-out verification donors);
- final specificity fields (`specificity_calibrated`, `specificity_pass`,
  `specificity_interval_pass`, `specificity_bin30/interval30/dual30`,
  `specificity_zero100`) and any `specificity_*_final` gate;
- `seam_pass` (uses held-out donor edits), `seam_max_ratio_q99`,
  `range_out_values` (computed over working + held-out edits);
- `noise_stable` (final noise seeds, part of final gate);
- `delay_pass_unchanged`, `delay_pass_equivariant` (delay gate, excluded per
  brief);
- all `strong_*` outcome fields and `wrong_flip_classes` / random control
  counts except the ranking-specific fields listed above.

**Disclosure about current `ranked_cal`:** `BeaconExplainer._select_candidate`
does **not** use held-out gates. Its key uses only working-only gate
diagnostics: `specificity_calibrated_ranking` (specificity ranking),
`seam_working_pass`, `minimal`, `noise_ranking_both_flip`, plus
`min_target_margin_working` and `-total_samples` as tie-breakers. The saved
scripts also use `-mask_size`, `-total_changed_samples`, and (calibrated)
`-random_ranking_flip_rate_interval` as further tie-breakers. This pilot
preserves those mappings explicitly and checks whether the mapped
`BeaconExplainer` key selects the same candidate as each artifact's reported
key.

## Reproduction mapping for baseline selectors

- **BeaconExplainer common key** (max): `(spec_rank, seam_working_pass,
  minimal, noise_ranking_both_flip, min_target_margin_working,
  -total_samples)`; `first_fit` (min): `(total_samples, intervals)`.
- **motif** reported semantics: `first_fit` min `(length, start, end)`;
  `ranked_cal` max `(specificity_calibrated_ranking, seam_working_pass,
  noise_ranking_both_flip, min_target_margin_working, -length)`
  (`minimal` constant True, no mask_size).
- **calibrated** reported semantics: `first_fit` is candidate `[0]` in the
  artifact's candidate list; `ranked_cal` max
  `(specificity_calibrated_ranking, seam_working_pass, minimal,
  noise_ranking_both_flip, min_target_margin_working, -mask_size,
  -total_changed_samples, -random_ranking_flip_rate_interval)`.
  Also check BeaconExplainer-style `first_fit` min
  `(total_changed_samples, intervals)` as a mapping caveat.
- **phalanges**: no single `ranked_cal` label exists in the source artifact.
  Report all source selectors: `original_first_fit` / `original_ranked` (flags
  in candidate list from baseline 175-mask audit), `refined_first_fit`
  (min `(mask_size, total_changed_samples, intervals)`), and
  `refined_ranked_bin`, `refined_ranked_interval`, `refined_ranked_robust`
  (max over the endpoint-specific ranking specificity, `seam_working_pass`,
  `minimal`, `noise_ranking_both_flip`, `min_target_margin_working`,
  `-mask_size`, `-total_changed_samples`). Primary endpoint mapping is
  `refined_ranked_robust`; endpoint-specific sensitivity reports all three
  endpoints.

The script must reproduce every reported selection/oracle count from the
source artifacts; any mismatch is recorded (expected 0 mismatches).

## Pre-specified working-only selector variants

For every artifact's candidate list (and primary endpoint mapping), evaluate
the mapped `ranked_cal` baseline plus the following nine pre-specified
working-only lexicographic prioritization orders (all max keys). They only
reorder/omit allowed working-only fields from the baseline key; no tuning was
performed. Let `spec` = mapped working-only ranking specificity, `seam` =
`seam_working_pass`, `minimal` = `minimal`, `noise` =
`noise_ranking_both_flip`, `margin` = `min_target_margin_working`, `total` =
`length` / `total_changed_samples`, `nmask` = `mask_size` (1 for motif single
intervals):

| Variant | Max key (descending priority) |
|---|---|
| `seam_first` | `(seam, spec, minimal, noise, margin, -total, -nmask)` |
| `margin_first` | `(margin, spec, seam, minimal, noise, -total, -nmask)` |
| `noise_first` | `(noise, spec, seam, minimal, margin, -total, -nmask)` |
| `length_first` | `(-total, spec, seam, minimal, noise, margin, -nmask)` |
| `spec_margin_first` | `(spec, margin, seam, minimal, noise, -total, -nmask)` |
| `spec_no_minimal` | `(spec, seam, noise, margin, -total, -nmask)` |
| `spec_seam_margin_noise` | `(spec, seam, margin, minimal, noise, -total, -nmask)` |
| `seam_margin_first` | `(seam, margin, spec, minimal, noise, -total, -nmask)` |
| `no_spec` | `(seam, minimal, noise, margin, -total, -nmask)` |

No variant uses `transport_pass`, final specificity, `seam_pass`,
`noise_stable`, `delay_*`, or `strong_*` outcomes.

## Evaluation and reporting

- Per artifact (primary endpoint): reproduce `first_fit`, `ranked_cal`,
  oracle `L3+/L4+/L5+`; report counts, rates (/60 and /n_issued), oracle gaps,
  and selected-level distributions.
- Compare each pre-specified variant to `ranked_cal` on the same pairs:
  counts at `L3+/L4+/L5+`, gained/lost pair IDs, delta (pp, all 60 pairs and
  issued denominator), paired bootstrap 95% CI (2000 resamples over all 60
  pairs, seed 20261219), and exact two-sided McNemar/binomial p from
  discordant counts.
- Report schema endpoint sensitivity: calibrated endpoints `calibrated`,
  `bin30`, `interval30`, `dual30`, `zero100`; phalanges endpoints `bin`,
  `interval`, `robust`. All endpoints use their own stored fields; do not
  treat zero-flip and rate<=0.10 specificity as equivalent.
- Report missed-oracle candidate evidence (working-only fields and level
  failures) honestly; held-out gate outcomes appear only in this evaluation
  evidence, never in selector keys.
- Decision/verdict: the pilot reports whether candidate-level evidence
  supports a next TRAIN-only experiment. Criteria: nonzero oracle gap *and*
  pre-specified working-only variants show replicated paired gains of more
  than a single pair swap at L4+/L5+ (or a clear L3+ mechanism without
  held-out field use), interpreted against tiny positive counts, schema
  noise, and heterogeneous candidate pools. No multiplicity adjustment is
  applied; every variant and endpoint is reported, no cherry-picking.

## Deliverables

- `artifacts/selector_pilot_2026_12_22/protocol.md` (this file)
- `artifacts/selector_pilot_2026_12_22/run_selector_pilot.py`
- `artifacts/selector_pilot_2026_12_22/report.json`
- `artifacts/selector_pilot_2026_12_22/summary.md`

## Disclosure

This protocol was written after schema inspection and reproduction checks of
the four saved artifacts and before the final analysis script run. No variant
was selected based on its outcome counts; all nine variants and all schema
endpoints are reported.
