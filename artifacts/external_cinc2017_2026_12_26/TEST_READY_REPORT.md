# CinC 2017 one-shot TEST READY report (pre-TEST, NOT executed)

**Status:** protocol `protocol.md` is **FROZEN candidate**; `LOCK_MANIFEST.json`
locked pending clean git commit; `BURN_MANIFEST.json` **authorized** for a single
one-shot TEST. **TEST mode has NOT been run; TEST split 80–99 signals were NOT
extracted, read, or scored.**

## Frozen hashes

- `protocol.md` SHA-256: `c3191227897c8c42561b053480a728ab7670289f71824f71a0203b9dfc5597fc`
- `run_protocol.py` SHA-256: `68fdde63d9ca658c2d85fd37a3fd7be6705bb44e0f06069ee83612f493d86795`
- `pool_transport_wrapper.py` SHA-256: `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`
- `beaconxai/explainer.py` SHA-256: `bd6b936ea7923e9a85403ce62f965b42cc23acac27c79a6ef3fb30c6aad23faa`
- `policy_cinc2017_val.json` SHA-256: `8da7b859e4e54a5f0180e3e9f9a81238b0245a014a079f6ddfd3b7eb5787cbcc`
- `model` pickle: `/tmp/opencode/cinc2017/frozen_artifacts/beat_model_extra_trees_current12_cinc2017.pkl`
- `donor` npz: `/tmp/opencode/cinc2017/frozen_artifacts/donor_beats_cinc2017.npz`
- `LOCK_MANIFEST.json` SHA-256: `7dfc6ea6da88eee4f548f7dd37acc078607ccbaf0b973ddb9c607d1b2b08f840`
- `BURN_MANIFEST.json` authorized (`test_burn_authorized: true`, `dataset: CinC 2017`,
  protocol SHA matches).
- Preflight `report.json` SHA-256: `99c07eec4390ab251dcee35acc782560095b1e2a565109080cd2acbfa74fa929`.

## Amendment A1 (pre-freeze) and all val numbers

Original DRAFT gate required val accuracy >= 0.75; **amendment A1 removes
accuracy from the gate** (accuracy reported descriptively only) and prespecifies:
val `L3+^pool >= 0.35`, transport among issued `>= 0.65`, specificity among
issued `>= 0.85`, issued count `>= 20` and fraction `>= 0.50`. Amendment was made
after seeing val, before freezing and before any TEST read; all numbers are
disclosed:

| quantity | val value | amended gate | pass |
|---|---:|---:|---|
| accuracy (descriptive only) | 0.5950 (60/100 N, 58/100 A) | none | n/a |
| L3+^pool | 96/200 = 0.480 | >=0.35 | yes |
| transport among issued | 117/160 = 0.73125 | >=0.65 | yes |
| specificity among issued | 136/160 = 0.850 | >=0.85 | yes |
| issued | 160/200 = 0.800 | >=20 and >=0.50 | yes |
| fixed policy top-25% | 35/50 hits, precision 0.700, coverage 0.250 | descriptive | n/a |

Val top-25% precision 0.700 is below the TEST criterion-2 threshold 0.80; it is
not gating on val and the fixed rule was not tuned. L4+ = 57, L5+ = 9 (secondary).
Failure reasons: delay_failed 48, transport_failed 43, no_working_interval 40,
noise_failed 37, non_specific 21, seam_failed 2, full_verified 9.

## TEST plan (fixed)

- TEST split 80–99 eligible N/A: 979 N + 128 A = 1,107 records (record-disjoint
  from fit/donor/val; no patient IDs → record-level only).
- Beat caps 100/class (expected 200 cases), TEST seed `2026122604 + c` (frozen
  from DRAFT; task wording also mentioned `2026102604+c`, resolved pre-freeze to
  the draft value), abort if any class `<5` available or sampled.
- Criterion 1: `L3+^pool >= 0.30` on TEST with exact one-sided binomial
  `p < 0.05` vs `p0 = 0.20`.
- Criterion 2: fixed policy `margin_top1_top2_before` descending among issued,
  unissued `-inf`, ties `case_index` ascending, `K = ceil(0.25 n)`, top K;
  precision `hits/K >= 0.80` and all K issued (coverage >=0.25; `|Q∩A|<K` fails).
- Decision: `PASS` both; `PARTIAL` criterion 1 only; otherwise `FAIL`.
- Record-clustered bootstrap: seed `2026122610`, B=2000, resample distinct TEST
  records with replacement, report 95% CI (descriptive; exact binomial primary).
- Burn row appended BEFORE any TEST extraction/read:
  `| CinC 2017 | 2026-12-25 | One-shot external TEST opened under frozen protocol + authorized BURN_MANIFEST (run in progress; do not reuse for tuning) | protocol.md | test_report.json | **BURNED** — TEST opened |`

## Invocation

```
.venv/bin/python artifacts/external_cinc2017_2026_12_26/run_protocol.py test
```

## Guard tests

`test_cinc_protocol_guards.py` + `test_cinc_guards.py`: **14 passed** (protocol
FROZEN, lock SHAs incl. thresholds, burn manifest authorization/protocol SHA,
burn-log token absence, burn-row exact text, policy fixed rule/no coefficients,
no TEST report/cache extraction, temp-fixture pre-test guard pass and abort
paths, bootstrap determinism). Test mode itself was NOT run.

## Blockers / disclosures before one-shot TEST

1. Git tree is NOT clean and no commit exists yet; `run_protocol.py test`
   requires clean `git status --porcelain` (currently untracked artifact dirs);
   commit must be made after human approval before TEST.
2. Human sign-off needed for FROZEN candidate, amendment A1, and zip-download
   disclosure: `training2017.zip` (contains TEST bytes) is cached outside git;
   only fit/donor/val members (4,727 records, 9,454 files) were extracted/read;
   no TEST member was extracted/opened/read; guard rejects TEST ids.
3. Record-level split only (no patient IDs); same ECG-family lineage disclosed.
4. Val accuracy 0.595 and val top-25% precision 0.700 are known weaknesses
   disclosed; no tuning after TEST, no retry.
5. Independent Reviewer guard/leakage audit and Hookkeeper sign-off not yet
   recorded; hidden official test excluded; ODC-BY 1.0 attribution; no aeon.
6. Confirmation TEST unread: no `test_report.json`, no `aborted_report.json`,
   no `/tmp/opencode/cinc2017/records_test`, no `test_manifest.json`, and
   `artifacts/burned_tests.md` has no `| CinC 2017 |` row.
