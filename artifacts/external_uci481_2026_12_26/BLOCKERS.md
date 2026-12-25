# BLOCKERS — UCI 481 TRAIN-only preflight (after Amendments 1–3)

Status: **STOP at no-burn gate (pre-TEST; TEST unread; dataset unburned)**.
No TEST member (`04,10,11,26,30,33`) was decompressed/opened/parsed. No
`aeon`; no commit; no edits to frozen/, .research/, beaconxai/explainer.py.
Prior structural STOP retained in `BLOCKERS_prior_stop.md`,
`prior_stop_report.json`, `REPORT_prior_stop.md`.

## Resolved pre-freeze blockers (documented in PROTOCOL_DRAFT.md §9)

- **B1 sampling mismatch — resolved by Amendment 1:** all 60 allowed files
  median Δt = 1.0 ms (~1000 Hz); guard amended to [0.9, 1.1] ms and >=95%
  within 1 ms (60/60 pass); 1000→100 Hz via uniform 1 ms grid then
  `resample_poly(up=1, down=10)`.
- **B2 malformed line — resolved by Amendment 3:** drop lines not parseable
  as exactly 10 numeric columns, count/disclose; only 1 dropped line
  (`34/1_raw_data_10-51_07.04.16.txt` line 79766, 9 columns); 0 hard parse
  violations; subject kept; identical rule at TEST.
- **B3 run-length window rule — resolved by Amendment 2:** multiple
  non-overlapping T=80 windows per class-1/2 run if `L>=80` at 100 Hz; caps
  max values and split unchanged; explicit `seed_arm` recorded.

## Current open blocker (gate STOP, not structural)

- **G1 val accuracy 0.5417 (39/72) < 0.75 → no-burn gate FAIL (STOP).**
  Also brief G4 specificity among issued 0.8060 < 0.85 (draft threshold
  >=0.80 passes, but G1 fails both threshold sets). L3+^pool 0.4861,
  transport/issued 0.7164, issued 67/72 (0.9306) pass; fixed-policy top-25%
  precision 0.6111 (11/18, coverage 0.25) is descriptive only.
- Consequence: TEST remains unread/unburned; no retry/re-split/tuning. Human
  decision needed on accepting STOP as the pre-registered outcome (or a new
  pre-registered design/amendment before any TEST read). Nothing here
  authorizes opening TEST.
