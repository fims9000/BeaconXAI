# HARTH TRAIN-only preflight blockers / disclosures

**Outcome:** `TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN`

- Protocol remains DRAFT; no human approval / FROZEN status yet; no git commit made.
- TEST subjects S012,S024,S025,S026 and windows.npz were never downloaded, opened, parsed, or scored; TEST remains unread/unburned; no burn-log row created.
- TEST runner not implemented/executed; one-shot burn requires lock + human authorization after gate PASS.
- Source is third-party HF mirror conversion at pinned commit; file SHA-256 verified against HF x-linked-etag and schema/rows checked for the 18 allowed files only; all rows were not independently recomputed against the official UCI zip.
- Windows are non-overlapping 100-row blocks from continuous rows; this deliberately differs from the mirror's pre-segmented windows.npz/2 s majority-vote windows and from the original 1 s har paper; results are not a reproduction of mirror benchmark numbers.
- S006 10 ms timestamp anomaly is disclosed, windowed by row count; median time diffs per subject reported in pools stats.
- Static Sitting/Standing windows may be amplified sensor noise after per-window z-score; pre-z std quantiles reported in pool stats.
- Val has only 2 subject clusters and TEST has only 4; exact binomial and case-level criteria ignore clustering and are anti-conservative; subject-clustered bootstrap is coarse.
- LOCK_MANIFEST_DRAFT.json is a draft; independent Reviewer/Hookkeeper sign-off not yet recorded; no TEST open authorized by this report.
