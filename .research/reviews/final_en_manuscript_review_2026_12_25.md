# Full English manuscript review — 25 Dec 2026 (commit 26be09b, read-only)

Verdict: **PASS-WITH-MINOR**. Numbers, overclaim controls, refs and limitations are solid; two wording corrections (one P1, one P2) before freeze.

## Checked
- **Numbers trace:** Table 1 clean-TEST values, Wilson bounds and p-values match RU/paper and saved reports; Table 2 correlations match RU lines 309–313 exactly; proxy 180-pair numbers, replication 0/24 (78.1%, 25/32, 5% L4+), PV4 12/42 (12/21, 57.1%), audit numbers (Δ −0.003/CI, L4+ +0.089/+0.184, LODO 1/7 & 3/7, 0/7 eligible, CRC ranges, 0.52–0.56 Mondrian, CP lowers 0.1581/0.8238/0.2836, LODO L3+ 0, L4+ −0.079/−0.210, 678→154/133→31), pre-search 0/8(0/7), 0.522/0.549 vs 0.681/0.667, 0.9–18.0%/15.9–28.7 pp all match.
- **Overclaim:** no SOTA/first/causal/human/VERIFIED; conformal explicitly framed as measured failure with no guarantee obtained; L4+ labelled secondary/post-hoc; confidence 100% tautological; pre-search feature-level-only caveat and `selection="working"` provenance present.
- **References:** 17 alphabetical entries, all cited in text; no wrong arXiv IDs or duplicates; DOIs/arXiv match verified RU/EN lists; Stradiotti 2025 and scope honest.
- **RU count:** `manuscript_reliability_audit_ru.md:510` now says 643 passed.
- **Limitations:** eight-item list covers post-hoc selection, small n, class enrichment, siblings, gate-conditioning, no metered baselines/human/guarantee, audit caveats.

## Issues
**P1** — `manuscript_reliability_audit_en.md:142`: “the denominator is 7 and the 6/8 threshold was unreachable on the available data.” With 7 eligible datasets, 6 passing of 7 would satisfy “≥6 of 8” (reaching 6/8 counts is possible; only 7/8 is the ceiling). It was *not met* (best 3/7), not unreachable. Replace with “the threshold was not met (best 3/7); only seven datasets had eligible files” to match the frozen paper/RU wording. Conclusion unchanged.

**P2** — `manuscript_reliability_audit_en.md:152`: “τ_S = 0.85 or a single held-out donor empties tiers 4 and 5.” Sensitivity table shows only cp levels 0–2, i.e. tier 3 is emptied too (tiers 3–5). Change to “empties the certified tiers (3–5)” to match `confidence_tier_audit_2026_12_24/summary.md:82`.

Internal review, not independent external review.
