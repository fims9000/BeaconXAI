# Finalization gate review — 24 Dec 2026 (read-only, internal)

Verdict: **NOT READY TO FREEZE** — one P0 citation-integrity defect; P1 consistency/caveat fixes are small and local. Audit numbers themselves check out. This is not independent external review.

## Verified / strengths
- Three audit reports set `official_test_arrays_read: false`, no `aeon` import, protocols timestamped before reports (prospective 15:13→16:00; presearch 16:17→16:51; confidence 16:23→16:29); `git status --short` clean; all 9 ledger evidence SHA-256 values match files.
- Spot-checks against summaries all match: prospective Δ −0.0032, dev +0.106/+0.112, L4+ +0.089/+0.184, LODO PV4 8/24 & 1/7, V2_logistic_L4 15/24 & 3/7, CRC ranges 0.03–0.21/0.03–0.43, empty folds 63–94%, violation 0.31–0.72, Mondrian 0.52–0.56; presearch 0/8 (0/7), 0.522/0.549 vs 0.681/0.667, call cut 0.9–18.0%, loss 15.9–28.7 pp; confidence CP lowers 0.1581/0.8238/0.2836, 100% tautological, LODO L3+ 0.000, L4+ matched −0.079 / AP −0.210, dev L4+ 678→154.
- No SOTA/“first”/causal/human/VERIFIED claim; conformal text is framed as failed exchangeability/vacuity, not a guarantee; threshold ≥6/8 vs 7 eligible datasets is stated in paper/RU/STATE.

## P0
1. **Fabricated/wrong references and citation mismatch — `docs/beacon_2026/paper_draft_en.md:93-98`.** arXiv:2103.15511 (ref 12, “Singh … Counterfactual Explanation for Time Series Classification”) resolves to an I/Q-imbalance wireless paper; arXiv:2211.15161 (ref 14, “Bajaj … Subgraph Explanation”) resolves to “De-noising non-Gaussian fields in cosmology”. Refs 11–16 are not cited anywhere in the EN body (no Molnar/Singh/Wang/Bajaj/Pawelczyk/Goethals citation) and 11–14 do not match the RU list (RU 11–14 are Ntekouli/Chukwu/Wang-Z/Refoyo). Fix: delete uncited/fabricated refs 11–14 (and either cite 15–16 in EN or remove from EN list), renumber; keep only the 8 verified selective/conformal refs actually cited.
2. **Duplicate reference — `paper_draft_en.md:91` and `:99`.** Geifman & El-Yaniv 2017 appears as refs 9 and 17 (RU has it once, as 17). Remove one and renumber citations.

## P1
3. **CLAIMS table broken — `.research/CLAIMS.md:22-25`.** The closing prose line 22 ends the Markdown table; new rows (gate_blind_audit, confidence_tier_audit, presearch_triage_audit) sit outside it and will not render as table rows. Move prose below table and add all three rows. Header still dated 23 Dec.
4. **Pre-search “feature-level only” caveat missing in manuscript — `paper_draft_en.md:61`, `manuscript_reliability_audit_ru.md:401`.** Summary §7 states residual target-selection provenance (`explain_best_target(selection="working")`) and that “pre-search” means feature-level G0 observability only. Add this caveat (and “post-hoc score/sign choice”); avoid “pre-registered rule” without that qualifier (EN:61).
5. **L4+ gap not explicitly labelled secondary in paper/RU/handoff.** EN:61 and RU:401 report L4+ Δ positively without “secondary/non-pre-specified endpoint”; STATE has it. Add “secondary (post-hoc)” to both, and to `FINAL_HANDOFF_2026_12_23.md:131` if kept as summary.
6. **Third audit absent from manuscripts.** Confidence-tier audit appears in CLAIMS/STATE/ledger/handoff (§3.1) but not in `paper_draft_en.md:61` or RU §5.6 (`manuscript_reliability_audit_ru.md:399-401`). Either add 2-sentence exploratory/negative sentence (`MEASUREMENT_CAUTION_NOT_A_METHOD`, tautological 100% realised precision, LODO L3+ Δ 0, dev L4+ 678→154) or state explicitly it is omitted as measurement caution.

## P2
7. **Stale status — `.research/STATE.md:12`** ledger counts (says 1 exploratory; ledger now 4 exploratory, 16 claims); line 13 test/link counts pre-date edits; line 42 says “all corrected (24 refs now in EN draft)” and “pending Rank 2/3” — inaccurate given P0/P1 above.
8. **IDEAS_ANALYSIS stale — `.research/IDEAS_ANALYSIS.md:3,26,57-58,66,68,74`** still calls Rank 2/3 pending, says refs 21–24 absent / no EN review, so conflicts with STATE:42. Add dated addendum or mark superseded (do not rewrite history).
9. **RU/EN year mismatch** `manuscript_reliability_audit_ru.md:135` “Stradiotti et al., 2026” vs EN/ref 24 “2025” (ref 24 says 2025/2026). Harmonise; keep REX scope wording (“post-hoc rejector for attribution explanations”) — currently honest.
10. **Ledger metadata** `ledger.json:3` `updated_utc` still 2026-12-23 despite 24 Dec rows; update.

## Checks to rerun
After fixing refs/CLAIMS: Markdown link checks (new/changed docs), `scripts/harness_squared.py validate` (ledger), and lock-hash test; `pytest -q` only if any code/harness test expectations change (no audit code changed; previous 642 passed is stale after docs edits). Do not rerun heavy sweeps.
