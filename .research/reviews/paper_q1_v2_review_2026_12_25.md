# Review: paper_q1_v2_en.md (25 Dec 2026, read-only)

Verdict: **PASS-WITH-MINOR**. Core numbers, new-gate honesty, fold-9 disclosure and criterion-2 failure are sound; two disclosure/wording fixes.

## Verified
- PTB-XL fold 10: L3+^pool 105/200=52.5%, p=2.29e-24; criterion 2 3/50=6.0% (47 selected unissued, scoring flaw); issued 153/200, transport 120/153=78.4%, specificity 138/153=90.2%; 62/43 by class, 103 patients/189 patients, 191 records; fold-9 4/8 values 111/200, 122/151, 140/151 match diagnostic report. Protocol confirms frozen −1.0 flaw, m=8/k=4, ≥2 records, fold-9 selection.
- CinC: 103/200=51.5%, p=4.35e-23; issued 173/200, transport 132/173, specificity 144/173, L4+ 67, L5+ 9; criterion 2 33/50=66.0%, all 50 issued; bootstrap CIs 44.7–58.3% and 51.8–77.6%, boot P(crit2)=0.009; 158 records (90/68); val 35/50=70.0% and amendment A1 accurately disclosed.
- Gate v2 is consistently labelled NEW/relaxed, fold-9-selected, not original 2/2 L3+; rates not claimed as improvement; PARTIAL positives and burned TESTs; criterion-2 policy flaw and genuine 66% shortfall explicit; failures/limitations (non-independence, patient/record clustering, anti-conservative binomial, no human/SOTA/causal/guarantee) present. Audit numbers match frozen summaries.
- 17 references all cited, metadata match verified lists; no fabricated entries; no VERIFIED/first/SOTA-positive wording. Burned registry, CLAIMS and STATE include both external v2 tests and v1 external failures.

## Issues
**P1 — MPAG caveat omitted (`paper_q1_v2_en.md:56`).** The sentence says criterion 2 on MiddlePhalanxTW and both Flood datasets is gate-conditioned composite, implying MPAG is not; the frozen full manuscript (`manuscript_reliability_audit_en.md` §5.2/§6, `paper_draft_en.md:51`) states MPAG's SC-core policy uses 12 working and post-edit/selected features fitted on TRAIN L3 labels and is likewise a learned, partly gate-conditioned composite. Add MPAG to that sentence (or state all four are partly post-edit/policy-conditioned).

**P2 — Coverage wording (`paper_q1_v2_en.md:98`).** “The protocol required 25% coverage among issued cards” can read as 25% of issued cards; protocol criterion 2 is top ceil(0.25n) of all TEST cards with all selected issued. Rephrase to “top-25% of all TEST cards, all selected cards issued.”

**P2 — Amendment wording (`paper_q1_v2_en.md:102`).** “did not alter model, features, split, gate or policy” follows removal of validation accuracy from the no-burn gate; clarify “card gate v2” (the no-burn gate was changed by A1).

Internal review, not independent external.
