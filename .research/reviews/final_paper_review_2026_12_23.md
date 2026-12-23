# Independent review of `docs/beacon_2026/paper_draft_en.md` under the research-roles gate

Date: 23 Dec 2026. Reviewer: independent read-only subagent (no code/frozen files edited; no aeon/TEST arrays loaded).
Scope: `docs/beacon_2026/paper_draft_en.md` (88 lines), 10 completed clean reports + 1 aborted report, `artifacts/audit_benchmark_2026_12_19/report.json`, `.research/CLAIMS.md`, `.research/STATE.md`, `.research/ROLES.md`, `artifacts/burned_tests.md`, frozen hashes, path existence, reference hygiene.

## Verdict: CONDITIONAL PASS

All tabulated numbers, criterion outcomes, p-values, Wilson bounds, class compositions, and correlation statistics match the saved JSON/report artifacts. One methodological statement is false for one of the ten protocols, one positive (MPAG) is missing from the gate-conditioned circularity caveat, and the §1 competitor comparison omits an unfavorable control present in the same report. None is fabrication or a wrong primary result; each needs a textual correction before the draft is treated as final.

## Verified against saved artifacts (no discrepancy)

- Table rows (n, accuracy, L3+/L4+/L5+ counts and rates, selective hits/coverage/precision, criterion booleans) all match reports: MPAG 60/0.500/29-15-10/19-21@35%; SyntheticControl 120/0.892/60-57-5/58-86@71.7%; Computers k=4 60/0.467/41-38-8/11-15@25%; DPAG 55/0.636/25-12-5/11-14@25.5%; PowerCons 120/0.983/68-63-30/22-30@25%; MTW 128/0.500/83-56-20/32-32@25%; Flood1 80/0.925/48-46-13/19-20@25%; Flood3 80/0.9125/38-34-2/19-20@25%; Asphalt 80/0.9875/27-24-7/12-20@25%; Flood2 55/0.927/12-12-1/11-14@25.5%. Criterion1 pass/fail pattern (9/10; Flood2 fails) and both-pass 4/10 correct.
- p-values 8.15e-7, 3.97e-28, 5.83e-15, 3.10e-8, 0.00276 and selective Wilson lows 71.1%/89.3%/76.4% match. Aborted ProximalPhalanxTW report: class 0 = 2 (<5), 0 cards, TEST read/burned. All 10 reports have `official_test_arrays_read=true` and `official_test_burned=true`.
- Issued counts 44/60, 115/128, 72/80, 72/80; Computers 49/55 transport; k=2 vs k=4 (L3 40/41, L5 18/8, SC6 86.7%/73.3%, calls 13,901 vs 17,731) match.
- Class composition: Flood1 top-25% 18/20 class1 (class1 L3+ 34/40 vs class0 14/40); Flood3 20/20 class1 (30/40 vs 8/40); MTW class5 7/30 L3+ and 0/32 selected; Flood2 class0 0/40, class1 12/15 — all match.
- Splits: MPAG 400→280/120→196/84; MTW 399→279/120→195/84; seeds 20262101/20262102; MPAG frozen model C=0.03, 12 features, threshold 0.5, top-up 0.25. W four-component definition and gate/level thresholds match `beaconxai/explainer.py` (n_random=100, spec 0.10, noise 4/5 at 0.10 std, delay 0.10, seam q99).
- Correlations in §5 and abstract match report JSON exactly (42 dev: L4 ρ=−0.27 p=.084, r=−0.57 p=7.4e-5; L3 ρ=−0.039 p=.805, r=−0.18 p=.255; n=57: ρ=−0.14 p=.309, r=−0.23 p=.091; n=52: ρ=−0.085 p=.549, r=−0.185 p=.188); 42 dev rows = 7 datasets, 3 families, 2 configs; family means 0.777/0.164, 0.729/0.189, 0.690/0.155; replication 0/24 across 4 datasets.
- Competitor proxy totals (NG 180/180, 16/180 L4+; SHAP 176/180, 18/180; LIME 148/180, 1/180; BEACON legacy 63/180 L4+) match `competitor_proxy_totals`.
- `artifacts/burned_tests.md` has all 15 rows; policy-level TESTs are ElectricDevices/Wafer/LargeKitchen; 82-row audit counts 15+42+10+15 match STATE.
- `artifacts/audit_benchmark_2026_12_19/report.json` has `official_test_arrays_read=false`.
- References: all 10 entries match `docs/beacon_2026/manuscript_reliability_audit_ru.md` lines 510–533/551–552 (names, venues, DOIs/arXiv); no fabricated citation. References section present.
- All 30+ artifact/doc paths named in §7 and text exist (reports, protocols, errata, reviews, ru notes, scripts/build_audit_benchmark_report.py, audit_benchmark_ru.md, clean_positive_results_en.md, test_usage_audit_2026_12_22.md).
- Role/gate compliance: paper has no authors/funding/acknowledgments/submission statements; `.research/CLAIMS.md`, `STATE.md`, `ROLES.md` reserve submission/authorship/funding/external communication to the human Sponsor and record no agent action in the Sponsor's name. Git tree clean; commit 9d8c196 added only `.research/*`, a test, and 4 doc lines. `.research/config_locked.json` SHA-256 matches its `.sha256`, and all 29 frozen files match their recorded hashes (frozen protocols/reports untouched).

## Findings (ordered by severity)

### F1. [MEDIUM] False universal `candidate_selection="length_balanced"` statement (SyntheticControl is an exception)
- Locators: `docs/beacon_2026/paper_draft_en.md:21`; same issue in `docs/beacon_2026/clean_positive_results_en.md:25`; table row `paper_draft_en.md:34`.
- Evidence: line 21 says "All clean results below use this setting with `candidate_selection="length_balanced"`". The SyntheticControl report (`artifacts/confirmatory_synthetic_control_test_2026_12_19/report.json`, `configs.logreg_mixed.candidate_selection`) is `"margin_top"`; its protocol explicitly pins `margin_top` (lines 25–27), `artifacts/burned_tests.md:13` records `margin_top`, and audit row `synthetic_control` has `candidate_selection="margin_top"`. Also table line 34 labels the config `mixed_b25`, while report.json `primary_config`/config key is `logreg_mixed` (the protocol calls it `mixed_b25`), so label and JSON key disagree.
- Consequence: the draft misstates a core methodological setting for a negative protocol and weakens reproducibility; the claim "All values are from the saved JSON reports" is not literally true for this label.
- Fix: change line 21 to "All clean results except SyntheticControl used `candidate_selection="length_balanced"`; SyntheticControl (frozen before `length_balanced` became default) used `margin_top`." Apply same correction at clean_positive_results_en.md:25. Add footnote/align config name (`logreg_mixed` in report JSON vs `mixed_b25` in protocol) and mention in §3 that coverage there is 71.7% under the W=1 threshold rule.

### F2. [MEDIUM] MPAG's selective policy omitted from gate/post-edit-conditioned circularity caveat
- Locators: `docs/beacon_2026/paper_draft_en.md:51` and `:64` (§4 and §6.4); compare `docs/beacon_2026/clean_positive_results_en.md:44`.
- Evidence: paper states gate-conditioned-by-construction caveat only for H4/MiddlePhalanxTW and SC6/Flood1/3 ("W/H4/SC6 circularity means criterion 2 on MiddlePhalanxTW and the Flood datasets is partly by construction"). MPAG's frozen SC-core model has 12 features (`artifacts/next_clean_candidate_2026_12_19/selective_model_short7.json`: `feature_names`) that include **all six SC6 post-edit features** (`p_target_after`, `margin_top1_top2_after`, `interval_len_frac`, `dist_work_ratio_bank`, `donor_p_target_work_mean`, `target_pool_frac_correct`), is fit on TRAIN L3 outcomes, and achieves 90.5% only after the 0.50 threshold plus pre-specified top-up to 21/60 (35% coverage). The internal doc already notes "MPAG's selective features also came from working-only gate quantities", but the paper dropped this caveat and only says all four were selected post hoc on TRAIN.
- Consequence: readers may infer MPAG's 90.5% selective result is prospective/pre-verification evidence, while it is also post-edit-conditioned composite selection (though not rank(W)-based). This is an overclaim asymmetry relative to MTW/Flood.
- Fix: extend §4 "Gate-conditioned circularity" and §6.4 to state that MPAG's SC-core uses the same post-edit features as SC6 (plus working/pre-edit features), was fit on TRAIN L3 labels/isotonic, and its criterion 2 (90.5% @35%) is likewise post-edit/gate-conditioned selection, partly by construction; criterion 1 is unaffected.

### F3. [MEDIUM] §1 competitor comparison omits the report's unfavorable random-geometry control and misattributes mean-call figures
- Locators: `docs/beacon_2026/paper_draft_en.md:13`; `docs/beacon_2026/paper_draft_en.md:65` (§6.5).
- Evidence: the same cited `artifacts/audit_benchmark_2026_12_19/report.json` (`competitor_proxy_totals`) shows `random_geometry_matched` = 82/180 L3+ and 65/180 L4+, i.e. **higher** than legacy `beacon_fixed` (74/180 L3+, 63/180 L4+) under identical gates. The draft mentions only the proxy-vs-legacy contrast, which can be read as evidence for BEACON's ranking. Also, the mean-call numbers `497, 915, 599 vs 2,654` and the `5,000-window` cap are not present in report.json; they are documented in `docs/beacon_2026/audit_benchmark_ru.md:175-177`, `docs/beacon_2026/diverse_audit_ru.md:39`, and `docs/beacon_2026/competitor_baselines_ru.md:19`, so the sentence's citation is wrong for those figures.
- Consequence: omitting the random control while citing the report is an overclaim by omission; the legitimate claim (gates/audit pipeline separates raw flips from verified cards) is stronger and more honest when the random control is disclosed.
- Fix: add to §1: "However, `random_geometry_matched` under the same gates scored 82/180 L3+ and 65/180 L4+ vs 74/180 and 63/180 for legacy BEACON, so the comparison supports the gate/audit pipeline, not margin ranking." Cite `audit_benchmark_ru.md`/`competitor_baselines_ru.md` (or competitor report) for mean calls and the 5,000-window cap, not `audit_benchmark_2026_12_19/report.json`.

### F4. [LOW] Policy classification inaccuracy: W=1 is not a top-25% policy; abstract coverage rounding
- Locators: `docs/beacon_2026/paper_draft_en.md:27`, `:5`.
- Evidence: line 27 lists "pre-registered top-25% policies, including H4, SC6, PV4, H1, S1, and W=1"; SyntheticControl's W=1 is a threshold rule selecting 86/120 = 71.7% coverage (`primary_criteria.criterion2_selective_W1...`, protocol), not top-25%. Abstract line 5 says "precision at 25% coverage" for DPAG and Flood2, but both had 14/55 = 25.5% coverage.
- Fix: separate W=1 from the top-25% list ("SyntheticControl used a frozen W=1 threshold policy, realized 71.7% coverage"); in abstract write "~25% coverage (25.0–25.5%)" or give exact coverages.

### F5. [LOW] Citation hygiene: two listed references are never cited; §6.1 parenthetical includes a negative-policy example
- Locators: `docs/beacon_2026/paper_draft_en.md:84`, `:88` (refs 6 Li et al. Bake-Off; 10 Kan et al. 2024); `:61` (§6.1).
- Evidence: refs 6 and 10 appear in References but no in-text citation; all 10 refs do match manuscript audit (no fabrication). §6.1 says "all four positive protocols (including TRAIN-only searches and development for H4, SC6, PV4, and SC-core)" — PV4 belongs to negative Asphalt, not a positive protocol.
- Fix: cite Li et al. and Kan et al. in §1 framing (benchmark/comparison literature) or remove; reword §6.1 to "for H4, SC6, SC-core and the negative PV4/H1/S1 policies".

## Residual risks / unverified

- No aeon/TEST arrays were loaded and no full `pytest` was run (read-only review; STATE reports 643 tests after gate adoption).
- No human evaluation and no metered official TS-CF baselines exist; paper correctly disclaims SOTA/causal/human-usefulness and treats TEST results as post-hoc-TRAIN-conditioned (disclosed).
- All TEST splits are burned; confirmatory evidence cannot be extended without new unburned data.
- "Leak-free" is defined in §4/§6.4 as no TEST-label leakage/no TEST tuning rather than prospective pre-verification; the abstract's bare "leak-free working-only target selection" could be tightened to "no TEST-label leakage" for readers who skip §4.
- Wilson intervals for positives remain wide and MPAG/Flood selective lower bounds (71.1%, 76.4%) are below 80%; paper discloses this correctly.
- Source-doc consistency: `docs/beacon_2026/clean_positive_results_en.md:25` shares the F1 error; fix alongside the paper.
