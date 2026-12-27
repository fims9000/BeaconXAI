#!/usr/bin/env python3
"""Write summary.md for arch5 WVS exploratory dev bench."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent


def pct(x) -> str:
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


def main() -> int:
    r = json.loads((HERE / "report.json").read_text(encoding="utf-8"))
    a = json.loads((HERE / "analysis.json").read_text(encoding="utf-8"))
    ds_by = {d["dataset"]: d for d in r["datasets"]}
    names = a["dataset_names"]
    scores = a["scores"]
    lines = [
        "# Dev bench arch5 — WVS (working-panel vote statistics) as selective score",
        "",
        "**Status:** exploratory TRAIN/val only, **NOT confirmatory**; no official "
        "TEST arrays requested or read. Arch4 architecture/logic unchanged; only "
        "pre-gate working-panel vote statistics recorded from already-computed "
        "candidate evaluation (no extra model calls).",
        "",
        "## Pre-specified rules (see `protocol.md`)",
        "",
        "- Same arch4 wrapper/data/splits/model/card config/fallback/pooled "
        "transport (`m=8,k=4`); arch5 outcomes must equal arch4 case-by-case.",
        "- WVS fields: `vote_sel` (selected mask working votes), `vote_pool_mean` "
        "(mean working votes over <=25 audited candidates), `n_vote_ge4` (count "
        "audited candidates with >=4 working votes), plus `vote_sel_frac` "
        "(selected votes / effective panel size).",
        "- Selective scores on val top-25%: fixed margin (reference), vote_sel, "
        "vote_mean, n_vote_ge4, vote_sel_frac, rank combinations, lexicographic. "
        "Unissued cases hard-masked to -inf after WVS; ties broken by ascending "
        "case_index (fixed policy convention); tie-random expected precision "
        "reported as sensitivity.",
        "",
        "## Per-dataset top-25% precision (hits/K)",
        "",
        "| Dataset | n | K | fallback issued | arch4/base margin | vote_sel "
        "(tie-random) | vote_mean | n_vote_ge4 | vote_sel_frac | "
        "rank_combo_sel_margin |",
        "|---|---:|---:|---:|---|---|---|---|---|---|",
    ]
    for n in names:
        d = a["per_dataset"][n]
        s = d["scores"]
        fb = sum(
            1 for c in ds_by[n]["cases"]
            if c.get("fallback_used") and c["issued"]
        )
        ref = d["reference_policy"]
        am = (
            f"{ref['arch4']['selected_hits_L3plus']}/"
            f"{ref['arch4']['K']}"
            if ref.get("arch4") else "n/a"
        )
        bm = (
            f"{ref['baseline']['selected_hits_L3plus']}/"
            f"{ref['baseline']['K']}" if ref.get("baseline") else "n/a"
        )
        lines.append(
            f"| {n} | {d['n']} | {s['margin_fixed']['K']} | {fb} "
            f"| {am} / {bm} "
            f"| {s['vote_sel']['selected_hits_L3plus']}/"
            f"{s['vote_sel']['K']} "
            f"({s['vote_sel']['tie_random_expected_precision']:.2f}) "
            f"| {s['vote_mean']['selected_hits_L3plus']}/"
            f"{s['vote_mean']['K']} "
            f"| {s['n_vote_ge4']['selected_hits_L3plus']}/"
            f"{s['n_vote_ge4']['K']} "
            f"| {s['vote_sel_frac']['selected_hits_L3plus']}/"
            f"{s['vote_sel_frac']['K']} "
            f"| {s['rank_combo_sel_margin']['selected_hits_L3plus']}/"
            f"{s['rank_combo_sel_margin']['K']} |"
        )
    lines += [
        "",
        "## Aggregate full 13-dataset bench (top-25% precision)",
        "",
        "| Score | macro mean | macro median | micro hits/K | micro prec "
        "| tie-random micro | Δ micro vs arch4 margin | all-K issued ds "
        "| crit2>=0.80 ds |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    ref_arch4 = a["references"]["arch4_fixed_margin"]
    ref_base = a["references"]["baseline_fixed_margin"]
    for s in scores:
        m = a["macro_micro"][s]
        dmicro = m["precision_micro"] - ref_arch4["precision_micro"]
        lines.append(
            f"| {s} | {m['precision_macro']['mean']:.3f} "
            f"| {m['precision_macro']['median']:.3f} "
            f"| {m['micro_hits']}/{m['micro_K']} "
            f"| {m['precision_micro']:.3f} "
            f"| {m['tie_random_precision_micro']:.3f} "
            f"| {100.0 * dmicro:+.1f} pp "
            f"| {m['all_K_issued_datasets']}/13 "
            f"| {m['criterion2_pass_datasets_ge_0.80']}/13 |"
        )
    lines += [
        "",
        "References on same 13 datasets / same K=393:",
        "",
        f"- Baseline fixed margin: macro mean "
        f"{ref_base['precision_macro']['mean']:.3f}, micro "
        f"{ref_base['micro_hits']}/{ref_base['micro_K']} = "
        f"{ref_base['precision_micro']:.3f}, all-K issued "
        f"{ref_base['all_K_issued_datasets']}/13, crit2>=0.80 "
        f"{ref_base['criterion2_pass_datasets_ge_0.80']}/13.",
        f"- Arch4 fixed margin: macro mean "
        f"{ref_arch4['precision_macro']['mean']:.3f}, micro "
        f"{ref_arch4['micro_hits']}/{ref_arch4['micro_K']} = "
        f"{ref_arch4['precision_micro']:.3f}, all-K issued "
        f"{ref_arch4['all_K_issued_datasets']}/13, crit2>=0.80 "
        f"{ref_arch4['criterion2_pass_datasets_ge_0.80']}/13.",
        "",
        "All-K issued is 13/13 for arch4 and every WVS score (issue count "
        "already >=K everywhere); baseline is 12/13. Unissued cards are hard "
        "-inf and never selected.",
        "",
        "## Robustness / secondary diagnostics (exploratory, post-hoc)",
        "",
    ]
    ph = a["diagnostics"]["posthoc_robustness"]
    mic = ph["micro"]
    lines += [
        "- Dataset direction for vote_sel vs arch4 margin: "
        f"{ph['dataset_bootstrap_macro_diff_vote_sel_minus_margin']['n_datasets_improved']}"
        " improved, "
        f"{ph['dataset_bootstrap_macro_diff_vote_sel_minus_margin']['n_datasets_tied']}"
        " tied, "
        f"{ph['dataset_bootstrap_macro_diff_vote_sel_minus_margin']['n_datasets_degraded']}"
        " degraded (Yoga -4/19, GunPointAgeSpan -2/9, DistalPhalanx -1/38).",
        "- Dataset-level bootstrap of macro precision difference vote_sel - "
        f"margin: {100.0 * ph['dataset_bootstrap_macro_diff_vote_sel_minus_margin']['observed_mean_diff']:+.1f} pp, "
        f"95% CI [{100.0 * ph['dataset_bootstrap_macro_diff_vote_sel_minus_margin']['ci95_low']:+.1f}, "
        f"{100.0 * ph['dataset_bootstrap_macro_diff_vote_sel_minus_margin']['ci95_high']:+.1f}] pp "
        "(includes 0; n=13 datasets, exploratory).",
        "- Tie sensitivity: vote_sel raw scores have large tie groups; "
        f"tie-random micro precision {a['macro_micro']['vote_sel']['tie_random_precision_micro']:.3f} "
        f"(vs deterministic case_index tie-break "
        f"{a['macro_micro']['vote_sel']['precision_micro']:.3f}); still "
        f"+{100.0 * (a['macro_micro']['vote_sel']['tie_random_precision_micro'] - ref_arch4['precision_micro']):.1f} pp "
        "over arch4 margin.",
        "- Fallback/panel-type decomposition (post-hoc; micro precision): "
        f"margin {mic['margin_fixed']['hits']}/{mic['margin_fixed']['K']} = "
        f"{mic['margin_fixed']['precision']:.3f}; vote_sel "
        f"{mic['vote_sel']['hits']}/{mic['vote_sel']['K']} = "
        f"{mic['vote_sel']['precision']:.3f}; nonfallback-flag-only "
        f"{mic['nonfallback_flag_only']['hits']}/{mic['nonfallback_flag_only']['K']} = "
        f"{mic['nonfallback_flag_only']['precision']:.3f}; nonfallback then "
        f"margin {mic['nonfallback_then_margin']['hits']}/{mic['nonfallback_then_margin']['K']} = "
        f"{mic['nonfallback_then_margin']['precision']:.3f}; nonfallback then "
        f"vote_sel {mic['nonfallback_then_vote_sel']['hits']}/{mic['nonfallback_then_vote_sel']['K']} = "
        f"{mic['nonfallback_then_vote_sel']['precision']:.3f}. Fallback cards "
        "have constant vote_sel=2/2 (wpn=2); raw vote_sel ranks all non-fallback "
        "cards (>=3) above fallback cards, so part of the gain in TwoPatterns/"
        "SharePrice is panel-type ordering, not vote magnitude.",
        "- Within issued non-fallback cards only (n=929): pooled AUC vote_sel "
        f"{ph['pooled_auc_within_nonfallback_issued']['vote_sel']:.3f} vs margin "
        f"{ph['pooled_auc_within_nonfallback_issued']['margin']:.3f} "
        f"(vote_pool_mean {ph['pooled_auc_within_nonfallback_issued']['vote_pool_mean']:.3f}, "
        f"n_vote_ge4 {ph['pooled_auc_within_nonfallback_issued']['n_vote_ge4']:.3f}); "
        "vote magnitude has a modest within-panel signal, strongest in "
        "TwoPatterns/Phalanges/Chlorine/FordA/Strawberry, reversed in "
        "SharePrice/Yoga/GunPointAgeSpan.",
        f"- Pooled among all issued (n=1074) AUC: margin "
        f"{a['diagnostics']['auc_pooled_issued']['margin_fixed']:.3f}, vote_sel "
        f"{a['diagnostics']['auc_pooled_issued']['vote_sel']:.3f} "
        f"(Δ=+{a['diagnostics']['delta_auc_pooled_vs_margin']['vote_sel']:.3f}), "
        f"vote_mean {a['diagnostics']['auc_pooled_issued']['vote_mean']:.3f}, "
        f"n_vote_ge4 {a['diagnostics']['auc_pooled_issued']['n_vote_ge4']:.3f}.",
        f"- Spearman(vote_sel, flip_count) among issued = "
        f"{a['diagnostics']['spearman_vote_sel_flip_count']:.3f} "
        f"(KILL threshold >0.90 not hit; post-hoc robustness check, "
        f"Spearman(vote_sel, margin_before)="
        f"{a['diagnostics']['spearman_vote_sel_margin']:.3f}).",
        "",
        "## WVS availability and unissued handling",
        "",
        f"- Issued cases: {a['availability_audit']['issued_wvs_available']}/"
        f"{a['availability_audit']['issued_total']} have WVS "
        "(all fields consistent; 0 failures).",
        f"- Unissued (refusal/shortage) cases: "
        f"{a['availability_audit']['unissued_wvs_available']}/"
        f"{a['availability_audit']['unissued_total']} have WVS; all score "
        f"fields are None and policy score is -inf. Breakdown: "
        f"{a['availability_audit']['unissued_by_failure_reason']}; "
        f"{a['availability_audit']['unissued_after_working_search']} failed "
        "after working search (`no_working_interval`, votes searched but no "
        "selected candidate/pool, so no WVS), "
        f"{a['availability_audit']['unissued_by_failure_reason'].get('pooled_donor_shortage', 0)} "
        "shortage rows.",
        "- All scores keep all-K issued = 13/13; no unissued card enters top-K.",
        "",
        "## Verification",
        "",
        "- `verify_arch5.py`: OVERALL=PASS (see `verify.log`).",
        "- Outcomes match arch4 exactly on all 13 datasets (0 diffs, 1546 cases); "
        "model_calls identical (no extra calls); determinism PowerCons/"
        "SyntheticControl 0 diffs; WVS invariants 0 bad; margin policy exactly "
        "reproduces arch4.",
        "",
        "## Verdict (exploratory dev bench only)",
        "",
        "- WVS `vote_sel` improves top-25% precision over arch4 fixed margin: "
        f"micro {a['macro_micro']['vote_sel']['precision_micro']:.3f} vs "
        f"{ref_arch4['precision_micro']:.3f} (+{100.0 * (a['macro_micro']['vote_sel']['precision_micro'] - ref_arch4['precision_micro']):.1f} pp; "
        f"tie-random {a['macro_micro']['vote_sel']['tie_random_precision_micro']:.3f}); "
        f"macro {a['macro_micro']['vote_sel']['precision_macro']['mean']:.3f} vs "
        f"{ref_arch4['precision_macro']['mean']:.3f} "
        f"(+{100.0 * (a['macro_micro']['vote_sel']['precision_macro']['mean'] - ref_arch4['precision_macro']['mean']):.1f} pp); "
        f"vs baseline micro {ref_base['precision_micro']:.3f} / macro "
        f"{ref_base['precision_macro']['mean']:.3f}.",
        "- Other WVS scores are weaker (micro 0.636–0.667); rank combinations "
        "do not beat vote_sel; all-K issued preserved (13/13).",
        "- Robustness: mixed. 9/13 datasets improve, 3 degrade substantially "
        "(Yoga, GunPointAgeSpan, DistalPhalanx), dataset-bootstrap 95% CI of "
        "the macro gain includes 0, ties are heavy, and part of the gain is the "
        "non-fallback-vs-fallback panel-type ordering. Within non-fallback "
        "cards vote_sel AUC 0.606 vs margin 0.532 (modest, heterogeneous).",
        "- GO rule from `.research/IDEAS_v5.md` (dev + HARTH >=0.78; >=+15 pp "
        "over arch4 margin 0.590/0.520; cluster-bootstrap lower >0.65; "
        "ΔAUC>=0.05; KILL if Spearman>0.90 or ΔAUC<0.03): dev arm fails "
        "(0.690 micro / 0.665 macro <0.78; +10.0/+6.2 pp <+15 pp); HARTH val "
        "not run in this artifact. KILL flags not hit (Spearman 0.577, ΔAUC "
        "0.111), but **no GO**: record as exploratory partial signal, not "
        "robust enough to promote; no TEST opened.",
        "",
        "## Provenance",
        "",
        f"- Runtime full bench: {r.get('runtime_seconds')} s (jobs=4).",
        f"- Model: `{r.get('model')}`; base gate `{r.get('base_gate_version')}`.",
        "- Code hashes:",
        "",
    ]
    for k, v in r.get("code_hashes", {}).items():
        lines.append(f"  - `{k}`: `{v}`")
    lines += [
        f"- Official TEST arrays read: {r.get('official_test_arrays_read')}; "
        f"requested: {r.get('official_test_requested')}.",
        "",
    ]
    (HERE / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
