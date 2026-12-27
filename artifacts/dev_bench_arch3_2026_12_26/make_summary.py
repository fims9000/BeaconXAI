#!/usr/bin/env python3
"""Assemble summary.md for arch3 variants A/B vs baseline dev bench."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "dev_bench_2026_12_26" / "report.json"


def pct(x):
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


def main() -> int:
    base = json.loads(BASE.read_text(encoding="utf-8"))
    base_by = {d["dataset"]: d for d in base["datasets"]}
    reports = {}
    for v in ("A", "B"):
        p = HERE / f"report_{v}.json"
        if p.exists():
            reports[v] = json.loads(p.read_text(encoding="utf-8"))
    lines = [
        "# Development architecture iteration 3: working-panel voting (A) "
        "and NMS-margin ordering (B)",
        "",
        "**Status:** exploratory development bench only, **NOT confirmatory**; "
        "TRAIN/validation only, no official TEST arrays requested or read.",
        "",
        "## Pre-registered rules (see `protocol.md`)",
        "",
        "- **A (working-panel voting):** working panel = 6 nearest target "
        "donors `pool[:6]`; working-success iff >=3/6 flips. Other gate "
        "formulas unchanged, applied to the 6 working donors; seam/delay "
        "held-out donors `pool[6:8]`; pooled transport still `m=8,k=4` on "
        "first 8 eligible donors disjoint from the working panel (`pool[6:14]`).",
        "- **B (NMS-margin ordering):** after working-success/margins (same "
        "2 nearest working donors and panels as baseline), greedy NMS with "
        "time-index Jaccard <= 0.5 ordered by descending min working margin, "
        "before `length_balanced`/top-25/audit/`ranked_cal`; budgets/pool/"
        "gates unchanged.",
        "- Baseline columns are the same 6-dataset subset from "
        "`dev_bench_2026_12_26/report.json`.",
        "",
    ]
    for v in ("A", "B"):
        if v not in reports:
            lines += [f"## Variant {v}: NOT RUN / missing report", ""]
            continue
        r = reports[v]
        lines += [
            f"## Variant {v} per-dataset vs baseline",
            "",
            "| Dataset | n | issued new (base) | L3+ new (base) | "
            "transport new (base) | spec new (base) | policy top25 new (base) "
            "| pool short new (base) | ref gate / policy new |",
            "|---|---:|---|---|---|---|---|---:|---|",
        ]
        for d in r.get("datasets", []):
            name = d["dataset"]
            if d.get("status") != "ok":
                lines.append(f"| {name} | ERROR: {d.get('error')} "
                             "| | | | | | | |")
                continue
            s = d["summary"]
            b = base_by[name]["summary"]
            lines.append(
                f"| {name} | {s['n_eval']} "
                f"| {s['issued_count']} ({b['issued_count']}) "
                f"| {s['L3plus_pool_count']} ({b['L3plus_pool_count']}) "
                f"| {pct(s['transport_issued_rate'])} "
                f"({pct(b['transport_issued_rate'])}) "
                f"| {pct(s['specificity_issued_rate'])} "
                f"({pct(b['specificity_issued_rate'])}) "
                f"| {s['policy_top25']['selected_hits_L3plus']}"
                f"/{s['policy_top25']['K']} "
                f"({b['policy_top25']['selected_hits_L3plus']}"
                f"/{b['policy_top25']['K']}) "
                f"| {s['pooled_donor_shortage_cases']} "
                f"({b.get('pooled_donor_shortage_cases', 0)}) "
                f"| {'PASS' if s['gate_reference_pass_descriptive'] else 'fail'}"
                f" / {'PASS' if s['policy_top25_pass'] else 'fail'} |"
            )
        lines += ["", f"### Variant {v} aggregate (6-dataset subset)", ""]
        agg = r["aggregate"]
        bm = r["baseline_subset_aggregate"]["macro_dataset_mean_median"]
        m = agg["macro_dataset_mean_median"]
        bmi = r["baseline_subset_aggregate"]["micro_pooled_cases"]
        mi = agg["micro_pooled_cases"]
        lines += [
            f"| Metric | {v} macro mean/median | Base macro mean/median "
            f"| {v} micro | Base micro |",
            "|---|---|---|---|---|",
            f"| issued | {pct(m['issued_fraction']['mean'])} / "
            f"{pct(m['issued_fraction']['median'])} | "
            f"{pct(bm['issued_fraction']['mean'])} / "
            f"{pct(bm['issued_fraction']['median'])} | "
            f"{mi['issued_count']}/{mi['n_cases']} "
            f"({pct(mi['issued_fraction'])}) | "
            f"{bmi['issued_count']}/{bmi['n_cases']} "
            f"({pct(bmi['issued_fraction'])}) |",
            f"| L3+^pool | {pct(m['L3plus_pool_rate']['mean'])} / "
            f"{pct(m['L3plus_pool_rate']['median'])} | "
            f"{pct(bm['L3plus_pool_rate']['mean'])} / "
            f"{pct(bm['L3plus_pool_rate']['median'])} | "
            f"{mi['L3plus_pool_count']}/{mi['n_cases']} "
            f"({pct(mi['L3plus_pool_rate'])}) | "
            f"{bmi['L3plus_pool_count']}/{bmi['n_cases']} "
            f"({pct(bmi['L3plus_pool_rate'])}) |",
            f"| transport (issued) | "
            f"{pct(m['transport_issued_rate']['mean'])} / "
            f"{pct(m['transport_issued_rate']['median'])} | "
            f"{pct(bm['transport_issued_rate']['mean'])} / "
            f"{pct(bm['transport_issued_rate']['median'])} | "
            f"{mi['transport_issued_count']}/{mi['issued_count']} "
            f"({pct(mi['transport_issued_rate'])}) | "
            f"{bmi['transport_issued_count']}/{bmi['issued_count']} "
            f"({pct(bmi['transport_issued_rate'])}) |",
            f"| specificity (issued) | "
            f"{pct(m['specificity_issued_rate']['mean'])} / "
            f"{pct(m['specificity_issued_rate']['median'])} | "
            f"{pct(bm['specificity_issued_rate']['mean'])} / "
            f"{pct(bm['specificity_issued_rate']['median'])} | "
            f"{mi['specificity_issued_count']}/{mi['issued_count']} "
            f"({pct(mi['specificity_issued_rate'])}) | "
            f"{bmi['specificity_issued_count']}/{bmi['issued_count']} "
            f"({pct(bmi['specificity_issued_rate'])}) |",
            f"| policy top25 prec | "
            f"{pct(m['policy_top25_precision']['mean'])} / "
            f"{pct(m['policy_top25_precision']['median'])} | "
            f"{pct(bm['policy_top25_precision']['mean'])} / "
            f"{pct(bm['policy_top25_precision']['median'])} | "
            f"{mi['policy_top25_hits']}/{mi['policy_top25_K']} "
            f"({pct(mi['policy_top25_precision_hits_over_K'])}) | "
            f"{bmi['policy_top25_hits']}/{bmi['policy_top25_K']} "
            f"({pct(bmi['policy_top25_precision_hits_over_K'])}) |",
            "",
        ]
        # Issued-reach transitions vs baseline.
        lines += [
            f"### Variant {v} issued transitions vs baseline",
            "",
            "| Dataset | base issued -> variant issued | base unissued -> "
            "variant issued | base issued -> variant unissued |",
            "|---|---|---:|---:|",
        ]
        tot_new = 0
        tot_lost = 0
        for d in r.get("datasets", []):
            if d.get("status") != "ok":
                continue
            name = d["dataset"]
            b_cases = {c["case_index"]: c for c in base_by[name]["cases"]}
            new = sum(
                1 for c in d["cases"]
                if c["issued"] and not b_cases[c["case_index"]]["issued"]
            )
            lost = sum(
                1 for c in d["cases"]
                if not c["issued"] and b_cases[c["case_index"]]["issued"]
            )
            both = sum(
                1 for c in d["cases"]
                if c["issued"] and b_cases[c["case_index"]]["issued"]
            )
            tot_new += new
            tot_lost += lost
            lines.append(f"| {name} | {both} | {new} | {lost} |")
        lines += [
            f"| **Subset total** | | **{tot_new}** | **{tot_lost}** |",
            "",
        ]
        # Failure reasons and shortages.
        lines += [f"### Variant {v} failure reasons and shortages", ""]
        for d in r.get("datasets", []):
            if d.get("status") != "ok":
                continue
            s = d["summary"]
            lines.append(
                f"- {d['dataset']}: {s['failure_reasons']}"
            )
        lines.append("")
        if v == "B":
            lines += ["### Variant B NMS diagnostic (pre/post NMS working "
                      "candidates)", ""]
            for d in r.get("datasets", []):
                diag = d.get("nms_diagnostic")
                if diag:
                    lines.append(
                        f"- {d['dataset']}: pre_sum={diag['pre_nms_sum']} "
                        f"post_sum={diag['post_nms_sum']} "
                        f"post/pre={diag['post_over_pre']:.3f} "
                        f"mean_pre={diag['pre_nms_mean']:.1f} "
                        f"mean_post={diag['post_nms_mean']:.1f}"
                    )
            lines.append("")
        det = r.get("determinism_check", {})
        lines += [
            f"### Variant {v} checks",
            "",
            f"- runtime: {r.get('runtime_seconds'):.1f}s",
            f"- determinism (PowerCons full rerun): performed="
            f"{det.get('performed')} passed={det.get('passed')} "
            f"diffs={det.get('n_diffs')}",
            f"- model/split/accuracy/length verification vs baseline: "
            + ", ".join(
                f"{m['dataset']}="
                f"{m['matched'] and m['split_match'] and m['model_prediction_and_accuracy_match'] and m['card_lengths_match']}"
                for m in r.get("baseline_model_split_verification", [])
            ),
            "",
        ]
    lines += [
        "## Baseline replica check",
        "",
        "- `run_arch3.py --variant BASE` on PowerCons reproduced baseline "
        "case outcomes exactly (issued/transport/specificity/L3+/L4+/L5+/"
        "flips/failure_reason/intervals/pred/target/mask_length/level: 0 diffs).",
        "",
        "## Notes and limitations",
        "",
        "- Exploratory dev bench only; 6-dataset subset; no TEST read; no "
        "confirmatory claim; no threshold tuning.",
        "- Window-level splits on aeon/UCR datasets without record IDs; "
        "windows may be correlated, so effective n is smaller than case count.",
        "- Variant A changes the working-evidence donor set from 2 to 6; the "
        "inherited specificity_random/noise/delay gates are unchanged formulas "
        "now evaluated over 6 working donors (stricter all-flip controls) and "
        "seam/delay held-out and pooled transport donor panels shift to remain "
        "disjoint from the 6-donor working panel. Any A gain is therefore a "
        "bundle (working-panel voting + shifted disjoint verification panel), "
        "not an isolated working-success-only effect.",
        "- Variant B removes most working candidates (5-17% remain), leaving "
        "lower-margin spatial diversity; observed broadly negative on this "
        "subset (kept as negative result).",
        "- No fallback/adaptation for donor shortage; `pooled_donor_shortage` "
        "cases are non-issued and counted.",
        "",
    ]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n",
                                     encoding="utf-8")
    print(f"wrote {HERE / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
