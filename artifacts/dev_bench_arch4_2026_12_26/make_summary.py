#!/usr/bin/env python3
"""Assemble summary.md for arch4 (variant A + deterministic fallback)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV_BENCH = HERE.parent / "dev_bench_2026_12_26"
ARCH3 = HERE.parent / "dev_bench_arch3_2026_12_26"
sys.path.insert(0, str(DEV_BENCH))
from run_dev_bench import aggregate_datasets  # noqa: E402

SUBSET = [
    "PhalangesOutlinesCorrect",
    "DistalPhalanxOutlineCorrect",
    "MiddlePhalanxOutlineCorrect",
    "FordA",
    "SyntheticControl",
    "PowerCons",
]


def pct(x):
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


def main() -> int:
    r = json.loads((HERE / "report.json").read_text(encoding="utf-8"))
    base = json.loads((DEV_BENCH / "report.json").read_text(encoding="utf-8"))
    arch3 = json.loads((ARCH3 / "report_A.json").read_text(encoding="utf-8"))
    base_by = {d["dataset"]: d for d in base["datasets"]}
    arch3_by = {d["dataset"]: d for d in arch3["datasets"]}
    ds_by = {d["dataset"]: d for d in r["datasets"]}

    lines = [
        "# Development architecture iteration 4: working-panel voting (A) "
        "with deterministic fallback",
        "",
        "**Status:** exploratory development bench only, **NOT confirmatory**; "
        "TRAIN/validation only, no official TEST arrays requested or read.",
        "",
        "## Pre-registered rules (see `protocol.md`)",
        "",
        "- **Variant A + fallback:** working panel = 6 nearest target donors "
        "`pool[:6]`, working-success iff >=3/6 flips; other gates unchanged "
        "on the 6 working donors; seam/delay held-out `pool[6:8]`; pooled "
        "transport `m=8,k=4` on `pool[6:14]`. If eligible target donor pool "
        "`< 14` or `< 2` distinct donor records, that card falls back to the "
        "original baseline rule (2 working donors 2/2, held-out `pool[2:4]`, "
        "pooled `pool[2:10]`). No threshold tuning.",
        "- Baseline = `dev_bench_2026_12_26/report.json` (same 13 datasets). "
        "Arch3 A = `dev_bench_arch3_2026_12_26/report_A.json` (6-dataset "
        "subset, no fallback).",
        "",
        "## Per-dataset results (full 13-dataset bench)",
        "",
        "| Dataset | n | issued new (base) | L3+^pool new (base) | "
        "transport new (base) | spec new (base) | policy top25 new (base) | "
        "pool short new (base) | fallback n/issued/short | ref gate / policy new |",
        "|---|---:|---|---|---|---|---|---:|---|---|",
    ]
    for name in r["dataset_names"]:
        d = ds_by[name]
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
            f"({b['pooled_donor_shortage_cases']}) "
            f"| {s['fallback_cases']}/{s['fallback_issued_cases']}/"
            f"{s['fallback_shortage_cases']} "
            f"| {'PASS' if s['gate_reference_pass_descriptive'] else 'fail'}"
            f" / {'PASS' if s['policy_top25_pass'] else 'fail'} |"
        )

    lines += [
        "",
        "## Aggregate full 13-dataset bench",
        "",
        "| Metric | arch4 macro mean/median | base macro mean/median | "
        "arch4 micro | base micro |",
        "|---|---|---|---|---|",
    ]
    agg = r["aggregate"]["macro_dataset_mean_median"]
    agg_m = r["aggregate"]["micro_pooled_cases"]
    b_agg = r["baseline_full_aggregate"]["macro_dataset_mean_median"]
    b_m = r["baseline_full_aggregate"]["micro_pooled_cases"]

    def row(label, key, micro_label, micro_ab, micro_b):
        return (
            f"| {label} | {pct(agg[key]['mean'])} / "
            f"{pct(agg[key]['median'])} | "
            f"{pct(b_agg[key]['mean'])} / {pct(b_agg[key]['median'])} | "
            f"{micro_label(micro_ab)} | {micro_label(micro_b)} |"
        )

    lines += [
        row("issued", "issued_fraction",
            lambda m: f"{m['issued_count']}/{m['n_cases']} "
                      f"({pct(m['issued_fraction'])})",
            agg_m, b_m),
        row("L3+^pool", "L3plus_pool_rate",
            lambda m: f"{m['L3plus_pool_count']}/{m['n_cases']} "
                      f"({pct(m['L3plus_pool_rate'])})",
            agg_m, b_m),
        row("transport (issued)", "transport_issued_rate",
            lambda m: f"{m['transport_issued_count']}/"
                      f"{m['issued_count']} ({pct(m['transport_issued_rate'])})",
            agg_m, b_m),
        row("specificity (issued)", "specificity_issued_rate",
            lambda m: f"{m['specificity_issued_count']}/"
                      f"{m['issued_count']} ({pct(m['specificity_issued_rate'])})",
            agg_m, b_m),
        row("policy top25 prec", "policy_top25_precision",
            lambda m: f"{m['policy_top25_hits']}/"
                      f"{m['policy_top25_K']} "
                      f"({pct(m['policy_top25_precision_hits_over_K'])})",
            agg_m, b_m),
    ]

    # 6-dataset subset comparison: arch4 vs arch3 A vs baseline.
    sub_new = aggregate_datasets([ds_by[n] for n in SUBSET])
    sub_a = aggregate_datasets([arch3_by[n] for n in SUBSET])
    sub_b = aggregate_datasets([base_by[n] for n in SUBSET])
    lines += [
        "",
        "## 6-dataset subset vs arch3 variant A (no fallback) and baseline",
        "",
        "| Dataset | n | issued arch4 (arch3A / base) | "
        "L3+ arch4 (arch3A / base) | transport arch4 (arch3A / base) | "
        "spec arch4 (arch3A / base) | fallback n |",
        "|---|---:|---|---|---|---|---:|",
    ]
    for name in SUBSET:
        s = ds_by[name]["summary"]
        a = arch3_by[name]["summary"]
        b = base_by[name]["summary"]
        lines.append(
            f"| {name} | {s['n_eval']} "
            f"| {s['issued_count']} ({a['issued_count']} / {b['issued_count']}) "
            f"| {s['L3plus_pool_count']} "
            f"({a['L3plus_pool_count']} / {b['L3plus_pool_count']}) "
            f"| {pct(s['transport_issued_rate'])} "
            f"({pct(a['transport_issued_rate'])} / "
            f"{pct(b['transport_issued_rate'])}) "
            f"| {pct(s['specificity_issued_rate'])} "
            f"({pct(a['specificity_issued_rate'])} / "
            f"{pct(b['specificity_issued_rate'])}) "
            f"| {s['fallback_cases']} |"
        )
    lines += [
        "",
        "| Metric (subset) | arch4 macro | arch3A macro | base macro | "
        "arch4 micro | arch3A micro | base micro |",
        "|---|---|---|---|---|---|---|",
    ]

    def srow(label, key, fmt):
        return (
            f"| {label} "
            f"| {pct(sub_new['macro_dataset_mean_median'][key]['mean'])} "
            f"| {pct(sub_a['macro_dataset_mean_median'][key]['mean'])} "
            f"| {pct(sub_b['macro_dataset_mean_median'][key]['mean'])} "
            f"| {fmt(sub_new['micro_pooled_cases'])} "
            f"| {fmt(sub_a['micro_pooled_cases'])} "
            f"| {fmt(sub_b['micro_pooled_cases'])} |"
        )

    lines += [
        srow("issued", "issued_fraction",
             lambda m: f"{m['issued_count']}/{m['n_cases']} "
                       f"({pct(m['issued_fraction'])})"),
        srow("L3+^pool", "L3plus_pool_rate",
             lambda m: f"{m['L3plus_pool_count']}/{m['n_cases']} "
                       f"({pct(m['L3plus_pool_rate'])})"),
        srow("transport (issued)", "transport_issued_rate",
             lambda m: f"{m['transport_issued_count']}/"
                       f"{m['issued_count']} "
                       f"({pct(m['transport_issued_rate'])})"),
        srow("specificity (issued)", "specificity_issued_rate",
             lambda m: f"{m['specificity_issued_count']}/"
                       f"{m['issued_count']} "
                       f"({pct(m['specificity_issued_rate'])})"),
        srow("policy top25 prec", "policy_top25_precision",
             lambda m: f"{m['policy_top25_hits']}/"
                       f"{m['policy_top25_K']} "
                       f"({pct(m['policy_top25_precision_hits_over_K'])})"),
    ]

    lines += [
        "",
        "## Fallback logic verification",
        "",
        "- Fallback predicate (`pool < 14` or `< 2` distinct donor records) "
        "triggered only on insufficient support:",
    ]
    for name in r["dataset_names"]:
        d = ds_by[name]
        cases = d["cases"]
        fb = [c for c in cases if c.get("fallback_used")]
        if not fb:
            continue
        pools = sorted({c.get("pool_eligible_donors") for c in cases})
        targets = sorted({c.get("target") for c in fb})
        pred = r["consistency_checks"]["fallback_predicate"][name]
        lines.append(
            f"  - {name}: fallback {len(fb)}/{len(cases)} cases; "
            f"pool sizes {pools}; fallback targets {targets}; "
            f"fallback_on_sufficient="
            f"{len(pred['fallback_on_sufficient'])}; "
            f"no_fallback_on_insufficient="
            f"{len(pred['no_fallback_on_insufficient'])}."
        )
    fvb = r["consistency_checks"]["fallback_vs_baseline"]
    lines.append(
        "- Fallback cases vs baseline report outcomes (issued/gates/"
        "failure/intervals/flip counts/pooled donor records): "
        + ("all exact matches"
           if all(v["passed"] for v in fvb.values())
           else "MISMATCH")
        + f" ({ {k: v['n_cases'] for k, v in fvb.items()} })."
    )
    sva = r["consistency_checks"]["sufficient_vs_arch3_A"]
    lines.append(
        "- Non-fallback subset cases vs arch3 variant A outcomes: "
        + ("all exact matches"
           if all(v["passed"] for v in sva.values())
           else "MISMATCH")
        + f" ({ {k: v['n_cases'] for k, v in sva.items()} })."
    )
    lines.append(
        f"- Determinism: performed={r['determinism_check']['performed']}, "
        f"passed={r['determinism_check']['passed']} "
        f"({ {k: v['n_diffs'] for k, v in r['determinism_check']['datasets'].items()} } diffs)."
    )
    lines.append(f"- Runtime: {r['runtime_seconds']:.1f}s.")

    lines += [
        "",
        "## Failure reasons per dataset (arch4)",
        "",
    ]
    for name in r["dataset_names"]:
        s = ds_by[name]["summary"]
        lines.append(f"- {name}: {s['failure_reasons']}")

    lines += [
        "",
        "## Notes and limitations",
        "",
        "- Exploratory dev bench only; full 13-dataset TRAIN/val bench; no TEST "
        "read; no confirmatory claim; no threshold tuning.",
        "- Window-level splits on aeon/UCR datasets without record IDs; windows "
        "may be correlated, so effective n is smaller than case count.",
        "- Fallback is deterministic and based only on eligible target-donor "
        "support (pool < 14 or < 2 distinct donor records); it restores the "
        "baseline rule for insufficient-support cards (notably all "
        "SyntheticControl cards, plus low-support target classes in "
        "TwoPatterns/ChlorineConcentration/SharePriceIncrease).",
        "- Fallback cases are exact baseline replicas; sufficient-support "
        "cases are exact arch3-A replicas (verified case-by-case).",
    ]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
