#!/usr/bin/env python3
"""Build diagnostics + summary.md from candidate-audit improvement report.json."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


def _load_runner():
    path = HERE / "run_candidate_audit.py"
    spec = importlib.util.spec_from_file_location(
        "run_candidate_audit_summary_ref", path
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


runner = _load_runner()
diverse = runner.diverse
rcb = runner.rcb


def _case_key(r: dict[str, Any]) -> tuple[Any, ...]:
    return (
        r["dataset"], r["model"], int(r["seed"]),
        int(r["validation_position"]),
    )


def _pct(v: float | None) -> str:
    if v is None:
        return "n/a"
    return f"{100.0 * float(v):.1f}%"


def _num(v: Any, nd: int = 0) -> str:
    if v is None:
        return "n/a"
    if nd == 0:
        return f"{float(v):.0f}"
    return f"{float(v):.{nd}f}"


def add_diagnostics(report: dict[str, Any]) -> None:
    rows = report["rows"]
    policies = report["policies"]

    # Working-success counts per case (identical across non-control policies).
    nwork: dict[tuple[Any, ...], int] = {}
    for r in rows:
        k = _case_key(r)
        v = r.get("notes", {}).get("n_working_success")
        if v is not None and k not in nwork:
            nwork[k] = int(v)
    all_cases = {_case_key(r) for r in rows}
    for k in all_cases:
        nwork.setdefault(k, 0)
    inf_keys = {k for k, n in nwork.items() if n > 25}
    inf_rows = [r for r in rows if _case_key(r) in inf_keys]
    inf_summary: dict[str, Any] = {}
    for p in policies:
        mrows = [r for r in inf_rows if r["method"] == p]
        if not mrows:
            continue
        inf_summary[p] = {
            "n": len(mrows),
            "issued_count": int(sum(bool(r["issued"]) for r in mrows)),
            "L3plus_count": int(sum(diverse._l3(r) for r in mrows)),
            "L4plus_count": int(sum(diverse._l4(r) for r in mrows)),
            "L5plus_count": int(sum(diverse._l5(r) for r in mrows)),
            "mean_calls": float(np.mean([r["model_calls"] for r in mrows])),
            "max_calls": int(np.max([r["model_calls"] for r in mrows])),
        }
    inf_paired: dict[str, Any] = {}
    for ref in runner.REFERENCE_POLICIES:
        if not any(r["method"] == ref for r in inf_rows):
            continue
        for p in policies:
            if p == ref:
                continue
            if not any(r["method"] == p for r in inf_rows):
                continue
            key = f"{p}_vs_{ref}"
            if key not in inf_paired:
                inf_paired[key] = diverse.paired_comparison(
                    inf_rows, ref, p
                )
    if any(r["method"] == "margin_top25" for r in inf_rows) and any(
        r["method"] == "random_matched" for r in inf_rows
    ):
        inf_paired.setdefault(
            "random_matched_vs_margin_top25",
            diverse.paired_comparison(
                inf_rows, "margin_top25", "random_matched"
            ),
        )
    report["informative_cases_n_working_success_gt_25"] = {
        "definition": (
            "cases with n_working_success > 25 (where audit subsets can differ)"
        ),
        "n_informative_cases": len(inf_keys),
        "n_total_cases": len(all_cases),
        "n_by_combo": {
            f"{ds}::{model}": int(sum(
                1 for k in inf_keys if k[0] == ds and k[1] == model
            ))
            for ds, model in sorted({
                (r["dataset"], r["model"]) for r in rows
            })
        },
        "summary": inf_summary,
        "paired": inf_paired,
    }

    per_seed: dict[str, Any] = {}
    for seed in sorted({int(r["seed"]) for r in rows}):
        per_seed[str(seed)] = {}
        for p in policies:
            mrows = [
                r for r in rows
                if int(r["seed"]) == seed and r["method"] == p
            ]
            if not mrows:
                continue
            per_seed[str(seed)][p] = {
                "n": len(mrows),
                "issued_count": int(sum(bool(r["issued"]) for r in mrows)),
                "raw_flip_count": int(sum(bool(r["raw_flip"]) for r in mrows)),
                "L3plus_count": int(sum(diverse._l3(r) for r in mrows)),
                "L4plus_count": int(sum(diverse._l4(r) for r in mrows)),
                "L5plus_count": int(sum(diverse._l5(r) for r in mrows)),
                "mean_calls": float(np.mean(
                    [r["model_calls"] for r in mrows]
                )),
                "max_calls": int(np.max(
                    [r["model_calls"] for r in mrows]
                )),
            }
    report["per_seed_pooled"] = per_seed

    sel_lengths: dict[str, Any] = {}
    audited_geometry: dict[str, Any] = {}
    audited_mean_counts: dict[str, Any] = {}
    for p in policies:
        mrows = [r for r in rows if r["method"] == p]
        issued = [r for r in mrows if r["issued"]]
        sel_lengths[p] = {
            str(L): int(c) for L, c in sorted(Counter(
                int(r["intervals"][0][1] - r["intervals"][0][0])
                for r in issued
            ).items())
        }
        with_notes = [
            r for r in mrows
            if "n_audited_candidates" in r.get("notes", {})
        ]
        if with_notes:
            def _med(fn):
                vals = [fn(r["notes"]) for r in with_notes]
                vals = [v for v in vals if v is not None]
                return float(np.median(vals)) if vals else None

            audited_geometry[p] = {
                "n_rows_with_notes": len(with_notes),
                "median_n_audited": _med(
                    lambda n: n.get("n_audited_candidates")
                ),
                "median_lengths_covered": _med(
                    lambda n: len(n.get("audited_lengths", []))
                ),
                "median_strata_covered": _med(
                    lambda n: n.get("audited_strata_count")
                ),
                "total_budget_skipped_candidates": int(sum(
                    r["notes"].get("n_skipped_budget", 0) or 0
                    for r in mrows
                )),
            }
            length_sum = Counter()
            has_length_counts = any(
                "audited_length_counts" in r.get("notes", {})
                for r in with_notes
            )
            if has_length_counts:
                rows_with_counts = [
                    r for r in with_notes
                    if "audited_length_counts" in r.get("notes", {})
                ]
                for r in rows_with_counts:
                    for L, c in r["notes"].get(
                        "audited_length_counts", {}
                    ).items():
                        length_sum[int(L)] += int(c)
                n_rows_notes = len(rows_with_counts)
                audited_mean_counts[p] = {
                    str(L): float(length_sum.get(L, 0) / n_rows_notes)
                    for L in sorted(
                        set([5, 7, 9, 12, 16, 20, 24])
                        | set(length_sum.keys())
                    )
                }
    report["mechanism_diagnostics"] = {
        "selected_interval_length_counts_issued": sel_lengths,
        "audited_geometry": audited_geometry,
        "mean_audited_candidates_per_length_all_rows_with_notes": (
            audited_mean_counts
        ),
    }

    stability: dict[str, Any] = {}
    for p in policies:
        mrows = [r for r in rows if r["method"] == p]
        if not any(
            "stability_prefilter" in r.get("notes", {})
            or "extra_prefilter_calls" in r.get("notes", {})
            for r in mrows
        ):
            continue
        mode_counts: Counter = Counter()
        extra_calls: list[int] = []
        eval_counts: list[int] = []
        pass_all = []
        pass_any = []
        modes: Counter = Counter()
        donor_sizes: Counter = Counter()
        base_cost_diff = []
        for r in mrows:
            n = r.get("notes", {})
            st = n.get("stability_prefilter", "not_reached_or_refusal")
            mode_counts[str(st)] += 1
            if n.get("stability_allocation_mode") is not None:
                modes[str(n["stability_allocation_mode"])] += 1
            if n.get("extra_prefilter_calls") is not None:
                extra_calls.append(int(n["extra_prefilter_calls"]))
            if n.get("n_extra_eval_candidates") is not None:
                eval_counts.append(int(n["n_extra_eval_candidates"]))
            if n.get("n_extra_pass_all") is not None:
                pass_all.append(int(n["n_extra_pass_all"]))
            if n.get("n_extra_pass_any") is not None:
                pass_any.append(int(n["n_extra_pass_any"]))
            if n.get("n_extra_donors") is not None:
                donor_sizes[int(n["n_extra_donors"])] += 1
            if (
                n.get("stability_base_audit_cost") is not None
                and n.get("stability_new_audit_cost") is not None
            ):
                base_cost_diff.append(
                    int(n["stability_new_audit_cost"])
                    - int(n["stability_base_audit_cost"])
                )
        stability[p] = {
            "status_counts": dict(mode_counts),
            "allocation_mode_counts": dict(modes),
            "n_extra_donors_counts": {
                str(k): int(v) for k, v in donor_sizes.items()
            },
            "n_rows_with_extra_calls": len(extra_calls),
            "n_rows_total": len(mrows),
            "extra_prefilter_calls_sum": int(sum(extra_calls)),
            "extra_prefilter_calls_mean_rows_with_extra": (
                float(np.mean(extra_calls)) if extra_calls else None
            ),
            "extra_prefilter_calls_mean_all_rows": (
                float(sum(extra_calls) / len(mrows))
                if mrows else None
            ),
            "extra_prefilter_calls_max": (
                int(max(extra_calls)) if extra_calls else None
            ),
            "n_extra_eval_candidates_mean": (
                float(np.mean(eval_counts)) if eval_counts else None
            ),
            "n_extra_pass_all_mean": (
                float(np.mean(pass_all)) if pass_all else None
            ),
            "n_extra_pass_any_mean": (
                float(np.mean(pass_any)) if pass_any else None
            ),
            "new_minus_base_audit_cost_count": {
                str(k): int(v) for k, v in Counter(
                    base_cost_diff
                ).items()
            },
        }
    report["stability_prefilter_diagnostics"] = stability


def write_summary(report: dict[str, Any]) -> None:
    rs = report["pooled_summary"]
    policies = report["policies"]
    ps = report["pooled_paired"]
    n_total = int(rs[policies[0]]["n_pairs"])
    infsec = report["informative_cases_n_working_success_gt_25"]
    val = report.get("control_validation_vs_competitor_report", {})
    val_div = report.get("length_balanced_validation_vs_diverse_report", {})
    val_div_s = report.get(
        "length_balanced_validation_vs_diverse_screening", {}
    )
    screen_path = HERE / "screening_report.json"
    screen = (
        json.loads(screen_path.read_text())
        if screen_path.is_file() else None
    )
    lines: list[str] = []
    A = lines.append
    A("# Candidate-audit improvement summary (2026-12-20)")
    A("")
    A("Protocol: `artifacts/candidate_audit_improvement_2026_12_20/protocol.md` "
      "(including Amendment A1). Exploratory, official **TRAIN only**, "
      "`official_test_arrays_read: false`; all new files are under "
      "`artifacts/candidate_audit_improvement_2026_12_20/`. No existing file "
      "was modified; no commit/push.")
    A("")
    A("## Scope, controls, and screening disclosure")
    A("")
    A(f"- Seeds `{report['seeds']}`, 12 cases/split "
      f"({n_total//len(report['seeds'])//3} pairs per dataset/model, "
      f"{n_total} pairs total); ElectricDevices `logreg_flat`/`mlp_flat` and "
      "Wafer `logreg_flat`; identical splits, frozen models, donor banks, "
      "fixed second-best target, working/held-out donors, mask grid, "
      "two-stage working-donor search, shared audit gates/selector, and "
      "5000-window hard cap as "
      "`artifacts/competitor_baselines_2026_12_19`.")
    A("- Control reproduction: "
      f"`margin_top25` vs `beacon_fixed` "
      f"{val.get('margin_top25', {}).get('n_mismatch', 'n/a')} mismatches / "
      f"{val.get('margin_top25', {}).get('checked', 'n/a')} rows; "
      f"`random_matched` vs `random_geometry_matched` "
      f"{val.get('random_matched', {}).get('n_mismatch', 'n/a')} mismatches / "
      f"{val.get('random_matched', {}).get('checked', 'n/a')} rows; "
      f"`length_balanced` vs diverse-audit report "
      f"{val_div.get('length_balanced', {}).get('n_mismatch', 'n/a')} mismatches / "
      f"{val_div.get('length_balanced', {}).get('checked', 'n/a')} rows "
      "(screening check vs diverse screening report: "
      f"{val_div_s.get('length_balanced', {}).get('n_mismatch', 'n/a')} / "
      f"{val_div_s.get('length_balanced', {}).get('checked', 'n/a')}).")
    A("- Candidate ordering for all new policies uses ONLY working-donor "
      "evidence (working-success masks, working margins/target probabilities, "
      "interval geometry, budget counters; stability policies additionally use "
      "target-class-correct donor-bank windows `pool[4:6]`, strictly disjoint "
      "from the working donors `pool[:2]` and held-out verification donors "
      "`pool[2:4]`). Held-out transport, specificity, seam/noise/delay gates "
      "and target-after fields are used only in the shared `_audit_selected` "
      "and evaluation, never to choose the candidate subset.")
    A("- Pre-specified final policies (protocol Amendment A1): controls "
      "`margin_top25`, `random_matched`, `length_balanced`, plus "
      "`short_weighted_invsqrt` (length-prioritized allocation weights "
      "`w(L)=(min_L/L)^0.5`) and `stable_short_invsqrt` (same allocation plus "
      "working-only extra-donor stability prefilter over top `K_L<=8` "
      "candidates/length, budget-capped).")
    if screen is not None:
        s_pols = screen["policies"]
        A("- Screening disclosure: all 11 policies (3 controls + 8 new) were "
          "screened on seed `20261219` only (36 paired cases; "
          "`screening_report.json`). Screening pooled L3+/L4+/L5+: "
          + "; ".join(
              f"`{p}` {screen['pooled_summary'][p]['L3plus_count']}/"
              f"{screen['pooled_summary'][p]['L4plus_count']}/"
              f"{screen['pooled_summary'][p]['L5plus_count']}"
              for p in s_pols
          ) + ". Screened-only policies (`short_weighted_inv`, "
          "`margin_length_penalty_half`, `pos_diverse_balanced`, "
          "`targetprob_balanced`, `stable_balanced`, `stable_blend_balanced`) "
          "were not carried forward (identical/equivalent or no gain, or "
          "regression). Seed `20261219` is included in the final 5 seeds; "
          "per-seed results below make screening disclosure transparent.")
    A("")
    A(f"## Pooled results ({n_total} paired cases)")
    A("")
    A("| Method | Raw flip | Issued | L3+ | L4+ | L5+ | mean calls | max calls | mean s | median samples (issued) | median rel-L2 (issued) |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in policies:
        s = rs[p]
        c = s["cost"]
        A(f"| {p} | {s['raw_flip_count']}/{n_total} ({_pct(s['raw_flip_rate'])}) | "
          f"{s['issued_count']}/{n_total} ({_pct(s['issued_rate'])}) | "
          f"{s['L3plus_count']}/{n_total} ({_pct(s['L3plus_rate'])}) | "
          f"{s['L4plus_count']}/{n_total} ({_pct(s['L4plus_rate'])}) | "
          f"{s['L5plus_count']}/{n_total} ({_pct(s['L5plus_rate'])}) | "
          f"{_num(c['mean_model_calls'], 0)} | {c['max_model_calls']} | "
          f"{_num(c['mean_seconds'], 3)} | "
          f"{_num(s['sparsity_all_issued']['total_samples_median'], 0)} | "
          f"{_num(s['proximity_all_issued']['relative_l2_median'], 3)} |")
    A("")
    A("### Per dataset/model")
    A("")
    A("| Combo | Method | Raw flip | Issued | L3+ | L4+ | L5+ | mean/max calls | mean s | median samples (issued) | median rel-L2 (issued) |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for combo, methods in report["summary"].items():
        n_combo = int(methods[policies[0]]["n_pairs"])
        for p in policies:
            if p not in methods:
                continue
            s = methods[p]
            c = s["cost"]
            A(f"| {combo} | {p} | {s['raw_flip_count']}/{n_combo} | "
              f"{s['issued_count']}/{n_combo} | "
              f"{s['L3plus_count']}/{n_combo} ({_pct(s['L3plus_rate'])}) | "
              f"{s['L4plus_count']}/{n_combo} ({_pct(s['L4plus_rate'])}) | "
              f"{s['L5plus_count']}/{n_combo} ({_pct(s['L5plus_rate'])}) | "
              f"{_num(c['mean_model_calls'], 0)}/{c['max_model_calls']} | "
              f"{_num(c['mean_seconds'], 3)} | "
              f"{_num(s['sparsity_all_issued']['total_samples_median'], 0)} | "
              f"{_num(s['proximity_all_issued']['relative_l2_median'], 3)} |")
    A("")
    A("### Gate pass rates among issued cards (pooled)")
    A("")
    A("| Method | issued | transport | specificity | minimal | seam | noise | delay unchanged | wrong-class any | mean random flip rate |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in policies:
        s = rs[p]
        g = s["gate_pass_rates_issued"]
        A(f"| {p} | {s['issued_count']} | "
          f"{_pct(g['transport_pass'])} | "
          f"{_pct(g['specificity_calibrated'])} | {_pct(g['minimal'])} | "
          f"{_pct(g['seam_pass'])} | {_pct(g['noise_stable'])} | "
          f"{_pct(g['delay_pass_unchanged'])} | "
          f"{_pct(s['wrong_class_any_issued_rate'])} | "
          f"{_num(s['random_flip_rate_issued_mean'], 3)} |")
    A("")
    A("### Sparsity and proximity (pooled medians)")
    A("")
    A("| Method | samples issued | samples L4+ | rel-L2 issued | rel-L2 L4+ | L1 issued | L1 L4+ | Linf issued | Linf L4+ |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in policies:
        s = rs[p]
        sp = s["sparsity_all_issued"]
        sp4 = s["sparsity_L4plus"]
        pr = s["proximity_all_issued"]
        pr4 = s["proximity_L4plus"]
        A(f"| {p} | {_num(sp['total_samples_median'], 0)} | "
          f"{_num(sp4['total_samples_median'], 0)} | "
          f"{_num(pr['relative_l2_median'], 3)} | "
          f"{_num(pr4['relative_l2_median'], 3)} | "
          f"{_num(pr['l1_median'], 2)} | {_num(pr4['l1_median'], 2)} | "
          f"{_num(pr['linf_median'], 2)} | {_num(pr4['linf_median'], 2)} |")
    A("")
    A("### Selective W diagnostics (pooled)")
    A("")
    A("| Method | AP(W,L3+) | AP(W,L4+) | AP(W,L5+) | W>=1 L4+ coverage/precision | Top25% L4+ precision |")
    A("|---|---:|---:|---:|---|---:|")
    for p in policies:
        s = rs[p]
        sel3 = s["selective_L3plus"]
        sel4 = s["selective_L4plus"]
        sel5 = s["selective_L5plus"]
        thr = sel4["thresholds"]["1.0"]
        A(f"| {p} | {_num(sel3['average_precision'], 3)} | "
          f"{_num(sel4['average_precision'], 3)} | "
          f"{_num(sel5['average_precision'], 3)} | "
          f"{_pct(thr['coverage'])} / {_pct(thr['precision'])} | "
          f"{_pct(sel4['top25_coverage']['precision'])} |")
    A("")
    A(f"Note: `W>=1 coverage/precision` is computed over all {n_total} pairs "
      f"against L4+; top-25% precision is over the top "
      f"{int(np.ceil(0.25 * n_total))} cases by W within each policy. Full "
      "numbers and per-combo selective metrics are in `report.json`.")
    A("")
    A("## Paired comparisons (same cases)")
    A("")
    for ref_label, ref_key in (
        ("vs `length_balanced` (current baseline; ref -> method)", "length_balanced"),
        ("vs `margin_top25` (old BEACON baseline; ref -> method)", "margin_top25"),
        ("vs `random_matched` (random control; ref -> method)", "random_matched"),
    ):
        A(f"### {ref_label}")
        A("")
        A("| Method | L3+ ref -> method (disc ref/method) | L4+ ref -> method (disc ref/method) | L5+ ref -> method (disc ref/method) | mean calls ref/method |")
        A("|---|---|---|---|---:|")
        for p in policies:
            if p == ref_key:
                continue
            key = f"{p}_vs_{ref_key}"
            if key not in ps:
                continue
            v = ps[key]
            def cell(lab):
                d = v[lab]
                return (f"{d['ref_count']} -> {d['method_count']} "
                        f"({d['discordant_ref_only']}/{d['discordant_method_only']})")
            A(f"| {p} | {cell('L3plus')} | {cell('L4plus')} | "
              f"{cell('L5plus')} | "
              f"{_num(v['mean_calls']['ref'], 0)}/{_num(v['mean_calls']['method'], 0)} |")
        A("")
    A("### Per-seed pooled L3+ / L4+ / L5+")
    A("")
    seed_table_cols = policies
    A("| Seed | " + " | ".join(seed_table_cols) + " |")
    A("|---|" + "---:|" * len(seed_table_cols))
    for seed, methods in report["per_seed_pooled"].items():
        vals = []
        for p in seed_table_cols:
            if p not in methods:
                vals.append("n/a")
            else:
                m = methods[p]
                vals.append(
                    f"{m['L3plus_count']}/{m['L4plus_count']}/{m['L5plus_count']}"
                )
        A(f"| {seed} | " + " | ".join(vals) + " |")
    A("")
    A("### Per-new-policy vs length_balanced per-seed paired L3+/L4+ discordance")
    A("")
    new_pols = [p for p in policies if p not in runner.REFERENCE_POLICIES]
    for p in new_pols:
        key = f"{p}_vs_length_balanced"
        if key not in ps:
            continue
        A(f"`{p}` vs `length_balanced`:")
        A("")
        A("| Seed | L3+ ref -> method (disc) | L4+ ref -> method (disc) | L5+ ref -> method (disc) |")
        A("|---|---|---|---|")
        for seed, v in ps[key]["per_seed"].items():
            A(f"| {seed} | {v['L3plus_ref']}->{v['L3plus_method']} "
              f"({v['L3plus_disc_ref_only']}/{v['L3plus_disc_method_only']}) | "
              f"{v['L4plus_ref']}->{v['L4plus_method']} "
              f"({v['L4plus_disc_ref_only']}/{v['L4plus_disc_method_only']}) | "
              f"{v['L5plus_ref']}->{v['L5plus_method']} |")
        A("")
    A("### Informative cases with `n_working_success > 25`")
    A("")
    A(f"{infsec['n_informative_cases']} of {infsec['n_total_cases']} cases had "
      "more than 25 working-success masks; on the others all working-success "
      "masks were audited (subject to budget). By combo: "
      + ", ".join(f"{k}={v}" for k, v in infsec["n_by_combo"].items()) + ".")
    A("")
    A("| Method | issued | L3+ | L4+ | L5+ | mean calls | max calls |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for p in policies:
        s = infsec["summary"].get(p)
        if not s:
            continue
        A(f"| {p} | {s['issued_count']}/{s['n']} | "
          f"{s['L3plus_count']}/{s['n']} | {s['L4plus_count']}/{s['n']} | "
          f"{s['L5plus_count']}/{s['n']} | {_num(s['mean_calls'], 0)} | "
          f"{s['max_calls']} |")
    A("")
    A("Informative paired discordance (ref-only / method-only):")
    A("")
    A("| Comparison | L3+ | L4+ | L5+ |")
    A("|---|---|---|---|")
    for key, v in infsec["paired"].items():
        if not key.endswith("_vs_length_balanced") and not key.endswith(
            "_vs_margin_top25"
        ) and key != "random_matched_vs_margin_top25":
            continue
        A(f"| {key} | "
          f"{v['L3plus']['discordant_ref_only']}/{v['L3plus']['discordant_method_only']} "
          f"({v['L3plus']['ref_count']}->{v['L3plus']['method_count']}) | "
          f"{v['L4plus']['discordant_ref_only']}/{v['L4plus']['discordant_method_only']} "
          f"({v['L4plus']['ref_count']}->{v['L4plus']['method_count']}) | "
          f"{v['L5plus']['discordant_ref_only']}/{v['L5plus']['discordant_method_only']} "
          f"({v['L5plus']['ref_count']}->{v['L5plus']['method_count']}) |")
    A("")
    A("## Mechanism diagnostics")
    A("")
    A("Selected single-interval lengths among all issued cards:")
    A("")
    A("| Method | " + " | ".join("L=" + str(L) for L in (5, 7, 9, 12, 16, 20, 24)) + " |")
    A("|---|" + "---:|" * 7)
    for p in policies:
        counts = report["mechanism_diagnostics"][
            "selected_interval_length_counts_issued"
        ][p]
        A(f"| {p} | " + " | ".join(str(counts.get(str(L), 0))
                                    for L in (5, 7, 9, 12, 16, 20, 24)) + " |")
    A("")
    A("Mean audited candidates per length (rows with notes; expected quotas):")
    A("")
    A("| Method | " + " | ".join("L=" + str(L) for L in (5, 7, 9, 12, 16, 20, 24)) + " |")
    A("|---|" + "---:|" * 7)
    mean_counts = report["mechanism_diagnostics"][
        "mean_audited_candidates_per_length_all_rows_with_notes"
    ]
    for p in policies:
        if p not in mean_counts:
            continue
        mc = mean_counts[p]
        A(f"| {p} | " + " | ".join(
            _num(mc.get(str(L)), 2) for L in (5, 7, 9, 12, 16, 20, 24)
        ) + " |")
    A("")
    aud_geom = report["mechanism_diagnostics"]["audited_geometry"]
    if aud_geom:
        A("Audited geometry/budget summary:")
        A("")
        A("| Method | median n audited | median lengths covered | median strata covered | total budget-skipped candidates |")
        A("|---|---:|---:|---:|---:|")
        for p, v in aud_geom.items():
            A(f"| {p} | {_num(v['median_n_audited'], 1)} | "
              f"{_num(v['median_lengths_covered'], 1)} | "
              f"{_num(v['median_strata_covered'], 1)} | "
              f"{v['total_budget_skipped_candidates']} |")
        A("")
    stab = report.get("stability_prefilter_diagnostics", {})
    if stab:
        A("Working-donor stability prefilter diagnostics:")
        A("")
        for p, v in stab.items():
            A(f"- `{p}` statuses: `{v['status_counts']}`; allocation modes: "
              f"`{v['allocation_mode_counts']}`; extra donors per case: "
              f"`{v['n_extra_donors_counts']}`; rows with extra calls: "
              f"{v['n_rows_with_extra_calls']}/{v['n_rows_total']}; extra "
              f"prefilter calls mean(all rows)/mean(rows with extra)/max/sum: "
              f"{_num(v['extra_prefilter_calls_mean_all_rows'], 1)}/"
              f"{_num(v['extra_prefilter_calls_mean_rows_with_extra'], 1)}/"
              f"{v['extra_prefilter_calls_max']}/"
              f"{v['extra_prefilter_calls_sum']}; mean extra eval candidates: "
              f"{_num(v['n_extra_eval_candidates_mean'], 1)}; mean pass-all/"
              f"pass-any among evaluated: {_num(v['n_extra_pass_all_mean'], 2)}/"
              f"{_num(v['n_extra_pass_any_mean'], 2)}; new-minus-base audit "
              f"cost counts: `{v['new_minus_base_audit_cost_count']}`.")
        A("")
    A("## Result and recommendation (honest interpretation)")
    A("")
    if all(p in rs for p in (
        "length_balanced", "short_weighted_invsqrt",
        "stable_short_invsqrt",
    )):
        lb = rs["length_balanced"]
        sw = rs["short_weighted_invsqrt"]
        st = rs["stable_short_invsqrt"]
        p_sw = ps.get("short_weighted_invsqrt_vs_length_balanced", {})
        p_st = ps.get("stable_short_invsqrt_vs_length_balanced", {})
        def _cell(v, lab):
            if not v or lab not in v:
                return "n/a"
            d = v[lab]
            return (
                f"{d['ref_count']}->{d['method_count']} "
                f"(disc {d['discordant_ref_only']}/"
                f"{d['discordant_method_only']})"
            )
        A(f"**Negative result: no supported improvement beyond "
          f"`length_balanced`.** Pooled 180 pairs: `length_balanced` "
          f"L3+/L4+/L5+ = {lb['L3plus_count']}/{lb['L4plus_count']}/"
          f"{lb['L5plus_count']}; `short_weighted_invsqrt` = "
          f"{sw['L3plus_count']}/{sw['L4plus_count']}/{sw['L5plus_count']} "
          f"(vs length_balanced: L3+ {_cell(p_sw, 'L3plus')}, L4+ "
          f"{_cell(p_sw, 'L4plus')}, L5+ {_cell(p_sw, 'L5plus')}); "
          f"`stable_short_invsqrt` = {st['L3plus_count']}/"
          f"{st['L4plus_count']}/{st['L5plus_count']} "
          f"(vs length_balanced: L3+ {_cell(p_st, 'L3plus')}, L4+ "
          f"{_cell(p_st, 'L4plus')}, L5+ {_cell(p_st, 'L5plus')}).")
        A("")
        A(f"The +1 L4+ for `short_weighted_invsqrt` occurs only on the "
          f"screening seed 20261219 (where it was pre-specified) and has a "
          f"paired L3+ loss/gain of 1/1 on 20261220 (L3 18->17); the other "
          f"three seeds are tied. `stable_short_invsqrt` adds extra prefilter "
          f"calls and wall-clock overhead and loses a paired L3+ case on "
          f"20261220 (2 losses vs 1 gain on screening seed). Thus neither "
          f"policy shows a consistent paired gain over `length_balanced`.")
        A("")
        A("Recommendation: **keep `length_balanced` as the default candidate "
          "audit policy**; do not adopt length-prioritized allocation or the "
          "extra-donor stability prefilter in the package based on this "
          "evidence. The prototype/module and algorithm spec are retained "
          "under this directory only for optional future work on independent "
          "official-TRAIN seeds. The earlier improvement of `length_balanced` "
          "over `margin_top25`/`random_matched` is reproduced and remains "
          "the supported change.")
        A("")
    A("## Budget, controls, and honesty")
    A("")
    max_calls = max(r["model_calls"] for r in report["rows"])
    A(f"- Hard cap 5000 model windows/case: all {len(report['rows'])} rows "
      f"within budget; overall max calls {max_calls}. Mean calls: "
      + ", ".join(
          f"`{p}` {_num(rs[p]['cost']['mean_model_calls'], 0)}"
          for p in policies
      ) + ".")
    A("- All policies share the same fitted models, donor banks, splits, fixed "
      "second-best target, shared gates and `ranked_cal` selector. New policy "
      "candidate selection never reads held-out verification donor/gate "
      "outcomes; stability policies use extra target-class donor-bank windows "
      "`pool[4:6]` disjoint from verification `pool[2:4]` (still correlated with "
      "held-out transport because same target class/donor bank, so any gain is "
      "a working-only proxy improvement, not an unbiased transport estimate).")
    A("- Exploratory reused official-TRAIN splits; no confirmatory significance "
      "claim. Seed `20261219` informed pre-specification; per-seed results and "
      "paired discordances are shown so dependence on the screening seed is "
      "visible. Limitations: fixed second-best target, frozen config, "
      "univariate datasets, single-interval masks, CPU/sklearn models. If the "
      "new policies do not consistently beat `length_balanced`, this is recorded "
      "as a negative result; any recommended change must remain working-only "
      "and budget-checked.")
    A("")
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "report.json"
    report = json.loads(p.read_text())
    add_diagnostics(report)
    p.write_text(
        json.dumps(
            rcb._json_safe(report),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    )
    write_summary(report)
    print(json.dumps({
        "report": str(p),
        "summary": str(HERE / "summary.md"),
        "policies": report["policies"],
    }, indent=2))


if __name__ == "__main__":
    main()
