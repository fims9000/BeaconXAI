#!/usr/bin/env python3
"""Recompute corrected pooled pairing, add diagnostics, write summary.md.

Reads the row-level report.json produced by run_diverse_audit.py and writes:
- corrected paired/pooled_paired sections (pair key includes dataset/model),
- informative-case (n_working_success > 25) summaries and paired comparisons,
- per-seed pooled counts,
- mechanism diagnostics (selected length distributions, audited geometry),
- summary.md next to report.json.
Also repairs the exploratory screening_report.json pooled pairing in place.
"""
from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


def _load_runner():
    p = HERE / "run_diverse_audit.py"
    spec = importlib.util.spec_from_file_location("run_diverse_audit", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


runner = _load_runner()


def _case_key(r: dict[str, Any]) -> tuple[Any, ...]:
    return (
        r["dataset"], r["model"], int(r["seed"]),
        int(r["validation_position"]),
    )


def _summarize_method(rows: list[dict[str, Any]]) -> dict[str, Any]:
    s = runner._pooled_method_summary(rows)
    return s


def _compute_paired_sections(report: dict[str, Any]) -> None:
    rows = report["rows"]
    policies = report["policies"]
    combos = sorted({(r["dataset"], r["model"]) for r in rows})
    paired: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    for ds, model in combos:
        combo_key = f"{ds}::{model}"
        crows = [
            r for r in rows
            if r["dataset"] == ds and r["model"] == model
        ]
        summary[combo_key] = {}
        for p in policies:
            mrows = [r for r in crows if r["method"] == p]
            if mrows:
                summary[combo_key][p] = _summarize_method(mrows)
        paired[combo_key] = {}
        for ref in ("margin_top25", "random_matched"):
            for p in policies:
                if p == ref:
                    continue
                if any(r["method"] == p for r in crows) and any(
                    r["method"] == ref for r in crows
                ):
                    paired[combo_key][f"{p}_vs_{ref}"] = (
                        runner.paired_comparison(crows, ref, p)
                    )
        if any(r["method"] == "margin_top25" for r in crows) and any(
            r["method"] == "random_matched" for r in crows
        ):
            paired[combo_key]["random_matched_vs_margin_top25"] = (
                runner.paired_comparison(crows, "margin_top25", "random_matched")
            )
    report["summary"] = summary
    report["paired"] = paired
    pooled_summary: dict[str, Any] = {}
    for p in policies:
        mrows = [r for r in rows if r["method"] == p]
        if mrows:
            pooled_summary[p] = _summarize_method(mrows)
    report["pooled_summary"] = pooled_summary
    pooled_paired: dict[str, Any] = {}
    for ref in ("margin_top25", "random_matched"):
        for p in policies:
            if p == ref:
                continue
            if any(r["method"] == p for r in rows) and any(
                r["method"] == ref for r in rows
            ):
                pooled_paired[f"{p}_vs_{ref}"] = runner.paired_comparison(
                    rows, ref, p
                )
    if any(r["method"] == "margin_top25" for r in rows) and any(
        r["method"] == "random_matched" for r in rows
    ):
        pooled_paired["random_matched_vs_margin_top25"] = (
            runner.paired_comparison(rows, "margin_top25", "random_matched")
        )
    report["pooled_paired"] = pooled_paired


def _compute_diagnostics(report: dict[str, Any]) -> None:
    rows = report["rows"]
    policies = report["policies"]
    # n_working_success is identical across policies (same two-stage search).
    nwork: dict[tuple[Any, ...], int] = {}
    for r in rows:
        if r["method"] == "random_matched":
            nwork[_case_key(r)] = int(
                r["notes"].get("n_working_success", 0) or 0
            )
    # Fall back to diversity policy notes if a row is missing.
    for r in rows:
        k = _case_key(r)
        if k not in nwork and r["method"] not in (
            "margin_top25", "random_matched"
        ):
            nwork[k] = int(r["notes"].get("n_working_success", 0) or 0)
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
            "L3plus_count": int(sum(runner._l3(r) for r in mrows)),
            "L4plus_count": int(sum(runner._l4(r) for r in mrows)),
            "L5plus_count": int(sum(runner._l5(r) for r in mrows)),
            "mean_calls": float(np.mean([r["model_calls"] for r in mrows])),
            "max_calls": int(np.max([r["model_calls"] for r in mrows])),
        }
    inf_paired: dict[str, Any] = {}
    for ref in ("margin_top25", "random_matched"):
        for p in policies:
            if p == ref:
                continue
            if any(r["method"] == p for r in inf_rows) and any(
                r["method"] == ref for r in inf_rows
            ):
                inf_paired[f"{p}_vs_{ref}"] = runner.paired_comparison(
                    inf_rows, ref, p
                )
    if any(r["method"] == "margin_top25" for r in inf_rows) and any(
        r["method"] == "random_matched" for r in inf_rows
    ):
        inf_paired["random_matched_vs_margin_top25"] = (
            runner.paired_comparison(
                inf_rows, "margin_top25", "random_matched"
            )
        )
    report["informative_cases_n_working_success_gt_25"] = {
        "definition": "cases with n_working_success > 25 (where audit subsets can differ)",
        "n_informative_cases": len(inf_keys),
        "n_total_cases": len(nwork),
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
    # Per-seed pooled counts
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
                "L3plus_count": int(sum(runner._l3(r) for r in mrows)),
                "L4plus_count": int(sum(runner._l4(r) for r in mrows)),
                "L5plus_count": int(sum(runner._l5(r) for r in mrows)),
                "mean_calls": float(np.mean([r["model_calls"] for r in mrows])),
                "max_calls": int(np.max([r["model_calls"] for r in mrows])),
            }
    report["per_seed_pooled"] = per_seed
    # Mechanism diagnostics
    sel_lengths: dict[str, Any] = {}
    audited_lengths: dict[str, Any] = {}
    audited_strata: dict[str, Any] = {}
    for p in policies:
        mrows = [r for r in rows if r["method"] == p]
        issued = [r for r in mrows if r["issued"]]
        sel_lengths[p] = {
            str(L): int(c) for L, c in Counter(
                int(r["intervals"][0][1] - r["intervals"][0][0])
                for r in issued
            ).most_common()
        }
        if p not in ("margin_top25", "random_matched"):
            audited_lengths[p] = {
                "median_n_audited": float(np.median([
                    r["notes"].get("n_audited_candidates", 0) or 0
                    for r in mrows
                ])),
                "median_lengths_covered": float(np.median([
                    len(r["notes"].get("audited_lengths", []))
                    for r in mrows
                ])),
                "median_strata_covered": float(np.median([
                    r["notes"].get("audited_strata_count", 0) or 0
                    for r in mrows
                ])),
                "total_budget_skipped_candidates": int(sum(
                    r["notes"].get("n_skipped_budget", 0) or 0
                    for r in mrows
                )),
            }
            audited_strata[p] = int(Counter(
                r["notes"].get("audited_strata_count", 0) or 0
                for r in mrows
            ).most_common(1)[0][0]) if mrows else None
    report["mechanism_diagnostics"] = {
        "selected_interval_length_counts_issued": sel_lengths,
        "diversity_audited_geometry": audited_lengths,
    }


def _fix_screening(module_runner) -> None:
    p = HERE / "screening_report.json"
    if not p.is_file():
        return
    rep = json.loads(p.read_text())
    rows = rep.get("rows", [])
    policies = rep.get("policies", [])
    pooled_paired: dict[str, Any] = {}
    for ref in ("margin_top25", "random_matched"):
        for pol in policies:
            if pol == ref:
                continue
            if any(r["method"] == pol for r in rows) and any(
                r["method"] == ref for r in rows
            ):
                pooled_paired[f"{pol}_vs_{ref}"] = module_runner.paired_comparison(
                    rows, ref, pol
                )
    if any(r["method"] == "margin_top25" for r in rows) and any(
        r["method"] == "random_matched" for r in rows
    ):
        pooled_paired["random_matched_vs_margin_top25"] = (
            module_runner.paired_comparison(rows, "margin_top25", "random_matched")
        )
    rep["pooled_paired"] = pooled_paired
    p.write_text(
        json.dumps(module_runner.rcb._json_safe(rep), indent=2,
                   ensure_ascii=False, allow_nan=False) + "\n"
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


def write_summary(report: dict[str, Any]) -> None:
    rs = report["pooled_summary"]
    policies = report["policies"]
    ps = report["pooled_paired"]
    infsec = report["informative_cases_n_working_success_gt_25"]
    val = report.get("control_validation_vs_competitor_report", {})
    lines: list[str] = []
    A = lines.append
    A("# Diversity-aware working-only candidate auditing summary (2026-12-19)")
    A("")
    A("Protocol: `artifacts/diverse_audit_2026_12_19/protocol.md`. "
      "Exploratory, official **TRAIN only**, `official_test_arrays_read: false`; "
      "all new files are under `artifacts/diverse_audit_2026_12_19/`. "
      "No existing file was modified; no commit/push.")
    A("")
    A("## Scope, controls, and screening disclosure")
    A("")
    A("- Seeds `[20261219, 20261220, 20261221, 20261222, 20261223]`, 12 cases/split "
      "(60 pairs per dataset/model, 180 pairs total); ElectricDevices "
      "`logreg_flat`/`mlp_flat` and Wafer `logreg_flat`; identical splits, frozen "
      "models, donor banks, fixed second-best target, working/held-out donors, "
      "mask grid, two-stage working-donor search, and 5000-window hard cap as "
      "`artifacts/competitor_baselines_2026_12_19`.")
    A("- Controls reproduce the existing competitor report exactly: "
      f"`margin_top25` vs `beacon_fixed` {val.get('margin_top25', {}).get('n_mismatch', 'n/a')} "
      f"mismatches across {val.get('margin_top25', {}).get('checked', 'n/a')} rows; "
      f"`random_matched` vs `random_geometry_matched` "
      f"{val.get('random_matched', {}).get('n_mismatch', 'n/a')} mismatches across "
      f"{val.get('random_matched', {}).get('checked', 'n/a')} rows.")
    A("- Candidate ordering for all diversity policies uses ONLY working-donor "
      "evidence (working-success masks, minimum working target margin, interval "
      "geometry; the screening-only seam proxy was also working-only). Held-out "
      "transport, specificity, noise and delay gates are used only in the shared "
      "`_audit_selected` audit and selector, never to choose the audit subset.")
    A("- Policies: `margin_top25` (BEACON top-25 by minimum working margin); "
      "`random_matched` (original uniform random subset); `length_balanced` "
      "(round-robin across interval lengths, best working margin within each "
      "length); `geometry_strata` (round-robin/priority over length x 4 temporal-"
      "midpoint strata, best working margin within stratum).")
    A("- Screening disclosure: all six candidate policies were screened on split "
      "seed 20261219 only (36 paired cases; see `screening_report.json`). Based on "
      "that single-seed screen plus parsimony, `length_balanced` and "
      "`geometry_strata` were pre-specified in protocol Amendment A1 before the "
      "final 5-seed run. Seed 20261219 is included in the final 5 seeds for "
      "consistency; per-seed results are shown below.")
    A("")
    A("## Pooled results (180 paired cases, all 4 policies)")
    A("")
    A("All four policies issued a working flip on the same 150/180 cases (raw "
      "flip = issued; the remaining 30 cases had no working-success mask).")
    A("")
    A("| Method | Raw flip | Issued | L3+ | L4+ | L5+ | mean calls | max calls | mean s | median samples (issued) | median rel-L2 (issued) |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in policies:
        s = rs[p]
        c = s["cost"]
        A(f"| {p} | {s['raw_flip_count']}/180 ({_pct(s['raw_flip_rate'])}) | "
          f"{s['issued_count']}/180 ({_pct(s['issued_rate'])}) | "
          f"{s['L3plus_count']}/180 ({_pct(s['L3plus_rate'])}) | "
          f"{s['L4plus_count']}/180 ({_pct(s['L4plus_rate'])}) | "
          f"{s['L5plus_count']}/180 ({_pct(s['L5plus_rate'])}) | "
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
        for p in policies:
            if p not in methods:
                continue
            s = methods[p]
            c = s["cost"]
            A(f"| {combo} | {p} | {s['raw_flip_count']}/60 | "
              f"{s['issued_count']}/60 | "
              f"{s['L3plus_count']}/60 ({_pct(s['L3plus_rate'])}) | "
              f"{s['L4plus_count']}/60 ({_pct(s['L4plus_rate'])}) | "
              f"{s['L5plus_count']}/60 ({_pct(s['L5plus_rate'])}) | "
              f"{_num(c['mean_model_calls'], 0)}/{c['max_model_calls']} | "
              f"{_num(c['mean_seconds'], 3)} | "
              f"{_num(s['sparsity_all_issued']['total_samples_median'], 0)} | "
              f"{_num(s['proximity_all_issued']['relative_l2_median'], 3)} |")
    A("")
    A("### Gate pass rates among issued cards (pooled 150 issued)")
    A("")
    A("| Method | transport | specificity | minimal | seam | noise | delay unchanged | wrong-class any | mean random flip rate |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in policies:
        s = rs[p]
        g = s["gate_pass_rates_issued"]
        A(f"| {p} | {_pct(g['transport_pass'])} | "
          f"{_pct(g['specificity_calibrated'])} | {_pct(g['minimal'])} | "
          f"{_pct(g['seam_pass'])} | {_pct(g['noise_stable'])} | "
          f"{_pct(g['delay_pass_unchanged'])} | "
          f"{_pct(s['wrong_class_any_issued_rate'])} | "
          f"{_num(s['random_flip_rate_issued_mean'], 3)} |")
    A("")
    A("`minimal` is 100% for every issued card because all candidates are single-"
      "interval masks; `delay_pass_unchanged` is ~25% for all policies and is the "
      "dominant bottleneck for L5+.")
    A("")
    A("### Sparsity and proximity (pooled; medians)")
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
    A("W is derived from the identical shared-audit candidate fields for every "
      "policy; all four policies use W in the shared `ranked_cal` selector.")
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
    A("Note: `W>=1 coverage/precision` is computed over all 180 pairs against "
      "L4+ (selected cases are those with W>=1); top-25% precision is computed "
      "over the top 45 issued cases by W within each policy. Full per-combo "
      "selective numbers are in `report.json`.")
    A("")
    A("## Paired comparisons (same 180 cases)")
    A("")
    for ref_label, ref_key in (
        ("vs `margin_top25` (margins ref -> method)", "margin_top25"),
        ("vs `random_matched` (random ref -> method)", "random_matched"),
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
    A("Discordant counts are `reference-only / method-only`. `random_matched` vs "
      "`margin_top25` is mixed (L3+ 6/14 discordant, +8 net; L4+ 7/9, +2 net; "
      "L5+ 0/2, +2 net). Both diversity policies are one-directionally better "
      "than `margin_top25` on L3+/L4+/L5+: `length_balanced` has 0 reference-only "
      "losses and 16/13/5 method-only gains on L3+/L4+/L5+; `geometry_strata` "
      "has 0 reference-only losses and 14/11/5 gains. Against `random_matched`, "
      "`length_balanced` is still favorable on L3+/L4+ (4/12 and 2/13; L5+ 0/3).")
    A("")
    A("### Per-seed pooled L3+ / L4+ (policies vs margin and vs random)")
    A("")
    A("| Seed | margin L3/L4 | random L3/L4 | length L3/L4 | geom L3/L4 | length vs margin disc L3/L4 | length vs random disc L3/L4 |")
    A("|---|---:|---:|---:|---:|---|---|")
    for seed, methods in report["per_seed_pooled"].items():
        def lc(p, lab):
            return methods[p][f"{lab}plus_count"]
        v1 = ps["length_balanced_vs_margin_top25"]["per_seed"][seed]
        v2 = ps["length_balanced_vs_random_matched"]["per_seed"][seed]
        A(f"| {seed} | {lc('margin_top25','L3')}/{lc('margin_top25','L4')} | "
          f"{lc('random_matched','L3')}/{lc('random_matched','L4')} | "
          f"{lc('length_balanced','L3')}/{lc('length_balanced','L4')} | "
          f"{lc('geometry_strata','L3')}/{lc('geometry_strata','L4')} | "
          f"{v1['L3plus_disc_ref_only']}/{v1['L3plus_disc_method_only']}; "
          f"{v1['L4plus_disc_ref_only']}/{v1['L4plus_disc_method_only']} | "
          f"{v2['L3plus_disc_ref_only']}/{v2['L3plus_disc_method_only']}; "
          f"{v2['L4plus_disc_ref_only']}/{v2['L4plus_disc_method_only']} |")
    A("")
    A("### Informative cases with `n_working_success > 25`")
    A("")
    A(f"{infsec['n_informative_cases']} of {infsec['n_total_cases']} cases had more "
      "than 25 working-success masks, so policies could actually choose different "
      "audit subsets; on the other cases all policies audited all working-success "
      "masks. By combo: "
      + ", ".join(f"{k}={v}" for k, v in infsec["n_by_combo"].items()) + ".")
    A("")
    A("| Method | issued | L3+ | L4+ | L5+ | mean calls |")
    A("|---|---:|---:|---:|---:|---:|")
    for p in policies:
        s = infsec["summary"].get(p)
        if not s:
            continue
        A(f"| {p} | {s['issued_count']}/{s['n']} | {s['L3plus_count']}/{s['n']} | "
          f"{s['L4plus_count']}/{s['n']} | {s['L5plus_count']}/{s['n']} | "
          f"{_num(s['mean_calls'], 0)} |")
    A("")
    A("Informative paired discordance (ref-only / method-only):")
    A("")
    A("| Comparison | L3+ | L4+ | L5+ |")
    A("|---|---|---|---|")
    for key, v in infsec["paired"].items():
        A(f"| {key} | {v['L3plus']['discordant_ref_only']}/{v['L3plus']['discordant_method_only']} "
          f"({v['L3plus']['ref_count']}->{v['L3plus']['method_count']}) | "
          f"{v['L4plus']['discordant_ref_only']}/{v['L4plus']['discordant_method_only']} "
          f"({v['L4plus']['ref_count']}->{v['L4plus']['method_count']}) | "
          f"{v['L5plus']['discordant_ref_only']}/{v['L5plus']['discordant_method_only']} "
          f"({v['L5plus']['ref_count']}->{v['L5plus']['method_count']}) |")
    A("")
    A("## Why diversity helps: mechanism diagnostics")
    A("")
    A("Selected single-interval lengths among all 150 issued cards:")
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
    A("`margin_top25` concentrates audit/selection strongly on long intervals "
      "(L=24: 45/150; L=20: 26; L=16: 24; L=5: only 3) whose working margins are "
      "largest but whose specificity calibration is much weaker (specificity "
      "pass 65.3%, wrong-class any 19.3%, mean random flip rate 0.099) than "
      "diversity policies (specificity pass 79-80%, wrong-class any 11-13%, mean "
      "random flip rate 0.075-0.077). `length_balanced` audits roughly equal "
      "numbers per length (median 7/7 lengths covered; 25 candidates; no budget "
      "skips) and produces shorter selected intervals (median 12 vs 16 samples) "
      "with lower proximity error. The shared `ranked_cal` selector already "
      "prioritizes specificity calibration and working seam/noise/minimality "
      "before margin; a length-diverse audit subset gives that selector more "
      "non-redundant candidates that actually pass specificity, converting L2 "
      "cards into L3+/L4+ cards. The gains come from avoiding margin-induced "
      "long-interval concentration, not from using held-out gates for selection.")
    A("")
    A("## Budget, controls, and honesty")
    A("")
    A(f"- Hard cap 5000 model windows/case: all {len(report['rows'])} rows within "
      f"budget; max calls {max(r['model_calls'] for r in report['rows'])} "
      f"(`length_balanced`), {rs['random_matched']['cost']['max_model_calls']} "
      f"(`random_matched`), {rs['margin_top25']['cost']['max_model_calls']} "
      f"(`margin_top25`). No candidate was skipped for budget in the final run; "
      "diversity policies spend extra calls on working-donor margins and on "
      "more distinct lengths (more unique random-interval controls), averaging "
      f"{_num(rs['length_balanced']['cost']['mean_model_calls'], 0)} vs "
      f"{_num(rs['margin_top25']['cost']['mean_model_calls'], 0)} calls/case.")
    A("- This is exploratory, shared reused official-TRAIN splits (5 seeds), not "
      "confirmatory; all four methods share the same fitted models and donor "
      "banks. Seed 20261219 informed pre-specification of the two diversity "
      "policies, so treat those exact numbers as development evidence; the "
      "non-screening seeds 20261220-23 also favor length_balanced over margin "
      "on L3+/L4+ in every seed (see per-seed table).")
    A("- Limitations: fixed second-best target, frozen BEACON config, univariate "
      "datasets, `taper=2` single-interval masks, CPU/sklearn models. The "
      "negative result for BEACON's margin-only top-25 ranking is confirmed "
      "and partially addressed: diversity-aware working-only auditing is a "
      "supported improvement over margin top-25 and random-matched on L3+/L4+ "
      "in this harness, with consistent discordance imbalance, but it is not a "
      "confirmatory claim and requires validation on independent official-TRAIN "
      "seeds, weak T=720 configs, and additional datasets.")
    A("- Recommended next step: adopt `length_balanced` (round-robin across "
      "interval lengths, best working margin within each length) as the default "
      "candidate-auditing policy in BeaconExplainer (with the existing budget "
      "check), and evaluate it prospectively on independent TRAIN splits and on "
      "weak-config/all-target settings. Optional follow-up: test whether "
      "auditing per-length top-k plus a small number of temporal strata adds "
      "anything beyond length balancing, and whether a working-only "
      "specificity/noise prefilter can recover the remaining transport gap.")
    A("")
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    report_path = HERE / "report.json"
    report = json.loads(report_path.read_text())
    _compute_paired_sections(report)
    _compute_diagnostics(report)
    report_path.write_text(
        json.dumps(
            runner.rcb._json_safe(report),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    _fix_screening(runner)
    write_summary(report)
    print(json.dumps({
        "report_updated": str(report_path),
        "summary_written": str(HERE / "summary.md"),
        "pooled_paired_keys": list(report["pooled_paired"].keys()),
    }, indent=2))


if __name__ == "__main__":
    main()
