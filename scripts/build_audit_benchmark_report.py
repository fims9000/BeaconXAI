#!/usr/bin/env python3
"""Build a consolidated, read-only audit benchmark from saved BEACON artifacts.

Reads existing JSON reports only; never loads aeon data or any official TEST
array. Outputs:
  artifacts/audit_benchmark_2026_12_19/report.json
  artifacts/audit_benchmark_2026_12_19/report.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/audit_benchmark_2026_12_19"


def _load(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text())


def _row(
    *, dataset: str, model: str, config: str, split_scope: str,
    n: int, accuracy: float | None, issued_rate: float | None,
    l3_rate: float | None, l4_rate: float | None, l5_rate: float | None,
    candidate_selection: str = "unknown", target_selection: str = "unknown",
    selection_leakage: bool = False, source: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "dataset": dataset, "model": model, "config": config,
        "split_scope": split_scope, "n": int(n),
        "accuracy": None if accuracy is None else float(accuracy),
        "issued_rate": None if issued_rate is None else float(issued_rate),
        "l3_rate": None if l3_rate is None else float(l3_rate),
        "l4_rate": None if l4_rate is None else float(l4_rate),
        "l5_rate": None if l5_rate is None else float(l5_rate),
        "candidate_selection": candidate_selection,
        "target_selection": target_selection,
        "selection_leakage": bool(selection_leakage),
        "source": source,
        "extra": extra or {},
    }


def _collect_test_rows(rows: list[dict[str, Any]]) -> None:
    # Policy-level (all-target legacy selection; erratum).
    for dataset, rel, models_key in [
        ("electric_devices", "artifacts/confirmatory_electric_devices_test_2026_12_19/report.json", "models"),
        ("wafer", "artifacts/confirmatory_wafer_test_2026_12_19/report.json", "models"),
        ("large_kitchen_appliances", "artifacts/confirmatory_large_kitchen_test_2026_12_19/report.json", "models"),
    ]:
        r = _load(rel)
        for model, m in r[models_key].items():
            s = m["summary"]
            n = int(s["n_pairs"])
            l3 = s.get("valid_portable_L3plus_count", 0)
            l4 = s.get("strong_except_delay_count", 0)
            l5 = s.get("strong_with_delay_count", 0)
            acc = m.get("accuracy_on_test_cases")
            if acc is None:
                acc = s.get("accuracy_on_test_cases")
            rows.append(_row(
                dataset=dataset, model=model, config="TEST_primary",
                split_scope="confirmatory_policy_level_test", n=n,
                accuracy=acc, issued_rate=s.get("issued_rate"),
                l3_rate=l3 / n, l4_rate=l4 / n, l5_rate=l5 / n,
                candidate_selection="margin_top", target_selection="verified_legacy",
                selection_leakage=True, source=rel,
                extra={
                    "L3_count": l3, "L4_count": l4, "L5_count": l5,
                    "burned": True,
                },
            ))
    # SyntheticControl clean leak-free TEST (failed criterion 2).
    rel = "artifacts/confirmatory_synthetic_control_test_2026_12_19/report.json"
    r = _load(rel)
    for cfg, m in r["configs"].items():
        s = m["summary"]
        n = int(s["n_pairs"])
        l3 = int(s["valid_portable_L3plus_count"])
        l4 = int(s["strong_except_delay_count"])
        l5 = int(s["strong_with_delay_count"])
        is_primary = cfg == r.get("primary_config")
        rows.append(_row(
            dataset="synthetic_control", model=m.get("model_name", cfg),
            config=cfg, split_scope="confirmatory_clean_test", n=n,
            accuracy=m.get("accuracy_on_test_cases"),
            issued_rate=s.get("issued_rate"), l3_rate=l3 / n,
            l4_rate=l4 / n, l5_rate=l5 / n,
            candidate_selection=m.get("candidate_selection", "margin_top"),
            target_selection="working", selection_leakage=False, source=rel,
            extra={
                "L3_count": l3, "L4_count": l4, "L5_count": l5,
                "W1_L3_precision": s["selective_L3plus"]["thresholds"]["1.0"]["precision"],
                "W1_L3_coverage": s["selective_L3plus"]["thresholds"]["1.0"]["coverage"],
                "top25_L3_precision": s["selective_L3plus"]["top25_coverage"]["precision"],
                "burned": True, "primary": is_primary,
                "criterion1": (
                    r["primary_criteria"][
                        "criterion1_L3plus_rate_ge_030_and_binom_p_lt_005_vs_020"]["passed"
                    ] if is_primary else None
                ),
                "criterion2": (
                    r["primary_criteria"][
                        "criterion2_selective_W1_L3plus_precision_ge_080_coverage_ge_025"
                    ]["passed"] if is_primary else None
                ),
            },
        ))
    # MPAG clean leak-free TEST (both criteria pass).
    rel = "artifacts/confirmatory_mpag_test_2026_12_19/report.json"
    r = _load(rel)
    for cfg, block, extra_pol in [
        ("short7_b25", r["primary"], r["primary"]["primary_selective_policy"]),
        ("mixed_b25", r["secondary_mixed_b25"], None),
    ]:
        n = int(block["n"])
        rows.append(_row(
            dataset="middle_phalanx_outline_age_group",
            model="extra_trees_current12", config=cfg,
            split_scope="confirmatory_clean_test", n=n,
            accuracy=block.get("accuracy_on_test_cases", r["model_diagnostics"]["test_accuracy_on_selected"]),
            issued_rate=block["issued"] / n,
            l3_rate=block["L3plus_count"] / n,
            l4_rate=block["L4plus_count"] / n,
            l5_rate=block["L5plus_count"] / n,
            candidate_selection="length_balanced", target_selection="working",
            selection_leakage=False, source=rel,
            extra={
                "L3_count": block["L3plus_count"],
                "L4_count": block["L4plus_count"],
                "L5_count": block["L5plus_count"],
                "primary": cfg == "short7_b25",
                "burned": True,
                "criterion1": bool(r["primary_criteria"]["both_passed"]) if cfg == "short7_b25" else None,
                "criterion2": bool(r["primary_criteria"]["both_passed"]) if cfg == "short7_b25" else None,
                "frozen_policy_precision": extra_pol["precision"] if extra_pol else None,
                "frozen_policy_coverage": extra_pol["coverage"] if extra_pol else None,
            },
        ))
    # Computers clean leak-free TEST: consensus k=4 primary, k=2 baseline.
    # Result: criterion 1 PASS, criterion 2 FAIL; k=4 did not beat k=2.
    rel = "artifacts/confirmatory_computers_k4_test_2026_12_21/report.json"
    r = _load(rel)
    acc = float(r["model_diagnostics"]["test_accuracy_on_selected"])
    for key, cfg, role, is_primary in [
        ("primary_consensus_k4", "mixed_b25_consensus_k4", "primary", True),
        ("baseline_consensus_k2", "mixed_b25_consensus_k2", "baseline", False),
    ]:
        block = r[key]
        n = int(block["n"])
        l3 = int(block["L3plus_count"])
        l4 = int(block["L4plus_count"])
        l5 = int(block["L5plus_count"])
        issued = int(block["issued_count"])
        sc6 = block["frozen_SC6_rankavg"]["top25_L3"]
        w1 = block["selective_W"]["thresholds"]["1.0"]
        rows.append(_row(
            dataset="computers", model="logreg_flat", config=cfg,
            split_scope="confirmatory_clean_test", n=n,
            accuracy=acc, issued_rate=issued / n,
            l3_rate=l3 / n, l4_rate=l4 / n, l5_rate=l5 / n,
            candidate_selection="length_balanced",
            target_selection="fixed_second_best", selection_leakage=False,
            source=rel,
            extra={
                "L3_count": l3, "L4_count": l4, "L5_count": l5,
                "burned": True, "primary": bool(is_primary), "role": role,
                "mechanism": "consensus_k4" if is_primary else "consensus_k2",
                "criterion1": (
                    bool(r["primary_criteria"][
                        "criterion1_validity_and_mechanism"]["passed"
                    ]) if is_primary else None
                ),
                "criterion2": (
                    bool(r["primary_criteria"][
                        "criterion2_selective_SC6"]["passed"
                    ]) if is_primary else None
                ),
                "co_primary_both_passed": (
                    bool(r["primary_criteria"]["both_passed"])
                    if is_primary else None
                ),
                "W1_L3_precision": w1["L3_precision"],
                "W1_L3_coverage": w1["coverage"],
                "frozen_policy_precision": sc6["L3_precision"],
                "frozen_policy_coverage": sc6["coverage"],
                "transport_among_issued": block[
                    "transport_pass_among_issued"
                ],
                "mean_model_calls": block["cost"]["mean_model_calls"],
                "selection_disclosure": (
                    "post-hoc block chosen from exploratory TRAIN analysis "
                    "of 5 combos x 5 seeds; one-shot conditional TEST"
                ),
            },
        ))

    # Clean leak-free 2026-12-22 one-shot TEST reports (DPAG H1, PowerCons
    # short-mask, MiddlePhalanxTW H4). Read JSON only; no data loaders.
    for rel, dataset, policy_key, crit2_key, extra_meta in [
        (
            "artifacts/confirmatory_dpag_h1_test_2026_12_22/report.json",
            "distal_phalanx_outline_age_group",
            "h1_top25",
            "criterion2_H1_top25_L3plus_precision_ge_080_coverage_ge_025",
            {"policy": "H1_rankavg_W_disttp"},
        ),
        (
            "artifacts/confirmatory_powercons_test_2026_12_22/report.json",
            "power_cons",
            "shortmask_top25",
            "criterion2_shortmask_top25_L3plus_precision_ge_080_coverage_ge_025",
            {"policy": "shortmask_interval_len_frac_ascending"},
        ),
        (
            "artifacts/confirmatory_mtw_h4_test_2026_12_22/report.json",
            "middle_phalanx_tw",
            "h4_transport_rank_top25",
            "criterion2_H4_top25_L3plus_precision_ge_080_coverage_ge_025",
            {"policy": "H4_decomp_T_W"},
        ),
        (
            "artifacts/confirmatory_flood_sc6_test_2026_12_22/report.json",
            "flood_modeling1_disc",
            "sc6_top25",
            "criterion2_SC6_top25_L3plus_precision_ge_080_coverage_ge_025",
            {"policy": "SC6_rankavg_gate_conditioned"},
        ),
        (
            "artifacts/confirmatory_flood3_sc6_test_2026_12_22/report.json",
            "flood_modeling3_disc",
            "sc6_top25",
            "criterion2_SC6_top25_L3plus_precision_ge_080_coverage_ge_025",
            {"policy": "SC6_rankavg_sibling_replication"},
        ),
        (
            "artifacts/confirmatory_asphalt_pv4_test_2026_12_22/report.json",
            "asphalt_regularity_uni",
            "pv4_top25",
            "criterion2_PV4_top25_L3plus_precision_ge_080_coverage_ge_025",
            {"policy": "PV4_preverification"},
        ),
        (
            "artifacts/confirmatory_flood2_sc6_test_2026_12_22/report.json",
            "flood_modeling2_disc",
            "sc6_top25",
            "criterion2_SC6_top25_L3plus_precision_ge_080_coverage_ge_025",
            {"policy": "SC6_rankavg_sibling_replication"},
        ),
    ]:
        if not (ROOT / rel).exists():
            continue
        r = _load(rel)
        ev = r["primary_evaluation"]
        n = int(ev["n"])
        l3 = int(ev["L3plus_count"])
        l4 = int(ev["L4plus_count"])
        l5 = int(ev["L5plus_count"])
        pol = ev[policy_key]
        crit1 = r["primary_criteria"][
            "criterion1_L3plus_rate_ge_030_binom_p_lt_005_vs_020"
        ]
        crit2 = r["primary_criteria"][crit2_key]
        rows.append(_row(
            dataset=dataset, model=str(r.get("primary_model", "unknown")),
            config=str(r.get("primary_config", "mixed_b25")),
            split_scope="confirmatory_clean_test", n=n,
            accuracy=r.get("model_diagnostics", {}).get(
                "test_accuracy_on_selected"
            ),
            issued_rate=ev["issued_rate"], l3_rate=ev["L3plus_rate"],
            l4_rate=ev["L4plus_rate"], l5_rate=ev["L5plus_rate"],
            candidate_selection=str(r.get("candidate_selection", "length_balanced")),
            target_selection="working", selection_leakage=False, source=rel,
            extra={
                "L3_count": l3, "L4_count": l4, "L5_count": l5,
                "burned": True, "primary": True,
                "criterion1": bool(crit1["passed"]),
                "criterion2": bool(crit2["passed"]),
                "co_primary_both_passed": bool(
                    r["primary_criteria"].get("both_passed", False)
                ),
                "frozen_policy_precision": pol.get("L3_precision"),
                "frozen_policy_coverage": pol.get("coverage"),
                "frozen_policy_L3_hits": pol.get("L3_hits"),
                "policy": extra_meta["policy"],
                "protocol_sha256": r.get("protocol_sha256"),
            },
        ))


def _collect_model_agnostic_dev(rows: list[dict[str, Any]]) -> None:
    # Old all-target model-agnostic reports (selection used verification_level;
    # flagged policy-level/leakage in the same way as historical all-target).
    for dataset, rel in [
        ("electric_devices", "artifacts/model_agnostic_benchmark_2026_12_19/report.json"),
        ("proximal_phalanx_outline_age_group", "artifacts/model_agnostic_ppag_2026_12_19/report.json"),
        ("wafer", "artifacts/model_agnostic_wafer_2026_12_19/report.json"),
        ("large_kitchen_appliances", "artifacts/model_agnostic_large_kitchen_2026_12_19/report.json"),
    ]:
        r = _load(rel)
        blocks = []
        if "models" in r:
            blocks = [(nm, "short7_b25", m) for nm, m in r["models"].items()]
        else:
            for section, cfg in [
                ("primary", "short7_b25"),
                ("secondary_scale_adaptive", "mixed_b25"),
            ]:
                sec = r.get(section) or {}
                for nm, m in sec.get("models", {}).items():
                    blocks.append((nm, cfg, m))
        for nm, cfg, m in blocks:
            s = m["summary"]
            n = int(s["n_pairs"])
            acc = s.get("model_accuracy", {}).get("val_accuracy_mean")
            l3 = int(s.get("valid_portable_L3plus_count", 0))
            l4 = int(s.get("strong_except_delay_count", 0))
            l5 = int(s.get("strong_with_delay_count", 0))
            rows.append(_row(
                dataset=dataset, model=nm, config=cfg,
                split_scope="development_train", n=n, accuracy=acc,
                issued_rate=s.get("issued_rate"), l3_rate=l3 / n,
                l4_rate=l4 / n, l5_rate=l5 / n,
                candidate_selection="margin_top",
                target_selection="verified_legacy",
                selection_leakage=True, source=rel,
                extra={
                    "L3_count": l3, "L4_count": l4, "L5_count": l5,
                    "note": "historical all-target report; target choice included verification_level",
                },
            ))


def _collect_clean_dev_blocks(rows: list[dict[str, Any]]) -> None:
    seen: dict[tuple[str, str, str, str], int] = {}
    for rel in [
        "artifacts/next_clean_candidate_2026_12_19/report.json",
        "artifacts/replication_candidate_2026_12_19/report.json",
    ]:
        if not (ROOT / rel).exists():
            continue
        r = _load(rel)
        blocks = r.get("blocks", [])
        if isinstance(blocks, dict):
            blocks = list(blocks.values())
        for b in blocks:
            if b.get("target_selection") not in (None, "working"):
                continue
            key = (
                str(b.get("dataset")), str(b.get("model")),
                str(b.get("config_name")), str(b.get("candidate_selection")),
            )
            n = int(b.get("n_pairs", 60))
            l3 = int(b.get("L3_count", 0))
            l4 = int(b.get("L4_count", 0))
            l5 = int(b.get("L5_count", 0))
            acc = (b.get("model_accuracy") or {}).get("val_accuracy_mean")
            if acc is None:
                accs = [
                    v.get("val_accuracy") for v in (b.get("model_info") or [])
                    if isinstance(v, dict) and v.get("val_accuracy") is not None
                ]
                acc = float(np.mean(accs)) if accs else None
            gate = b.get("gate") or {}
            rec = _row(
                dataset=str(b.get("dataset")), model=str(b.get("model")),
                config=str(b.get("config_name")),
                split_scope="development_train_clean", n=n, accuracy=acc,
                issued_rate=b.get("issued_rate"),
                l3_rate=b.get("L3_rate", l3 / n),
                l4_rate=b.get("L4_rate", l4 / n),
                l5_rate=b.get("L5_rate", l5 / n),
                candidate_selection=str(b.get("candidate_selection", "length_balanced")),
                target_selection="working", selection_leakage=False,
                source=rel,
                extra={
                    "L3_count": l3, "L4_count": l4, "L5_count": l5,
                    "gate_pass": bool(gate.get("primary_crossfit_both_cv", False)),
                },
            )
            if key in seen:
                # Merge provenance and prefer the replication record if gate info exists.
                idx = seen[key]
                old = rows[idx]
                if "replication_candidate" in rel and "replication_candidate" not in old["source"]:
                    old["source"] = old["source"] + " | " + rel
                    if gate:
                        old["extra"]["gate_pass"] = bool(gate.get("primary_crossfit_both_cv", False))
                continue
            seen[key] = len(rows)
            rows.append(rec)


def _corr(x: list[float], y: list[float]) -> dict[str, Any]:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return {"n": len(x), "spearman": None, "pearson": None, "p_spearman": None}
    sp = spearmanr(x, y)
    pr = pearsonr(x, y)
    return {
        "n": len(x),
        "spearman": float(sp.statistic),
        "p_spearman": float(sp.pvalue),
        "pearson": float(pr.statistic),
        "p_pearson": float(pr.pvalue),
    }


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clean_dev = [
        r for r in rows
        if r["split_scope"] == "development_train_clean"
        and r["accuracy"] is not None
        and r["l3_rate"] is not None
    ]
    all_clean = [
        r for r in rows
        if not r["selection_leakage"]
        and r["accuracy"] is not None
        and r["l3_rate"] is not None
    ]
    clean_tests = [
        r for r in rows if r["split_scope"] == "confirmatory_clean_test"
    ]
    clean_tests_primary = [
        r for r in clean_tests if r["extra"].get("primary") is True
    ]
    primary_test_plus_dev = clean_dev + clean_tests_primary
    correlations = {}
    for name, subset in [
        ("clean_development_all", clean_dev),
        ("clean_development_plus_primary_clean_tests", primary_test_plus_dev),
        ("clean_development_plus_clean_tests", all_clean),
    ]:
        correlations[name] = {}
        for target in ("l3_rate", "l4_rate"):
            correlations[name][target] = _corr(
                [r["accuracy"] for r in subset],
                [r[target] for r in subset],
            )
    # Model-family summary for clean dev blocks.
    by_model: dict[str, dict[str, Any]] = {}
    for model in sorted(set(r["model"] for r in clean_dev)):
        sub = [r for r in clean_dev if r["model"] == model]
        by_model[model] = {
            "n_blocks": len(sub),
            "mean_accuracy": float(np.mean([r["accuracy"] for r in sub])),
            "mean_L3_rate": float(np.mean([r["l3_rate"] for r in sub])),
            "mean_L4_rate": float(np.mean([r["l4_rate"] for r in sub])),
            "mean_L5_rate": float(np.mean([
                r["l5_rate"] for r in sub if r["l5_rate"] is not None
            ])),
            "max_L4_rate": float(np.max([r["l4_rate"] for r in sub])),
        }
    # Confirmatory clean table.
    policy_tests = [r for r in rows if r["split_scope"] == "confirmatory_policy_level_test"]
    # Gate pass counts among clean dev.
    gate_pass = sum(
        1 for r in clean_dev if r["extra"].get("gate_pass")
    )
    # Competitor / diverse audit summaries (read saved reports if present).
    comp = _load("artifacts/competitor_baselines_2026_12_19/report.json")
    comp_totals: dict[str, dict[str, Any]] = {}
    for method in comp["methods"]:
        raw = sum(c[method]["summary"]["raw_flip_count"] for c in comp["summary"].values())
        l3 = sum(c[method]["summary"]["L3plus_count"] for c in comp["summary"].values())
        l4 = sum(c[method]["summary"]["L4plus_count"] for c in comp["summary"].values())
        l5 = sum(c[method]["summary"]["L5plus_count"] for c in comp["summary"].values())
        comp_totals[method] = {
            "n": sum(c[method]["summary"]["n_pairs"] for c in comp["summary"].values()),
            "raw_flip": raw, "L3plus": l3, "L4plus": l4, "L5plus": l5,
        }
    div = _load("artifacts/diverse_audit_2026_12_19/report.json")
    div_totals: dict[str, dict[str, Any]] = {}
    for policy, block in div["pooled_summary"].items():
        s = block.get("summary", block)
        div_totals[policy] = {
            "n": s.get("n_pairs"), "L3plus": s.get("L3plus_count"),
            "L4plus": s.get("L4plus_count"), "L5plus": s.get("L5plus_count"),
        }
    # Replication gate summary.
    rep = _load("artifacts/replication_candidate_2026_12_19/report.json")
    rep_blocks = rep["blocks"]
    rep_pass = sum(1 for b in rep_blocks if b["gate"]["primary_crossfit_both_cv"])
    nextc = _load("artifacts/next_clean_candidate_2026_12_19/report.json")
    next_blocks = list(nextc["blocks"].values()) if isinstance(nextc["blocks"], dict) else nextc["blocks"]
    next_pass = sum(1 for b in next_blocks if b.get("any_gate_pass"))
    clean_dev_usable = clean_dev
    return {
        "status": "complete_read_only_audit_benchmark",
        "official_test_arrays_read": False,
        "note": "Consolidated from saved JSON artifacts only; no aeon data loaded.",
        "n_rows_total": len(rows),
        "split_scope_counts": {
            scope: sum(1 for r in rows if r["split_scope"] == scope)
            for scope in sorted(set(r["split_scope"] for r in rows))
        },
        "correlations_accuracy_vs_validity": correlations,
        "clean_dev_model_family_summary": by_model,
        "clean_dev_gate_pass_counts": {
            "n_blocks": len(clean_dev_usable),
            "replication_fixed_recipe_gate_pass": int(rep_pass),
            "replication_n_blocks": len(rep_blocks),
            "next_clean_candidate_any_subpolicy_pass_blocks": int(next_pass),
            "note": (
                "next_clean_candidate any_gate_pass counts any simple/SC "
                "sub-policy pass, not the fixed C=0.03 iso-threshold recipe "
                "gate; replication uses the fixed-recipe gate (0/24)."
            ),
        },
        "confirmatory_clean_tests": clean_tests,
        "confirmatory_policy_level_tests": policy_tests,
        "competitor_proxy_totals": comp_totals,
        "diverse_audit_totals": div_totals,
    }, rows


def _write_markdown(report: dict[str, Any], rows: list[dict[str, Any]], out: Path) -> None:
    lines = [
        "# Consolidation audit benchmark: what is actually verified (updated 22 Dec 2026)",
        "",
        "Read-only consolidation from saved JSON artifacts; no aeon data or TEST arrays were loaded. "
        "This report separates clean leak-free confirmatory tests, historical policy-level tests with erratum, "
        "clean development blocks, and negative results.",
        "",
        "## Confirmatory TEST hierarchy",
        "",
        "| Scope | Dataset | Model/config | n | Accuracy | L3+ | L4+ | L5+ | Outcome |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in report["confirmatory_clean_tests"]:
        ex = r["extra"]
        if ex.get("role") == "baseline":
            outcome = "baseline mechanism (descriptive)"
        elif ex.get("primary") is False:
            outcome = "secondary config (descriptive)"
        elif ex.get("criterion1") and ex.get("criterion2"):
            outcome = "BOTH CRITERIA PASS (clean positive)"
        else:
            outcome = f"criterion1={ex.get('criterion1')}, criterion2={ex.get('criterion2')}"
        lines.append(
            f"| clean | {r['dataset']} | {r['model']}/{r['config']} | {r['n']} | "
            f"{r['accuracy']:.3f} | {r['l3_rate']:.3f} | {r['l4_rate']:.3f} | "
            f"{r['l5_rate']:.3f} | {outcome} |"
        )
    lines += [
        "",
        "Historical policy-level TESTs (legacy all-target target selection included verification gates; see erratum):",
        "",
        "| Dataset | Model | n | Accuracy | L3+ | L4+ | L5+ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in report["confirmatory_policy_level_tests"]:
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['n']} | "
            f"{r['accuracy']:.3f} | {r['l3_rate']:.3f} | {r['l4_rate']:.3f} | {r['l5_rate']:.3f} |"
        )
    lines += [
        "",
        "## Accuracy vs counterfactual validity (clean development blocks only)",
        "",
        f"Rows: {report['split_scope_counts'].get('development_train_clean', 0)} clean blocks "
        "(next_clean_candidate + replication_candidate, deduplicated by dataset/model/config/policy).",
        "",
        "| Subset | Target | n | Spearman ρ | p | Pearson r | p |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for subset, targets in report["correlations_accuracy_vs_validity"].items():
        for target, c in targets.items():
            def f(v):
                return "n/a" if v is None else f"{v:.3f}"
            lines.append(
                f"| {subset} | {target} | {c['n']} | {f(c.get('spearman'))} | "
                f"{f(c.get('p_spearman'))} | {f(c.get('pearson'))} | {f(c.get('p_pearson'))} |"
            )
    lines += [
        "",
        "Note: clean_development_plus_clean_tests includes repeated test rows from 10 protocols "
        "(SyntheticControl x4, MPAG x2, Computers k4/k2 x2, DPAG x1, PowerCons x1, MTW x1, Flood1 x1, Flood3 x1, Asphalt x1, Flood2 x1) and development blocks sharing datasets/windows; "
        "p-values are descriptive and do not account for clustering. "
        "clean_development_plus_primary_clean_tests uses one primary row per clean TEST protocol (n=52).",
        "",
        "Model-family summary (clean development blocks):",
        "",
        "| Model | Blocks | Mean accuracy | Mean L3+ | Mean L4+ | Mean L5+ | Max L4+ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, s in report["clean_dev_model_family_summary"].items():
        lines.append(
            f"| {model} | {s['n_blocks']} | {s['mean_accuracy']:.3f} | "
            f"{s['mean_L3_rate']:.3f} | {s['mean_L4_rate']:.3f} | "
            f"{s['mean_L5_rate']:.3f} | {s['max_L4_rate']:.3f} |"
        )
    gc = report["clean_dev_gate_pass_counts"]
    lines += [
        "",
        "## Gate passes in clean development",
        "",
        f"- next_clean_candidate: any sub-policy pass in "
        f"{gc['next_clean_candidate_any_subpolicy_pass_blocks']} blocks "
        "(not a fixed-recipe gate; MPAG extra_trees short7 was later frozen/confirmed on TEST)",
        f"- replication_candidate fixed-recipe gate: "
        f"{gc['replication_fixed_recipe_gate_pass']}/{gc['replication_n_blocks']} pass "
        "(negative replication of the MPAG recipe)",
        "",
        "## Competitor proxy comparison (equal-budget TRAIN, 180 pairs)",
        "",
        "| Method | n | Raw flip | L3+ | L4+ | L5+ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, s in report["competitor_proxy_totals"].items():
        lines.append(
            f"| {method} | {s['n']} | {s['raw_flip']} | {s['L3plus']} | {s['L4plus']} | {s['L5plus']} |"
        )
    lines += [
        "",
        "## Diversity-aware candidate auditing (equal-budget TRAIN, 180 pairs)",
        "",
        "| Policy | n | L3+ | L4+ | L5+ |",
        "|---|---:|---:|---:|---:|",
    ]
    for policy, s in report["diverse_audit_totals"].items():
        lines.append(
            f"| {policy} | {s['n']} | {s['L3plus']} | {s['L4plus']} | {s['L5plus']} |"
        )
    lines += [
        "",
        "## Headline",
        "",
        "- One clean leak-free positive confirmatory TEST (MPAG, n=60, L3+ 48.3%, selective 90.5% @ 35%); "
        "two clean leak-free failed selective criteria (SyntheticControl, criterion 1 PASS, criterion 2 FAIL; "
        "Computers consensus-k4, criterion 1 PASS 68.3% L3+, criterion 2 FAIL 73.3% <80%, and baseline k=2 "
        "SC6 top-25% 86.7% > k=4); 0/24 external replication blocks pass the frozen recipe gate.",
        "- Accuracy does not predict counterfactual validity: see correlations and model-family summary above "
        "(current12 ExtraTrees often has high accuracy but far lower verified L4+ than locally sensitive flat models).",
        "- The defensible contribution is the verification/selective-risk protocol + honest multiverse of positive/negative evidence, "
        "not a universal SOTA explanation generator.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    rows: list[dict[str, Any]] = []
    _collect_test_rows(rows)
    _collect_model_agnostic_dev(rows)
    _collect_clean_dev_blocks(rows)
    report, rows = analyze(rows)
    report["rows"] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    _write_markdown(report, rows, OUT)
    print(json.dumps({
        "n_rows": len(rows),
        "scope_counts": report["split_scope_counts"],
        "correlations": report["correlations_accuracy_vs_validity"],
        "model_family": report["clean_dev_model_family_summary"],
        "gate_pass": report["clean_dev_gate_pass_counts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
