#!/usr/bin/env python3
"""Validate ElectricDevices design and proxy-ranking experiment reports."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _close(a: Any, b: float, tol: float = 1e-12) -> bool:
    if a is None:
        return False
    return abs(float(a) - float(b)) <= tol


def _validate_variant_report(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if report.get("status") != "complete_exploratory":
        errors.append("status != complete_exploratory")
    if report.get("official_test_arrays_read") is not False:
        errors.append("official_test_arrays_read must be false")
    checks = report.get("checks", {})
    required_checks = [
        "protocol_present",
        "only_official_train_split_requested",
        "baseline_reproduces_reference",
    ]
    if "same_pairs_across_variants" in checks:
        required_checks.append("same_pairs_across_variants")
    for key in required_checks:
        if checks.get(key) is not True:
            errors.append(f"checks.{key} is not true")
    if checks.get("official_test_arrays_read") is not False:
        errors.append("checks.official_test_arrays_read must be false")
    variants = report.get("variants")
    records_by = report.get("records")
    summaries = report.get("variants_summary")
    if not isinstance(variants, list) or not variants:
        return errors + ["variants list missing"]
    names = [str(v.get("name")) for v in variants]
    if len(set(names)) != len(names):
        errors.append("duplicate variant names")
    if not isinstance(records_by, dict) or set(records_by) != set(names):
        errors.append("records keys do not match variants")
        return errors
    if not isinstance(summaries, dict) or set(summaries) != set(names):
        errors.append("variants_summary keys do not match variants")
        return errors
    ref_keys: set[tuple[int, int]] | None = None
    for name in names:
        recs = records_by[name]
        summary = summaries[name]
        if not recs:
            errors.append(f"{name}: no records")
            continue
        keys = [
            (int(r["seed"]), int(r["validation_position"]))
            for r in recs
        ]
        if len(set(keys)) != len(keys):
            errors.append(f"{name}: duplicate pair keys")
        if ref_keys is None:
            ref_keys = set(keys)
        elif set(keys) != ref_keys:
            errors.append(f"{name}: pair keys differ across variants")
        n = len(recs)
        issued = [r for r in recs if r.get("issued")]
        n_issued = len(issued)
        if int(summary.get("n_pairs", -1)) != n:
            errors.append(f"{name}: n_pairs mismatch")
        if int(summary.get("n_issued", -1)) != n_issued:
            errors.append(f"{name}: n_issued mismatch")
        if not _close(summary.get("coverage"), n_issued / n):
            errors.append(f"{name}: coverage mismatch")
        selections = summary.get("selections", {})
        for method in ("first_fit", "ranked"):
            sel = selections.get(method)
            if not isinstance(sel, dict):
                errors.append(f"{name}: missing selection {method}")
                continue
            strong_count = sum(
                1 for r in issued
                if bool(r[method].get("strong_except_delay"))
            )
            delay_count = sum(
                1 for r in issued
                if bool(r[method].get("strong_with_delay"))
            )
            if int(sel.get("strong_except_delay_count", -1)) != strong_count:
                errors.append(f"{name}.{method}: strong count mismatch")
            if int(sel.get("strong_with_delay_count", -1)) != delay_count:
                errors.append(f"{name}.{method}: delay strong count mismatch")
            if not _close(
                sel.get("strong_except_delay_rate_all"), strong_count / n
            ):
                errors.append(f"{name}.{method}: strong rate mismatch")
            if not _close(
                sel.get("delay_unchanged_rate_issued"),
                sum(bool(r[method].get("delay_pass_unchanged")) for r in issued)
                / n_issued if n_issued else None,
            ):
                errors.append(f"{name}.{method}: delay unchanged rate mismatch")
            funnel = sel.get("funnel", {})
            for node_name, node in funnel.items():
                if node_name == "pairs":
                    continue
                if not isinstance(node, dict):
                    errors.append(f"{name}.{method}: invalid funnel node {node_name}")
                    continue
                total = (
                    int(node.get("pass", 0)) + int(node.get("fail", 0))
                    + int(node.get("skip", 0))
                )
                if total != n:
                    errors.append(
                        f"{name}.{method}: funnel.{node_name} sums to {total}"
                    )
        oracle_ex = sum(1 for r in issued if r.get("oracle_except_delay"))
        oracle_delay = sum(1 for r in issued if r.get("oracle_with_delay"))
        ex_node = selections.get("oracle_except_delay", {})
        delay_node = selections.get("oracle_with_delay", {})
        if int(ex_node.get("strong_except_delay_count", -1)) != oracle_ex:
            errors.append(f"{name}: oracle_ex count mismatch")
        if int(delay_node.get("strong_with_delay_count", -1)) != oracle_delay:
            errors.append(f"{name}: oracle_delay count mismatch")
        all_candidates = [
            c for r in issued for c in r.get("candidates", [])
        ]
        ca = summary.get("candidate_analysis", {})
        if int(ca.get("total_flip_candidates", -1)) != len(all_candidates):
            errors.append(f"{name}: total_flip_candidates mismatch")
        if not _close(
            ca.get("mean_flip_candidates_all_pairs"),
            len(all_candidates) / n,
        ):
            errors.append(f"{name}: mean candidates mismatch")
        tiers = ca.get("candidate_tiers", {})
        for tier in (
            "transport_pass", "specificity_pass", "minimal",
            "seam_pass", "noise_stable", "strong_except_delay",
            "strong_with_delay",
        ):
            expected = sum(bool(c.get(tier)) for c in all_candidates)
            if int(tiers.get(tier, -1)) != expected:
                errors.append(f"{name}: candidate_tiers.{tier} mismatch")
        gate = ca.get("gate_oracle_pairs", {})
        if int(gate.get("n_issued", -1)) != n_issued:
            errors.append(f"{name}: gate n_issued mismatch")
        for key, field in (
            ("any_transport", "transport_pass"),
            ("any_specificity", "specificity_pass"),
            ("any_minimal", "minimal"),
            ("any_seam", "seam_pass"),
            ("any_noise", "noise_stable"),
            ("any_strong_except_delay", "strong_except_delay"),
            ("any_strong_with_delay", "strong_with_delay"),
        ):
            expected = sum(
                1 for r in issued
                if any(bool(c.get(field)) for c in r["candidates"])
            )
            if int(gate.get(key, -1)) != expected:
                errors.append(f"{name}: gate_oracle.{key} mismatch")
        paired = summary.get("paired_vs_baseline", {})
        for metric in (
            "issued", "strong_first_fit", "strong_ranked",
            "strong_oracle", "strong_oracle_with_delay",
        ):
            node = paired.get(metric)
            if not isinstance(node, dict):
                errors.append(f"{name}: paired metric {metric} missing")
                continue
            if int(node.get("n_pairs", -1)) != n:
                errors.append(f"{name}.paired.{metric}: n_pairs mismatch")
            if int(node.get("base_count", -1)) < 0 or int(
                node.get("variant_count", -1)
            ) < 0:
                errors.append(f"{name}.paired.{metric}: negative count")
    return errors


def _validate_proxy_report(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if report.get("status") != "complete_exploratory":
        errors.append("status != complete_exploratory")
    if report.get("official_test_arrays_read") is not False:
        errors.append("official_test_arrays_read must be false")
    checks = report.get("checks", {})
    for key in (
        "protocol_present",
        "only_official_train_split_requested",
        "baseline_selectors_reproduce_reference",
        "proxy_donors_distinct_from_working_and_heldout",
    ):
        if checks.get(key) is not True:
            errors.append(f"checks.{key} is not true")
    if checks.get("official_test_arrays_read") is not False:
        errors.append("checks.official_test_arrays_read must be false")
    n = int(report.get("n_pairs", -1))
    if n <= 0:
        return errors + ["n_pairs invalid"]
    selectors = report.get("selectors", {})
    if not isinstance(selectors, dict) or not selectors:
        return errors + ["selectors missing"]
    for name, s in selectors.items():
        if int(s.get("n_pairs", -1)) != n:
            errors.append(f"{name}: n_pairs mismatch")
        counts = s.get("status_counts", {})
        if sum(counts.values()) != n:
            errors.append(f"{name}: status_counts do not sum to n_pairs")
        n_sel = int(s.get("n_selected", -1))
        n_ref_base = int(s.get("n_refusal_baseline", -1))
        n_ref_proxy = int(s.get("n_refusal_proxy_filter", -1))
        if n_sel + n_ref_base + n_ref_proxy != n:
            errors.append(f"{name}: selected + refusals != n_pairs")
        if n_sel != n - n_ref_base - n_ref_proxy:
            errors.append(f"{name}: n_selected mismatch")
        if int(counts.get("refusal", -1)) != n_ref_base:
            errors.append(f"{name}: refusal status count mismatch")
        if int(counts.get("refusal_proxy_filter", 0)) != n_ref_proxy:
            errors.append(f"{name}: proxy refusal status count mismatch")
        strong_pairs = s.get("strong_pairs", [])
        if len(strong_pairs) != int(s.get("strong_except_delay_count", -1)):
            errors.append(f"{name}: strong_pairs count mismatch")
        if len(set(map(tuple, strong_pairs))) != len(strong_pairs):
            errors.append(f"{name}: duplicate strong pairs")
        if int(s.get("strong_with_delay_count", 0)) != 0:
            errors.append(f"{name}: unexpected strong_with_delay")
        if s.get("strong_except_delay_rate_all") is not None and not _close(
            s["strong_except_delay_rate_all"],
            len(strong_pairs) / n,
        ):
            errors.append(f"{name}: strong rate mismatch")
    oracles = report.get("oracles", {})
    if not isinstance(oracles, dict) or "oracle_baseline" not in oracles:
        errors.append("oracles or oracle_baseline missing")
    for name, node in oracles.items():
        pairs = node.get("strong_pairs", [])
        if len(pairs) != int(node.get("strong_except_delay_count", -1)):
            errors.append(f"{name}: oracle strong_pairs count mismatch")
    diag = report.get("proxy_diagnostics", {})
    totals = []
    for key in ("proxy1", "proxy2_both"):
        node = diag.get(key, {})
        total = (
            int(node.get("tp", 0)) + int(node.get("fp", 0))
            + int(node.get("fn", 0)) + int(node.get("tn", 0))
        )
        totals.append(total)
        if total <= 0:
            errors.append(f"proxy_diagnostics.{key}: empty")
        if int(node.get("strong_pass_proxy", 0)) > int(node.get("n_strong", 0)):
            errors.append(f"proxy_diagnostics.{key}: strong_pass > n_strong")
        proxy_pass = int(node.get("tp", 0)) + int(node.get("fp", 0))
        if int(node.get("proxy_pass", -1)) != proxy_pass:
            errors.append(f"proxy_diagnostics.{key}: proxy_pass mismatch")
        pass_rate = int(node.get("tp", 0)) / proxy_pass if proxy_pass else None
        fail = int(node.get("fn", 0)) + int(node.get("tn", 0))
        fail_rate = int(node.get("fn", 0)) / fail if fail else None
        if not _close(node.get("proxy_pass_transport_rate"), pass_rate):
            errors.append(f"proxy_diagnostics.{key}: pass rate mismatch")
        if not _close(node.get("proxy_fail_transport_rate"), fail_rate):
            errors.append(f"proxy_diagnostics.{key}: fail rate mismatch")
    if len(totals) == 2 and totals[0] != totals[1]:
        errors.append("proxy diagnostics totals differ")
    paired = report.get("paired_vs_baseline_ranked", {})
    base_count = selectors.get("baseline_ranked", {}).get(
        "strong_except_delay_count"
    )
    for name, node in paired.items():
        if name not in selectors:
            errors.append(f"paired metric for unknown selector {name}")
            continue
        if int(node.get("base_count", -1)) != int(base_count):
            errors.append(f"paired.{name}: base_count mismatch")
        if int(node.get("variant_count", -1)) != int(
            selectors[name].get("strong_except_delay_count", -2)
        ):
            errors.append(f"paired.{name}: variant_count mismatch")
        expected_delta = (
            (int(node["variant_count"]) - int(node["base_count"])) / n * 100.0
        )
        if not _close(node.get("delta_pp"), expected_delta):
            errors.append(f"paired.{name}: delta_pp mismatch")
    return errors


def _validate_boundary_report(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if report.get("status") != "complete_exploratory":
        errors.append("status != complete_exploratory")
    if report.get("official_test_arrays_read") is not False:
        errors.append("official_test_arrays_read must be false")
    checks = report.get("checks", {})
    required_checks = [
        "protocol_present",
        "only_official_train_split_requested",
        "original_masks_reproduce_baseline_gates",
    ]
    for optional in (
        "same_issued_pairs_as_reference", "fresh_split_seeds",
        "only_official_train_split_requested",
    ):
        if optional in checks:
            required_checks.append(optional)
    for key in required_checks:
        if checks.get(key) is not True:
            errors.append(f"checks.{key} is not true")
    if checks.get("official_test_arrays_read") is not False:
        errors.append("checks.official_test_arrays_read must be false")
    records = report.get("records")
    if not isinstance(records, list) or not records:
        return errors + ["records missing"]
    n = len(records)
    if int(report.get("n_pairs", -1)) != n:
        errors.append("n_pairs mismatch")
    keys = [
        (int(r["seed"]), int(r["validation_position"]))
        for r in records
    ]
    if len(set(keys)) != len(keys):
        errors.append("duplicate pair keys")
    issued = [r for r in records if r.get("issued")]
    n_issued = len(issued)
    selections = report.get("selections", {})
    for method in (
        "original_first_fit", "original_ranked",
        "refined_first_fit", "refined_ranked",
    ):
        sel = selections.get(method)
        if not isinstance(sel, dict):
            errors.append(f"missing selection {method}")
            continue
        strong_count = sum(
            1 for r in issued if r[method]["strong_except_delay"]
        )
        delay_count = sum(
            1 for r in issued if r[method]["strong_with_delay"]
        )
        if int(sel.get("n_issued", -1)) != n_issued:
            errors.append(f"{method}: n_issued mismatch")
        if int(sel.get("strong_except_delay_count", -1)) != strong_count:
            errors.append(f"{method}: strong count mismatch")
        if int(sel.get("strong_with_delay_count", -1)) != delay_count:
            errors.append(f"{method}: delay strong count mismatch")
        if len(sel.get("strong_pairs", [])) != strong_count:
            errors.append(f"{method}: strong_pairs length mismatch")
        if sum(sel.get("status_counts", {}).values()) != n:
            errors.append(f"{method}: status_counts do not sum to n")
        if not _close(sel.get("strong_except_delay_rate_all"), strong_count / n):
            errors.append(f"{method}: strong rate mismatch")
        for field, key in (
            ("delay_unchanged_rate_issued", "delay_pass_unchanged"),
            ("delay_equivariant_rate_issued", "delay_pass_equivariant"),
        ):
            expected = (
                sum(bool(r[method][key]) for r in issued) / n_issued
                if n_issued else None
            )
            actual = sel.get(field)
            if expected is None:
                if actual is not None:
                    errors.append(f"{method}: {field} should be null")
            elif not _close(actual, expected):
                errors.append(f"{method}: {field} mismatch")
    oracle_ex = sum(
        1 for r in issued if r.get("oracle_except_delay")
    )
    oracle_delay = sum(
        1 for r in issued if r.get("oracle_with_delay")
    )
    for name, expected, key in (
        ("local_oracle_except_delay", oracle_ex, "strong_except_delay_count"),
        ("local_oracle_with_delay", oracle_delay, "strong_with_delay_count"),
        ("baseline_all175_oracle_except_delay", sum(
            1 for r in issued
            if r.get("baseline_all175_oracle_except_delay")
        ), "strong_except_delay_count"),
        ("baseline_all175_oracle_with_delay", sum(
            1 for r in issued
            if r.get("baseline_all175_oracle_with_delay")
        ), "strong_with_delay_count"),
    ):
        if name in selections:
            node = selections[name]
            if int(node.get(key, -1)) != expected:
                errors.append(f"{name}: count mismatch")
            if len(node.get("strong_pairs", [])) != expected:
                errors.append(f"{name}: strong_pairs length mismatch")
    all_candidates = [
        c for r in issued for c in r.get("candidates", [])
    ]
    tiers = report.get("candidate_tiers_local", {})
    if int(tiers.get("total", -1)) != len(all_candidates):
        errors.append("candidate_tiers_local.total mismatch")
    for key in (
        "transport_pass", "specificity_pass", "minimal",
        "seam_pass", "noise_stable", "strong_except_delay",
        "strong_with_delay",
    ):
        expected = sum(bool(c.get(key)) for c in all_candidates)
        if int(tiers.get(key, -1)) != expected:
            errors.append(f"candidate_tiers_local.{key} mismatch")
    counts = {
        "original_first_fit": sum(
            1 for r in issued if r["original_first_fit"]["strong_except_delay"]
        ),
        "original_ranked": sum(
            1 for r in issued if r["original_ranked"]["strong_except_delay"]
        ),
        "refined_first_fit": sum(
            1 for r in issued if r["refined_first_fit"]["strong_except_delay"]
        ),
        "refined_ranked": sum(
            1 for r in issued if r["refined_ranked"]["strong_except_delay"]
        ),
    }
    for name, node in report.get("paired", {}).items():
        base_name = "original_first_fit" if "first_fit" in name.split("_vs_")[0] else "original_ranked"
        var_name = "refined_first_fit" if name.endswith("original_first_fit") or "refined_first_fit_vs" in name else "refined_ranked"
        if "refined_first_fit_vs_original_first_fit" == name:
            base_name, var_name = "original_first_fit", "refined_first_fit"
        elif "refined_ranked_vs_original_ranked" == name:
            base_name, var_name = "original_ranked", "refined_ranked"
        elif "refined_first_fit_vs_refined_ranked" == name:
            base_name, var_name = "refined_first_fit", "refined_ranked"
        if int(node.get("base_count", -1)) != counts[base_name]:
            errors.append(f"paired.{name}: base_count mismatch")
        if int(node.get("variant_count", -1)) != counts[var_name]:
            errors.append(f"paired.{name}: variant_count mismatch")
        expected_delta = (
            (counts[var_name] - counts[base_name]) / n * 100.0
        )
        if not _close(node.get("delta_pp"), expected_delta):
            errors.append(f"paired.{name}: delta_pp mismatch")
        if not (
            float(node.get("ci95_low_pp", 1e9))
            <= float(node.get("delta_pp", 0.0)) + 1e-12
            <= float(node.get("ci95_high_pp", -1e9)) + 1e-12
        ):
            errors.append(f"paired.{name}: CI does not contain delta")
    return errors


def _validate_external_report(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if report.get("status") != "complete_exploratory_external":
        errors.append("status != complete_exploratory_external")
    if report.get("official_test_arrays_read") is not False:
        errors.append("official_test_arrays_read must be false")
    checks = report.get("checks", {})
    for key in (
        "protocol_present",
        "only_official_train_split_requested",
        "original_masks_reproduce_baseline_bin_gates",
    ):
        if checks.get(key) is not True:
            errors.append(f"checks.{key} is not true")
    if checks.get("official_test_arrays_read") is not False:
        errors.append("checks.official_test_arrays_read must be false")
    records = report.get("records")
    if not isinstance(records, list) or not records:
        return errors + ["records missing"]
    n = len(records)
    if int(report.get("n_pairs", -1)) != n:
        errors.append("n_pairs mismatch")
    keys = [
        (int(r["seed"]), int(r["validation_position"]))
        for r in records
    ]
    if len(set(keys)) != len(keys):
        errors.append("duplicate pair keys")
    issued = [r for r in records if r.get("issued")]
    if int(report.get("n_issued_baseline", -1)) != len(issued):
        errors.append("n_issued_baseline mismatch")
    ep_fields = {
        "bin": ("strong_except_delay", "strong_with_delay"),
        "interval": (
            "strong_except_delay_interval", "strong_with_delay_interval"
        ),
        "robust": (
            "strong_except_delay_robust", "strong_with_delay_robust"
        ),
    }
    summaries = report.get("selections_by_endpoint", {})
    for ep, (se_field, delay_field) in ep_fields.items():
        if ep not in summaries:
            errors.append(f"missing endpoint {ep}")
            continue
        for selector, s in summaries[ep].items():
            if int(s.get("n_pairs", -1)) != n:
                errors.append(f"{ep}.{selector}: n_pairs mismatch")
            if int(s.get("n_issued", -1)) != len(issued):
                errors.append(f"{ep}.{selector}: n_issued mismatch")
            if sum(s.get("status_counts", {}).values()) != n:
                errors.append(f"{ep}.{selector}: status sum mismatch")
            strong_pairs = []
            delay_count = 0
            for r in issued:
                c = r.get("selected_by_selector", {}).get(selector)
                if c is None:
                    errors.append(f"{ep}.{selector}: missing selected candidate")
                    continue
                if bool(c[se_field]):
                    strong_pairs.append([
                        int(r["seed"]), int(r["validation_position"])
                    ])
                if bool(c[delay_field]):
                    delay_count += 1
            if int(s.get("strong_except_delay_count", -1)) != len(strong_pairs):
                errors.append(f"{ep}.{selector}: strong count mismatch")
            if len(s.get("strong_pairs", [])) != len(strong_pairs):
                errors.append(f"{ep}.{selector}: strong_pairs length mismatch")
            if not _close(
                s.get("strong_except_delay_rate_all"),
                len(strong_pairs) / n,
            ):
                errors.append(f"{ep}.{selector}: strong rate mismatch")
            if int(s.get("strong_with_delay_count", -1)) != delay_count:
                errors.append(f"{ep}.{selector}: delay strong count mismatch")
    oracles = report.get("oracles_by_endpoint", {})
    for ep, (se_field, delay_field) in ep_fields.items():
        node = oracles.get(ep, {})
        pairs = [
            [int(r["seed"]), int(r["validation_position"])]
            for r in issued
            if any(bool(c[se_field]) for c in r.get("candidates", []))
        ]
        delay_pairs = [
            [int(r["seed"]), int(r["validation_position"])]
            for r in issued
            if any(bool(c[delay_field]) for c in r.get("candidates", []))
        ]
        if int(node.get("strong_except_delay_count", -1)) != len(pairs):
            errors.append(f"oracles.{ep}: strong count mismatch")
        if len(node.get("strong_pairs", [])) != len(pairs):
            errors.append(f"oracles.{ep}: strong_pairs length mismatch")
        if int(node.get("strong_with_delay_count", -1)) != len(delay_pairs):
            errors.append(f"oracles.{ep}: delay strong count mismatch")
    all_candidates = [
        c for r in issued for c in r.get("candidates", [])
    ]
    tiers = report.get("candidate_tiers_local", {})
    if int(tiers.get("total", -1)) != len(all_candidates):
        errors.append("candidate_tiers_local.total mismatch")
    for key, field in (
        ("transport_pass", "transport_pass"),
        ("specificity_bin_pass", "specificity_pass"),
        ("specificity_interval_pass", "specificity_interval_pass"),
        ("minimal", "minimal"),
        ("seam_pass", "seam_pass"),
        ("noise_stable", "noise_stable"),
        ("strong_except_delay_bin", "strong_except_delay"),
        ("strong_except_delay_interval", "strong_except_delay_interval"),
        ("strong_except_delay_robust", "strong_except_delay_robust"),
        ("strong_with_delay_bin", "strong_with_delay"),
        ("strong_with_delay_robust", "strong_with_delay_robust"),
    ):
        expected = sum(bool(c.get(field)) for c in all_candidates)
        if int(tiers.get(key, -1)) != expected:
            errors.append(f"candidate_tiers_local.{key} mismatch")
    both_spec = sum(
        1 for c in all_candidates
        if c.get("specificity_pass")
        and c.get("specificity_interval_pass")
    )
    if int(tiers.get("specificity_both_pass", -1)) != both_spec:
        errors.append("candidate_tiers_local.specificity_both_pass mismatch")
    paired = report.get("paired_by_endpoint", {})
    for ep, (se_field, _) in ep_fields.items():
        if ep not in paired:
            errors.append(f"missing paired endpoint {ep}")
            continue
        for name, node in paired[ep].items():
            if not isinstance(node, dict):
                errors.append(f"paired.{ep}.{name}: invalid")
                continue
            base_name = node.get("base_selector")
            var_name = node.get("variant_selector")
            if base_name not in summaries.get(ep, {}) or var_name not in summaries.get(ep, {}):
                errors.append(f"paired.{ep}.{name}: unknown selector")
                continue
            b = int(summaries[ep][base_name]["strong_except_delay_count"])
            v = int(summaries[ep][var_name]["strong_except_delay_count"])
            if int(node.get("base_count", -1)) != b:
                errors.append(f"paired.{ep}.{name}: base_count mismatch")
            if int(node.get("variant_count", -1)) != v:
                errors.append(f"paired.{ep}.{name}: variant_count mismatch")
            expected_delta = (v - b) / n * 100.0
            if not _close(node.get("delta_pp"), expected_delta):
                errors.append(f"paired.{ep}.{name}: delta mismatch")
            if int(node.get("gained", -1)) < 0 or int(node.get("lost", -1)) < 0:
                errors.append(f"paired.{ep}.{name}: negative gained/lost")
            if not (
                float(node.get("ci95_low_pp", 1e9))
                <= float(node.get("delta_pp", 0.0)) + 1e-12
                <= float(node.get("ci95_high_pp", -1e9)) + 1e-12
            ):
                errors.append(f"paired.{ep}.{name}: CI does not contain delta")
    primary = report.get("primary_endpoint", {})
    if primary:
        comp = primary.get("comparison", {})
        ref = paired.get("robust", {}).get(
            "refined_ranked_robust_vs_original_ranked"
        )
        if ref is None or (
            int(comp.get("base_count", -1)) != int(ref.get("base_count", -2))
            or int(comp.get("variant_count", -1))
            != int(ref.get("variant_count", -2))
            or not _close(comp.get("delta_pp"), ref.get("delta_pp"))
        ):
            errors.append("primary_endpoint comparison mismatch")
    base_oracles = report.get("baseline_all175_oracles", {})
    if base_oracles:
        expected = sum(
            1 for r in issued
            if r.get("baseline_all175_oracle_except_delay")
        )
        if int(base_oracles.get("bin_except_delay_count", -1)) != expected:
            errors.append("baseline_all175_oracles count mismatch")
    return errors


def _validate_stabilized_report(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if report.get("status") != "complete_exploratory_stabilized":
        errors.append("status != complete_exploratory_stabilized")
    if report.get("official_test_arrays_read") is not False:
        errors.append("official_test_arrays_read must be false")
    if int(report.get("n_draw", -1)) != 30:
        errors.append("n_draw != 30")
    checks = report.get("checks", {})
    for key in (
        "protocol_present",
        "only_official_train_split_requested",
        "same_pairs_as_source_report",
    ):
        if checks.get(key) is not True:
            errors.append(f"checks.{key} is not true")
    records = report.get("records")
    if not isinstance(records, list) or not records:
        return errors + ["records missing"]
    n = len(records)
    if int(report.get("n_pairs", -1)) != n:
        errors.append("n_pairs mismatch")
    keys = [
        (int(r["seed"]), int(r["validation_position"]))
        for r in records
    ]
    if len(set(keys)) != len(keys):
        errors.append("duplicate pair keys")
    issued = [r for r in records if r.get("issued")]
    if int(report.get("n_issued_baseline", -1)) != len(issued):
        errors.append("n_issued_baseline mismatch")
    ep_fields = {
        ep: (f"strong_except_delay_{ep}", f"strong_with_delay_{ep}")
        for ep in ("bin30", "interval30", "dual30")
    }
    summaries = report.get("selections_by_endpoint", {})
    for ep, (se_field, delay_field) in ep_fields.items():
        if ep not in summaries:
            errors.append(f"missing endpoint {ep}")
            continue
        for selector, s in summaries[ep].items():
            if int(s.get("n_pairs", -1)) != n:
                errors.append(f"{ep}.{selector}: n_pairs mismatch")
            if int(s.get("n_issued", -1)) != len(issued):
                errors.append(f"{ep}.{selector}: n_issued mismatch")
            if sum(s.get("status_counts", {}).values()) != n:
                errors.append(f"{ep}.{selector}: status sum mismatch")
            strong = 0
            delay = 0
            for r in issued:
                c = r.get("selected_by_selector", {}).get(selector)
                if c is None:
                    errors.append(f"{ep}.{selector}: missing selected")
                    continue
                strong += int(bool(c[se_field]))
                delay += int(bool(c[delay_field]))
            if int(s.get("strong_except_delay_count", -1)) != strong:
                errors.append(f"{ep}.{selector}: strong count mismatch")
            if len(s.get("strong_pairs", [])) != strong:
                errors.append(f"{ep}.{selector}: strong_pairs length mismatch")
            if int(s.get("strong_with_delay_count", -1)) != delay:
                errors.append(f"{ep}.{selector}: delay strong count mismatch")
    oracles = report.get("oracles_by_endpoint", {})
    for ep, (se_field, delay_field) in ep_fields.items():
        node = oracles.get(ep, {})
        strong = sum(
            1 for r in issued
            if any(
                bool(c[se_field])
                for c in r.get("candidates_reaudit30", [])
            )
        )
        delay = sum(
            1 for r in issued
            if any(
                bool(c[delay_field])
                for c in r.get("candidates_reaudit30", [])
            )
        )
        if int(node.get("strong_except_delay_count", -1)) != strong:
            errors.append(f"oracles.{ep}: strong count mismatch")
        if int(node.get("strong_with_delay_count", -1)) != delay:
            errors.append(f"oracles.{ep}: delay strong count mismatch")
    all_c = [
        c for r in issued for c in r.get("candidates_reaudit30", [])
    ]
    tiers = report.get("candidate_tiers_local", {})
    if int(tiers.get("total", -1)) != len(all_c):
        errors.append("candidate_tiers_local.total mismatch")
    for key, field in (
        ("transport_pass", "transport_pass"),
        ("specificity_bin30", "specificity_bin30"),
        ("specificity_interval30", "specificity_interval30"),
        ("specificity_dual30", "specificity_dual30"),
        ("minimal", "minimal"),
        ("seam_pass", "seam_pass"),
        ("noise_stable", "noise_stable"),
        ("strong_except_delay_bin30", "strong_except_delay_bin30"),
        ("strong_except_delay_interval30", "strong_except_delay_interval30"),
        ("strong_except_delay_dual30", "strong_except_delay_dual30"),
        ("strong_with_delay_bin30", "strong_with_delay_bin30"),
        ("strong_with_delay_interval30", "strong_with_delay_interval30"),
        ("strong_with_delay_dual30", "strong_with_delay_dual30"),
    ):
        expected = sum(bool(c.get(field)) for c in all_c)
        if int(tiers.get(key, -1)) != expected:
            errors.append(f"candidate_tiers_local.{key} mismatch")
    paired = report.get("paired_by_endpoint", {})
    for ep in ("bin30", "interval30", "dual30"):
        if ep not in paired:
            errors.append(f"missing paired endpoint {ep}")
            continue
        for name, node in paired[ep].items():
            base_name = node.get("base_selector")
            var_name = node.get("variant_selector")
            if base_name not in summaries.get(ep, {}) or var_name not in summaries.get(ep, {}):
                errors.append(f"paired.{ep}.{name}: unknown selector")
                continue
            b = int(summaries[ep][base_name]["strong_except_delay_count"])
            v = int(summaries[ep][var_name]["strong_except_delay_count"])
            if int(node.get("base_count", -1)) != b:
                errors.append(f"paired.{ep}.{name}: base_count mismatch")
            if int(node.get("variant_count", -1)) != v:
                errors.append(f"paired.{ep}.{name}: variant_count mismatch")
            expected_delta = (v - b) / n * 100.0
            if not _close(node.get("delta_pp"), expected_delta):
                errors.append(f"paired.{ep}.{name}: delta mismatch")
            if int(node.get("gained", -1)) != len(node.get("gained_pairs", [])):
                errors.append(f"paired.{ep}.{name}: gained mismatch")
            if int(node.get("lost", -1)) != len(node.get("lost_pairs", [])):
                errors.append(f"paired.{ep}.{name}: lost mismatch")
            if not (
                float(node.get("ci95_low_pp", 1e9))
                <= float(node.get("delta_pp", 0.0)) + 1e-12
                <= float(node.get("ci95_high_pp", -1e9)) + 1e-12
            ):
                errors.append(f"paired.{ep}.{name}: CI does not contain delta")
    primary = report.get("primary_endpoint", {})
    if primary:
        comp = primary.get("comparison", {})
        ref = paired.get("interval30", {}).get(
            "refined_ranked_interval30_vs_original_ranked"
        )
        if ref is None or (
            int(comp.get("base_count", -1)) != int(ref.get("base_count", -2))
            or int(comp.get("variant_count", -1))
            != int(ref.get("variant_count", -2))
            or not _close(comp.get("delta_pp"), ref.get("delta_pp"))
        ):
            errors.append("primary_endpoint comparison mismatch")
    return errors


def validate_card_design_report(report: dict[str, Any]) -> list[str]:
    if "selections_by_endpoint" in report:
        if report.get("status") == "complete_exploratory_stabilized":
            return _validate_stabilized_report(report)
        return _validate_external_report(report)
    if "variants_summary" in report:
        return _validate_variant_report(report)
    if "selectors" in report:
        return _validate_proxy_report(report)
    if "candidate_tiers_local" in report:
        return _validate_boundary_report(report)
    return ["unrecognised report format"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path)
    args = p.parse_args()
    failed = False
    for path in args.reports:
        report = json.loads(path.read_text())
        errors = validate_card_design_report(report)
        if errors:
            failed = True
            print(f"FAIL: {path}")
            for err in errors:
                print("-", err)
        else:
            print(f"PASS: {path}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
