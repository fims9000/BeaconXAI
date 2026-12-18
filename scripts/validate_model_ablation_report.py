#!/usr/bin/env python3
"""Validate invariants of the paired ElectricDevices model-ablation report."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _status(r: dict[str, Any]) -> str:
    return "issued" if r.get("issued") else str(r.get("status"))


def _close(a: Any, b: float, tol: float = 1e-12) -> bool:
    if a is None:
        return False
    return abs(float(a) - float(b)) <= tol


def validate_model_ablation_report(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if report.get("status") != "complete_exploratory":
        errors.append("status != complete_exploratory")
    if report.get("official_test_arrays_read") is not False:
        errors.append("official_test_arrays_read must be false")
    checks = report.get("checks", {})
    for key in (
        "protocol_present",
        "only_official_train_split_requested",
        "reference_reconstructed_predictions_match",
        "same_pair_ids_as_reference",
        "same_requested_targets_as_reference",
        "same_target_donor_ids_as_reference",
        "same_pair_ids_and_donor_ids_as_reference",
    ):
        if checks.get(key) is not True:
            errors.append(f"checks.{key} is not true")
    if checks.get("official_test_arrays_read") is not False:
        errors.append("checks.official_test_arrays_read must be false")

    models = report.get("models")
    records_by_model = report.get("records")
    summaries = report.get("models_summary")
    if not isinstance(models, list) or not models:
        return errors + ["models is missing or empty"]
    if not isinstance(records_by_model, dict) or set(records_by_model) != set(models):
        errors.append("records keys do not match models")
        return errors
    if not isinstance(summaries, dict) or set(summaries) != set(models):
        errors.append("models_summary keys do not match models")
        return errors

    n_pairs = int(report.get("reference_summary", {}).get("n_pairs", -1))
    if n_pairs <= 0:
        errors.append("reference_summary.n_pairs missing")

    for model in models:
        recs = records_by_model[model]
        summary = summaries[model]
        if len(recs) != n_pairs:
            errors.append(f"{model}: len(records) != n_pairs")
        keys = [
            (int(r["seed"]), int(r["validation_position"]))
            for r in recs
        ]
        if len(set(keys)) != len(keys):
            errors.append(f"{model}: duplicate pair keys")
        issued = [r for r in recs if r.get("issued")]
        n_issued = len(issued)
        skipped = sum(
            1 for r in recs
            if r.get("status") == "baseline_already_target"
        )
        if int(summary.get("n_pairs", -1)) != len(recs):
            errors.append(f"{model}: summary n_pairs mismatch")
        if int(summary.get("n_issued", -1)) != n_issued:
            errors.append(f"{model}: summary n_issued mismatch")
        if int(summary.get("baseline_already_target", -1)) != skipped:
            errors.append(f"{model}: baseline_already_target mismatch")
        if not _close(summary.get("coverage"), n_issued / len(recs)):
            errors.append(f"{model}: coverage mismatch")
        expected_status = dict(sorted(Counter(
            _status(r) for r in recs
        ).items()))
        if summary.get("status_counts") != expected_status:
            errors.append(f"{model}: status_counts mismatch")

        selections = summary.get("selections", {})
        for method in ("first_fit", "ranked"):
            sel_summary = selections.get(method)
            if not isinstance(sel_summary, dict):
                errors.append(f"{model}: missing selection {method}")
                continue
            if int(sel_summary.get("n_issued", -1)) != n_issued:
                errors.append(f"{model}.{method}: n_issued mismatch")
            strong_count = sum(
                1 for r in issued
                if bool(r[method].get("strong_except_delay"))
            )
            delay_count = sum(
                1 for r in issued
                if bool(r[method].get("strong_with_delay"))
            )
            if int(sel_summary.get("strong_except_delay_count", -1)) != strong_count:
                errors.append(f"{model}.{method}: strong_except_delay_count mismatch")
            if int(sel_summary.get("strong_with_delay_count", -1)) != delay_count:
                errors.append(f"{model}.{method}: strong_with_delay_count mismatch")
            if not _close(
                sel_summary.get("strong_except_delay_rate_all"),
                strong_count / len(recs),
            ):
                errors.append(f"{model}.{method}: strong_except_delay_rate_all mismatch")
            if not _close(
                sel_summary.get("strong_with_delay_rate_all"),
                delay_count / len(recs),
            ):
                errors.append(f"{model}.{method}: strong_with_delay_rate_all mismatch")
            for field, key in (
                ("delay_unchanged_rate_issued", "delay_pass_unchanged"),
                ("delay_equivariant_rate_issued", "delay_pass_equivariant"),
            ):
                expected = (
                    sum(bool(r[method].get(key)) for r in issued) / n_issued
                    if n_issued else None
                )
                actual = sel_summary.get(field)
                if expected is None:
                    if actual is not None:
                        errors.append(f"{model}.{method}: {field} should be null")
                elif not _close(actual, expected):
                    errors.append(f"{model}.{method}: {field} mismatch")
            recomputed = (
                sum(bool(r.get("delay_recomputed_pass")) for r in issued) / n_issued
                if n_issued else None
            )
            actual = sel_summary.get("delay_recomputed_rate_issued")
            if recomputed is None:
                if actual is not None:
                    errors.append(
                        f"{model}.{method}: delay_recomputed_rate_issued should be null"
                    )
            elif not _close(actual, recomputed):
                errors.append(
                    f"{model}.{method}: delay_recomputed_rate_issued mismatch"
                )
            funnel = sel_summary.get("funnel", {})
            for node_name, node in funnel.items():
                if node_name == "pairs":
                    continue
                if not isinstance(node, dict):
                    errors.append(f"{model}.{method}: funnel.{node_name} invalid")
                    continue
                total = (
                    int(node.get("pass", 0)) + int(node.get("fail", 0))
                    + int(node.get("skip", 0))
                )
                if total != len(recs):
                    errors.append(
                        f"{model}.{method}: funnel.{node_name} sums to {total} != {len(recs)}"
                    )

        oracle_ex_count = sum(
            1 for r in issued if r.get("oracle_except_delay")
        )
        oracle_delay_count = sum(
            1 for r in issued if r.get("oracle_with_delay")
        )
        for name, expected_count, field in (
            ("oracle_except_delay", oracle_ex_count, "strong_except_delay"),
            ("oracle_with_delay", oracle_delay_count, "strong_with_delay"),
        ):
            node = selections.get(name, {})
            if int(node.get(f"{field}_count", -1)) != expected_count:
                errors.append(f"{model}.{name}: count mismatch")
            if not _close(
                node.get(f"{field}_rate_all"),
                expected_count / len(recs),
            ):
                errors.append(f"{model}.{name}: rate_all mismatch")
            if not _close(
                node.get(f"{field}_rate_issued"),
                expected_count / n_issued if n_issued else None,
            ):
                errors.append(f"{model}.{name}: rate_issued mismatch")

        all_candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for r in issued:
            if not r.get("oracle_with_delay") and r.get("oracle_except_delay") is None:
                errors.append(f"{model}: missing oracle flags")
            if r.get("oracle_with_delay") and not r.get("oracle_except_delay"):
                errors.append(f"{model}: oracle_with_delay without oracle_except_delay")
            first = r.get("first_fit", {})
            ranked = r.get("ranked", {})
            cands = r.get("candidates", [])
            if int(r.get("n_candidates", -1)) != len(cands):
                errors.append(f"{model}: n_candidates != len(candidates)")
            if not cands:
                errors.append(f"{model}: issued pair has zero candidates")
                continue
            if first.get("mask_bins") != cands[0].get("mask_bins"):
                errors.append(f"{model}: first_fit is not candidates[0]")
            cand_masks = {
                tuple(int(v) for v in c.get("mask_bins", []))
                for c in cands
            }
            for method_name, selected in (
                ("first_fit", first),
                ("ranked", ranked),
            ):
                if tuple(int(v) for v in selected.get("mask_bins", [])) not in cand_masks:
                    errors.append(f"{model}: {method_name} mask not in candidates")
                if selected.get("mask_size") != len(selected.get("mask_bins", [])):
                    errors.append(f"{model}: {method_name} mask_size mismatch")
                strong_ex = (
                    bool(selected.get("transport_pass"))
                    and bool(selected.get("minimal"))
                    and bool(selected.get("specificity_pass"))
                    and bool(selected.get("seam_pass"))
                    and bool(selected.get("noise_stable"))
                )
                if bool(selected.get("strong_except_delay")) != strong_ex:
                    errors.append(f"{model}: {method_name} strong_except_delay inconsistent")
                if bool(selected.get("strong_with_delay")) != (
                    strong_ex and bool(selected.get("delay_pass_unchanged"))
                ):
                    errors.append(f"{model}: {method_name} strong_with_delay inconsistent")
            for c in cands:
                all_candidates.append((r, c))
                strong_ex = (
                    bool(c.get("transport_pass"))
                    and bool(c.get("minimal"))
                    and bool(c.get("specificity_pass"))
                    and bool(c.get("seam_pass"))
                    and bool(c.get("noise_stable"))
                )
                if bool(c.get("strong_except_delay")) != strong_ex:
                    errors.append(f"{model}: candidate strong_except_delay inconsistent")
                if bool(c.get("strong_with_delay")) != (
                    strong_ex and bool(c.get("delay_pass_unchanged"))
                ):
                    errors.append(f"{model}: candidate strong_with_delay inconsistent")

        ca = summary.get("candidate_analysis", {})
        n_cand = len(all_candidates)
        if int(ca.get("total_flip_candidates", -1)) != n_cand:
            errors.append(f"{model}: total_flip_candidates mismatch")
        if not _close(
            ca.get("mean_flip_candidates_all_pairs"),
            n_cand / len(recs),
        ):
            errors.append(f"{model}: mean_flip_candidates_all_pairs mismatch")
        if not _close(
            ca.get("mean_flip_candidates_issued_pairs"),
            n_cand / n_issued if n_issued else None,
        ):
            errors.append(f"{model}: mean_flip_candidates_issued_pairs mismatch")
        tiers = ca.get("candidate_tiers", {})
        for tier, key in (
            ("transport_pass", "transport_pass"),
            ("specificity_pass", "specificity_pass"),
            ("minimal", "minimal"),
            ("seam_pass", "seam_pass"),
            ("noise_stable", "noise_stable"),
            ("strong_except_delay", "strong_except_delay"),
            ("strong_with_delay", "strong_with_delay"),
        ):
            expected = sum(bool(c.get(key)) for _, c in all_candidates)
            if int(tiers.get(tier, -1)) != expected:
                errors.append(f"{model}: candidate_tiers.{tier} mismatch")
        gate_oracle = ca.get("gate_oracle_pairs", {})
        if int(gate_oracle.get("n_issued", -1)) != n_issued:
            errors.append(f"{model}: gate_oracle_pairs.n_issued mismatch")
        for key, field in (
            ("any_transport", "transport_pass"),
            ("any_specificity", "specificity_pass"),
            ("any_seam", "seam_pass"),
            ("any_noise", "noise_stable"),
            ("any_strong_except_delay", "strong_except_delay"),
            ("any_strong_with_delay", "strong_with_delay"),
        ):
            expected = sum(
                1 for r in issued
                if any(bool(c.get(field)) for c in r.get("candidates", []))
            )
            if int(gate_oracle.get(key, -1)) != expected:
                errors.append(f"{model}: gate_oracle_pairs.{key} mismatch")

        paired = summary.get("paired_vs_current12", {})
        for metric in (
            "issued",
            "strong_first_fit",
            "strong_ranked",
            "strong_oracle",
            "strong_oracle_with_delay",
        ):
            node = paired.get(metric)
            if not isinstance(node, dict):
                errors.append(f"{model}: paired metric {metric} missing")
                continue
            if int(node.get("n_pairs", -1)) != len(recs):
                errors.append(f"{model}.paired.{metric}: n_pairs mismatch")
            if int(node.get("n_boot", -1)) != 2000:
                errors.append(f"{model}.paired.{metric}: n_boot != 2000")
            lo, delta, hi = (
                node.get("ci95_low_pp"), node.get("delta_pp"),
                node.get("ci95_high_pp"),
            )
            if None in (lo, delta, hi) or not (float(lo) <= float(delta) + 1e-12 <= float(hi) + 1e-12):
                errors.append(f"{model}.paired.{metric}: CI does not contain delta")
            if metric == "issued":
                expected_new = n_issued / len(recs) * 100.0
            elif metric == "strong_first_fit":
                expected_new = (
                    sum(
                        1 for r in issued
                        if r["first_fit"].get("strong_except_delay")
                    ) / len(recs) * 100.0
                )
            elif metric == "strong_ranked":
                expected_new = (
                    sum(
                        1 for r in issued
                        if r["ranked"].get("strong_except_delay")
                    ) / len(recs) * 100.0
                )
            elif metric == "strong_oracle":
                expected_new = oracle_ex_count / len(recs) * 100.0
            else:
                expected_new = oracle_delay_count / len(recs) * 100.0
            if not _close(node.get("new_rate"), expected_new / 100.0):
                errors.append(f"{model}.paired.{metric}: new_rate mismatch")
    return errors


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    report = json.loads(args.report.read_text())
    errors = validate_model_ablation_report(report)
    if errors:
        print("FAIL")
        for err in errors:
            print("-", err)
        raise SystemExit(1)
    print(
        "PASS: "
        f"{len(report['models'])} models, "
        f"{report['reference_summary']['n_pairs']} paired cases"
    )


if __name__ == "__main__":
    main()
