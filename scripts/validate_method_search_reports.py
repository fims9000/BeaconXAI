#!/usr/bin/env python3
"""Validate prototype-donor, linear-model and calibrated-specificity reports."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _rank_key(c: dict[str, Any], endpoint: str, variant: str = "proto") -> tuple:
    if variant == "proto":
        if endpoint == "dual30":
            spec = int(
                c["specificity_ranking_bin30"]
                and c["specificity_ranking_interval30"]
            )
        else:
            spec = int(c[f"specificity_ranking_{endpoint}"])
        return (
            spec,
            int(c["seam_working_pass"]),
            int(c["minimal"]),
            int(c["noise_ranking_both_flip"]),
            float(c["min_target_margin_working"]),
            -int(c["mask_size"]),
            -int(c["total_changed_samples"]),
        )
    if variant == "cal":
        return (
            int(c["specificity_calibrated_ranking"]),
            int(c["seam_working_pass"]),
            int(c["minimal"]),
            int(c["noise_ranking_both_flip"]),
            float(c["min_target_margin_working"]),
            -int(c["mask_size"]),
            -int(c["total_changed_samples"]),
            -float(c["random_ranking_flip_rate_interval"]),
        )
    if variant == "zero":
        return (
            int((not c["wrong_any"]) and int(c["int_ranking_both_flip"]) == 0),
            int(c["seam_working_pass"]),
            int(c["minimal"]),
            int(c["noise_ranking_both_flip"]),
            float(c["min_target_margin_working"]),
            -int(c["mask_size"]),
            -int(c["total_changed_samples"]),
            0.0,
        )
    raise ValueError(variant)


def _validate_prototype(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if report.get("status") != "complete_exploratory":
        errors.append("status mismatch")
    checks = report.get("checks", {})
    for key in ("protocol_present", "only_official_train_split_requested"):
        if checks.get(key) is not True:
            errors.append(f"checks.{key} not true")
    if report.get("official_test_arrays_read") is not False:
        errors.append("official_test_arrays_read not false")
    records = report.get("records", [])
    n = len(records)
    if int(report.get("n_pairs", -1)) != n:
        errors.append("n_pairs mismatch")
    for ep in ("bin30", "interval30", "dual30"):
        sel = report.get("selections_by_endpoint", {}).get(ep, {})
        for method in ("baseline", "prototype"):
            block_recs = [
                r for r in records
                if r.get(method, {}).get("issued")
            ]
            for kind in ("first_fit", "ranked"):
                strong_pairs = []
                for r in block_recs:
                    cands = r[method]["candidates"]
                    c = (
                        cands[0] if kind == "first_fit"
                        else max(cands, key=lambda x: _rank_key(x, ep))
                    )
                    if c[f"strong_except_delay_{ep}"]:
                        strong_pairs.append([
                            r["seed"], r["validation_position"]
                        ])
                node = sel.get(f"{method}__{kind}")
                if node is None:
                    errors.append(f"{ep}.{method}__{kind} missing")
                    continue
                if int(node.get("strong_except_delay_count", -1)) != len(strong_pairs):
                    errors.append(f"{ep}.{method}__{kind} strong count mismatch")
                if len(node.get("strong_pairs", [])) != len(strong_pairs):
                    errors.append(f"{ep}.{method}__{kind} pairs length mismatch")
                if int(node.get("n_issued", -1)) != len(block_recs):
                    errors.append(f"{ep}.{method}__{kind} n_issued mismatch")
            oracle_pairs = [
                [r["seed"], r["validation_position"]]
                for r in block_recs
                if any(
                    c[f"strong_except_delay_{ep}"]
                    for c in r[method]["candidates"]
                )
            ]
            node = sel.get(f"{method}__oracle")
            if node is None or int(
                node.get("strong_except_delay_count", -1)
            ) != len(oracle_pairs):
                errors.append(f"{ep}.{method}__oracle mismatch")
    for method in ("baseline", "prototype"):
        cs = [
            c for r in records
            if r.get(method, {}).get("issued")
            for c in r[method]["candidates"]
        ]
        tiers = report.get("candidate_tiers", {}).get(method, {})
        if int(tiers.get("total", -1)) != len(cs):
            errors.append(f"{method} tiers total mismatch")
        if int(tiers.get("transport_pass", -1)) != sum(
            bool(c["transport_pass"]) for c in cs
        ):
            errors.append(f"{method} tiers transport mismatch")
        if int(tiers.get("strong_except_delay_interval30", -1)) != sum(
            bool(c["strong_except_delay_interval30"]) for c in cs
        ):
            errors.append(f"{method} tiers strong mismatch")
    return errors


def _validate_linear(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if report.get("status") != "complete_exploratory":
        errors.append("status mismatch")
    if report.get("official_test_arrays_read") is not False:
        errors.append("official_test_arrays_read not false")
    if report.get("checks", {}).get("protocol_present") is not True:
        errors.append("protocol_present not true")
    for model_name, model in report.get("models", {}).items():
        records = model.get("records", [])
        if len(records) != 60:
            errors.append(f"{model_name}: records != 60")
        for ep in ("bin30", "interval30", "dual30"):
            sel = model.get("selections_by_endpoint", {}).get(ep, {})
            for kind in ("first_fit", "ranked"):
                strong_pairs = []
                for r in records:
                    if not r.get("issued"):
                        continue
                    cands = r["candidates"]
                    c = (
                        cands[0] if kind == "first_fit"
                        else max(cands, key=lambda x: _rank_key(
                            x, ep.replace("dual30", "dual30")
                        ))
                    )
                    if c[f"strong_except_delay_{ep}"]:
                        strong_pairs.append([
                            r["seed"], r["validation_position"]
                        ])
                node = sel.get(kind)
                if node is None or int(
                    node.get("strong_except_delay_count", -1)
                ) != len(strong_pairs):
                    errors.append(f"{model_name}.{ep}.{kind} mismatch")
            oracle_pairs = [
                [r["seed"], r["validation_position"]]
                for r in records if r.get("issued") and any(
                    c[f"strong_except_delay_{ep}"]
                    for c in r["candidates"]
                )
            ]
            node = sel.get("oracle")
            if node is None or int(
                node.get("strong_except_delay_count", -1)
            ) != len(oracle_pairs):
                errors.append(f"{model_name}.{ep}.oracle mismatch")
        cs = [
            c for r in records if r.get("issued")
            for c in r["candidates"]
        ]
        tiers = model.get("candidate_tiers", {})
        if int(tiers.get("total", -1)) != len(cs):
            errors.append(f"{model_name}: tiers total mismatch")
    return errors


def _validate_calibrated(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if report.get("status") != "complete_exploratory_calibrated":
        errors.append("status mismatch")
    if report.get("official_test_arrays_read") is not False:
        errors.append("official_test_arrays_read not false")
    checks = report.get("checks", {})
    if int(checks.get("n_draw", -1)) != 100:
        errors.append("n_draw != 100")
    if abs(float(checks.get("threshold", -1)) - 0.10) > 1e-12:
        errors.append("threshold != 0.10")
    if checks.get("protocol_present") is not True:
        errors.append("protocol_present not true")
    records = report.get("records", [])
    n = len(records)
    if int(report.get("n_pairs", -1)) != n:
        errors.append("n_pairs mismatch")
    for name, node in report.get("selections", {}).items():
        if "zero100" in name:
            strong_field = "strong_zero100"
        else:
            strong_field = "strong_calibrated"
        if name.startswith("first_fit"):
            kind = "first_fit"
        else:
            kind = "ranked_cal" if name == "ranked_cal" else "ranked_zero"
        pairs = []
        for r in records:
            if not r.get("issued"):
                continue
            cands = r["candidates"]
            if kind == "first_fit":
                c = cands[0]
            else:
                variant = "cal" if kind == "ranked_cal" else "zero"
                c = max(cands, key=lambda x: _rank_key(x, "", variant))
            if c[strong_field]:
                pairs.append([r["seed"], r["validation_position"]])
        if int(node.get("strong_except_delay_count", -1)) != len(pairs):
            errors.append(f"{name}: strong count mismatch")
        if len(node.get("strong_pairs", [])) != len(pairs):
            errors.append(f"{name}: strong_pairs length mismatch")
        if int(node.get("n_pairs", -1)) != n:
            errors.append(f"{name}: n_pairs mismatch")
        if sum(node.get("status_counts", {}).values()) != n:
            errors.append(f"{name}: status sum mismatch")
    for field in ("strong_calibrated", "strong_zero100"):
        node = report.get("oracles", {}).get(field)
        if node is None:
            errors.append(f"oracle {field} missing")
            continue
        pairs = [
            [r["seed"], r["validation_position"]]
            for r in records if r.get("issued") and any(
                c[field] for c in r["candidates"]
            )
        ]
        if int(node.get("strong_except_delay_count", -1)) != len(pairs):
            errors.append(f"oracle {field} mismatch")
    all_c = [
        c for r in records if r.get("issued")
        for c in r["candidates"]
    ]
    tiers = report.get("candidate_tiers", {})
    if int(tiers.get("total", -1)) != len(all_c):
        errors.append("tiers total mismatch")
    for key in (
        "transport_pass", "specificity_calibrated",
        "specificity_zero100", "strong_calibrated",
        "strong_zero100", "strong_calibrated_with_delay",
    ):
        expected = sum(bool(c.get(key)) for c in all_c)
        if int(tiers.get(key, -1)) != expected:
            errors.append(f"tiers.{key} mismatch")
    return errors


def _validate_motif(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if report.get("status") != "complete_exploratory":
        errors.append("status mismatch")
    if report.get("official_test_arrays_read") is not False:
        errors.append("official_test_arrays_read not false")
    checks = report.get("checks", {})
    for key in ("protocol_present", "only_official_train_split_requested"):
        if checks.get(key) is not True:
            errors.append(f"checks.{key} not true")
    if int(checks.get("n_draw", -1)) != 100:
        errors.append("n_draw != 100")
    if abs(float(checks.get("threshold", -1)) - 0.10) > 1e-12:
        errors.append("threshold != 0.10")
    records = report.get("records", [])
    n = len(records)
    if int(report.get("n_pairs", -1)) != n:
        errors.append("n_pairs mismatch")
    issued = [r for r in records if r.get("issued")]
    if int(report.get("n_issued", -1)) != len(issued):
        errors.append("n_issued mismatch")

    def sel(cands, selector):
        if selector == "first_fit":
            return min(cands, key=lambda c: (
                c["length"], c["start"], c["end"]
            ))
        return max(cands, key=lambda c: (
            int(c["specificity_calibrated_ranking"]),
            int(c["seam_working_pass"]),
            int(c["noise_ranking_both_flip"]),
            float(c["min_target_margin_working"]),
            -int(c["length"]),
        ))

    for selector in ("first_fit", "ranked_cal"):
        node = report.get("selections", {}).get(selector)
        if node is None:
            errors.append(f"selection {selector} missing")
            continue
        pairs = []
        delay_pairs = []
        for r in issued:
            c = sel(r["candidates"], selector)
            if c["strong_except_delay"]:
                pairs.append([r["seed"], r["validation_position"]])
            if c["strong_with_delay"]:
                delay_pairs.append([r["seed"], r["validation_position"]])
        if int(node.get("strong_except_delay_count", -1)) != len(pairs):
            errors.append(f"{selector}: strong count mismatch")
        if int(node.get("strong_with_delay_count", -1)) != len(delay_pairs):
            errors.append(f"{selector}: delay count mismatch")
        if len(node.get("strong_pairs", [])) != len(pairs):
            errors.append(f"{selector}: strong_pairs length mismatch")
        if sum(node.get("status_counts", {}).values()) != n:
            errors.append(f"{selector}: status sum mismatch")
    oracle = report.get("selections", {}).get("oracle")
    if oracle is None:
        errors.append("oracle missing")
    else:
        pairs = [
            [r["seed"], r["validation_position"]]
            for r in issued
            if any(c["strong_except_delay"] for c in r["candidates"])
        ]
        delay_pairs = [
            [r["seed"], r["validation_position"]]
            for r in issued
            if any(c["strong_with_delay"] for c in r["candidates"])
        ]
        if int(oracle.get("strong_except_delay_count", -1)) != len(pairs):
            errors.append("oracle strong count mismatch")
        if int(oracle.get("strong_with_delay_count", -1)) != len(delay_pairs):
            errors.append("oracle delay count mismatch")
    all_c = [c for r in issued for c in r["candidates"]]
    tiers = report.get("candidate_tiers", {})
    if int(tiers.get("total", -1)) != len(all_c):
        errors.append("tiers total mismatch")
    for key in (
        "transport_pass", "specificity_calibrated", "seam_pass",
        "noise_stable", "strong_except_delay", "strong_with_delay",
    ):
        expected = sum(bool(c.get(key)) for c in all_c)
        if int(tiers.get(key, -1)) != expected:
            errors.append(f"tiers.{key} mismatch")
    return errors


def validate_method_report(report: dict[str, Any]) -> list[str]:
    if "specificity_threshold" in report and "selections" in report:
        return _validate_calibrated(report)
    if "models" in report:
        return _validate_linear(report)
    if "lengths" in report and "budget" in report:
        return _validate_motif(report)
    if "selections_by_endpoint" in report and "records" in report:
        return _validate_prototype(report)
    return ["unrecognised method report"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path)
    args = p.parse_args()
    failed = False
    for path in args.reports:
        report = json.loads(path.read_text())
        errors = validate_method_report(report)
        if errors:
            failed = True
            print(f"FAIL: {path}")
            for e in errors:
                print("-", e)
        else:
            print(f"PASS: {path}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
