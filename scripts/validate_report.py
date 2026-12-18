#!/usr/bin/env python3
"""Validate invariants of card audit reports (no silent denominator drift)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _outcome(r: dict[str, Any]) -> str:
    if not r.get("issued"):
        return "refusal"
    if r.get("strong_except_delay"):
        return "strong_except_delay"
    if not r.get("transport_pass"):
        return "transport_failed"
    if not r.get("specificity_pass"):
        return "non_specific"
    if not r.get("minimal"):
        return "not_minimal"
    if not r.get("seam_pass"):
        return "seam_inadmissible"
    if not r.get("noise_stable"):
        return "noise_unstable"
    return "other"


def validate_report(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    records = report.get("records")
    if not isinstance(records, list) or not records:
        return ["report has no records list"]
    n = len(records)
    if report.get("n_records") is not None and int(report["n_records"]) != n:
        errors.append(f"n_records={report['n_records']} != len(records)={n}")

    overall = report.get("overall", {})
    if int(overall.get("n_pairs", -1)) != n:
        errors.append("overall.n_pairs != len(records)")
    issued = [r for r in records if r.get("issued")]
    n_issued = len(issued)
    refusals = n - n_issued
    if int(overall.get("n_issued", -1)) != n_issued:
        errors.append("overall.n_issued mismatch")
    counts = overall.get("status_counts", {})
    if sum(counts.values()) != n:
        errors.append("overall status_counts do not sum to n_pairs")
    if int(counts.get("refusal", 0)) != refusals:
        errors.append("refusal count != n_pairs - n_issued")
    strong_ex = [r for r in records if r.get("strong_except_delay")]
    strong_delay = [r for r in records if r.get("strong_with_delay")]
    if overall.get("strong_except_delay_rate_all") is not None:
        expected = len(strong_ex) / n
        if abs(overall["strong_except_delay_rate_all"] - expected) > 1e-12:
            errors.append("strong_except_delay_rate_all mismatch")
    if overall.get("strong_with_delay_rate_all") is not None:
        expected = len(strong_delay) / n
        if abs(overall["strong_with_delay_rate_all"] - expected) > 1e-12:
            errors.append("strong_with_delay_rate_all mismatch")

    for i, r in enumerate(records):
        status = r.get("status")
        expected = _outcome(r)
        if status != expected:
            errors.append(
                f"record {i}: status={status!r} != expected {expected!r}"
            )
        if r.get("issued"):
            required = [
                "transport_pass", "specificity_pass", "minimal",
                "seam_pass", "noise_stable", "delay_pass",
            ]
            missing = [k for k in required if k not in r]
            if missing:
                errors.append(f"record {i}: missing {missing}")
                continue
            se = (
                bool(r["transport_pass"]) and bool(r["minimal"])
                and bool(r["specificity_pass"]) and bool(r["seam_pass"])
                and bool(r["noise_stable"])
            )
            if bool(r.get("strong_except_delay")) != se:
                errors.append(
                    f"record {i}: strong_except_delay inconsistent"
                )
            sw = bool(r.get("strong_with_delay"))
            if sw != (se and bool(r["delay_pass"])):
                errors.append(
                    f"record {i}: strong_with_delay inconsistent"
                )
        else:
            if r.get("strong_except_delay") or r.get("strong_with_delay"):
                errors.append(f"record {i}: refusal cannot be strong")
        if not r.get("strong_with_delay") and r.get("strong_except_delay") is None:
            errors.append(f"record {i}: missing strong flags")

    # Funnel invariants.
    funnel = overall.get("funnel")
    if isinstance(funnel, dict):
        def check_triplet(name: str, expected_pass: int) -> None:
            node = funnel.get(name)
            if not isinstance(node, dict):
                errors.append(f"funnel.{name} missing")
                return
            p = int(node.get("pass", 0))
            f = int(node.get("fail", 0))
            s = int(node.get("skip", 0))
            if p != expected_pass:
                errors.append(
                    f"funnel.{name}.pass={p} != expected {expected_pass}"
                )
            if p + f + s != n:
                errors.append(
                    f"funnel.{name}: pass+fail+skip != n_pairs"
                )
        check_triplet("issued", n_issued)
        # Counts after ordered gates.
        trans = [r for r in issued if r.get("transport_pass")]
        check_triplet("transport", len(trans))
        mini = [r for r in trans if r.get("minimal")]
        check_triplet("minimal", len(mini))
        spec = [r for r in mini if r.get("specificity_pass")]
        check_triplet("specificity", len(spec))
        seam = [r for r in spec if r.get("seam_pass")]
        check_triplet("seam_range", len(seam))
        noise = [r for r in seam if r.get("noise_stable")]
        check_triplet("noise", len(noise))
        if int(funnel.get("strong_except_delay", {}).get("pass", -1)) != len(noise):
            errors.append("funnel.strong_except_delay.pass mismatch")
        check_triplet("delay", len([r for r in noise if r.get("delay_pass")]))
        if int(funnel.get("strong_with_delay", {}).get("pass", -1)) != len(strong_delay):
            errors.append("funnel.strong_with_delay.pass mismatch")
    else:
        errors.append("overall.funnel missing")

    # Per-dataset aggregation consistency.
    per_dataset = report.get("per_dataset", {})
    if per_dataset:
        total = 0
        for ds, agg in per_dataset.items():
            ds_recs = [r for r in records if r.get("dataset") == ds]
            if int(agg.get("n_pairs", -1)) != len(ds_recs):
                errors.append(f"per_dataset.{ds}.n_pairs mismatch")
                continue
            total += int(agg["n_pairs"])
            if sum(agg.get("status_counts", {}).values()) != len(ds_recs):
                errors.append(f"per_dataset.{ds}.status_counts mismatch")
            if int(agg.get("n_issued", -1)) != sum(
                1 for r in ds_recs if r.get("issued")
            ):
                errors.append(f"per_dataset.{ds}.n_issued mismatch")
        if total != n:
            errors.append("sum per_dataset.n_pairs != total n_pairs")
    return errors


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    report = json.loads(args.report.read_text())
    errors = validate_report(report)
    if errors:
        print("FAIL")
        for e in errors:
            print("-", e)
        raise SystemExit(1)
    n = len(report["records"])
    print(
        f"PASS: {n} records, "
        f"issued={report['overall']['n_issued']}, "
        f"strong_except_delay={report['overall'].get('strong_except_delay_rate_all')}, "
        f"strong_with_delay={report['overall'].get('strong_with_delay_rate_all')}"
    )


if __name__ == "__main__":
    main()
