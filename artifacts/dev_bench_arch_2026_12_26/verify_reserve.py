#!/usr/bin/env python3
"""Read-only consistency checks for the reserve-panel architecture run."""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = [
    "PhalangesOutlinesCorrect",
    "DistalPhalanxOutlineCorrect",
    "MiddlePhalanxOutlineCorrect",
    "FordA",
    "SyntheticControl",
    "PowerCons",
]


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"FAIL: {msg}")
    print(f"ok: {msg}")


def main() -> None:
    rep = json.loads((HERE / "report.json").read_text(encoding="utf-8"))
    check(rep["status"] == "DEVELOPMENT_BENCH_ARCH_ONLY_NOT_CONFIRMATORY",
          "status")
    check(rep["official_test_arrays_read"] is False, "TEST not read")
    check(rep["official_test_requested"] is False, "TEST not requested")
    check(rep["loader_guard"]["guard_selftest"]["test_split_rejected"] is True,
          "guard rejects split=test")
    check(rep["loader_guard"]["allowed_split"] == "train", "allowed split train")
    check(rep["gate_version"]
          == "pooled_transport_m8_k4_v2_reserve_panel_10_17", "gate version")
    ok = [d for d in rep["datasets"] if d.get("status") == "ok"]
    check(len(ok) == 6, f"completed datasets={len(ok)}")
    check([d["dataset"] for d in ok] == DATASETS, "dataset order/subset")
    check(rep["determinism_check"]["performed"] is True, "determinism performed")
    check(rep["determinism_check"]["passed"] is True, "determinism passed")
    check(rep["determinism_check"]["n_diffs"] == 0, "determinism zero diffs")
    for m in rep["baseline_model_split_verification"]:
        check(m["matched"] and m["split_match"]
              and m["model_prediction_and_accuracy_match"]
              and m["card_lengths_match"],
              f"{m['dataset']}: same model/splits/predictions as baseline")

    for d in ok:
        name = d["dataset"]
        cases = d["cases"]
        n = len(cases)
        s = d["summary"]
        check(n == s["n_eval"], f"{name}: n")
        issued = sum(bool(c["issued"]) for c in cases)
        l3 = sum(bool(c["L3plus_pool"]) for c in cases)
        trans = sum(bool(c["transport_pass"]) for c in cases if c["issued"])
        spec = sum(bool(c["specificity_calibrated"]) for c in cases
                   if c["issued"])
        check(issued == s["issued_count"], f"{name}: issued count")
        check(l3 == s["L3plus_pool_count"], f"{name}: L3 count")
        check(trans == s["transport_issued_count"], f"{name}: transport")
        check(spec == s["specificity_issued_count"], f"{name}: spec")
        res_short = sum(
            1 for c in cases
            if c["failure_reason"] == "reserve_panel_donor_shortage"
        )
        pool_short = sum(
            1 for c in cases
            if c["failure_reason"] == "pooled_donor_shortage"
        )
        check(res_short == s["reserve_panel_donor_shortage_cases"],
              f"{name}: reserve shortage count")
        check(pool_short == s["pooled_donor_shortage_cases"],
              f"{name}: pooled shortage count")
        check(sum(s["failure_reasons"].values()) == n,
              f"{name}: failure reason partition")
        K = int(math.ceil(0.25 * n))
        check(s["policy_top25"]["K"] == K, f"{name}: K")
        check(abs(s["policy_top25"]["precision_hits_over_K"]
                  - s["policy_top25"]["selected_hits_L3plus"] / K) < 1e-12,
              f"{name}: policy precision")
        for c in cases:
            if c["issued"] and c["transport_pass"] and c["specificity_calibrated"]:
                if not c["L3plus_pool"]:
                    raise SystemExit(f"FAIL: {name}: L3 definition")
            if c["issued"]:
                check_tp = bool(c["gates"].get("transport_pass"))
                if check_tp != c["transport_pass"]:
                    raise SystemExit(f"FAIL: {name}: gate transport mismatch")
        # Reserve-panel invariants on audited cases (those with donor indices).
        audited = [c for c in cases if c["pooled_heldout_donor_indices"]]
        for c in audited:
            idx = c["pooled_heldout_donor_indices"]
            pos = c["pooled_heldout_panel_positions"]
            if len(idx) != 8 or len(set(idx)) != 8:
                raise SystemExit(f"FAIL: {name} case {c['case_index']}: m=8")
            if sorted(pos) != list(range(10, 18)):
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: panel positions {pos}"
                )
            if not set(idx).isdisjoint(set(c["working_donor_indices"])):
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: overlaps working"
                )
            if not set(idx).isdisjoint(set(c["heldout_donor_indices"])):
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: overlaps seam heldout"
                )
            if c["n_distinct_pooled_donor_records"] < 2:
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: <2 donor records"
                )
            if c["transport_pass"] != (int(c["flip_count"]) >= 4):
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: k=4 threshold"
                )
            if abs(float(c["flip_rate"]) - int(c["flip_count"]) / 8.0) > 1e-12:
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: flip rate"
                )
        check(True, f"{name}: audited reserve-panel invariants "
                    f"({len(audited)} cases)")

    agg = rep["aggregate"]
    micro = agg["micro_pooled_cases"]
    check(micro["n_cases"] == sum(d["summary"]["n_eval"] for d in ok),
          "aggregate n_cases")
    check(micro["L3plus_pool_count"] == sum(
        d["summary"]["L3plus_pool_count"] for d in ok), "aggregate L3 count")
    check(rep["baseline_subset_aggregate"]["micro_pooled_cases"]["n_cases"]
          == micro["n_cases"], "baseline subset n matches")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
