#!/usr/bin/env python3
"""Read-only consistency checks for the dev bench report."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"FAIL: {msg}")
    print(f"ok: {msg}")


def main() -> None:
    rep = json.loads((HERE / "report.json").read_text(encoding="utf-8"))
    check(rep["status"] == "DEVELOPMENT_BENCH_ONLY_NOT_CONFIRMATORY", "status")
    check(rep["official_test_arrays_read"] is False, "TEST not read")
    check(rep["official_test_requested"] is False, "TEST not requested")
    check(rep["loader_guard"]["guard_selftest"]["test_split_rejected"] is True,
          "guard rejects split=test")
    check(rep["loader_guard"]["allowed_split"] == "train", "allowed split train")
    ok = [d for d in rep["datasets"] if d.get("status") == "ok"]
    check(len(ok) >= 10, f"completed datasets={len(ok)}")
    for d in ok:
        cases = d["cases"]
        n = len(cases)
        s = d["summary"]
        check(n == s["n_eval"], f"{d['dataset']}: n")
        issued = sum(bool(c["issued"]) for c in cases)
        l3 = sum(bool(c["L3plus_pool"]) for c in cases)
        trans = sum(bool(c["transport_pass"]) for c in cases if c["issued"])
        spec = sum(bool(c["specificity_calibrated"]) for c in cases
                   if c["issued"])
        check(issued == s["issued_count"], f"{d['dataset']}: issued count")
        check(l3 == s["L3plus_pool_count"], f"{d['dataset']}: L3 count")
        check(trans == s["transport_issued_count"], f"{d['dataset']}: transport")
        check(spec == s["specificity_issued_count"], f"{d['dataset']}: spec")
        for c in cases:
            if c["issued"] and c["transport_pass"] and c["specificity_calibrated"]:
                if not c["L3plus_pool"]:
                    raise SystemExit(f"FAIL: {d['dataset']}: L3 definition")
        K = int(math.ceil(0.25 * n))
        check(s["policy_top25"]["K"] == K, f"{d['dataset']}: K")
        check(s["policy_top25"]["precision_hits_over_K"]
              == s["policy_top25"]["selected_hits_L3plus"] / K,
              f"{d['dataset']}: policy precision")
    agg = rep["aggregate"]
    micro = agg["micro_pooled_cases"]
    check(micro["n_cases"] == sum(d["summary"]["n_eval"] for d in ok),
          "aggregate n_cases")
    check(micro["L3plus_pool_count"] == sum(
        d["summary"]["L3plus_pool_count"] for d in ok), "aggregate L3 count")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
