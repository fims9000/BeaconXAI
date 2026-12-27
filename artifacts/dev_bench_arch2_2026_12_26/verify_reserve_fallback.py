#!/usr/bin/env python3
"""Read-only consistency checks for the arch2 reserve+fallback run."""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV_BENCH = HERE.parent / "dev_bench_2026_12_26"
ARCH1 = HERE.parent / "dev_bench_arch_2026_12_26"
SUBSET6 = [
    "PhalangesOutlinesCorrect",
    "DistalPhalanxOutlineCorrect",
    "MiddlePhalanxOutlineCorrect",
    "FordA",
    "SyntheticControl",
    "PowerCons",
]
BASELINE_KEYS = (
    "y", "val_index", "pred", "target", "issued", "transport_pass",
    "specificity_calibrated", "flip_count", "flip_rate", "failure_reason",
    "intervals", "mask_length", "level", "pooled_donor_records",
    "n_distinct_pooled_donor_records", "gates",
)
RESERVE_KEYS = BASELINE_KEYS + (
    "pooled_heldout_donor_indices", "pooled_heldout_panel_positions",
    "working_donor_indices", "heldout_donor_indices",
)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"FAIL: {msg}")
    print(f"ok: {msg}")


def main() -> None:
    rep = json.loads((HERE / "report.json").read_text(encoding="utf-8"))
    base_rep = json.loads(
        (DEV_BENCH / "report.json").read_text(encoding="utf-8")
    )
    reserve_rep = json.loads(
        (ARCH1 / "report.json").read_text(encoding="utf-8")
    )
    base_by = {d["dataset"]: d for d in base_rep["datasets"]}
    reserve_by = {d["dataset"]: d for d in reserve_rep["datasets"]}
    expected_names = [d["dataset"] for d in base_rep["datasets"]]

    check(rep["status"] == "DEVELOPMENT_BENCH_ARCH_ONLY_NOT_CONFIRMATORY",
          "status")
    check(rep["official_test_arrays_read"] is False, "TEST not read")
    check(rep["official_test_requested"] is False, "TEST not requested")
    check(rep["loader_guard"]["guard_selftest"]["test_split_rejected"] is True,
          "guard rejects split=test")
    check(rep["loader_guard"]["allowed_split"] == "train", "allowed split train")
    check(rep["gate_version"]
          == "pooled_transport_m8_k4_v2_reserve_panel_10_17_fallback_nearest8",
          "gate version")
    mech = rep["mechanism"]
    check(mech["panel_positions"] == list(range(10, 18)), "panel positions")
    check(mech["m"] == 8 and mech["k"] == 4, "m=8 k=4")
    check(mech["adaptive_m_k"] is False, "no adaptive m/k")
    check(mech["other_gates_changed"] is False, "other gates unchanged")
    rule = mech["fallback_rule"].lower()
    check("nearest-8" in rule and "pool[10:18]" in rule
          and "pooled_donor_shortage" in rule,
          "fallback rule declared")
    ok = [d for d in rep["datasets"] if d.get("status") == "ok"]
    check(len(ok) == 13, f"completed datasets={len(ok)}")
    check([d["dataset"] for d in ok] == expected_names,
          "dataset order/13-dataset full bench")

    dets = rep["determinism_checks"]
    check([d["dataset"] for d in dets] == ["PowerCons", "SyntheticControl"],
          "determinism datasets")
    for dc in dets:
        check(dc["performed"] is True, f"determinism {dc['dataset']} performed")
        check(dc["passed"] is True, f"determinism {dc['dataset']} passed")
        check(dc["n_diffs"] == 0, f"determinism {dc['dataset']} zero diffs")

    check(len(rep["baseline_model_split_verification"]) == 13,
          "baseline verification rows=13")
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
        pool_short = sum(
            1 for c in cases
            if c["failure_reason"] == "pooled_donor_shortage"
        )
        check(pool_short == s["pooled_donor_shortage_cases"],
              f"{name}: pooled shortage count")
        check(s["reserve_panel_donor_shortage_cases"] == 0,
              f"{name}: no unresolved reserve shortage")
        res_short = sum(
            1 for c in cases
            if c["failure_reason"] == "reserve_panel_donor_shortage"
        )
        check(res_short == 0, f"{name}: zero reserve_panel_donor_shortage")
        fb = sum(1 for c in cases if c.get("reserve_panel_fallback"))
        check(fb == s["reserve_panel_fallback_cases"],
              f"{name}: fallback count")
        check(sum(s["failure_reasons"].values()) == n,
              f"{name}: failure reason partition")
        K = int(math.ceil(0.25 * n))
        check(s["policy_top25"]["K"] == K, f"{name}: K")
        check(abs(s["policy_top25"]["precision_hits_over_K"]
                  - s["policy_top25"]["selected_hits_L3plus"] / K) < 1e-12,
              f"{name}: policy precision")

        base_by_case = {
            int(c["case_index"]): c for c in base_by[name]["cases"]
        }
        reserve_by_case = (
            {int(c["case_index"]): c for c in reserve_by[name]["cases"]}
            if name in reserve_by else None
        )
        for c in cases:
            if c["issued"] and c["transport_pass"] and c["specificity_calibrated"]:
                if not c["L3plus_pool"]:
                    raise SystemExit(f"FAIL: {name}: L3 definition")
            if c["issued"]:
                check_tp = bool(c["gates"].get("transport_pass"))
                if check_tp != c["transport_pass"]:
                    raise SystemExit(f"FAIL: {name}: gate transport mismatch")
            mode = c.get("pooled_heldout_panel_mode")
            is_fb = bool(c.get("reserve_panel_fallback"))
            if is_fb != (mode == "nearest_fallback"):
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: mode/fallback mismatch"
                )
            if not c["issued"] and not c["pooled_heldout_donor_indices"]:
                # Non-issued without audited donor panel.
                if c["failure_reason"] in (
                    "pooled_donor_shortage", "reserve_panel_donor_shortage"
                ):
                    if mode != "pooled_shortage":
                        raise SystemExit(
                            f"FAIL: {name} case {c['case_index']}: shortage mode"
                        )
                    if is_fb:
                        raise SystemExit(
                            f"FAIL: {name} case {c['case_index']}: shortage "
                            f"marked fallback"
                        )
                continue
            # Audited donor panel invariants.
            idx = c["pooled_heldout_donor_indices"]
            pos = c["pooled_heldout_panel_positions"]
            if len(idx) != 8 or len(set(idx)) != 8:
                raise SystemExit(f"FAIL: {name} case {c['case_index']}: m=8")
            if len(pos) != 8 or len(set(pos)) != 8:
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: 8 positions"
                )
            if not set(idx).isdisjoint(set(c["working_donor_indices"])):
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: overlaps working"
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
            pool_size = c.get("pooled_heldout_target_pool_size")
            work_pos = c.get("pooled_heldout_working_positions") or []
            expected = c.get("pooled_heldout_expected_nearest_panel_positions")
            if pool_size is None or len(expected) != 8:
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: pool/expected audit"
                )
            eligible_pos = [
                p for p in range(int(pool_size)) if p not in set(work_pos)
            ]
            if expected != sorted(eligible_pos[:8]):
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: expected nearest-8 "
                    f"positions are not first-8 eligible"
                )
            if mode == "reserve_10_17":
                # Reserve positions 10..17 must also be disjoint from the
                # seam/delay held-out donors (pool[2:4]); the nearest-8
                # fallback inherits baseline overlap with pool[2:4] by design.
                if not set(idx).isdisjoint(set(c["heldout_donor_indices"])):
                    raise SystemExit(
                        f"FAIL: {name} case {c['case_index']}: reserve "
                        f"overlaps seam heldout"
                    )
                if sorted(pos) != list(range(10, 18)):
                    raise SystemExit(
                        f"FAIL: {name} case {c['case_index']}: reserve pos {pos}"
                    )
                if c.get("reserve_panel_donor_shortage_reason") is not None:
                    raise SystemExit(
                        f"FAIL: {name} case {c['case_index']}: reserve reason"
                    )
            elif mode == "nearest_fallback":
                if sorted(pos) != expected:
                    raise SystemExit(
                        f"FAIL: {name} case {c['case_index']}: fallback pos"
                    )
                reserve_avail = [
                    p for p in range(10, 18)
                    if p < int(pool_size) and p not in set(work_pos)
                ]
                if len(reserve_avail) >= 8:
                    raise SystemExit(
                        f"FAIL: {name} case {c['case_index']}: fallback used "
                        f"but reserve panel had >=8 eligible slots"
                    )
                if not c.get("reserve_panel_donor_shortage_reason"):
                    raise SystemExit(
                        f"FAIL: {name} case {c['case_index']}: missing reason"
                    )
                # Fallback outcome must equal baseline outcome exactly.
                b = base_by_case[int(c["case_index"])]
                for k in BASELINE_KEYS:
                    av, bv = c.get(k), b.get(k)
                    if isinstance(av, float) or isinstance(bv, float):
                        same = (
                            (av is None and bv is None)
                            or (av is not None and bv is not None
                                and abs(float(av) - float(bv)) <= 1e-12)
                        )
                    else:
                        same = av == bv
                    if not same:
                        raise SystemExit(
                            f"FAIL: {name} case {c['case_index']}: fallback "
                            f"differs from baseline on {k}"
                        )
            else:
                raise SystemExit(
                    f"FAIL: {name} case {c['case_index']}: unknown mode {mode}"
                )
            if reserve_by_case is not None:
                r = reserve_by_case[int(c["case_index"])]
                if is_fb:
                    if r.get("failure_reason") != "reserve_panel_donor_shortage":
                        raise SystemExit(
                            f"FAIL: {name} case {c['case_index']}: fallback "
                            f"but reserve-only was not shortage"
                        )
                else:
                    for k in RESERVE_KEYS:
                        av, bv = c.get(k), r.get(k)
                        if isinstance(av, float) or isinstance(bv, float):
                            same = (
                                (av is None and bv is None)
                                or (av is not None and bv is not None
                                    and abs(float(av) - float(bv)) <= 1e-12)
                            )
                        else:
                            same = av == bv
                        if not same:
                            raise SystemExit(
                                f"FAIL: {name} case {c['case_index']}: "
                                f"non-fallback differs from reserve-only {k}"
                            )
        if reserve_by_case is not None:
            res_short_idx = {
                int(c["case_index"]) for c in reserve_by[name]["cases"]
                if c.get("failure_reason") == "reserve_panel_donor_shortage"
            }
            fb_idx = {
                int(c["case_index"]) for c in cases
                if c.get("reserve_panel_fallback")
            }
            if res_short_idx != fb_idx:
                raise SystemExit(
                    f"FAIL: {name}: fallback set != reserve-only shortage set"
                )
        check(True, f"{name}: audited panel/fallback invariants "
                    f"({len(cases)} cases, {fb} fallback)")

    # Full-13 and 6-subset aggregate consistency.
    for key in ("aggregate", "baseline_aggregate"):
        a = rep[key]
        n_sum = sum(
            d["summary"]["n_eval"] for d in (
                ok if key == "aggregate"
                else [base_by[n] for n in expected_names]
            )
        )
        check(a["micro_pooled_cases"]["n_cases"] == n_sum,
              f"{key}: n_cases")
    sub = rep["subset6_comparison"]
    check(sub is not None, "subset6 comparison present")
    check(sub["datasets"] == SUBSET6, "subset6 dataset list")
    for key in ("new_aggregate", "reserve_only_aggregate",
                "baseline_aggregate"):
        check(sub[key]["micro_pooled_cases"]["n_cases"]
              == sum(ok[i]["summary"]["n_eval"]
                     for i in range(13) if ok[i]["dataset"] in SUBSET6),
              f"subset6 {key} n_cases")
    # Mechanism invariants recorded in report must all be true.
    for d in ok:
        inv = d["mechanism_invariants"]
        check(inv["fallback_matches_baseline"],
              f"{d['dataset']}: invariant fallback==baseline")
        rc = inv.get("reserve_only_comparison")
        if rc is not None:
            check(rc["fallback_equals_reserve_shortage_set"]
                  and rc["fallback_was_reserve_shortage"]
                  and rc["non_fallback_cases_match_reserve_only"],
                  f"{d['dataset']}: invariant reserve-only consistency")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
