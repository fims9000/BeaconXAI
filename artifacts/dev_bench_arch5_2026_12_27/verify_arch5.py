#!/usr/bin/env python3
"""Verify arch5 WVS report (TRAIN/val only, exploratory, no TEST)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
DEV_BENCH = HERE.parent / "dev_bench_2026_12_26"
ARCH4 = HERE.parent / "dev_bench_arch4_2026_12_26"

OUTCOME_KEYS = (
    "issued", "transport_pass", "specificity_calibrated",
    "L3plus_pool", "L4plus_pool", "L5plus_pool", "level",
    "failure_reason", "intervals", "flip_count", "flip_rate",
    "pooled_donor_shortage", "working_donor_indices",
    "heldout_donor_indices", "pooled_heldout_donor_indices",
    "mask_length", "pooled_donor_records",
)


def main() -> int:
    r = json.loads((HERE / "report.json").read_text(encoding="utf-8"))
    a = json.loads((HERE / "analysis.json").read_text(encoding="utf-8"))
    base = json.loads((DEV_BENCH / "report.json").read_text(encoding="utf-8"))
    arch4 = json.loads((ARCH4 / "report.json").read_text(encoding="utf-8"))
    base_by = {d["dataset"]: d for d in base["datasets"]}
    arch4_by = {d["dataset"]: d for d in arch4["datasets"]}
    ds = r.get("datasets", [])
    ds_by = {d["dataset"]: d for d in ds}
    ok_all = True
    lines: list[str] = []

    def chk(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok_all
        ok_all = ok_all and bool(cond)
        lines.append(
            f"{'PASS' if cond else 'FAIL'} {name}"
            + (f" :: {detail}" if detail else "")
        )

    chk(
        "no TEST read/requested",
        r.get("official_test_arrays_read") is False
        and r.get("official_test_requested") is False
        and str(r.get("status", "")).endswith("NOT_CONFIRMATORY"),
    )
    chk(
        "guard selftest rejects test split",
        bool(r.get("loader_guard", {}).get("guard_selftest", {})
             .get("test_split_rejected")),
    )
    ms = r.get("baseline_model_split_verification", [])
    chk(
        "model/split/accuracy/lengths match baseline (13 datasets)",
        len(ms) == 13 and all(
            m.get("matched") and m.get("split_match")
            and m.get("model_prediction_and_accuracy_match")
            and m.get("card_lengths_match") for m in ms
        ),
    )
    chk(
        "all 13 datasets ok",
        len(ds) == 13 and all(d.get("status") == "ok" for d in ds),
        f"n={len(ds)} total_cases={sum(len(d.get('cases', [])) for d in ds)}",
    )
    det = r.get("determinism_check", {})
    chk(
        "determinism performed/passed",
        det.get("performed") is True and det.get("passed") is True
        and set(det.get("datasets", {})) == {"PowerCons", "SyntheticControl"}
        and all(
            v.get("passed") and int(v.get("n_diffs", 1)) == 0
            for v in det.get("datasets", {}).values()
        ),
        json.dumps({
            k: (v.get("passed"), v.get("n_diffs"))
            for k, v in det.get("datasets", {}).items()
        }),
    )

    # Case-by-case arch4 outcome parity + no extra model calls.
    outcome_diffs = []
    call_diffs = []
    for name, d in ds_by.items():
        a_by = {int(c["case_index"]): c for c in arch4_by[name]["cases"]}
        if len(d["cases"]) != len(a_by):
            outcome_diffs.append(f"{name} n_cases")
        for c in d["cases"]:
            ci = int(c["case_index"])
            ref = a_by.get(ci)
            if ref is None:
                outcome_diffs.append(f"{name}:{ci} missing")
                continue
            for k in OUTCOME_KEYS:
                if c.get(k) != ref.get(k):
                    outcome_diffs.append(f"{name}:{ci} {k}")
            for k in (
                "margin_before", "pred", "target", "y", "val_index",
                "fallback_used", "pool_eligible_donors",
                "pool_distinct_donor_records", "n_working_donors",
                "n_candidate_masks", "n_working_candidates",
                "n_audited_candidates",
            ):
                if c.get(k) != ref.get(k):
                    outcome_diffs.append(f"{name}:{ci} {k}")
            if c.get("model_calls") != ref.get("model_calls"):
                call_diffs.append(
                    f"{name}:{ci} {c.get('model_calls')}!={ref.get('model_calls')}"
                )
    chk(
        "arch5 case outcomes == arch4 exactly (all 13 datasets)",
        not outcome_diffs,
        f"n_diffs={len(outcome_diffs)} {outcome_diffs[:5]}",
    )
    chk(
        "arch5 model_calls == arch4 (no extra calls for WVS)",
        not call_diffs,
        f"n_diffs={len(call_diffs)} {call_diffs[:5]}",
    )
    chk(
        "report consistency all_cases_vs_arch4 passed",
        all(
            v.get("passed") and int(v.get("n_diffs", 1)) == 0
            for v in r.get("consistency_checks", {})
            .get("all_cases_vs_arch4", {}).values()
        ),
    )

    # WVS invariants.
    bad = []
    n_issued = n_unissued = 0
    for name, d in ds_by.items():
        for c in d["cases"]:
            ci = int(c["case_index"])
            issued = bool(c["issued"])
            wpn = c.get("working_panel_votes_n")
            thr = c.get("working_vote_threshold_eff")
            ws = c.get("audited_working_votes", [])
            if issued:
                n_issued += 1
                if not c.get("wvs_available"):
                    bad.append(f"{name}:{ci} issued wvs_available False")
                for k in ("vote_sel", "vote_pool_mean", "vote_pool_max",
                          "n_vote_ge4", "vote_sel_frac", "vote_pool_mean_frac",
                          "working_panel_votes_n", "working_vote_threshold_eff"):
                    if c.get(k) is None:
                        bad.append(f"{name}:{ci} issued {k} None")
                if c.get("fallback_used"):
                    if wpn != 2 or thr != 2:
                        bad.append(f"{name}:{ci} fallback wpn/thr")
                    if c.get("vote_sel") != 2 or c.get("n_vote_ge4") != 0:
                        bad.append(f"{name}:{ci} fallback votes")
                else:
                    if wpn != 6 or thr != 3:
                        bad.append(f"{name}:{ci} voting wpn/thr")
                if c.get("vote_sel") != c.get("selected_working_votes"):
                    bad.append(f"{name}:{ci} vote_sel != selected_working_votes")
                if c.get("vote_sel") is None or c.get("vote_sel") < (thr or 0):
                    bad.append(f"{name}:{ci} vote_sel below threshold")
                if len(ws) != c.get("wvs_n_audited_candidates"):
                    bad.append(f"{name}:{ci} audited votes length")
                if not ws or c.get("vote_sel") not in ws:
                    bad.append(f"{name}:{ci} vote_sel not in audited votes")
                if any((not isinstance(v, int)) or v < 0 or v > wpn
                       for v in ws):
                    bad.append(f"{name}:{ci} audited votes out of range")
                if abs(c["vote_pool_mean"] - sum(ws) / len(ws)) > 1e-9:
                    bad.append(f"{name}:{ci} vote_pool_mean mismatch")
                if c["vote_pool_max"] != max(ws):
                    bad.append(f"{name}:{ci} vote_pool_max mismatch")
                if c["n_vote_ge4"] != sum(1 for v in ws if v >= 4):
                    bad.append(f"{name}:{ci} n_vote_ge4 mismatch")
                if abs(c["vote_sel_frac"] - c["vote_sel"] / wpn) > 1e-9:
                    bad.append(f"{name}:{ci} vote_sel_frac mismatch")
                if abs(c["vote_pool_mean_frac"]
                       - c["vote_pool_mean"] / wpn) > 1e-9:
                    bad.append(f"{name}:{ci} vote_pool_mean_frac mismatch")
            else:
                n_unissued += 1
                if c.get("wvs_available"):
                    bad.append(f"{name}:{ci} unissued wvs_available True")
                for k in ("vote_sel", "vote_pool_mean", "vote_pool_max",
                          "n_vote_ge4", "vote_sel_frac",
                          "vote_pool_mean_frac", "selected_working_votes"):
                    if c.get(k) is not None:
                        bad.append(f"{name}:{ci} unissued {k} not None")
                if c.get("audited_working_votes"):
                    bad.append(f"{name}:{ci} unissued audited votes nonempty")
                if c.get("failure_reason") not in (
                    "no_working_interval", "pooled_donor_shortage",
                ):
                    bad.append(f"{name}:{ci} unissued reason")
    chk(
        "WVS invariants (issued available+consistent; unissued None)",
        not bad,
        f"n_issued={n_issued} n_unissued={n_unissued} n_bad={len(bad)} "
        f"{bad[:5]}",
    )

    # Selective policy checks.
    chk(
        "margin_fixed reproduces arch4 policy exactly",
        a.get("margin_policy_matches_arch4") is True
        and not a.get("margin_policy_mismatches"),
        f"mismatches={a.get('margin_policy_mismatches')}",
    )
    chk(
        "analysis covers 13 datasets and all pre-specified scores",
        a.get("dataset_names") == [d["dataset"] for d in ds]
        and len(a.get("scores", [])) == 9,
        f"n_scores={len(a.get('scores', []))}",
    )
    topk_ok = True
    detail = []
    for name in a["dataset_names"]:
        cases = ds_by[name]["cases"]
        K = int(math.ceil(0.25 * len(cases)))
        for s in a["scores"]:
            sel_idx = a["per_dataset"][name]["scores"][s][
                "selected_case_indices"
            ]
            sel_issued = sum(
                1 for i in sel_idx if cases[int(i)]["issued"]
            )
            if len(sel_idx) != K or sel_issued != K:
                topk_ok = False
                detail.append(f"{name}:{s} K={K} issued={sel_issued}")
    chk(
        "all-K issued for every dataset and score (unissued excluded)",
        topk_ok,
        str(detail[:5]),
    )
    chk(
        "all-K issued counts 13/13 and no score uses unissued WVS",
        all(
            a["macro_micro"][s]["all_K_issued_datasets"] == 13
            for s in a["scores"]
        )
        and a["availability_audit"]["issued_wvs_available"]
        == a["availability_audit"]["issued_total"]
        and a["availability_audit"]["unissued_wvs_available"] == 0
        and a["availability_audit"]["unissued_wvs_field_non_none"] == [],
        f"unissued_total={a['availability_audit']['unissued_total']} "
        f"unissued_after_search="
        f"{a['availability_audit']['unissued_after_working_search']}",
    )
    ref_ok = (
        abs(a["macro_micro"]["margin_fixed"]["precision_micro"]
            - a["references"]["arch4_fixed_margin"]["precision_micro"])
        < 1e-12
        and a["macro_micro"]["margin_fixed"]["micro_hits"]
        == a["references"]["arch4_fixed_margin"]["micro_hits"]
    )
    chk("margin_fixed micro matches arch4 reference", ref_ok)
    chk(
        "code hashes present",
        all(k in r.get("code_hashes", {}) for k in (
            "run_arch5_py", "arch5_wrapper_py", "arch4_wrapper_py",
            "baseline_run_dev_bench_py",
            "baseline_pool_transport_wrapper_py", "explainer_py",
        )),
    )
    lines.append(f"OVERALL={'PASS' if ok_all else 'FAIL'}")
    (HERE / "verify.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
