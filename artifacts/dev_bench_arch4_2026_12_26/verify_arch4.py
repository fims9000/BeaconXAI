#!/usr/bin/env python3
"""Verify artifact-local arch4 report (TRAIN/val only, exploratory)."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "dev_bench_2026_12_26" / "report.json"
ARCH3 = HERE.parent / "dev_bench_arch3_2026_12_26" / "report_A.json"
SUBSET = [
    "PhalangesOutlinesCorrect",
    "DistalPhalanxOutlineCorrect",
    "MiddlePhalanxOutlineCorrect",
    "FordA",
    "SyntheticControl",
    "PowerCons",
]
BASELINE_KEYS = (
    "issued", "transport_pass", "specificity_calibrated",
    "L3plus_pool", "L4plus_pool", "L5plus_pool", "level",
    "failure_reason", "intervals", "flip_count", "flip_rate",
    "pooled_donor_shortage", "mask_length", "pooled_donor_records",
)


def main() -> int:
    r = json.loads((HERE / "report.json").read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8"))
    arch3 = json.loads(ARCH3.read_text(encoding="utf-8"))
    base_by = {d["dataset"]: d for d in base["datasets"]}
    arch3_by = {d["dataset"]: d for d in arch3["datasets"]}
    ok_all = True
    lines = []

    def chk(name, cond, detail=""):
        nonlocal ok_all
        ok_all = ok_all and bool(cond)
        lines.append(
            f"{'PASS' if cond else 'FAIL'} {name}"
            + (f" :: {detail}" if detail else "")
        )

    chk("no TEST read",
        r.get("official_test_arrays_read") is False
        and r.get("official_test_requested") is False)
    chk("guard selftest",
        bool(r.get("loader_guard", {}).get("guard_selftest", {})
             .get("test_split_rejected")))
    chk("model/split verification 13 datasets",
        len(r.get("baseline_model_split_verification", [])) == 13
        and all(m.get("matched") and m.get("split_match")
                and m.get("model_prediction_and_accuracy_match")
                and m.get("card_lengths_match")
                for m in r.get("baseline_model_split_verification", [])))
    det = r.get("determinism_check", {})
    chk("determinism performed and passed",
        det.get("performed") and det.get("passed")
        and all(v.get("passed") and int(v.get("n_diffs", 1)) == 0
                for v in det.get("datasets", {}).values()),
        json.dumps({k: (v.get("passed"), v.get("n_diffs"))
                    for k, v in det.get("datasets", {}).items()}))
    ds = r.get("datasets", [])
    chk("all 13 datasets ok",
        len(ds) == 13 and all(d.get("status") == "ok" for d in ds),
        f"n={len(ds)}")

    cons = r.get("consistency_checks", {})
    # Fallback predicate check (every dataset)
    for name in r.get("dataset_names", []):
        d = next((x for x in ds if x["dataset"] == name), None)
        if d is None or d.get("status") != "ok":
            chk(f"{name} status ok", False)
            continue
        cases = d["cases"]
        pred = cons.get("fallback_predicate", {}).get(name, {})
        chk(f"{name} fallback predicate only on insufficient support",
            pred.get("passed") is True,
            f"fb={pred.get('n_fallback')} bad_fb="
            f"{len(pred.get('fallback_on_sufficient', []))} "
            f"bad_nofb={len(pred.get('no_fallback_on_insufficient', []))}")
        # Panel invariants
        bad_panel = []
        bad_fb_panel = []
        bad_disjoint = []
        bad_records = []
        for c in cases:
            if not c.get("issued"):
                continue
            if set(c["pooled_heldout_donor_indices"]) & set(
                    c["working_donor_indices"]):
                bad_disjoint.append(c["case_index"])
            if c.get("fallback_used"):
                if (len(c["working_donor_indices"]) != 2
                        or len(c["heldout_donor_indices"]) != 2):
                    bad_fb_panel.append(c["case_index"])
            else:
                if (len(c["working_donor_indices"]) != 6
                        or c["n_working_donors"] != 6):
                    bad_panel.append(c["case_index"])
            if len(set(c.get("pooled_donor_records", []))) < 2:
                bad_records.append(c["case_index"])
        chk(f"{name} issued panel size 6 (non-fallback)",
            not bad_panel, f"n_bad={len(bad_panel)}")
        chk(f"{name} issued fallback panel size 2",
            not bad_fb_panel, f"n_bad={len(bad_fb_panel)}")
        chk(f"{name} pooled disjoint working",
            not bad_disjoint, f"n_overlap={len(bad_disjoint)}")
        chk(f"{name} pooled >=2 distinct records",
            not bad_records, f"n_bad={len(bad_records)}")
        # Compare outcomes with baseline for fallback cases
        fb = [c for c in cases if c.get("fallback_used")]
        if fb:
            b_by = {int(c["case_index"]): c for c in base_by[name]["cases"]}
            diffs = []
            for c in fb:
                b = b_by[int(c["case_index"])]
                for k in BASELINE_KEYS:
                    if c.get(k) != b.get(k, None):
                        # baseline shortage rows omit some keys
                        if b.get("pooled_donor_shortage"):
                            continue
                        diffs.append(f"case {c['case_index']} {k}")
            chk(f"{name} fallback outcomes == baseline",
                not diffs, f"n_fb={len(fb)} n_diffs={len(diffs)}")
        # Compare outcomes with arch3 A for non-fallback subset cases
        if name in SUBSET and name in arch3_by:
            suf = [c for c in cases if not c.get("fallback_used")]
            a_by = {
                int(c["case_index"]): c for c in arch3_by[name]["cases"]
            }
            diffs = []
            for c in suf:
                a = a_by[int(c["case_index"])]
                for k in (
                    "issued", "transport_pass", "specificity_calibrated",
                    "L3plus_pool", "L4plus_pool", "L5plus_pool", "level",
                    "failure_reason", "intervals", "flip_count", "flip_rate",
                    "pooled_donor_shortage", "working_donor_indices",
                    "heldout_donor_indices",
                    "pooled_heldout_donor_indices", "mask_length",
                    "pooled_donor_records",
                ):
                    if c.get(k) != a.get(k):
                        diffs.append(f"case {c['case_index']} {k}")
            chk(f"{name} non-fallback outcomes == arch3 A",
                not diffs, f"n_suf={len(suf)} n_diffs={len(diffs)}")
    chk("arch3 subset non-fallback consistency report",
        all(v.get("passed") for v in cons.get(
            "sufficient_vs_arch3_A", {}).values()))
    chk("fallback vs baseline consistency report",
        all(v.get("passed") for v in cons.get(
            "fallback_vs_baseline", {}).values()))
    # SyntheticControl expected entirely fallback
    sc = next(d for d in ds if d["dataset"] == "SyntheticControl")
    chk("SyntheticControl all cases fallback",
        all(c.get("fallback_used") for c in sc["cases"]),
        f"n_fb={sum(1 for c in sc['cases'] if c.get('fallback_used'))}")

    out = "\n".join(lines) + f"\nOVERALL={'PASS' if ok_all else 'FAIL'}\n"
    (HERE / "verify.log").write_text(out, encoding="utf-8")
    print(out)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
