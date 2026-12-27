#!/usr/bin/env python3
"""Verify artifact-local arch3 variant reports (TRAIN/val only)."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "dev_bench_2026_12_26" / "report.json"


def main() -> int:
    base = json.loads(BASE.read_text(encoding="utf-8"))
    base_by = {d["dataset"]: d for d in base["datasets"]}
    ok_all = True
    lines = []

    def chk(name, cond, detail=""):
        nonlocal ok_all
        ok_all = ok_all and bool(cond)
        lines.append(
            f"{'PASS' if cond else 'FAIL'} {name}"
            + (f" :: {detail}" if detail else "")
        )

    for variant in ("A", "B"):
        p = HERE / f"report_{variant}.json"
        if not p.exists():
            chk(f"{variant} report exists", False, str(p))
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        lines.append(f"== variant {variant} ==")
        chk(f"{variant} no TEST read",
            r.get("official_test_arrays_read") is False
            and r.get("official_test_requested") is False)
        chk(f"{variant} guard selftest",
            bool(r.get("loader_guard", {}).get("guard_selftest", {})
                 .get("test_split_rejected")))
        chk(f"{variant} model/split verification",
            all(m.get("matched") and m.get("split_match")
                and m.get("model_prediction_and_accuracy_match")
                and m.get("card_lengths_match")
                for m in r.get("baseline_model_split_verification", [])))
        det = r.get("determinism_check", {})
        chk(f"{variant} determinism",
            det.get("performed") and det.get("passed")
            and int(det.get("n_diffs", 1)) == 0,
            f"performed={det.get('performed')} passed={det.get('passed')} "
            f"n_diffs={det.get('n_diffs')}")
        ds = r.get("datasets", [])
        chk(f"{variant} all datasets ok",
            len(ds) == len(r.get("dataset_names", [])),
            f"n={len(ds)}")
        for d in ds:
            if d.get("status") != "ok":
                chk(f"{variant} {d.get('dataset')} status ok", False,
                    d.get("error", ""))
                continue
            name = d["dataset"]
            cases = d["cases"]
            # pooled heldout disjoint from working donors
            overlap = [
                c["case_index"] for c in cases
                if c.get("pooled_heldout_donor_indices")
                and c.get("working_donor_indices")
                and not set(c["pooled_heldout_donor_indices"]).isdisjoint(
                    set(c["working_donor_indices"]))
            ]
            chk(f"{variant} {name} pooled disjoint working",
                not overlap, f"n_overlap={len(overlap)}")
            if variant == "A":
                bad_panel = [
                    c["case_index"] for c in cases
                    if c["issued"] and c["n_working_donors"] != 6
                ]
                chk(f"{variant} {name} issued panel size 6",
                    not bad_panel, f"n_bad={len(bad_panel)}")
                bad_held = [
                    c["case_index"] for c in cases
                    if c["issued"]
                    and set(c["heldout_donor_indices"])
                    & set(c["working_donor_indices"])
                ]
                chk(f"{variant} {name} seam heldout disjoint panel",
                    not bad_held, f"n_bad={len(bad_held)}")
            if variant == "B":
                bad_nms = [
                    c["case_index"] for c in cases
                    if c.get("n_working_candidates_pre_nms") is not None
                    and c.get("n_working_candidates_post_nms") is not None
                    and c["n_working_candidates_post_nms"]
                    > c["n_working_candidates_pre_nms"]
                ]
                chk(f"{variant} {name} nms post<=pre",
                    not bad_nms, f"n_bad={len(bad_nms)}")
                b = base_by[name]
                b_issued = [c["case_index"] for c in b["cases"]
                            if c["issued"]]
                v_issued = [c["case_index"] for c in cases
                            if c["issued"]]
                chk(f"{variant} {name} issued set == baseline",
                    b_issued == v_issued,
                    f"base={len(b_issued)} var={len(v_issued)}")
        # class-level non-issued accounting
        lines.append(f"{variant} datasets: {len(ds)}")
    (HERE / "verify.log").write_text(
        "\n".join(lines) + f"\nOVERALL={'PASS' if ok_all else 'FAIL'}\n",
        encoding="utf-8",
    )
    print("\n".join(lines))
    print(f"OVERALL={'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
