#!/usr/bin/env python3
"""Sensitivity analysis on the 15 historical selective-calibration blocks.

These blocks are LEAKAGE-MARKED: their stored primary card target was chosen by
explain_best_target using verification_level (includes transport), and
candidate/target selection metadata is absent. They are never included in the
primary clean-set pass rates. We report both (a) stored main cards as a
leakage-marked historical reference and (b) explicit pretransport_card
(working-only target key) as a sensitivity check. Official TRAIN only; no TEST
data loaded. Writes old_sensitivity_report.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import analyze_policy as ap

HERE = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    old_blocks = ap.load_old_blocks()
    # Use the same 56 clean independent feature names (old blocks carry 98
    # features including gate proxies; the clean independent list is available).
    specs = ap.build_score_specs()
    clean_names = [
        "p_max_before", "p_second_before", "margin_top1_top2_before",
        "entropy_before", "p_target_before", "target_rank_before",
        "target_margin_before", "p_max_after", "p_second_after",
        "margin_top1_top2_after", "entropy_after", "p_target_after",
        "target_margin_after", "delta_p_target", "delta_target_margin",
        "delta_entropy", "n_candidate_masks", "n_working_candidates",
        "n_audited_candidates", "frac_working_masks", "audited_fraction",
        "log1p_n_working_candidates", "log1p_n_audited_candidates",
        "selected_min_target_margin_working", "cand_margin_mean",
        "cand_margin_median", "cand_margin_max", "cand_margin_min",
        "cand_margin_std", "cand_margin_sel_quantile",
        "cand_margin_sel_gap_max", "selected_margin_is_cand_max",
        "total_samples", "interval_len_frac", "n_intervals",
        "interval_start_frac", "interval_center_frac",
        "interval_center_offset", "touches_edge", "dist_bank_mean",
        "dist_work_mean", "dist_work_min", "dist_work_max",
        "dist_target_pool_mean", "dist_work_ratio_bank",
        "dist_work_ratio_target_pool", "donor_p_target_work_mean",
        "donor_p_target_work_min", "donor_accuracy", "n_classes",
        "donor_bank_size", "target_class_donor_count",
        "target_class_pool_size", "target_pool_frac_correct",
        "class_prior_target", "working_donors_n",
    ]
    specs = ap.add_full_and_special_specs(specs, clean_names)

    report = {
        "protocol": "Historical leakage-marked sensitivity only",
        "official_test_arrays_read": False,
        "warning": (
            "old blocks lack target_selection/candidate_selection; stored main "
            "cards have target-selection leakage (verification_level includes "
            "transport) and legacy candidate selection; pretransport_card view "
            "is working-only target sensitivity. Not part of primary clean set."
        ),
        "n_blocks": len(old_blocks),
        "views": {},
    }
    for view in ("main_leaky", "pretransport"):
        report["views"][view] = {}
        for bkey, block in sorted(old_blocks.items()):
            rows = ap._prepare_old_rows(
                block["payload"]["rows"], use_pretransport=(view == "pretransport")
            )
            payload = block["payload"]
            report["views"][view][bkey] = {
                "dataset": payload.get("dataset"),
                "model": payload.get("model"),
                "config_name": payload.get("config_name"),
                "n_rows": len(rows),
                "L3_count": int(sum(bool(r["labels"]["L3"]) for r in rows)),
                "L4_count": int(sum(bool(r["labels"]["L4"]) for r in rows)),
                "issued_count": int(sum(bool(r["labels"]["issued"]) for r in rows)),
                "loso": {},
                "window_grouped": {},
            }
            for mode in ("loso", "window_grouped"):
                for spec in specs:
                    try:
                        res = ap.eval_score_mode(rows, spec, mode)
                    except Exception as e:
                        print(f"ERROR {view} {bkey} {mode} {spec['name']}: {e}")
                        raise
                    report["views"][view][bkey][mode][spec["name"]] = {
                        "policy_metrics": res["policy_metrics"],
                        "ranking_raw": res["ranking_raw"],
                    }
            print(f"done {view} {bkey}", flush=True)
    report["runtime_seconds"] = time.time() - t0
    out = HERE / "old_sensitivity_report.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
