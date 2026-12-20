#!/usr/bin/env python3
"""Aggregate primary results + LODO + old sensitivity + exploratory outputs,
write per-block pass tables (CSV) and enrich report.json with aggregate
summaries. Official TRAIN only; no TEST data accessed."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import analyze_policy as ap

HERE = Path(__file__).resolve().parent


def _pass_counts(results, blocks, subset_keys, score, policy, mode=None):
    a = b = 0
    for bk in subset_keys:
        if mode is None:
            ok = (
                results[bk]["loso"][score]["policy_metrics"][policy]["pass_L3"]
                and results[bk]["window_grouped"][score]["policy_metrics"][policy]["pass_L3"]
            )
            l4ok = (
                results[bk]["loso"][score]["policy_metrics"][policy]["pass_L4"]
                and results[bk]["window_grouped"][score]["policy_metrics"][policy]["pass_L4"]
            )
        else:
            ok = results[bk][mode][score]["policy_metrics"][policy]["pass_L3"]
            l4ok = results[bk][mode][score]["policy_metrics"][policy]["pass_L4"]
        a += int(bool(ok))
        b += int(bool(l4ok))
    return a, b


def main():
    report = json.loads((HERE / "report.json").read_text())
    lodo = json.loads((HERE / "lodo_report.json").read_text())
    old = json.loads((HERE / "old_sensitivity_report.json").read_text())
    exp = json.loads((HERE / "exploratory_report.json").read_text())
    blocks = report["blocks"]
    results = report["results"]
    scores = [s["name"] for s in report["score_specs"]]
    policies = ap.POLICY_NAMES
    all_keys = sorted(blocks)
    eligible = [bk for bk in all_keys if blocks[bk]["eligible_L3_rate_ge_0.30"]]
    feasible = [bk for bk in all_keys if blocks[bk]["feasible_L3_count_ge_12"]]
    next30 = [bk for bk in all_keys if blocks[bk]["source"] == "next"]
    # replication 24 keys (includes 12 duplicates of next-clean)
    rep_files = sorted(
        p.name[:-5]
        for p in (Path(ap.ROOT) / "artifacts/replication_candidate_2026_12_19/features").glob("*.json")
    )
    rep24 = [bk for bk in rep_files if bk in blocks]
    fresh12 = [bk for bk in all_keys if blocks[bk]["source"] == "rep"]
    subsets = {
        "all_clean_42": all_keys,
        "eligible_L3_ge_30pct_21": eligible,
        "feasible_L3_ge_12_31": feasible,
        "next_clean_30": next30,
        "replication_24": rep24,
        "fresh_12": fresh12,
    }
    # Diagnostics per block from clean feature files.
    clean_blocks, _ = ap.load_clean_blocks()
    diagnostics = {}
    for bk in all_keys:
        rows = clean_blocks[bk]["payload"]["rows"]
        issued_rows = [r for r in rows if r["labels"]["issued"]]
        w1 = [r for r in issued_rows if ap.get_feature(r, "W") >= 0.9999]
        diagnostics[bk] = {
            "transport_rate_among_issued": (
                float(np.mean([r["gates"]["transport_pass"] for r in issued_rows]))
                if issued_rows else None
            ),
            "specificity_rate_among_issued": (
                float(np.mean([r["gates"]["specificity_calibrated"] for r in issued_rows]))
                if issued_rows else None
            ),
            "W1_count": len(w1),
            "W1_L3_hits": sum(int(r["labels"]["L3"]) for r in w1),
            "W1_L3_precision": (
                (sum(int(r["labels"]["L3"]) for r in w1) / len(w1)) if w1 else None
            ),
            "W1_L4_precision": (
                (sum(int(r["labels"]["L4"]) for r in w1) / len(w1)) if w1 else None
            ),
        }

    # Full pass count table CSV.
    full_rows = []
    for s in scores:
        for p in policies:
            rec = {"score": s, "policy": p}
            for sname, keys in subsets.items():
                loso, loso_l4 = _pass_counts(results, blocks, keys, s, p, "loso")
                wg, wg_l4 = _pass_counts(results, blocks, keys, s, p, "window_grouped")
                both, both_l4 = _pass_counts(results, blocks, keys, s, p, None)
                rec[f"loso_{sname}"] = loso
                rec[f"wg_{sname}"] = wg
                rec[f"both_{sname}"] = both
                rec[f"both_L4_{sname}"] = both_l4
            full_rows.append(rec)
    full_csv = HERE / "full_policy_pass_counts.csv"
    with full_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(full_rows[0].keys()))
        w.writeheader()
        w.writerows(full_rows)

    # Key candidates table.
    key_list = [
        ("SC12_C0.03", "iso_tau05_topup"),
        ("SC12_C0.03", "empq25_topup"),
        ("SC12_C0.03", "top25_pooled"),
        ("SC6_rankavg", "top25_pooled"),
        ("SC6_rankavg", "empq25_topup"),
        ("SC6_rankavg", "top25_seed"),
        ("SC4_C0.03", "empq25_topup"),
        ("SC4_C0.03", "top25_pooled"),
        ("SCfull_C0.1", "top25_pooled"),
        ("SCfull_C0.01", "empq25_topup"),
        ("W", "top25_pooled"),
        ("W", "top25_seed"),
        ("W", "empq25_topup"),
        ("W_plus_SC4_C0.03", "empq25_topup"),
    ]
    key_summary = {}
    for s, p in key_list:
        rec = {"score": s, "policy": p, "subsets": {}}
        for sname, keys in subsets.items():
            loso, loso_l4 = _pass_counts(results, blocks, keys, s, p, "loso")
            wg, wg_l4 = _pass_counts(results, blocks, keys, s, p, "window_grouped")
            both, both_l4 = _pass_counts(results, blocks, keys, s, p, None)
            rec["subsets"][sname] = {
                "n_blocks": len(keys),
                "loso_L3_pass": loso,
                "wg_L3_pass": wg,
                "both_L3_pass": both,
                "both_L4_pass": both_l4,
                "both_L3_pass_rate": both / len(keys) if keys else None,
            }
        both_blocks = [
            bk for bk in all_keys
            if results[bk]["loso"][s]["policy_metrics"][p]["pass_L3"]
            and results[bk]["window_grouped"][s]["policy_metrics"][p]["pass_L3"]
        ]
        rec["both_pass_blocks"] = both_blocks
        rec["both_pass_by_dataset"] = dict(sorted(
            ((ds, sum(1 for bk in both_blocks if blocks[bk]["dataset"] == ds))
             for ds in sorted(set(blocks[bk]["dataset"] for bk in all_keys))),
            key=lambda kv: (-kv[1], kv[0]),
        ))
        rec["both_pass_by_model"] = dict(sorted(
            ((m, sum(1 for bk in both_blocks if blocks[bk]["model"] == m))
             for m in sorted(set(blocks[bk]["model"] for bk in all_keys))),
            key=lambda kv: (-kv[1], kv[0]),
        ))
        key_summary[f"{s}__{p}"] = rec

    # Per-block pass table CSV with diagnostics.
    key_pairs = [
        ("SC12_C0.03", "iso_tau05_topup"),
        ("SC12_C0.03", "empq25_topup"),
        ("SC6_rankavg", "top25_pooled"),
        ("SC6_rankavg", "empq25_topup"),
        ("SC4_C0.03", "empq25_topup"),
        ("SCfull_C0.1", "top25_pooled"),
        ("W", "top25_pooled"),
    ]
    per_rows = []
    for bk in all_keys:
        b = blocks[bk]
        diag = diagnostics[bk]
        oracle = exp["per_block_oracle_best_single_feature"].get(bk, {})
        row = {
            "block_key": bk,
            "dataset": b["dataset"],
            "model": b["model"],
            "config_name": b["config_name"],
            "T": b["T"],
            "issued_count": b["issued_count"],
            "L3_count": b["L3_count"],
            "L3_rate": b["L3_rate"],
            "L4_count": b["L4_count"],
            "L4_rate": b["L4_rate"],
            "eligible_L3_rate_ge_0.30": b["eligible_L3_rate_ge_0.30"],
            "feasible_L3_count_ge_12": b["feasible_L3_count_ge_12"],
            "n_unique_train_windows": b["n_unique_train_windows"],
            "transport_rate_among_issued": diag["transport_rate_among_issued"],
            "specificity_rate_among_issued": diag["specificity_rate_among_issued"],
            "W1_count": diag["W1_count"],
            "W1_L3_hits": diag["W1_L3_hits"],
            "W1_L3_precision": diag["W1_L3_precision"],
            "oracle_best_single_feature": oracle.get("feature"),
            "oracle_best_single_feature_sign": oracle.get("sign"),
            "oracle_best_single_feature_top25_hits": oracle.get("hits"),
        }
        for s, p in key_pairs:
            for mode_tag, mode in (("loso", "loso"), ("wg", "window_grouped")):
                m = results[bk][mode][s]["policy_metrics"][p]
                pref = f"{s}__{p}__{mode_tag}"
                row[f"{pref}__L3_hits"] = m["L3_hits"]
                row[f"{pref}__selected"] = m["selected"]
                row[f"{pref}__L3_precision"] = m["L3_precision"]
                row[f"{pref}__coverage"] = m["coverage"]
                row[f"{pref}__pass_L3"] = m["pass_L3"]
                row[f"{pref}__L4_hits"] = m["L4_hits"]
                row[f"{pref}__L4_precision"] = m["L4_precision"]
                row[f"{pref}__pass_L4"] = m["pass_L4"]
        # W>=1 fixed threshold (mode-free)
        issued = np.asarray([bool(r["labels"]["issued"]) for r in clean_blocks[bk]["payload"]["rows"]], bool)
        wvals = np.asarray([ap.get_feature(r, "W") for r in clean_blocks[bk]["payload"]["rows"]], float)
        sel_w1 = issued & np.isfinite(wvals) & (wvals >= 1.0 - 1e-12)
        mw1 = ap.selection_metrics(sel_w1, clean_blocks[bk]["payload"]["rows"], "L3")
        row["W_ge_1__L3_hits"] = mw1["L3_hits"]
        row["W_ge_1__selected"] = mw1["selected"]
        row["W_ge_1__L3_precision"] = mw1["L3_precision"]
        row["W_ge_1__coverage"] = mw1["coverage"]
        row["W_ge_1__pass_L3"] = mw1["pass_L3"]
        row["W_ge_1__L4_precision"] = mw1["L4_precision"]
        per_rows.append(row)
    per_csv = HERE / "per_block_pass_table.csv"
    with per_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_rows[0].keys()))
        w.writeheader()
        w.writerows(per_rows)

    # LODO aggregate.
    lodo_summary = []
    lodo_scores = list(lodo["results"].keys())
    for s in lodo_scores:
        for p in policies:
            rec = {"score": s, "policy": p}
            for sname, keys in subsets.items():
                cnt = 0
                for bk in keys:
                    ds = blocks[bk]["dataset"]
                    m = lodo["results"][s][ds]["blocks"][bk]["policies"][p]
                    cnt += int(bool(m["pass_L3"]))
                rec[sname] = cnt
            lodo_summary.append(rec)
    lodo_summary.sort(key=lambda x: (-x["all_clean_42"], -x["eligible_L3_ge_30pct_21"]))

    # Old sensitivity aggregate.
    old_summary = {}
    for view in ("main_leaky", "pretransport"):
        rows = []
        for s in scores:
            for p in policies:
                both = 0
                blocks_pass = []
                for bk, e in old["views"][view].items():
                    ok = all(e[m][s]["policy_metrics"][p]["pass_L3"]
                             for m in ("loso", "window_grouped"))
                    if ok:
                        both += 1
                        blocks_pass.append(bk)
                rows.append({"score": s, "policy": p, "both_pass": both,
                             "blocks": blocks_pass})
        rows.sort(key=lambda x: (-x["both_pass"], x["score"], x["policy"]))
        old_summary[view] = rows[:15]

    # Add aggregate to master report.json.
    report["supplemental_reports"] = {
        "lodo_report": "lodo_report.json",
        "old_sensitivity_report": "old_sensitivity_report.json",
        "exploratory_report": "exploratory_report.json",
        "per_block_pass_table_csv": "per_block_pass_table.csv",
        "full_policy_pass_counts_csv": "full_policy_pass_counts.csv",
    }
    report["aggregate"] = {
        "block_counts": {
            "n_clean_blocks": len(all_keys),
            "n_eligible_L3_rate_ge_0.30": len(eligible),
            "n_feasible_L3_count_ge_12": len(feasible),
            "n_L4_count_ge_12": sum(1 for bk in all_keys if blocks[bk]["L4_count"] >= 12),
            "n_L4_rate_ge_0.30": sum(1 for bk in all_keys if blocks[bk]["L4_rate"] >= 0.30),
            "n_datasets": len(set(blocks[bk]["dataset"] for bk in all_keys)),
            "n_models": len(set(blocks[bk]["model"] for bk in all_keys)),
            "n_configs": len(set(blocks[bk]["config_name"] for bk in all_keys)),
            "subsets": {k: len(v) for k, v in subsets.items()},
        },
        "key_candidates": key_summary,
        "lodo_top": lodo_summary[:25],
        "old_sensitivity_top": old_summary,
        "exploratory_summary": {
            "warning": exp["protocol"],
            "top_single_features": exp["single_feature_scan"][:15],
            "adaptive_univariate_rankavg": {
                str(k): {
                    "top25_pooled_both_pass": len(v["top25_pooled"]["blocks"]),
                    "top25_pooled_eligible": v["top25_pooled"]["eligible"],
                    "top25_seed_both_pass": len(v["top25_seed"]["blocks"]),
                    "top25_seed_eligible": v["top25_seed"]["eligible"],
                    "top25_pooled_blocks": v["top25_pooled"]["blocks"],
                    "top25_seed_blocks": v["top25_seed"]["blocks"],
                } for k, v in exp["adaptive_univariate_rankavg"].items()
            },
            "posthoc_rankavg_sets": {
                name: {p: {"both_pass": len(d["blocks"]), "eligible": d["eligible"],
                           "blocks": d["blocks"]}
                       for p, d in v.items()}
                for name, v in exp["posthoc_rankavg_sets"].items()
            },
            "W_fixed_threshold": {
                tau: {
                    "pass_blocks": len(v["loso_blocks_pass"]),
                    "pass_eligible": v["loso_pass_eligible"],
                    "mean_selected": v["mean_selected"],
                    "mean_precision": v["mean_precision"],
                    "blocks": v["loso_blocks_pass"],
                } for tau, v in exp["W_fixed_threshold"].items()
            },
            "primary_L4_both_mode_pass_counts": exp["primary_L4_both_mode_pass_counts"],
        },
        "per_block_diagnostics": diagnostics,
    }
    (HERE / "report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(f"wrote {full_csv} ({len(full_rows)} rows)")
    print(f"wrote {per_csv} ({len(per_rows)} rows)")
    print(f"updated report.json size {(HERE / 'report.json').stat().st_size}")
    # Print key tables for inspection.
    print("\nKey candidate both-mode L3 passes (all42/elig21/feas31/rep24/fresh12):")
    for key, rec in key_summary.items():
        print(
            key,
            rec["subsets"]["all_clean_42"]["both_L3_pass"],
            rec["subsets"]["eligible_L3_ge_30pct_21"]["both_L3_pass"],
            rec["subsets"]["feasible_L3_ge_12_31"]["both_L3_pass"],
            rec["subsets"]["replication_24"]["both_L3_pass"],
            rec["subsets"]["fresh_12"]["both_L3_pass"],
            rec["both_pass_by_dataset"],
        )


if __name__ == "__main__":
    main()
