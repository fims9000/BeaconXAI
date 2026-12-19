#!/usr/bin/env python3
"""Cluster-level re-analysis of the 11-dataset motif graded/selective report.

The original pooled McNemar over 660 pairs treated 5 split seeds x 11 datasets
as independent. This script treats the 11 datasets as clusters and reports:
- per-dataset paired strong-rate differences;
- cluster bootstrap CI (resample datasets with replacement, weighted by pairs);
- leave-one-dataset-out pooled difference;
- contribution of dominant datasets.
No new data is read; official TEST is not touched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def analyze(report: dict[str, Any], *, n_boot: int = 10000,
            seed: int = 20261219) -> dict[str, Any]:
    rows = []
    for ds, methods in report["per_dataset"].items():
        motif = methods["ranked_cal"]["motif"]
        base = methods["ranked_cal"]["baseline"]
        n = int(motif["n_pairs"])
        ms = int(motif["strong_count"])
        bs = int(base["strong_count"])
        rows.append({
            "dataset": ds,
            "n_pairs": n,
            "motif_strong": ms,
            "baseline_strong": bs,
            "motif_rate": ms / n,
            "baseline_rate": bs / n,
            "diff_rate": (ms - bs) / n,
            "motif_mean_level": float(motif["mean_level"]),
            "baseline_mean_level": float(base["mean_level"]),
            "diff_mean_level": float(
                motif["mean_level"] - base["mean_level"]
            ),
            "motif_strong_per_100": 100.0 * ms / n,
            "baseline_strong_per_100": 100.0 * bs / n,
        })
    n_total = sum(r["n_pairs"] for r in rows)
    pooled_diff = sum(
        (r["motif_strong"] - r["baseline_strong"]) for r in rows
    ) / n_total
    pooled_level_diff = sum(
        r["diff_mean_level"] * r["n_pairs"] for r in rows
    ) / n_total
    rng = np.random.default_rng(seed)
    diffs = np.asarray([r["diff_rate"] for r in rows])
    weights = np.asarray([r["n_pairs"] for r in rows], dtype=float)
    lev = np.asarray([r["diff_mean_level"] for r in rows])
    boot_rate = []
    boot_level = []
    m = len(rows)
    for _ in range(n_boot):
        idx = rng.integers(0, m, size=m)
        w = weights[idx]
        boot_rate.append(float(np.sum(diffs[idx] * w) / np.sum(w)))
        boot_level.append(float(np.sum(lev[idx] * w) / np.sum(w)))
    lo, hi = np.percentile(boot_rate, [2.5, 97.5])
    llo, lhi = np.percentile(boot_level, [2.5, 97.5])
    # Leave-one-dataset-out pooled strong-rate difference.
    lodo = []
    for r in rows:
        n_l = n_total - r["n_pairs"]
        num = sum(
            (x["motif_strong"] - x["baseline_strong"])
            for x in rows if x["dataset"] != r["dataset"]
        )
        lodo.append({
            "left_out": r["dataset"],
            "pooled_diff_rate": num / n_l if n_l else None,
        })
    min_lodo = min(lodo, key=lambda x: x["pooled_diff_rate"])
    max_lodo = max(lodo, key=lambda x: x["pooled_diff_rate"])
    # Rank datasets by absolute contribution to pooled net gain.
    contribution = sorted(
        rows,
        key=lambda r: -abs(r["motif_strong"] - r["baseline_strong"]),
    )
    return {
        "n_datasets": m,
        "n_pairs": n_total,
        "naive_pooled": {
            "motif_strong": sum(r["motif_strong"] for r in rows),
            "baseline_strong": sum(r["baseline_strong"] for r in rows),
            "diff_rate": float(pooled_diff),
            "diff_mean_level": float(pooled_level_diff),
            "note": (
                "Original pair-level McNemar/bootstrap ignored clustering and "
                "is anti-conservative; retained only as archived exploratory "
                "statistic."
            ),
        },
        "cluster_bootstrap": {
            "n_boot": n_boot,
            "seed": seed,
            "unit": "dataset",
            "diff_rate_mean": float(np.mean(boot_rate)),
            "diff_rate_ci95": [float(lo), float(hi)],
            "diff_mean_level_mean": float(np.mean(boot_level)),
            "diff_mean_level_ci95": [float(llo), float(lhi)],
            "n_datasets_positive": int(np.sum(diffs > 0)),
            "n_datasets_zero": int(np.sum(diffs == 0)),
            "n_datasets_negative": int(np.sum(diffs < 0)),
        },
        "leave_one_dataset_out": {
            "min": min_lodo,
            "max": max_lodo,
            "all": lodo,
        },
        "dominant_by_abs_net_gain": [
            {
                "dataset": r["dataset"],
                "net_gain": r["motif_strong"] - r["baseline_strong"],
                "diff_rate": r["diff_rate"],
            }
            for r in contribution[:5]
        ],
        "per_dataset": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--report",
        type=Path,
        default=ROOT / "artifacts/card_graded_selective_2026_12_19/report.json",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts/cluster_level_motif_2026_12_19/report.json",
    )
    args = p.parse_args()
    report = json.loads(args.report.read_text())
    result = analyze(report)
    result["status"] = "archived_data_reanalysis_exploratory"
    result["official_test_arrays_read"] = False
    result["source_report"] = str(args.report.relative_to(ROOT))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "naive_pooled": result["naive_pooled"],
        "cluster_bootstrap": result["cluster_bootstrap"],
        "lodo_min": result["leave_one_dataset_out"]["min"],
        "lodo_max": result["leave_one_dataset_out"]["max"],
        "dominant": result["dominant_by_abs_net_gain"],
    }, indent=2))


if __name__ == "__main__":
    main()
