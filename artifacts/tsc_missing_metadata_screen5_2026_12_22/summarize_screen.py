#!/usr/bin/env python3
"""Summarize 1-seed screen blocks (TRAIN-only artifacts)."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="screen", choices=["screen", "dev"])
    args = p.parse_args()
    root = HERE / args.stage
    preflight = json.loads((root / "dataset_preflight.json").read_text()) if (root / "dataset_preflight.json").exists() else {}
    rows = []
    for fp in sorted((root / "features").glob("*.json")):
        d = json.loads(fp.read_text())
        if d.get("official_test_arrays_read") is not False:
            raise RuntimeError(f"bad official_test_arrays_read in {fp}")
        rs = d["rows"]
        issued = sum(1 for r in rs if r["labels"]["issued"])
        l3 = sum(1 for r in rs if r["labels"]["L3"])
        l4 = sum(1 for r in rs if r["labels"]["L4"])
        l5 = sum(1 for r in rs if r["labels"]["L5"])
        val = sum(m["val_accuracy"] for m in d["model_info"]) / len(d["model_info"])
        donor = sum(m["donor_accuracy"] for m in d["model_info"]) / len(d["model_info"])
        strong = (l3 >= 5 and l4 >= 3) or (l3 >= 8)
        by_class = defaultdict(lambda: {"n": 0, "issued": 0, "L3": 0, "L4": 0, "L5": 0})
        for r in rs:
            c = int(r["true_class"])
            by_class[c]["n"] += 1
            by_class[c]["issued"] += int(bool(r["labels"]["issued"]))
            by_class[c]["L3"] += int(bool(r["labels"]["L3"]))
            by_class[c]["L4"] += int(bool(r["labels"]["L4"]))
            by_class[c]["L5"] += int(bool(r["labels"]["L5"]))
        rows.append({
            "dataset": d["dataset"], "aeon_name": d["aeon_name"], "model": d["model"],
            "config": d["config_name"], "n": len(rs), "issued": issued,
            "L3": l3, "L4": l4, "L5": l5,
            "val_accuracy_mean": round(val, 4), "donor_accuracy_mean": round(donor, 4),
            "strong_by_rule": strong,
            "true_class_counts": dict(sorted(Counter(int(r["true_class"]) for r in rs).items())),
            "by_true_class": {str(k): dict(v) for k, v in sorted(by_class.items())},
            "T": d["T"], "C": d["C"], "n_train_official": d["n_train_official"],
            "class_counts_train": d["class_counts_train"],
            "official_test_arrays_read": d["official_test_arrays_read"],
            "loader_rejects_non_train": d["loader_rejects_non_train"],
        })
    out = {"stage": args.stage, "official_test_arrays_read": False,
           "preflight": preflight, "blocks": rows,
           "strong_blocks": [r for r in rows if r["strong_by_rule"]]}
    (HERE / f"{args.stage}_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        print(f"{r['dataset']:26s} {r['model']:22s} n={r['n']} issued={r['issued']} L3={r['L3']} L4={r['L4']} L5={r['L5']} val={r['val_accuracy_mean']:.3f} donor={r['donor_accuracy_mean']:.3f} strong={r['strong_by_rule']}")
        print("   by_true_class:", r["by_true_class"])
    print("strong blocks:", [f"{r['dataset']}:{r['model']}" for r in out["strong_blocks"]])


if __name__ == "__main__":
    main()
