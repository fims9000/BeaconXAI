#!/usr/bin/env python3
"""Analyze 1-seed 12-card TRAIN screens (22 Dec 2026 search)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
DEFAULT_FEATURES = HERE / "screen" / "features"


def _wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"low": float(max(0.0, center - half)), "high": float(min(1.0, center + half))}


def _threshold_metrics(y, issued, w, tau: float):
    sel = issued & (w >= tau - 1e-12)
    k = int(sel.sum())
    hits = int(y[sel].sum())
    return {
        "tau": tau, "selected": k, "hits": hits,
        "coverage": k / len(y) if len(y) else None,
        "precision": hits / k if k else None,
        "precision_wilson_95": _wilson(hits, k),
        "recall": hits / int(y.sum()) if int(y.sum()) else None,
    }


def _top25(y, issued, w):
    n = len(y)
    k = int(math.ceil(0.25 * n))
    order = np.argsort(-w, kind="stable")
    sel = np.zeros(n, dtype=bool)
    sel[order[:min(k, n)]] = True
    hits = int(y[sel].sum())
    return {
        "k": k, "hits": hits,
        "coverage": k / n if n else None,
        "precision": hits / k if k else None,
        "precision_wilson_95": _wilson(hits, k),
        "issued_in_top": int(issued[sel].sum()),
    }


def _label_metrics(y, issued, w):
    ap = None
    if issued.any() and 0 < int(y[issued].sum()) < int(issued.sum()):
        ap = float(average_precision_score(y[issued], w[issued]))
    return {
        "label_count": int(y.sum()),
        "label_rate": float(y.mean()) if len(y) else None,
        "label_rate_wilson_95": _wilson(int(y.sum()), len(y)),
        "average_precision_among_issued": ap,
        "thresholds": {
            f"{tau:.2f}": _threshold_metrics(y, issued, w, tau)
            for tau in (0.5, 0.75, 1.0)
        },
        "top25_working_confidence": _top25(y, issued, w),
    }


def _decision_for_label(m: dict[str, Any], label: str) -> dict[str, Any]:
    lcount = int(m["label_count"])
    top25 = m["top25_working_confidence"]
    w1 = m["thresholds"]["1.00"]
    top_ok = (
        top25["precision"] is not None and top25["k"] >= 3
        and top25["precision"] >= (2 / 3) - 1e-12
    )
    w1_ok = (
        w1["precision"] is not None and w1["selected"] >= 3
        and w1["precision"] >= (2 / 3) - 1e-12
    )
    promising = bool(lcount >= 4 and (top_ok or w1_ok))
    near = bool(
        lcount >= 3 and (
            (top25["precision"] is not None and top25["k"] >= 2
             and top25["precision"] >= 0.80 - 1e-12)
            or (w1["precision"] is not None and w1["selected"] >= 2
                and w1["precision"] >= 0.80 - 1e-12)
        )
    )
    return {
        "label": label, "count": lcount,
        "promising": promising, "near_miss": near,
        "top25_ok": bool(top_ok), "W1_ok": bool(w1_ok),
    }


def analyze_payload(payload: dict[str, Any]) -> dict[str, Any]:
    rows = payload["rows"]
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], dtype=bool)
    l3 = np.asarray([int(r["labels"]["L3"]) for r in rows], dtype=int)
    l4 = np.asarray([int(r["labels"]["L4"]) for r in rows], dtype=int)
    l5 = np.asarray([int(r["labels"]["L5"]) for r in rows], dtype=int)
    w = np.asarray([
        float(r["baseline_W"]) if issued[i] else -1.0 for i, r in enumerate(rows)
    ], dtype=float)
    true_classes = np.asarray([int(r["true_class"]) for r in rows], dtype=int)

    per_class = {}
    for c in sorted(set(true_classes.tolist())):
        m = true_classes == c
        per_class[str(c)] = {
            "n": int(m.sum()),
            "issued": int(issued[m].sum()),
            "L3": int(l3[m].sum()),
            "L4": int(l4[m].sum()),
            "L5": int(l5[m].sum()),
        }
    failures: dict[str, int] = {}
    for r in rows:
        fr = str(r["labels"]["failure_reason"])
        failures[fr] = failures.get(fr, 0) + 1
    levels = {}
    for lv in range(6):
        levels[str(lv)] = int(sum(
            1 for r in rows
            if (int(r["labels"]["level"]) if r["labels"]["issued"] or int(r["labels"]["level"]) == 0 else 0) == lv
        ))
    model_info = payload.get("model_info", [])
    m3 = _label_metrics(l3, issued, w)
    m4 = _label_metrics(l4, issued, w)
    d3 = _decision_for_label(m3, "L3")
    d4 = _decision_for_label(m4, "L4")
    return {
        "block_key": payload["block_key"],
        "dataset": payload["dataset"],
        "aeon_name": payload["aeon_name"],
        "model": payload["model"],
        "config_name": payload["config_name"],
        "candidate_selection": payload.get("candidate_selection"),
        "target_selection": payload.get("target_selection"),
        "T": payload["T"],
        "C": payload.get("C"),
        "n_train_official": payload.get("n_train_official"),
        "classes": payload.get("classes"),
        "class_counts_train": payload.get("class_counts_train"),
        "seeds": payload.get("seeds"),
        "n_pairs": n,
        "n_cases_completed": n,
        "issued_count": int(issued.sum()),
        "issued_rate": float(issued.mean()) if n else None,
        "L3_count": int(l3.sum()),
        "L3_rate": float(l3.mean()) if n else None,
        "L3_wilson_95": _wilson(int(l3.sum()), n),
        "L4_count": int(l4.sum()),
        "L4_rate": float(l4.mean()) if n else None,
        "L4_wilson_95": _wilson(int(l4.sum()), n),
        "L5_count": int(l5.sum()),
        "L5_rate": float(l5.mean()) if n else None,
        "level_distribution": levels,
        "failure_reason_counts": failures,
        "per_class": per_class,
        "model_accuracy": {
            "val_accuracy_mean": float(np.mean([m["val_accuracy"] for m in model_info])) if model_info else None,
            "donor_accuracy_mean": float(np.mean([m["donor_accuracy"] for m in model_info])) if model_info else None,
            "fit_seconds_mean": float(np.mean([m["fit_seconds"] for m in model_info])) if model_info else None,
        },
        "mean_model_calls": float(np.mean([r["model_calls"] for r in rows])) if rows else None,
        "mean_seconds_per_card": float(np.mean([r["seconds"] for r in rows])) if rows else None,
        "wall_seconds": payload.get("wall_seconds"),
        "selective": {"L3": m3, "L4": m4},
        "decision": {
            "L3": d3, "L4": d4,
            "any_promising": bool(d3["promising"] or d4["promising"]),
            "any_near_miss": bool(d3["near_miss"] or d4["near_miss"]),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    p.add_argument("--out", type=Path, default=HERE / "screen_report.json")
    args = p.parse_args()
    files = sorted(Path(args.features_dir).glob("*.json"))
    if not files:
        raise SystemExit(f"no feature files in {args.features_dir}")
    blocks = {}
    compact = []
    for fp in files:
        payload = json.loads(fp.read_text())
        if payload.get("official_test_arrays_read") is not False:
            raise ValueError(f"bad official_test_arrays_read in {fp}")
        if payload.get("target_selection") != "working":
            raise ValueError(f"bad target_selection in {fp}")
        res = analyze_payload(payload)
        blocks[res["block_key"]] = res
        s3 = res["selective"]["L3"]
        s4 = res["selective"]["L4"]
        top3 = s3["top25_working_confidence"]
        top4 = s4["top25_working_confidence"]
        w1_3 = s3["thresholds"]["1.00"]
        w1_4 = s4["thresholds"]["1.00"]
        compact.append({
            "block_key": res["block_key"],
            "dataset": res["dataset"],
            "model": res["model"],
            "n": res["n_pairs"],
            "issued": res["issued_count"],
            "L3": res["L3_count"], "L4": res["L4_count"], "L5": res["L5_count"],
            "val_acc": res["model_accuracy"]["val_accuracy_mean"],
            "donor_acc": res["model_accuracy"]["donor_accuracy_mean"],
            "W1_L3": [w1_3["hits"], w1_3["selected"], w1_3["precision"]],
            "W1_L4": [w1_4["hits"], w1_4["selected"], w1_4["precision"]],
            "top25_L3": [top3["hits"], top3["k"], top3["precision"]],
            "top25_L4": [top4["hits"], top4["k"], top4["precision"]],
            "mean_calls": res["mean_model_calls"],
            "mean_s_per_card": res["mean_seconds_per_card"],
            "wall_seconds": res["wall_seconds"],
            "promising": res["decision"]["any_promising"],
            "near_miss": res["decision"]["any_near_miss"],
        })
        print(json.dumps(compact[-1]), flush=True)
    report = {
        "protocol": "artifacts/expanded_fresh_search_2026_12_22/protocol.md",
        "official_test_arrays_read": False,
        "target_selection": "working",
        "candidate_selection": "length_balanced",
        "n_blocks": len(blocks),
        "compact": compact,
        "blocks": blocks,
    }
    Path(args.out).write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(json.dumps({
        "wrote": str(Path(args.out).relative_to(HERE.parents[1])),
        "n_blocks": len(blocks),
        "promising_blocks": [c["block_key"] for c in compact if c["promising"]],
        "near_miss_blocks": [c["block_key"] for c in compact if c["near_miss"] and not c["promising"]],
    }, indent=2))


if __name__ == "__main__":
    main()
