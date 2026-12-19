#!/usr/bin/env python3
"""Development benchmark for BeaconExplainer fixed-target vs all-target API."""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from aeon.datasets import load_classification
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_counterfactual_card_audit as audit
from beaconxai.explainer import BeaconConfig, BeaconExplainer

PROTOCOL = "artifacts/beacon_explainer_alltarget_protocol_2026-12-19.md"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
CASES_PER_SPLIT = 12


def _json_safe(v: Any) -> Any:
    return base._json_safe(v)


def _card_summary(card) -> dict[str, Any]:
    return {
        "predicted_class": card.predicted_class,
        "target_class": card.target_class,
        "issued": card.issued,
        "intervals": card.intervals,
        "verification_level": card.verification_level,
        "strong_except_delay": card.strong_except_delay,
        "strong_with_delay": card.strong_with_delay,
        "working_confidence": card.working_confidence,
        "failure_reason": card.failure_reason,
        "gates": card.gates,
        "target_probability_before": card.target_probability_before,
        "target_probability_after": card.target_probability_after,
        "counts": card.counts,
    }


def _aggregate(cards: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(cards)
    levels = [
        int(c["verification_level"])
        if c["issued"] or c["verification_level"] == 0 else 0
        for c in cards
    ]
    strong = [bool(c["strong_except_delay"]) for c in cards]
    delay = [bool(c["strong_with_delay"]) for c in cards]
    issued = [bool(c["issued"]) for c in cards]
    issued_cards = [c for c in cards if c["issued"]]
    sel = {}
    for tau in (0.5, 0.75, 1.0):
        selected = [
            c for c in issued_cards
            if float(c["working_confidence"] or 0.0) >= tau - 1e-12
        ]
        selected_cards = selected
        chosen = selected_cards
        strong_chosen = sum(bool(c["strong_except_delay"]) for c in chosen)
        total_strong = sum(strong)
        sel[str(tau)] = {
            "selected": len(chosen),
            "coverage": len(chosen) / n if n else None,
            "precision_strong": (
                strong_chosen / len(chosen) if chosen else None
            ),
            "recall_strong": (
                strong_chosen / total_strong if total_strong else None
            ),
        }
    ap = None
    if issued_cards:
        y = np.asarray([
            1 if c["strong_except_delay"] else 0 for c in issued_cards
        ])
        w = np.asarray([
            float(c["working_confidence"] or 0.0) for c in issued_cards
        ])
        if y.sum() > 0:
            ap = float(average_precision_score(y, w))
    return {
        "n_pairs": n,
        "issued_count": sum(issued),
        "issued_rate": sum(issued) / n if n else None,
        "level_counts": {
            str(k): sum(1 for v in levels if v == k) for k in range(6)
        },
        "mean_level": float(np.mean(levels)) if levels else None,
        "strong_except_delay_count": sum(strong),
        "strong_except_delay_rate": sum(strong) / n if n else None,
        "strong_with_delay_count": sum(delay),
        "strong_with_delay_rate": sum(delay) / n if n else None,
        "average_precision_strong": ap,
        "selective": sel,
        "mean_model_calls": float(np.mean([
            c["counts"].get("model_calls", 0) for c in cards
        ])) if cards else None,
    }


def _load_train(aeon_name: str, cache: Path) -> dict[str, Any]:
    if aeon_name == "ElectricDevices":
        d = pack._load_dataset("electric_devices", cache)
        return {
            "windows": d["windows"], "y": d["y"],
            "classes": d["classes"],
        }
    x_raw, y_raw = load_classification(
        name=aeon_name, split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    return {"windows": windows, "y": y, "classes": classes}


def run(
    out: Path,
    *,
    cache: Path,
    lengths: tuple[int, ...] = (5, 7, 9, 12, 16, 20, 24),
    dataset_key: str = "electric_devices",
    aeon_name: str = "ElectricDevices",
    protocol: str = PROTOCOL,
    seeds: tuple[int, ...] = SEEDS,
    cases_per_split: int = CASES_PER_SPLIT,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = _load_train(aeon_name, Path(cache))
    windows, y, classes = d["windows"], d["y"], d["classes"]
    rows = []
    fixed_cards_summary = []
    best_cards_summary = []
    for seed in seeds:
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        model = base.FeatureExtraTrees(300, base.SEED).fit(
            windows[tr], y[tr]
        )
        cfg = BeaconConfig(
            lengths=tuple(lengths),
            budget=25,
            n_random=100,
            specificity_threshold=0.10,
            seed=seed,
        )
        ex = BeaconExplainer(
            model, windows[tr], y[tr], config=cfg
        )
        selected = audit._select_cases(
            va, y, len(classes), limit=cases_per_split
        )
        for vpos in selected:
            vpos = int(vpos)
            x = windows[va[vpos]]
            ex.config.seed = seed + vpos
            t1 = time.time()
            calls_before_fixed = ex.model_calls
            fixed = ex.explain(x, source_id=vpos)
            t_fixed = time.time() - t1
            calls_fixed = ex.model_calls - calls_before_fixed
            ex.config.seed = seed + vpos
            t2 = time.time()
            calls_before_best = ex.model_calls
            best = ex.explain_best_target(x, source_id=vpos)
            t_best = time.time() - t2
            calls_best = ex.model_calls - calls_before_best
            fixed_summary = _card_summary(fixed)
            best_summary = _card_summary(best)
            fixed_summary["counts"] = {"model_calls": int(calls_fixed)}
            best_summary["counts"] = {
                "model_calls": int(calls_best),
                "selected_target_model_calls": int(
                    best.counts.get("model_calls", 0)
                ),
            }
            fixed_cards_summary.append(fixed_summary)
            best_cards_summary.append(best_summary)
            rows.append({
                "seed": seed,
                "validation_position": vpos,
                "fixed": fixed_summary,
                "best_target": best_summary,
                "seconds_fixed": t_fixed,
                "seconds_best_target": t_best,
            })
        print(json.dumps({
            "seed": seed, "elapsed": round(time.time() - t0, 1)
        }), flush=True)
    report = {
        "status": "complete_exploratory",
        "protocol": protocol,
        "official_test_arrays_read": False,
        "dataset": dataset_key,
        "aeon_name": aeon_name,
        "lengths": list(lengths),
        "seeds": list(seeds),
        "n_pairs": len(rows),
        "checks": {
            "protocol_present": True,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
        },
        "fixed_target": _aggregate(fixed_cards_summary),
        "best_target": _aggregate(best_cards_summary),
        "rows": rows,
        "wall_seconds": float(time.time() - t0),
    }
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/beacon_explainer_benchmark_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    p.add_argument(
        "--lengths", nargs="+", type=int,
        default=[5, 7, 9, 12, 16, 20, 24],
    )
    p.add_argument("--dataset", type=str, default="electric_devices")
    p.add_argument("--aeon-name", type=str, default="ElectricDevices")
    p.add_argument("--protocol", type=str, default=PROTOCOL)
    p.add_argument(
        "--seeds", nargs="+", type=int, default=list(SEEDS)
    )
    args = p.parse_args()
    r = run(
        args.out, cache=args.aeon_cache,
        lengths=tuple(args.lengths),
        dataset_key=args.dataset,
        aeon_name=args.aeon_name,
        protocol=args.protocol,
        seeds=tuple(args.seeds),
    )
    print(json.dumps({
        "n_pairs": r["n_pairs"],
        "fixed_target": r["fixed_target"],
        "best_target": r["best_target"],
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
