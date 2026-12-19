#!/usr/bin/env python3
"""Exploratory BEACON config search on weak T=720 multiclass official TRAIN.

Official TRAIN only; aeon split="test" is never requested. New files live only
under artifacts/weak_t720_exploration_2026_12_19/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts import build_counterfactual_card as base
from scripts import run_counterfactual_card_audit as audit
from scripts.run_beacon_explainer_benchmark import (
    CASES_PER_SPLIT,
    _card_summary,
    _json_safe,
    _load_train,
)
from scripts.run_model_agnostic_benchmark import (
    _summarize_cards,
    _valid_portable,
)
from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.explainer import BeaconConfig, BeaconExplainer

PROTOCOL = "artifacts/weak_t720_exploration_2026_12_19/protocol.md"
DEFAULT_OUT = Path("artifacts/weak_t720_exploration_2026_12_19")
DEFAULT_CACHE = Path("/tmp/opencode/aeon_cache")

SHORT7 = (5, 7, 9, 12, 16, 20, 24)
FRACTIONS = (0.05, 0.08, 0.11, 0.16, 0.22, 0.30)
GRID_5_24 = tuple(range(5, 25, 2))

DATASET_NAMES = {
    "refrigeration_devices": "RefrigerationDevices",
    "screen_type": "ScreenType",
    "large_kitchen_appliances": "LargeKitchenAppliances",
}
DEFAULT_SEEDS = {
    "refrigeration_devices": tuple(range(20261259, 20261264)),
    "screen_type": tuple(range(20261284, 20261289)),
    "large_kitchen_appliances": tuple(range(20261274, 20261279)),
}
MODEL_NAMES = ("extra_trees_current12", "logreg_flat", "mlp_flat")


def adaptive_lengths(
    T: int,
    fractions: tuple[float, ...],
    *,
    include_short: bool = False,
    short: tuple[int, ...] = SHORT7,
    max_changed_fraction: float = 0.35,
) -> tuple[int, ...]:
    """Scale interval lengths to T, optionally unioned with short lengths."""
    cap = max(2, int(max_changed_fraction * int(T)))
    vals: list[int] = []
    if include_short:
        vals.extend(int(v) for v in short)
    for f in fractions:
        L = int(round(float(f) * int(T)))
        L = max(2, min(cap, L))
        vals.append(L)
    return tuple(sorted(set(vals)))


def build_configs(T: int) -> dict[str, dict[str, Any]]:
    adp = adaptive_lengths(T, FRACTIONS)
    mixed = adaptive_lengths(T, FRACTIONS, include_short=True)
    grid_mixed = adaptive_lengths(
        T, FRACTIONS, include_short=True, short=GRID_5_24
    )
    return {
        "short7_b25": {
            "lengths": SHORT7, "budget": 25, "max_intervals": 1,
            "beam_width": 15,
        },
        "adaptive6_b25": {
            "lengths": adp, "budget": 25, "max_intervals": 1,
            "beam_width": 15,
        },
        "mixed_b25": {
            "lengths": mixed, "budget": 25, "max_intervals": 1,
            "beam_width": 15,
        },
        "grid_mixed_b25": {
            "lengths": grid_mixed, "budget": 25, "max_intervals": 1,
            "beam_width": 15,
        },
        "mixed_mi2_b25": {
            "lengths": mixed, "budget": 25, "max_intervals": 2,
            "beam_width": 15,
        },
        "mixed_b50": {
            "lengths": mixed, "budget": 50, "max_intervals": 1,
            "beam_width": 15,
        },
        "adaptive6_b50": {
            "lengths": adp, "budget": 50, "max_intervals": 1,
            "beam_width": 15,
        },
    }


def make_model(name: str, X: np.ndarray, y: np.ndarray):
    if name == "extra_trees_current12":
        return base.FeatureExtraTrees(300, base.SEED).fit(X, y)
    if name == "logreg_flat":
        return SklearnWindowAdapter(
            LogisticRegression(C=1.0, max_iter=500, random_state=0),
            scale=True,
        ).fit(X, y)
    if name == "mlp_flat":
        return SklearnWindowAdapter(
            MLPClassifier(
                hidden_layer_sizes=(64,), max_iter=80,
                early_stopping=True, random_state=0,
            ),
            scale=True,
        ).fit(X, y)
    raise ValueError(f"unknown model {name}")


def _failure_counts(cards: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(
        str(c["failure_reason"]) for c in cards
    ).items()))


def _block_summary(
    cards: list[dict[str, Any]], rows: list[dict[str, Any]],
    model_info: list[dict[str, Any]],
) -> dict[str, Any]:
    summary = _summarize_cards(cards)
    summary["model_accuracy"] = {
        "donor_accuracy_mean": float(np.mean(
            [m["donor_accuracy"] for m in model_info]
        )),
        "val_accuracy_mean": float(np.mean(
            [m["val_accuracy"] for m in model_info]
        )),
        "fit_seconds_mean": float(np.mean(
            [m["fit_seconds"] for m in model_info]
        )),
    }
    summary["failure_reason_counts"] = _failure_counts(cards)
    summary["no_working_interval"] = int(sum(
        1 for c in cards if c["failure_reason"] == "no_working_interval"
    ))
    summary["mean_seconds_per_card"] = float(np.mean(
        [r["seconds"] for r in rows]
    )) if rows else None
    summary["mean_model_calls"] = float(np.mean(
        [r["model_calls"] for r in rows]
    )) if rows else None
    return summary


def load_report(out: Path) -> dict[str, Any]:
    p = out / "report.json"
    if p.exists():
        return json.loads(p.read_text())
    return {
        "status": "running_exploratory",
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "checks": {
            "protocol_present": True,
            "donor_model_disjoint": True,
            "donor_bank_excludes_model_fit": True,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
        },
        "datasets": {},
    }


def save_report(report: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")


def run_block(
    *,
    dataset_key: str,
    aeon_name: str,
    cache: Path,
    model_name: str,
    config_name: str,
    configs: dict[str, dict[str, Any]],
    seeds: tuple[int, ...],
    cases_per_split: int = CASES_PER_SPLIT,
    windows=None,
    y=None,
    classes=None,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    if windows is None:
        d = _load_train(aeon_name, cache)
        windows, y, classes = d["windows"], d["y"], d["classes"]
    c = configs[config_name]
    cards_summary: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    model_info: list[dict[str, Any]] = []
    for seed in seeds:
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        fit_idx, donor_idx = train_test_split(
            tr, test_size=0.30, stratify=y[tr], random_state=seed + 1
        )
        fit_idx = np.sort(fit_idx.astype(int))
        donor_idx = np.sort(donor_idx.astype(int))
        t_fit = time.time()
        model = make_model(model_name, windows[fit_idx], y[fit_idx])
        fit_seconds = time.time() - t_fit
        donor_pred = np.argmax(
            model.predict_proba(windows[donor_idx]), axis=1
        )
        va_pred = np.argmax(model.predict_proba(windows[va]), axis=1)
        cfg = BeaconConfig(
            lengths=tuple(int(L) for L in c["lengths"]),
            budget=int(c["budget"]), n_random=100,
            specificity_threshold=0.10, seed=seed,
            max_intervals=int(c["max_intervals"]),
            beam_width=int(c["beam_width"]),
        )
        ex = BeaconExplainer(
            model, windows[donor_idx], y[donor_idx], config=cfg
        )
        selected = audit._select_cases(
            va, y, len(classes), limit=cases_per_split
        )
        model_info.append({
            "seed": int(seed),
            "n_fit": int(len(fit_idx)),
            "n_donor": int(len(donor_idx)),
            "n_val": int(len(va)),
            "donor_accuracy": float(np.mean(donor_pred == y[donor_idx])),
            "val_accuracy": float(np.mean(va_pred == y[va])),
            "fit_seconds": float(fit_seconds),
        })
        for vpos in selected:
            vpos = int(vpos)
            ex.config.seed = seed + vpos
            calls0 = ex.model_calls
            t1 = time.time()
            card = ex.explain_best_target(
                windows[va[vpos]], source_id=vpos
            )
            dt = time.time() - t1
            calls = ex.model_calls - calls0
            summary = _card_summary(card)
            summary["counts"] = {
                "model_calls": int(calls),
                "selected_target_model_calls": int(
                    card.counts.get("model_calls", 0)
                ),
            }
            summary["true_class"] = int(y[va[vpos]])
            cards_summary.append(summary)
            rows.append({
                "seed": int(seed),
                "validation_position": vpos,
                "true_class": int(y[va[vpos]]),
                "card": summary,
                "seconds": float(dt),
                "model_calls": int(calls),
            })
        print(json.dumps({
            "dataset": dataset_key, "model": model_name,
            "config": config_name, "seed": int(seed),
            "val_acc": round(model_info[-1]["val_accuracy"], 3),
            "elapsed": round(time.time() - t0, 1),
        }), flush=True)
    summary = _block_summary(cards_summary, rows, model_info)
    return {
        "dataset": dataset_key,
        "aeon_name": aeon_name,
        "model": model_name,
        "config_name": config_name,
        "config": {
            "lengths": [int(v) for v in c["lengths"]],
            "budget": int(c["budget"]),
            "max_intervals": int(c["max_intervals"]),
            "beam_width": int(c["beam_width"]),
            "n_random": 100,
            "specificity_threshold": 0.10,
            "selector": "ranked_cal",
            "max_changed_fraction": 0.35,
        },
        "seeds": [int(s) for s in seeds],
        "n_pairs": len(rows),
        "summary": summary,
        "per_seed": model_info,
        "rows": rows,
        "wall_seconds": float(time.time() - t0),
    }


def run(
    out: Path, cache: Path, *,
    datasets: list[str],
    models: list[str],
    config_names: list[str],
    seeds_override: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    report = load_report(out)
    for ds in datasets:
        aeon_name = DATASET_NAMES[ds]
        d = _load_train(aeon_name, Path(cache))
        windows, y, classes = d["windows"], d["y"], d["classes"]
        T = int(windows.shape[1])
        configs = build_configs(T)
        for cn in config_names:
            if cn not in configs:
                raise ValueError(f"unknown config {cn}")
        seeds = (
            tuple(int(s) for s in seeds_override)
            if seeds_override else DEFAULT_SEEDS[ds]
        )
        ds_entry = report["datasets"].setdefault(ds, {
            "aeon_name": aeon_name,
            "T": T,
            "n_train_official": int(len(y)),
            "classes": list(map(str, classes)),
            "runs": {},
        })
        for model_name in models:
            for cn in config_names:
                run_key = (
                    f"{cn}__{model_name}__"
                    + "_".join(str(s) for s in seeds)
                )
                block = run_block(
                    dataset_key=ds, aeon_name=aeon_name, cache=cache,
                    model_name=model_name, config_name=cn,
                    configs=configs, seeds=seeds,
                    windows=windows, y=y, classes=classes,
                )
                ds_entry["runs"][run_key] = block
                save_report(report, out)
                s = block["summary"]
                print(json.dumps({
                    "DONE": run_key, "dataset": ds,
                    "issued": s["issued_count"],
                    "L3plus": s["valid_portable_L3plus_count"],
                    "L4plus": s["strong_except_delay_count"],
                    "L5plus": s["strong_with_delay_count"],
                    "wall_seconds": round(time.time() - t0, 1),
                }), flush=True)
    report["wall_seconds"] = float(time.time() - t0)
    report["status"] = "complete_exploratory"
    save_report(report, out)
    return report


def write_markdown(report: dict[str, Any], out: Path) -> None:
    lines = [
        "# Weak T=720 TRAIN exploration (RefrigerationDevices, ScreenType, LargeKitchenAppliances)",
        "",
        f"Protocol: `{PROTOCOL}`. Exploratory; official TRAIN only, official TEST never loaded.",
        "",
    ]
    for ds, ds_entry in report["datasets"].items():
        lines += [
            f"## {ds} (T={ds_entry['T']}, n={ds_entry['n_train_official']})",
            "",
            "| Config | Model | Seeds | Val acc | Issued | L3+ | L4+ | L5+ | W=1 L3+ | Top25% L3+ | W=1 L4+ | Top25% L4+ | AP L4+ | no_working | calls/card | s/card |",
            "|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|",
        ]
        for run_key, b in ds_entry["runs"].items():
            s = b["summary"]
            sel3 = s["selective_L3plus"]
            sel4 = s["selective_L4plus"]

            def fmt(sel, top=False):
                if top:
                    t = sel["top25_coverage"]
                    return (
                        f"{t['precision']:.3f} @ {t['coverage']:.3f}"
                        if t["precision"] is not None else "n/a"
                    )
                t = sel["thresholds"]["1.0"]
                return (
                    f"{t['precision']:.3f} @ {t['coverage']:.3f}"
                    if t["precision"] is not None else "n/a"
                )

            n = s["n_pairs"]
            lines.append(
                f"| {b['config_name']} | {b['model']} | {len(b['seeds'])} | "
                f"{s['model_accuracy']['val_accuracy_mean']:.3f} | "
                f"{s['issued_count']}/{n} ({s['issued_rate']:.1%}) | "
                f"{s['valid_portable_L3plus_count']}/{n} ({s['valid_portable_L3plus_rate']:.1%}) | "
                f"{s['strong_except_delay_count']}/{n} ({s['strong_except_delay_rate']:.1%}) | "
                f"{s['strong_with_delay_count']}/{n} ({s['strong_with_delay_rate']:.1%}) | "
                f"{fmt(sel3)} | {fmt(sel3, True)} | "
                f"{fmt(sel4)} | {fmt(sel4, True)} | "
                f"{s['average_precision_strong'] if s['average_precision_strong'] is not None else 'n/a'} | "
                f"{s['no_working_interval']}/{n} | "
                f"{s['mean_model_calls']:.0f} | "
                f"{s['mean_seconds_per_card']:.2f} |"
            )
        lines.append("")
        # Failure reasons per run (compact).
        for run_key, b in ds_entry["runs"].items():
            lines.append(
                f"- {b['config_name']} / {b['model']} ({len(b['seeds'])} seeds): "
                + ", ".join(
                    f"{k}={v}"
                    for k, v in b["summary"]["failure_reason_counts"].items()
                )
            )
        lines.append("")
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--aeon-cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument(
        "--datasets", nargs="+",
        default=["refrigeration_devices", "screen_type"],
    )
    p.add_argument(
        "--models", nargs="+", default=list(MODEL_NAMES),
    )
    p.add_argument(
        "--configs", nargs="+",
        default=["short7_b25", "adaptive6_b25", "mixed_b25",
                 "grid_mixed_b25"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--markdown-only", action="store_true")
    args = p.parse_args()
    if args.markdown_only:
        report = load_report(args.out)
    else:
        report = run(
            args.out, args.aeon_cache,
            datasets=args.datasets, models=args.models,
            config_names=args.configs,
            seeds_override=(
                tuple(args.seeds) if args.seeds else None
            ),
        )
    write_markdown(report, args.out)
    print(json.dumps({
        "out": str(args.out),
        "datasets": list(report["datasets"].keys()),
        "runs": sum(len(v["runs"]) for v in report["datasets"].values()),
    }, indent=2))


if __name__ == "__main__":
    main()
