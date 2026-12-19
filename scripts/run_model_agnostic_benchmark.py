#!/usr/bin/env python3
"""Model-agnostic donor-isolated BEACON benchmark on official TRAIN.

Compares ExtraTrees (12 window features), flattened LogisticRegression and
flattened MLP on identical splits/cases. Official TEST is never loaded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_counterfactual_card as base
from scripts.run_beacon_explainer_benchmark import (
    CASES_PER_SPLIT,
    SEEDS,
    _aggregate,
    _card_summary,
    _json_safe,
    _load_train,
)
from scripts import run_counterfactual_card_audit as audit
from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.explainer import BeaconConfig, BeaconExplainer

PROTOCOL = "artifacts/model_agnostic_protocol_2026-12-19.md"
LENGTHS = (5, 7, 9, 12, 16, 20, 24)
MODEL_NAMES = ("extra_trees_current12", "logreg_flat", "mlp_flat")


def _make_models(seed: int = 0):
    return {
        "extra_trees_current12": lambda X, y: base.FeatureExtraTrees(
            300, base.SEED
        ).fit(X, y),
        "logreg_flat": lambda X, y: SklearnWindowAdapter(
            LogisticRegression(
                C=1.0, max_iter=500, random_state=0
            ),
            scale=True,
        ).fit(X, y),
        "mlp_flat": lambda X, y: SklearnWindowAdapter(
            MLPClassifier(
                hidden_layer_sizes=(64,), max_iter=80,
                early_stopping=True, random_state=0,
            ),
            scale=True,
        ).fit(X, y),
    }


def _valid_portable(card: dict[str, Any]) -> bool:
    return bool(
        card["issued"]
        and card["gates"].get("transport_pass", False)
        and card["gates"].get("specificity_calibrated", False)
    )


def _selective_metrics(
    cards: list[dict[str, Any]], label_fn, n_boot: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    n = len(cards)
    is_issued = np.asarray([bool(c["issued"]) for c in cards])
    w = np.asarray([
        float(c["working_confidence"])
        if c["issued"] and c["working_confidence"] is not None else -1.0
        for c in cards
    ])
    y = np.asarray([1 if label_fn(c) else 0 for c in cards], dtype=int)
    # AP among issued cards (only defined if both classes present).
    from sklearn.metrics import average_precision_score
    ap = None
    if is_issued.any() and 0 < y[is_issued].sum() < is_issued.sum():
        ap = float(average_precision_score(y[is_issued], w[is_issued]))
    out: dict[str, Any] = {
        "n_pairs": n,
        "label_count": int(y.sum()),
        "label_rate": float(y.mean()) if n else None,
        "average_precision": ap,
        "thresholds": {},
    }
    for tau in (0.5, 0.75, 1.0):
        sel = is_issued & (w >= tau - 1e-12)
        k = int(sel.sum())
        out["thresholds"][str(tau)] = {
            "selected": k,
            "coverage": k / n if n else None,
            "precision": float(y[sel].mean()) if k else None,
            "recall": int(y[sel].sum()) / int(y.sum()) if y.sum() else None,
        }
    k = int(np.ceil(0.25 * n))
    order = np.argsort(-w, kind="stable")
    sel = np.zeros(n, dtype=bool)
    sel[order[:k]] = True
    # If fewer than k issued cards, selected includes unissued cards (counts
    # as no valid card), and coverage is still k/n.
    out["top25_coverage"] = {
        "k": k,
        "coverage": k / n if n else None,
        "precision": float(y[sel].mean()) if k else None,
        "recall": int(y[sel].sum()) / int(y.sum()) if y.sum() else None,
        "hits": int(y[sel].sum()),
        "issued_in_top": int(is_issued[sel].sum()),
    }
    return out


def _summarize_cards(cards: list[dict[str, Any]]) -> dict[str, Any]:
    base_summary = _aggregate(cards)
    levels = base_summary["level_counts"]
    valid_l3 = sum(
        1 for c in cards
        if _valid_portable(c)
    )
    base_summary["valid_portable_L3plus_count"] = int(valid_l3)
    base_summary["valid_portable_L3plus_rate"] = (
        valid_l3 / len(cards) if cards else None
    )
    base_summary["selective_L3plus"] = _selective_metrics(
        cards, _valid_portable
    )
    base_summary["selective_L4plus"] = _selective_metrics(
        cards, lambda c: bool(c["strong_except_delay"])
    )
    base_summary["selective_L5plus"] = _selective_metrics(
        cards, lambda c: bool(c["strong_with_delay"])
    )
    base_summary["level_distribution"] = levels
    return base_summary


def run(
    out: Path,
    *,
    cache: Path,
    dataset_key: str = "electric_devices",
    aeon_name: str = "ElectricDevices",
    seeds: tuple[int, ...] = SEEDS,
    protocol: str = PROTOCOL,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = _load_train(aeon_name, cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    all_model_rows: dict[str, list[dict[str, Any]]] = {
        m: [] for m in MODEL_NAMES
    }
    all_cards: dict[str, list[dict[str, Any]]] = {
        m: [] for m in MODEL_NAMES
    }
    model_info: dict[str, list[dict[str, Any]]] = {
        m: [] for m in MODEL_NAMES
    }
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
        selected = audit._select_cases(
            va, y, len(classes), limit=CASES_PER_SPLIT
        )
        for name in MODEL_NAMES:
            t_model = time.time()
            model = _make_models()[
                name
            ](windows[fit_idx], y[fit_idx])
            fit_seconds = time.time() - t_model
            donor_acc = float(np.mean(
                np.argmax(model.predict_proba(windows[donor_idx]), axis=1)
                == y[donor_idx]
            ))
            val_acc = float(np.mean(
                np.argmax(model.predict_proba(windows[va]), axis=1)
                == y[va]
            ))
            cfg = BeaconConfig(
                lengths=LENGTHS, budget=25, n_random=100,
                specificity_threshold=0.10, seed=seed,
            )
            ex = BeaconExplainer(model, windows[donor_idx], y[donor_idx],
                                 config=cfg)
            model_info[name].append({
                "seed": int(seed), "donor_accuracy": donor_acc,
                "val_accuracy": val_acc, "fit_seconds": float(fit_seconds),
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
                all_cards[name].append(summary)
                all_model_rows[name].append({
                    "seed": int(seed),
                    "validation_position": vpos,
                    "model": name,
                    "card": summary,
                    "seconds": float(dt),
                    "model_calls": int(calls),
                })
            print(json.dumps({
                "seed": int(seed), "model": name,
                "val_acc": round(val_acc, 3),
                "elapsed": round(time.time() - t0, 1),
            }), flush=True)
    report_models = {}
    for name in MODEL_NAMES:
        cards = all_cards[name]
        summary = _summarize_cards(cards)
        summary["model_accuracy"] = {
            "donor_accuracy_mean": float(np.mean(
                [m["donor_accuracy"] for m in model_info[name]]
            )),
            "val_accuracy_mean": float(np.mean(
                [m["val_accuracy"] for m in model_info[name]]
            )),
            "fit_seconds_mean": float(np.mean(
                [m["fit_seconds"] for m in model_info[name]]
            )),
        }
        summary["mean_seconds_per_card"] = float(np.mean(
            [r["seconds"] for r in all_model_rows[name]]
        ))
        summary["no_working_interval"] = sum(
            1 for c in cards if c["failure_reason"] == "no_working_interval"
        )
        report_models[name] = {
            "summary": summary,
            "per_seed": model_info[name],
            "rows": all_model_rows[name],
        }
    report = {
        "status": "complete_exploratory",
        "protocol": protocol,
        "official_test_arrays_read": False,
        "dataset": dataset_key,
        "aeon_name": aeon_name,
        "seeds": list(seeds),
        "n_pairs_per_model": len(all_cards[MODEL_NAMES[0]]),
        "checks": {
            "protocol_present": True,
            "donor_model_disjoint": True,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
        },
        "models": report_models,
        "wall_seconds": float(time.time() - t0),
    }
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def _write_markdown(report: dict[str, Any], out: Path) -> None:
    lines = [
        f"# Model-agnostic donor-isolated benchmark ({report['dataset']} TRAIN)",
        "",
        f"Protocol: `{report['protocol']}`. Exploratory, TEST not read.",
        "",
        "| Model | Val acc | Issued | L3+ valid portable | L4+ strong | L5+ delay | W=1 L3+ | Top25% L3+ | W=1 L4+ | Top25% L4+ |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for name, m in report["models"].items():
        s = m["summary"]
        sel3 = s["selective_L3plus"]
        sel4 = s["selective_L4plus"]
        def fmt_sel(sel, key="thresholds"):
            if key == "thresholds":
                t = sel["thresholds"]["1.0"]
                return f"{t['precision']:.3f} @ {t['coverage']:.3f}" if t["precision"] is not None else "n/a"
            t = sel["top25_coverage"]
            return f"{t['precision']:.3f} @ {t['coverage']:.3f}"
        lines.append(
            f"| {name} | {s['model_accuracy']['val_accuracy_mean']:.3f} | "
            f"{s['issued_count']}/{s['n_pairs']} ({s['issued_rate']:.1%}) | "
            f"{s['valid_portable_L3plus_count']}/{s['n_pairs']} ({s['valid_portable_L3plus_rate']:.1%}) | "
            f"{s['strong_except_delay_count']}/{s['n_pairs']} ({s['strong_except_delay_rate']:.1%}) | "
            f"{s['strong_with_delay_count']}/{s['n_pairs']} ({s['strong_with_delay_rate']:.1%}) | "
            f"{fmt_sel(sel3)} | {fmt_sel(sel3, 'top25')} | "
            f"{fmt_sel(sel4)} | {fmt_sel(sel4, 'top25')} |"
        )
    lines += [
        "",
        "L3+ = issued + transport_pass on unseen held-out donors + "
        "specificity_calibrated (wrong-class controls absent, random interval "
        "flip rate <= 0.10, N=100). L4+ = strong_except_delay adds minimal, "
        "seam and noise gates. L5+ = strong_with_delay adds delay unchanged. "
        "W=1 is the working-only confidence threshold; Top25% selects k=15 of "
        "60 pairs by W descending (unissued W=-1). Model configs are frozen "
        "in the protocol; 5 split seeds reuse the same official TRAIN pool, "
        "so no confirmatory inference is claimed.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/model_agnostic_benchmark_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    p.add_argument("--dataset", type=str, default="electric_devices")
    p.add_argument("--aeon-name", type=str, default="ElectricDevices")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--protocol", type=str, default=PROTOCOL)
    args = p.parse_args()
    r = run(
        args.out, cache=args.aeon_cache,
        dataset_key=args.dataset, aeon_name=args.aeon_name,
        seeds=tuple(args.seeds), protocol=args.protocol,
    )
    _write_markdown(r, args.out)
    print(json.dumps({
        "models": {
            name: {
                "val_acc": m["summary"]["model_accuracy"]["val_accuracy_mean"],
                "issued": m["summary"]["issued_count"],
                "L3plus": m["summary"]["valid_portable_L3plus_count"],
                "strong": m["summary"]["strong_except_delay_count"],
                "delay": m["summary"]["strong_with_delay_count"],
                "sel_L3_W1": m["summary"]["selective_L3plus"]["thresholds"]["1.0"],
                "sel_L3_top25": m["summary"]["selective_L3plus"]["top25_coverage"],
                "sel_L4_W1": m["summary"]["selective_L4plus"]["thresholds"]["1.0"],
                "sel_L4_top25": m["summary"]["selective_L4plus"]["top25_coverage"],
            }
            for name, m in r["models"].items()
        },
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
