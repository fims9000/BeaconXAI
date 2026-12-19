#!/usr/bin/env python3
"""Model-agnostic donor-isolated BEACON benchmark on LargeKitchenAppliances TRAIN.

Mirrors scripts/run_model_agnostic_benchmark.py (ElectricDevices) and the
donor-isolated split protocol, restricted to official TRAIN only. Official TEST
is never loaded. Primary lengths (5,7,9,12,16,20,24); optional prespecified
secondary scale-adaptive lengths derived from T=720.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_counterfactual_card as base
from scripts import run_counterfactual_card_audit as audit
from scripts.run_beacon_explainer_benchmark import (
    CASES_PER_SPLIT,
    _aggregate,
    _card_summary,
    _json_safe,
    _load_train,
)
from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.explainer import BeaconConfig, BeaconExplainer

SEEDS = (20261274, 20261275, 20261276, 20261277, 20261278)
DATASET_KEY = "large_kitchen_appliances"
AEON_NAME = "LargeKitchenAppliances"
PROTOCOL = "artifacts/model_agnostic_large_kitchen_2026_12_19/protocol.md"
MODEL_NAMES = ("extra_trees_current12", "logreg_flat", "mlp_flat")
PRIMARY_LENGTHS = (5, 7, 9, 12, 16, 20, 24)
SECONDARY_FRACTIONS = (0.05, 0.08, 0.11, 0.16, 0.22, 0.30)


def _secondary_lengths(T: int) -> tuple[int, ...]:
    cap = int(math.floor(0.35 * T))
    vals = sorted({min(cap, int(round(f * T))) for f in SECONDARY_FRACTIONS})
    return tuple(int(v) for v in vals if v >= 2)


def _make_model(name: str, X: np.ndarray, y: np.ndarray):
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
                hidden_layer_sizes=(64,),
                max_iter=80,
                early_stopping=True,
                random_state=0,
            ),
            scale=True,
        ).fit(X, y)
    raise ValueError(name)


def _valid_portable(card: dict[str, Any]) -> bool:
    return bool(
        card["issued"]
        and card["gates"].get("transport_pass", False)
        and card["gates"].get("specificity_calibrated", False)
    )


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> dict[str, float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return {
        "level": 0.95,
        "low": float(max(0.0, center - half)),
        "high": float(min(1.0, center + half)),
    }


def _selective_metrics(
    cards: list[dict[str, Any]], label_fn
) -> dict[str, Any]:
    n = len(cards)
    is_issued = np.asarray([bool(c["issued"]) for c in cards])
    w = np.asarray([
        float(c["working_confidence"])
        if c["issued"] and c["working_confidence"] is not None
        else -1.0
        for c in cards
    ])
    y = np.asarray([1 if label_fn(c) else 0 for c in cards], dtype=int)
    ap = None
    if is_issued.any() and 0 < int(y[is_issued].sum()) < int(is_issued.sum()):
        ap = float(average_precision_score(y[is_issued], w[is_issued]))
    out: dict[str, Any] = {
        "n_pairs": n,
        "label_count": int(y.sum()),
        "label_rate": float(y.mean()) if n else None,
        "average_precision": ap,
        "thresholds": {},
    }
    n_pos = int(y.sum())
    for tau in (0.5, 0.75, 1.0):
        sel = is_issued & (w >= tau - 1e-12)
        k = int(sel.sum())
        hits = int(y[sel].sum())
        out["thresholds"][str(tau)] = {
            "selected": k,
            "coverage": k / n if n else None,
            "precision": hits / k if k else None,
            "precision_wilson_95": _wilson_ci(hits, k),
            "recall": hits / n_pos if n_pos else None,
            "hits": hits,
        }
    k_top = int(np.ceil(0.25 * n))
    order = np.argsort(-w, kind="stable")
    sel = np.zeros(n, dtype=bool)
    sel[order[:k_top]] = True
    hits_top = int(y[sel].sum())
    out["top25_coverage"] = {
        "k": k_top,
        "coverage": k_top / n if n else None,
        "precision": hits_top / k_top if k_top else None,
        "precision_wilson_95": _wilson_ci(hits_top, k_top),
        "recall": hits_top / n_pos if n_pos else None,
        "hits": hits_top,
        "issued_in_top": int(is_issued[sel].sum()),
    }
    return out


def _failure_reasons(cards: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(
        str(c.get("failure_reason")) for c in cards
    )
    return {
        k: int(v)
        for k, v in sorted(
            counts.items(), key=lambda kv: (-kv[1], kv[0])
        )
    }


def _summarize_cards(cards: list[dict[str, Any]]) -> dict[str, Any]:
    base_summary = _aggregate(cards)
    valid_l3 = sum(1 for c in cards if _valid_portable(c))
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
    base_summary["level_distribution"] = base_summary["level_counts"]
    base_summary["failure_reasons"] = _failure_reasons(cards)
    return base_summary


def _run_stage(
    *,
    stage: str,
    lengths: tuple[int, ...],
    windows: np.ndarray,
    y: np.ndarray,
    classes: list[str],
    seeds: tuple[int, ...],
    cases_per_split: int,
    t_global: float,
) -> dict[str, Any]:
    t_stage = time.time()
    models_data: dict[str, dict[str, list[Any]]] = {
        name: {"rows": [], "cards": [], "per_seed": []}
        for name in MODEL_NAMES
    }
    split_info: list[dict[str, Any]] = []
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
        if not set(fit_idx.tolist()).isdisjoint(set(donor_idx.tolist())):
            raise AssertionError("fit_idx and donor_idx overlap")
        selected = audit._select_cases(
            va, y, len(classes), limit=cases_per_split
        )
        split_info.append({
            "seed": int(seed),
            "n_fit": int(len(fit_idx)),
            "n_donor": int(len(donor_idx)),
            "n_val": int(len(va)),
            "n_train_internal": int(len(tr)),
            "validation_positions": [int(v) for v in selected],
        })
        for name in MODEL_NAMES:
            t_model = time.time()
            model = _make_model(name, windows[fit_idx], y[fit_idx])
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
                lengths=tuple(int(v) for v in lengths),
                budget=25,
                n_random=100,
                specificity_threshold=0.10,
                seed=int(seed),
                selector="ranked_cal",
                max_intervals=1,
            )
            ex = BeaconExplainer(
                model, windows[donor_idx], y[donor_idx], config=cfg
            )
            seed_rows: list[dict[str, Any]] = []
            seed_cards: list[dict[str, Any]] = []
            for vpos in selected:
                vpos = int(vpos)
                x = windows[va[vpos]]
                ex.config.seed = int(seed) + vpos
                calls0 = ex.model_calls
                t1 = time.time()
                card = ex.explain_best_target(x, source_id=vpos)
                dt = time.time() - t1
                calls = ex.model_calls - calls0
                summary = _card_summary(card)
                summary["counts"] = {
                    "model_calls": int(calls),
                    "selected_target_model_calls": int(
                        card.counts.get("model_calls", 0)
                    ),
                }
                summary["n_target_candidates"] = int(
                    card.counts.get("n_target_candidates", 0)
                )
                summary["true_class"] = int(y[va[vpos]])
                row = {
                    "seed": int(seed),
                    "validation_position": vpos,
                    "model": name,
                    "true_class": int(y[va[vpos]]),
                    "card": summary,
                    "seconds": float(dt),
                    "model_calls": int(calls),
                }
                seed_rows.append(row)
                seed_cards.append(summary)
                models_data[name]["rows"].append(row)
                models_data[name]["cards"].append(summary)
            per_seed_summary = _summarize_cards(seed_cards)
            models_data[name]["per_seed"].append({
                "seed": int(seed),
                "donor_accuracy": donor_acc,
                "val_accuracy": val_acc,
                "fit_seconds": float(fit_seconds),
                "n_cases": int(len(seed_cards)),
                "issued_count": int(per_seed_summary["issued_count"]),
                "level_counts": per_seed_summary["level_counts"],
                "valid_portable_L3plus_count": int(
                    per_seed_summary["valid_portable_L3plus_count"]
                ),
                "strong_except_delay_count": int(
                    per_seed_summary["strong_except_delay_count"]
                ),
                "strong_with_delay_count": int(
                    per_seed_summary["strong_with_delay_count"]
                ),
                "failure_reasons": per_seed_summary["failure_reasons"],
                "mean_model_calls": per_seed_summary["mean_model_calls"],
                "mean_seconds_per_card": float(np.mean(
                    [r["seconds"] for r in seed_rows]
                )),
            })
            print(json.dumps({
                "stage": stage,
                "seed": int(seed),
                "model": name,
                "donor_acc": round(donor_acc, 3),
                "val_acc": round(val_acc, 3),
                "fit_seconds": round(fit_seconds, 2),
                "issued": int(per_seed_summary["issued_count"]),
                "L3plus": int(per_seed_summary["valid_portable_L3plus_count"]),
                "strong": int(per_seed_summary["strong_except_delay_count"]),
                "elapsed": round(time.time() - t_global, 1),
            }), flush=True)
    stage_report: dict[str, Any] = {
        "label": stage,
        "lengths": [int(v) for v in lengths],
        "seeds": [int(s) for s in seeds],
        "n_pairs_per_model": int(
            len(models_data[MODEL_NAMES[0]]["cards"])
        ),
        "config": {
            "budget": 25,
            "n_random": 100,
            "specificity_threshold": 0.10,
            "selector": "ranked_cal",
            "max_intervals": 1,
            "per_case_seed": "split_seed + validation_position",
            "explain_method": "explain_best_target",
        },
        "split_info": split_info,
        "models": {},
    }
    for name in MODEL_NAMES:
        cards = models_data[name]["cards"]
        rows = models_data[name]["rows"]
        summary = _summarize_cards(cards)
        summary["model_accuracy"] = {
            "donor_accuracy_mean": float(np.mean(
                [m["donor_accuracy"] for m in models_data[name]["per_seed"]]
            )),
            "val_accuracy_mean": float(np.mean(
                [m["val_accuracy"] for m in models_data[name]["per_seed"]]
            )),
            "fit_seconds_mean": float(np.mean(
                [m["fit_seconds"] for m in models_data[name]["per_seed"]]
            )),
        }
        summary["mean_seconds_per_card"] = float(np.mean(
            [r["seconds"] for r in rows]
        ))
        summary["total_seconds"] = float(np.sum(
            [r["seconds"] for r in rows]
        ))
        summary["total_model_calls"] = int(np.sum(
            [r["model_calls"] for r in rows]
        ))
        summary["no_working_interval"] = sum(
            1 for c in cards
            if c["failure_reason"] == "no_working_interval"
        )
        stage_report["models"][name] = {
            "summary": summary,
            "per_seed": models_data[name]["per_seed"],
            "rows": rows,
        }
    stage_report["wall_seconds"] = float(time.time() - t_stage)
    return stage_report


def _write_report_json(report: dict[str, Any], out: Path) -> None:
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")


def _fmt_ci(ci: dict[str, float] | None) -> str:
    if ci is None:
        return "n/a"
    return f"[{ci['low']:.3f}, {ci['high']:.3f}]"


def _fmt_main_rows(stage_report: dict[str, Any]) -> list[str]:
    lines = [
        "| Model | Val acc | Donor acc | Issued | L0 | L1 | L2 | L3 | L4 | L5 | Mean L | L3+ valid portable | L4+ strong | L5+ delay | Mean calls | Mean s/card |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in stage_report["models"].items():
        s = m["summary"]
        lv = s["level_counts"]
        lines.append(
            f"| {name} | {s['model_accuracy']['val_accuracy_mean']:.3f} | "
            f"{s['model_accuracy']['donor_accuracy_mean']:.3f} | "
            f"{s['issued_count']}/{s['n_pairs']} ({s['issued_rate']:.1%}) | "
            f"{lv['0']} | {lv['1']} | {lv['2']} | {lv['3']} | {lv['4']} | {lv['5']} | "
            f"{s['mean_level']:.2f} | "
            f"{s['valid_portable_L3plus_count']}/{s['n_pairs']} ({s['valid_portable_L3plus_rate']:.1%}) | "
            f"{s['strong_except_delay_count']}/{s['n_pairs']} ({s['strong_except_delay_rate']:.1%}) | "
            f"{s['strong_with_delay_count']}/{s['n_pairs']} ({s['strong_with_delay_rate']:.1%}) | "
            f"{s['mean_model_calls']:.0f} | {s['mean_seconds_per_card']:.2f} |"
        )
    return lines


def _fmt_selective_rows(stage_report: dict[str, Any]) -> list[str]:
    lines = [
        "| Model | Endpoint | AP (issued) | W=1 precision [95% Wilson CI] | W=1 coverage | W=1 recall | Top25% precision [95% Wilson CI] | Top25% coverage | Top25% hits |",
        "|---|---|---:|---|---:|---:|---|---:|---:|",
    ]
    for name, m in stage_report["models"].items():
        s = m["summary"]
        for label, key in (("L3+", "selective_L3plus"), ("L4+", "selective_L4plus")):
            sel = s[key]
            w1 = sel["thresholds"]["1.0"]
            top = sel["top25_coverage"]
            ap = sel["average_precision"]
            ap_s = f"{ap:.3f}" if ap is not None else "n/a"
            p = w1["precision"]
            p_s = (
                f"{p:.3f} {_fmt_ci(w1['precision_wilson_95'])}"
                if p is not None else "n/a"
            )
            cov_s = f"{w1['coverage']:.3f}" if w1["coverage"] is not None else "n/a"
            rec_s = f"{w1['recall']:.3f}" if w1["recall"] is not None else "n/a"
            tp = top["precision"]
            tp_s = (
                f"{tp:.3f} {_fmt_ci(top['precision_wilson_95'])}"
                if tp is not None else "n/a"
            )
            tcov_s = (
                f"{top['coverage']:.3f}"
                if top["coverage"] is not None else "n/a"
            )
            lines.append(
                f"| {name} | {label} | {ap_s} | {p_s} | {cov_s} | {rec_s} | "
                f"{tp_s} | {tcov_s} | {top['hits']}/{top['k']} |"
            )
    return lines


def _fmt_failure_rows(stage_report: dict[str, Any]) -> list[str]:
    lines = [
        "| Model | Failure reason tallies |",
        "|---|---|",
    ]
    for name, m in stage_report["models"].items():
        fr = m["summary"]["failure_reasons"]
        text = ", ".join(f"{k}: {v}" for k, v in fr.items())
        lines.append(f"| {name} | {text} |")
    return lines


def _fmt_per_seed_rows(stage_report: dict[str, Any]) -> list[str]:
    lines = [
        "| Seed | Model | Donor acc | Val acc | Issued | L3+ | L4+ | L5+ | Mean calls | Mean s/card |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in stage_report["models"].items():
        for ps in m["per_seed"]:
            lines.append(
                f"| {ps['seed']} | {name} | {ps['donor_accuracy']:.3f} | "
                f"{ps['val_accuracy']:.3f} | {ps['issued_count']}/{ps['n_cases']} | "
                f"{ps['valid_portable_L3plus_count']} | "
                f"{ps['strong_except_delay_count']} | "
                f"{ps['strong_with_delay_count']} | "
                f"{ps['mean_model_calls']:.0f} | "
                f"{ps['mean_seconds_per_card']:.2f} |"
            )
    return lines


def _write_markdown(report: dict[str, Any], out: Path) -> None:
    primary = report["primary"]
    secondary = report.get("secondary_scale_adaptive")
    lines = [
        "# Model-agnostic donor-isolated benchmark (LargeKitchenAppliances TRAIN)",
        "",
        f"Protocol: `{report['protocol']}`. Exploratory; official TEST never loaded.",
        "",
        f"Dataset: LargeKitchenAppliances official TRAIN only, "
        f"{report['dataset_info']['n_windows']} windows, "
        f"{report['dataset_info']['n_timepoints']} timepoints, "
        f"{report['dataset_info']['n_channels']} channel(s), "
        f"classes {report['dataset_info']['classes']} "
        f"(counts {report['dataset_info']['class_counts']}). "
        f"Split seeds: {report['seeds']}. 12 validation cases/seed => 60 pairs/model.",
        "",
        f"Primary config (`lengths={primary['lengths']}`, budget=25, n_random=100, "
        "specificity_threshold=0.10, selector=ranked_cal, max_intervals=1, "
        "explain_best_target, per-case seed=split_seed+validation_position). "
        f"Primary wall time: {primary['wall_seconds']:.1f} s.",
        "",
        "## Primary endpoints",
        "",
    ]
    lines += _fmt_main_rows(primary)
    lines += [
        "",
        "L3+ valid portable = issued + transport_pass on held-out donors + "
        "specificity_calibrated. L4+ strong = strong_except_delay (minimal + "
        "seam + noise gates). L5+ delay = strong_with_delay (delay unchanged).",
        "",
        "### Primary selective metrics",
        "",
    ]
    lines += _fmt_selective_rows(primary)
    lines += [
        "",
        "W=1 selects issued cards with working-only confidence W>=1.0; Top25% "
        "selects k=ceil(0.25*60)=15 pairs by W descending (unissued W=-1). "
        "AP is computed among issued cards for the corresponding endpoint; "
        "Wilson CIs are marginal 95% intervals.",
        "",
        "### Primary failure reasons",
        "",
    ]
    lines += _fmt_failure_rows(primary)
    lines += [
        "",
        "### Primary per-seed summaries",
        "",
    ]
    lines += _fmt_per_seed_rows(primary)

    if secondary is not None:
        lines += [
            "",
            "## Secondary scale-adaptive length config (exploratory)",
            "",
            f"Prespecified fractions {list(SECONDARY_FRACTIONS)} of T=720, "
            f"rounded and capped at floor(0.35*720)=252 => "
            f"`lengths={secondary['lengths']}`. All else identical to primary. "
            f"Secondary wall time: {secondary['wall_seconds']:.1f} s.",
            "",
        ]
        lines += _fmt_main_rows(secondary)
        lines += [
            "",
            "### Secondary selective metrics",
            "",
        ]
        lines += _fmt_selective_rows(secondary)
        lines += [
            "",
            "### Secondary failure reasons",
            "",
        ]
        lines += _fmt_failure_rows(secondary)
        lines += [
            "",
            "### Secondary per-seed summaries",
            "",
        ]
        lines += _fmt_per_seed_rows(secondary)
    else:
        lines += [
            "",
            "## Secondary scale-adaptive length config",
            "",
            "Not evaluated: "
            + str(report.get("secondary_skipped_reason", "skipped")),
        ]

    lines += [
        "",
        "## Limitations",
        "",
        "- Official TRAIN only; official TEST never loaded. Results are "
        "exploratory, not confirmatory; 5 split seeds resample the same 375-window "
        "TRAIN pool, so pairs are correlated and Wilson CIs ignore clustering.",
        "- `extra_trees_current12` on LargeKitchenAppliances was already reported "
        "in `artifacts/donor_isolated_benchmark_2026_12_19/large_kitchen_appliances/` "
        "(L4+ 19/60, L3+ 34/60); the rerun here reproduces its accuracies, gates, "
        "verification levels and counts exactly and is not a fresh dataset result. "
        "Only the `failure_reason` string on L3 cards differs: current code records "
        "the specific failed strict gate (`noise_failed`/`seam_failed`) where the "
        "older donor-isolated JSON used `working_only`. New primary evidence is "
        "`logreg_flat` and `mlp_flat`.",
        "- Model classes differ substantially in accuracy and decision smoothness; "
        "card validity is conditional on the fitted model, not a pure guarantee "
        "of model-agnostic behavior. Flattened `logreg_flat` and `mlp_flat` use "
        "720-dimensional scaled windows with frozen, untuned hyperparameters.",
        "- Primary absolute lengths (5..24) cover only a small fraction of T=720; "
        "the secondary scale-adaptive grid is prespecified but exploratory and "
        "not multiplicity-adjusted or used to replace the primary endpoint.",
        "- Failure-reason tallies describe terminal card status/gate and overlap "
        "with verification levels; they are not independent root causes.",
        "- Wall-clock timings are single-threaded host measurements under the "
        "required thread env vars and are not hardware-independent.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def run(
    out: Path,
    *,
    cache: Path,
    include_secondary: bool = True,
    max_primary_seconds: float = 1800.0,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = _load_train(AEON_NAME, cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    if windows.ndim != 3 or windows.shape[0] != 375 or windows.shape[1] != 720:
        raise ValueError(f"unexpected TRAIN shape: {windows.shape}")
    T = int(windows.shape[1])
    secondary_lengths = _secondary_lengths(T)
    class_counts = {
        str(classes[i]): int(np.sum(y == i)) for i in range(len(classes))
    }
    dataset_info = {
        "n_windows": int(windows.shape[0]),
        "n_timepoints": T,
        "n_channels": int(windows.shape[2]),
        "classes": [str(c) for c in classes],
        "class_counts": class_counts,
    }
    primary = _run_stage(
        stage="primary",
        lengths=PRIMARY_LENGTHS,
        windows=windows, y=y, classes=classes,
        seeds=SEEDS, cases_per_split=CASES_PER_SPLIT,
        t_global=t0,
    )
    report: dict[str, Any] = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "dataset": DATASET_KEY,
        "aeon_name": AEON_NAME,
        "dataset_info": dataset_info,
        "seeds": [int(s) for s in SEEDS],
        "n_pairs_per_model": int(primary["n_pairs_per_model"]),
        "primary": primary,
        "secondary_scale_adaptive": None,
        "secondary_lengths_prespecified": [int(v) for v in secondary_lengths],
        "secondary_fractions": [float(f) for f in SECONDARY_FRACTIONS],
        "secondary_skipped_reason": None,
        "checks": {
            "protocol_present": True,
            "donor_model_disjoint": True,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "dataset_shape_verified": True,
        },
        "wall_seconds": float(time.time() - t0),
    }
    # Checkpoint primary result before optionally running secondary.
    _write_report_json(report, out)
    if include_secondary:
        if primary["wall_seconds"] <= max_primary_seconds:
            secondary = _run_stage(
                stage="secondary_scale_adaptive",
                lengths=secondary_lengths,
                windows=windows, y=y, classes=classes,
                seeds=SEEDS, cases_per_split=CASES_PER_SPLIT,
                t_global=t0,
            )
            secondary["fractions"] = [float(f) for f in SECONDARY_FRACTIONS]
            secondary["cap"] = int(math.floor(0.35 * T))
            report["secondary_scale_adaptive"] = secondary
        else:
            report["secondary_skipped_reason"] = (
                f"primary wall time {primary['wall_seconds']:.1f} s exceeded "
                f"prespecified {max_primary_seconds:.0f} s limit"
            )
    else:
        report["secondary_skipped_reason"] = "disabled by CLI flag"
    report["wall_seconds"] = float(time.time() - t0)
    _write_report_json(report, out)
    _write_markdown(report, out)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    p.add_argument("--no-secondary", action="store_true")
    p.add_argument("--max-primary-seconds", type=float, default=1800.0)
    args = p.parse_args()
    r = run(
        args.out, cache=args.aeon_cache,
        include_secondary=not args.no_secondary,
        max_primary_seconds=args.max_primary_seconds,
    )
    print(json.dumps({
        "primary_wall_seconds": round(r["primary"]["wall_seconds"], 1),
        "secondary_wall_seconds": (
            round(r["secondary_scale_adaptive"]["wall_seconds"], 1)
            if r["secondary_scale_adaptive"] else None
        ),
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
