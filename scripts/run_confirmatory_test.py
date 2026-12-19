#!/usr/bin/env python3
"""One-shot confirmatory ElectricDevices official TEST protocol.

Protocol: artifacts/confirmatory_electric_devices_test_protocol_2026-12-19.md
Official TEST is loaded once here after protocol freeze; do not rerun for
exploratory tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_counterfactual_card as base
from scripts.run_beacon_explainer_benchmark import (
    _aggregate,
    _card_summary,
    _json_safe,
    _load_train,
)
from scripts.run_model_agnostic_benchmark import _valid_portable
from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.explainer import BeaconConfig, BeaconExplainer

PROTOCOL = "artifacts/confirmatory_electric_devices_test_protocol_2026-12-19.md"
TRAIN_SPLIT_SEED = 20261219
DONOR_SPLIT_SEED = 20261220
CASE_SEED = 20261219
CASES_PER_CLASS = 20
N_TEST_CASES = 140
LENGTHS = (5, 7, 9, 12, 16, 20, 24)
PRIMARY_MODEL = "mlp_flat"
SECONDARY_MODELS = ("logreg_flat", "extra_trees_current12")


def _load_official_test(aeon_name: str, cache: Path, classes: list[str]):
    from aeon.datasets import load_classification

    x_raw, y_raw = load_classification(
        name=aeon_name, split="test", extract_path=str(cache)
    )
    X = np.asarray(x_raw, dtype=float).transpose(0, 2, 1)
    labels = [str(v) for v in y_raw.tolist()]
    mapping = {label: i for i, label in enumerate(classes)}
    if any(label not in mapping for label in set(labels)):
        raise ValueError("official TEST contains labels unseen in TRAIN")
    y = np.asarray([mapping[label] for label in labels], dtype=int)
    return np.ascontiguousarray(X), y


def _select_test_cases(
    y_test: np.ndarray, *, n_classes: int,
    per_class: int = CASES_PER_CLASS, seed: int = CASE_SEED,
) -> np.ndarray:
    chosen = []
    for c in range(n_classes):
        ids = np.flatnonzero(y_test == c)
        if len(ids) < per_class:
            raise ValueError(f"class {c} has fewer than {per_class} TEST windows")
        rng = np.random.default_rng(seed + c)
        pick = np.sort(rng.choice(ids, size=per_class, replace=False))
        chosen.extend(int(i) for i in pick)
    return np.asarray(chosen, dtype=int)


def _wilson(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


def _selective(cards: list[dict[str, Any]], label_fn) -> dict[str, Any]:
    n = len(cards)
    issued = np.asarray([bool(c["issued"]) for c in cards])
    w = np.asarray([
        float(c["working_confidence"])
        if c["issued"] and c["working_confidence"] is not None else -1.0
        for c in cards
    ])
    y = np.asarray([1 if label_fn(c) else 0 for c in cards], dtype=int)
    ap = None
    if issued.any() and 0 < y[issued].sum() < issued.sum():
        ap = float(average_precision_score(y[issued], w[issued]))
    out: dict[str, Any] = {
        "label_count": int(y.sum()),
        "label_rate": float(y.mean()) if n else None,
        "average_precision_issued": ap,
        "thresholds": {},
    }
    for tau in (0.5, 0.75, 1.0):
        sel = issued & (w >= tau - 1e-12)
        k = int(sel.sum())
        hits = int(y[sel].sum())
        out["thresholds"][str(tau)] = {
            "selected": k,
            "coverage": k / n if n else None,
            "hits": hits,
            "precision": hits / k if k else None,
            "precision_wilson95": _wilson(hits, k),
            "recall": hits / int(y.sum()) if y.sum() else None,
        }
    k = int(np.ceil(0.25 * n))
    order = np.argsort(-w, kind="stable")
    sel = np.zeros(n, dtype=bool)
    sel[order[:k]] = True
    hits = int(y[sel].sum())
    out["top25_coverage"] = {
        "k": k, "coverage": k / n if n else None, "hits": hits,
        "precision": hits / k if k else None,
        "recall": hits / int(y.sum()) if y.sum() else None,
        "issued_in_top": int(issued[sel].sum()),
        "precision_wilson95": _wilson(hits, k),
    }
    return out


def _evaluate_model(
    name: str,
    model,
    X_donor: np.ndarray,
    y_donor: np.ndarray,
    X_cases: np.ndarray,
    y_cases: np.ndarray,
    case_indices: np.ndarray,
    *,
    seed_base: int,
) -> dict[str, Any]:
    cfg = BeaconConfig(
        lengths=LENGTHS, budget=25, n_random=100,
        specificity_threshold=0.10, selector="ranked_cal",
        max_intervals=1, seed=seed_base,
    )
    ex = BeaconExplainer(model, X_donor, y_donor, config=cfg)
    rows = []
    cards = []
    t0 = time.time()
    for ci in range(len(X_cases)):
        seed = seed_base + ci
        ex.config.seed = seed
        calls0 = ex.model_calls
        t1 = time.time()
        card = ex.explain_best_target(X_cases[ci], source_id=ci)
        seconds = time.time() - t1
        calls = ex.model_calls - calls0
        summary = _card_summary(card)
        summary["counts"] = {
            "model_calls": int(calls),
            "selected_target_model_calls": int(card.counts.get("model_calls", 0)),
        }
        summary["case_index"] = int(ci)
        summary["official_test_index"] = int(case_indices[ci])
        summary["true_class"] = int(y_cases[ci])
        cards.append(summary)
        rows.append({
            "case_index": int(ci),
            "official_test_index": int(case_indices[ci]),
            "true_class": int(y_cases[ci]),
            "predicted_class": int(summary["predicted_class"]),
            "target_class": int(summary["target_class"]),
            "issued": bool(summary["issued"]),
            "verification_level": int(summary["verification_level"]),
            "strong_except_delay": bool(summary["strong_except_delay"]),
            "strong_with_delay": bool(summary["strong_with_delay"]),
            "working_confidence": summary["working_confidence"],
            "failure_reason": summary["failure_reason"],
            "intervals": summary["intervals"],
            "gates": summary["gates"],
            "model_calls": int(calls),
            "seconds": float(seconds),
        })
    base_summary = _aggregate(cards)
    n = len(cards)
    l3_hits = sum(1 for c in cards if _valid_portable(c))
    l4_hits = sum(1 for c in cards if c["strong_except_delay"])
    l5_hits = sum(1 for c in cards if c["strong_with_delay"])
    p_l3 = binomtest(l3_hits, n, 0.20, alternative="greater")
    p_l4 = binomtest(l4_hits, n, 0.20, alternative="greater")
    per_class = {}
    for cls in sorted(set(int(v) for v in y_cases)):
        mask = [i for i in range(n) if int(y_cases[i]) == cls]
        cc = [cards[i] for i in mask]
        per_class[str(cls)] = {
            "n": len(cc),
            "issued": int(sum(c["issued"] for c in cc)),
            "L3plus": int(sum(_valid_portable(c) for c in cc)),
            "L4plus": int(sum(c["strong_except_delay"] for c in cc)),
            "L5plus": int(sum(c["strong_with_delay"] for c in cc)),
            "refusals": int(sum(not c["issued"] for c in cc)),
        }
    accuracy = None  # filled by caller if model evaluated on X_cases
    out = {
        "model": name,
        "n_test_cases": n,
        "accuracy_on_test_cases": accuracy,
        "summary": {
            **base_summary,
            "valid_portable_L3plus_count": int(l3_hits),
            "valid_portable_L3plus_rate": l3_hits / n,
            "valid_portable_L3plus_wilson95": _wilson(l3_hits, n),
            "valid_portable_L3plus_binom_p_gt_020": float(p_l3.pvalue),
            "strong_except_delay_wilson95": _wilson(l4_hits, n),
            "strong_except_delay_binom_p_gt_020": float(p_l4.pvalue),
            "strong_with_delay_wilson95": _wilson(l5_hits, n),
            "selective_L3plus": _selective(cards, _valid_portable),
            "selective_L4plus": _selective(cards, lambda c: bool(c["strong_except_delay"])),
            "selective_L5plus": _selective(cards, lambda c: bool(c["strong_with_delay"])),
            "per_class": per_class,
            "no_working_interval": int(sum(
                c["failure_reason"] == "no_working_interval" for c in cards
            )),
        },
        "mean_seconds_per_card": float(np.mean([r["seconds"] for r in rows])),
        "mean_model_calls": float(np.mean([r["model_calls"] for r in rows])),
        "rows": rows,
        "wall_seconds": float(time.time() - t0),
    }
    return out


def run(out: Path, *, cache: Path) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t_start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / PROTOCOL
    if not protocol_path.exists():
        raise FileNotFoundError(PROTOCOL)
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    d = _load_train("ElectricDevices", cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    # Frozen official TRAIN internal splits.
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=0.30, stratify=y, random_state=TRAIN_SPLIT_SEED
    )
    tr = np.sort(tr.astype(int))
    va = np.sort(va.astype(int))
    fit_idx, donor_idx = train_test_split(
        tr, test_size=0.30, stratify=y[tr], random_state=DONOR_SPLIT_SEED
    )
    fit_idx = np.sort(fit_idx.astype(int))
    donor_idx = np.sort(donor_idx.astype(int))
    X_fit, y_fit = windows[fit_idx], y[fit_idx]
    X_donor, y_donor = windows[donor_idx], y[donor_idx]
    # Single opening of official TEST after protocol freeze.
    X_test, y_test = _load_official_test("ElectricDevices", cache, classes)
    selected_idx = _select_test_cases(
        y_test, n_classes=len(classes), per_class=CASES_PER_CLASS,
        seed=CASE_SEED,
    )
    X_cases = X_test[selected_idx]
    y_cases = y_test[selected_idx]
    subset_sha = hashlib.sha256(
        np.ascontiguousarray(X_cases).tobytes()
    ).hexdigest()
    models = {
        "mlp_flat": lambda: SklearnWindowAdapter(
            MLPClassifier(
                hidden_layer_sizes=(64,), max_iter=80,
                early_stopping=True, random_state=0,
            ),
            scale=True,
        ).fit(X_fit, y_fit),
        "logreg_flat": lambda: SklearnWindowAdapter(
            LogisticRegression(C=1.0, max_iter=500, random_state=0),
            scale=True,
        ).fit(X_fit, y_fit),
        "extra_trees_current12": lambda: base.FeatureExtraTrees(
            300, base.SEED
        ).fit(X_fit, y_fit),
    }
    model_results = {}
    for name in (PRIMARY_MODEL,) + SECONDARY_MODELS:
        t_model = time.time()
        model = models[name]()
        fit_seconds = time.time() - t_model
        # Diagnostics on official TRAIN only + selected TEST accuracy.
        va_acc = float(np.mean(
            np.argmax(model.predict_proba(windows[va]), axis=1) == y[va]
        ))
        donor_acc = float(np.mean(
            np.argmax(model.predict_proba(X_donor), axis=1) == y_donor
        ))
        test_pred = np.argmax(model.predict_proba(X_cases), axis=1)
        test_acc = float(np.mean(test_pred == y_cases))
        print(json.dumps({
            "phase": "model_start", "model": name,
            "val_acc": round(va_acc, 3),
            "test_acc": round(test_acc, 3),
        }), flush=True)
        res = _evaluate_model(
            name, model, X_donor, y_donor, X_cases, y_cases,
            selected_idx, seed_base=CASE_SEED,
        )
        res["accuracy_on_test_cases"] = test_acc
        res["summary"]["accuracy_on_test_cases"] = test_acc
        res["fit_seconds"] = float(fit_seconds)
        res["internal_val_accuracy"] = va_acc
        res["donor_accuracy"] = donor_acc
        model_results[name] = res
        s = res["summary"]
        print(json.dumps({
            "phase": "model_done", "model": name,
            "issued": s["issued_count"],
            "L3plus": s["valid_portable_L3plus_count"],
            "L4plus": s["strong_except_delay_count"],
            "L5plus": s["strong_with_delay_count"],
            "W1_L3": s["selective_L3plus"]["thresholds"]["1.0"],
            "W1_L4": s["selective_L4plus"]["thresholds"]["1.0"],
            "elapsed": round(time.time() - t_start, 1),
        }), flush=True)
    primary = model_results[PRIMARY_MODEL]["summary"]
    p_l3 = primary["selective_L3plus"]["thresholds"]["1.0"]
    crit1 = bool(
        primary["valid_portable_L3plus_rate"] >= 0.30
        and primary["valid_portable_L3plus_binom_p_gt_020"] < 0.05
    )
    crit2 = bool(
        p_l3["coverage"] is not None and p_l3["coverage"] >= 0.25
        and p_l3["precision"] is not None and p_l3["precision"] >= 0.80
    )
    report = {
        "status": "complete_confirmatory_one_shot",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": True,
        "official_test_burned": True,
        "burn_note": (
            "ElectricDevices official TEST was opened once for this frozen "
            "confirmatory protocol; do not reuse it for exploratory tuning."
        ),
        "dataset": "electric_devices",
        "primary_model": PRIMARY_MODEL,
        "secondary_models": list(SECONDARY_MODELS),
        "split": {
            "train_split_seed": TRAIN_SPLIT_SEED,
            "donor_split_seed": DONOR_SPLIT_SEED,
            "n_official_train": int(len(y)),
            "n_tr": int(len(tr)),
            "n_va": int(len(va)),
            "n_fit": int(len(fit_idx)),
            "n_donor": int(len(donor_idx)),
            "n_official_test": int(len(y_test)),
            "n_selected_test_cases": int(len(selected_idx)),
            "cases_per_class": CASES_PER_CLASS,
            "case_seed": CASE_SEED,
        },
        "selected_test_indices": selected_idx.tolist(),
        "selected_test_windows_sha256": subset_sha,
        "primary_criteria": {
            "criterion1_L3plus_rate_ge_030_and_binom_p_lt_005_vs_020": {
                "passed": crit1,
                "rate": primary["valid_portable_L3plus_rate"],
                "wilson95": primary["valid_portable_L3plus_wilson95"],
                "binom_p": primary["valid_portable_L3plus_binom_p_gt_020"],
            },
            "criterion2_selective_W1_L3plus_precision_ge_080_coverage_ge_025": {
                "passed": crit2,
                "selected": p_l3["selected"],
                "coverage": p_l3["coverage"],
                "precision": p_l3["precision"],
                "wilson95": p_l3["precision_wilson95"],
            },
            "both_passed": bool(crit1 and crit2),
        },
        "models": model_results,
        "wall_seconds": float(time.time() - t_start),
    }
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/confirmatory_electric_devices_test_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "official_test_arrays_read": r["official_test_arrays_read"],
        "primary_model": r["primary_model"],
        "primary_criteria": r["primary_criteria"],
        "models": {
            name: {
                "accuracy": m["accuracy_on_test_cases"],
                "issued": m["summary"]["issued_count"],
                "L3plus": m["summary"]["valid_portable_L3plus_count"],
                "L4plus": m["summary"]["strong_except_delay_count"],
                "L5plus": m["summary"]["strong_with_delay_count"],
                "W1_L3": m["summary"]["selective_L3plus"]["thresholds"]["1.0"],
                "W1_L4": m["summary"]["selective_L4plus"]["thresholds"]["1.0"],
            }
            for name, m in r["models"].items()
        },
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
