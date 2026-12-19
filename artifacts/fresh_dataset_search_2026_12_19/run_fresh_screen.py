#!/usr/bin/env python3
"""Fresh unburned dataset search for leak-free BEACON cards (official TRAIN only).

New files live only under artifacts/fresh_dataset_search_2026_12_19/.
aeon split="test" is never requested. explain_best_target is called with
selection="working" explicitly (leak-free target choice).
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

PROTOCOL = "artifacts/fresh_dataset_search_2026_12_19/protocol.md"
DEFAULT_OUT = Path("artifacts/fresh_dataset_search_2026_12_19")
DEFAULT_CACHE = Path("/tmp/opencode/aeon_cache")

SHORT7 = (5, 7, 9, 12, 16, 20, 24)
FRACTIONS = (0.05, 0.08, 0.11, 0.16, 0.22, 0.30)
MODEL_NAMES = ("extra_trees_current12", "logreg_flat", "mlp_flat")
SCREEN_SEED = 20262101
CONFIRM_SEEDS = tuple(range(20262101, 20262106))

DATASET_META = {
    "Computers": {"train": 250, "test_public": 250, "T": 720, "K": 2, "C": 1, "tier": "primary"},
    "ElectricDeviceDetection": {"train": 623, "test_public": 3767, "T": 256, "K": 2, "C": 1, "tier": "primary"},
    "StarLightCurves": {"train": 1000, "test_public": 8236, "T": 1024, "K": 3, "C": 1, "tier": "primary"},
    "Yoga": {"train": 300, "test_public": 3000, "T": 426, "K": 2, "C": 1, "tier": "primary"},
    "Earthquakes": {"train": 322, "test_public": 139, "T": 512, "K": 2, "C": 1, "tier": "primary"},
    "ChlorineConcentration": {"train": 467, "test_public": 3840, "T": 166, "K": 3, "C": 1, "tier": "primary"},
    "SyntheticControl": {"train": 300, "test_public": 300, "T": 60, "K": 6, "C": 1, "tier": "primary"},
    "SharePriceIncrease": {"train": 965, "test_public": 965, "T": 60, "K": 2, "C": 1, "tier": "primary"},
    "Blink": {"train": 500, "test_public": 450, "T": 510, "K": 2, "C": 4, "tier": "secondary"},
    "MixedShapes": {"train": 500, "test_public": 2425, "T": 1024, "K": 5, "C": 1, "tier": "secondary"},
    "MiddlePhalanxOutlineCorrect": {"train": 600, "test_public": 291, "T": 80, "K": 2, "C": 1, "tier": "secondary"},
    "DistalPhalanxOutlineCorrect": {"train": 600, "test_public": 276, "T": 80, "K": 2, "C": 1, "tier": "secondary"},
    "MiddlePhalanxOutlineAgeGroup": {"train": 400, "test_public": 154, "T": 80, "K": 3, "C": 1, "tier": "secondary"},
    "ProximalPhalanxTW": {"train": 400, "test_public": 205, "T": 80, "K": 6, "C": 1, "tier": "secondary"},
}


def dataset_key(aeon_name: str) -> str:
    out = []
    for i, ch in enumerate(aeon_name):
        if ch.isupper() and i > 0 and not aeon_name[i - 1].isupper():
            out.append("_")
        out.append(ch.lower())
    return "".join(out)


def adaptive_lengths(T: int, fractions: tuple[float, ...] = FRACTIONS,
                     *, include_short: bool = False,
                     max_changed_fraction: float = 0.35) -> tuple[int, ...]:
    cap = max(2, int(max_changed_fraction * int(T)))
    vals: list[int] = list(SHORT7) if include_short else []
    for f in fractions:
        L = int(round(float(f) * int(T)))
        vals.append(max(2, min(cap, L)))
    return tuple(sorted(set(int(v) for v in vals)))


def build_configs(T: int) -> dict[str, dict[str, Any]]:
    return {
        "short7_b25": {"lengths": SHORT7, "budget": 25, "max_intervals": 1, "beam_width": 15},
        "adaptive6_b25": {"lengths": adaptive_lengths(T), "budget": 25, "max_intervals": 1, "beam_width": 15},
        "mixed_b25": {"lengths": adaptive_lengths(T, include_short=True), "budget": 25, "max_intervals": 1, "beam_width": 15},
        "short7_b50": {"lengths": SHORT7, "budget": 50, "max_intervals": 1, "beam_width": 15},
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
    return dict(sorted(Counter(str(c["failure_reason"]) for c in cards).items()))


def _per_class(cards: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for cls in sorted(set(int(c["true_class"]) for c in cards)):
        cc = [c for c in cards if int(c["true_class"]) == cls]
        out[str(cls)] = {
            "n": len(cc),
            "issued": int(sum(bool(c["issued"]) for c in cc)),
            "L3plus": int(sum(_valid_portable(c) for c in cc)),
            "L4plus": int(sum(bool(c["strong_except_delay"]) for c in cc)),
            "L5plus": int(sum(bool(c["strong_with_delay"]) for c in cc)),
            "refusals": int(sum(not bool(c["issued"]) for c in cc)),
        }
    return out


def run_block(
    *, aeon_name: str, cache: Path, model_name: str, config_name: str,
    configs: dict[str, dict[str, Any]], seeds: tuple[int, ...],
    windows=None, y=None, classes=None,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    if windows is None:
        d = _load_train(aeon_name, cache)
        windows, y, classes = d["windows"], d["y"], d["classes"]
    c = configs[config_name]
    key = dataset_key(aeon_name)
    cards_summary: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    model_info: list[dict[str, Any]] = []
    for seed in seeds:
        idx = np.arange(len(y))
        tr, va = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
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
        donor_pred = np.argmax(model.predict_proba(windows[donor_idx]), axis=1)
        va_pred = np.argmax(model.predict_proba(windows[va]), axis=1)
        cfg = BeaconConfig(
            lengths=tuple(int(L) for L in c["lengths"]),
            budget=int(c["budget"]), n_random=100,
            specificity_threshold=0.10, seed=seed,
            max_intervals=int(c["max_intervals"]),
            beam_width=int(c["beam_width"]),
            selector="ranked_cal",
            max_changed_fraction=0.35,
        )
        ex = BeaconExplainer(model, windows[donor_idx], y[donor_idx], config=cfg)
        selected = audit._select_cases(va, y, len(classes), limit=CASES_PER_SPLIT)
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
                windows[va[vpos]], source_id=vpos, selection="working"
            )
            dt = time.time() - t1
            calls = ex.model_calls - calls0
            summary = _card_summary(card)
            summary["counts"] = {
                "model_calls": int(calls),
                "selected_target_model_calls": int(card.counts.get("model_calls", 0)),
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
            "dataset": key, "model": model_name, "config": config_name,
            "seed": int(seed), "val_acc": round(model_info[-1]["val_accuracy"], 3),
            "donor_acc": round(model_info[-1]["donor_accuracy"], 3),
            "elapsed": round(time.time() - t0, 1),
        }), flush=True)
    summary = _summarize_cards(cards_summary)
    summary["model_accuracy"] = {
        "donor_accuracy_mean": float(np.mean([m["donor_accuracy"] for m in model_info])),
        "val_accuracy_mean": float(np.mean([m["val_accuracy"] for m in model_info])),
        "fit_seconds_mean": float(np.mean([m["fit_seconds"] for m in model_info])),
    }
    summary["failure_reason_counts"] = _failure_counts(cards_summary)
    summary["no_working_interval"] = int(sum(
        1 for c in cards_summary if c["failure_reason"] == "no_working_interval"
    ))
    summary["per_class"] = _per_class(cards_summary)
    summary["mean_seconds_per_card"] = float(np.mean([r["seconds"] for r in rows])) if rows else None
    summary["mean_model_calls"] = float(np.mean([r["model_calls"] for r in rows])) if rows else None
    return {
        "dataset": key,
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
        "target_selection": "working",
        "seeds": [int(s) for s in seeds],
        "n_pairs": len(rows),
        "summary": summary,
        "per_seed": model_info,
        "rows": rows,
        "wall_seconds": float(time.time() - t0),
    }


def load_report(out: Path) -> dict[str, Any]:
    p = out / "report.json"
    if p.exists():
        return json.loads(p.read_text())
    return {
        "status": "running_exploratory_train_only",
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "target_selection": "working",
        "checks": {
            "protocol_present": True,
            "donor_model_disjoint": True,
            "donor_bank_excludes_model_fit": True,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "leak_free_target_selection_working": True,
        },
        "candidate_metadata": DATASET_META,
        "screens": {},
        "confirmations": {},
    }


def save_report(report: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")


def run(
    out: Path, cache: Path, *, aeon_names: list[str], models: list[str],
    config_names: list[str], seeds: tuple[int, ...], stage: str,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    out = Path(out)
    report = load_report(out)
    for aeon_name in aeon_names:
        key = dataset_key(aeon_name)
        d = _load_train(aeon_name, Path(cache))
        windows, y, classes = d["windows"], d["y"], d["classes"]
        T = int(windows.shape[1])
        configs = build_configs(T)
        entry = {
            "aeon_name": aeon_name,
            "T": T,
            "C": int(windows.shape[2]),
            "n_train_official": int(len(y)),
            "classes": list(map(str, classes)),
            "class_counts_train": {
                str(c): int((y == i).sum()) for i, c in enumerate(classes)
            },
        }
        bucket = report.setdefault("screens" if stage == "screen" else "confirmations", {})
        ds_entry = bucket.setdefault(key, {**entry, "runs": {}})
        for model_name in models:
            for cn in config_names:
                if cn not in configs:
                    raise ValueError(f"unknown config {cn}")
                run_key = f"{cn}__{model_name}__" + "_".join(str(s) for s in seeds)
                block = run_block(
                    aeon_name=aeon_name, cache=cache, model_name=model_name,
                    config_name=cn, configs=configs, seeds=seeds,
                    windows=windows, y=y, classes=classes,
                )
                ds_entry["runs"][run_key] = block
                save_report(report, out)
                s = block["summary"]
                print(json.dumps({
                    "DONE": run_key, "stage": stage,
                    "issued": s["issued_count"],
                    "L3plus": s["valid_portable_L3plus_count"],
                    "L4plus": s["strong_except_delay_count"],
                    "L5plus": s["strong_with_delay_count"],
                    "wall_seconds": round(block["wall_seconds"], 1),
                }), flush=True)
    report["status"] = "complete_exploratory_train_only"
    save_report(report, out)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--aeon-cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--aeon-names", nargs="+", required=True)
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
    p.add_argument("--configs", nargs="+", default=["short7_b25"])
    p.add_argument("--seeds", nargs="+", type=int, default=[SCREEN_SEED])
    p.add_argument("--stage", choices=["screen", "confirm"], default="screen")
    args = p.parse_args()
    run(
        args.out, args.aeon_cache, aeon_names=args.aeon_names,
        models=args.models, config_names=args.configs,
        seeds=tuple(args.seeds), stage=args.stage,
    )
    print(json.dumps({"out": str(args.out), "stage": args.stage}, indent=2))


if __name__ == "__main__":
    main()
