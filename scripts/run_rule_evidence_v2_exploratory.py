#!/usr/bin/env python3
"""Exploratory BEACON-R v2 study on internal validation (official TRAIN only).

Only the official TRAIN arrays of the four BEACON-R datasets are loaded.  The
official TEST arrays are NEVER loaded by this script.

Stage A compares the original 12 hand-crafted window statistics per channel
with Catch22 (22) and Catch24 (22 + mean/std) features using fixed ExtraTrees
and logistic-regression baselines.

Stage B compares the original single-tree explicit-rule architecture with an
ensemble rule bank (multi-tree candidates, Wilson lower-bound filtering,
optional quality-stability filtering, explicit own-class-rule coverage and
abstention metrics), on fixed predeclared hyperparameters.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from aeon.datasets import load_classification
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.rule_evidence import RuleEvidenceArchitecture
from beaconxai.rule_evidence_v2 import (
    EnsembleRuleArchitecture,
    extract_catch22_features,
)
from scripts import run_rule_evidence_benchmark as bench

SEED = bench.SEED
VALIDATION_FRACTION = bench.VALIDATION_FRACTION
PROTOCOL = "artifacts/rule_evidence_v2_exploratory_protocol_2026-12-18.md"
AEON_CACHE = bench.AEON_CACHE
DATASETS = list(bench.DATASETS)
REPRESENTATIONS = ("current12", "catch22", "catch24")

V1_KWARGS = dict(
    max_depth=3,
    min_samples_leaf=5,
    max_rules_per_class=8,
    min_precision=0.5,
    min_class_support=0.0,
    C=1.0,
    seed=SEED,
)
V2_KWARGS = dict(
    n_estimators=30,
    max_depth=3,
    min_samples_leaf=3,
    max_features="sqrt",
    max_candidates_per_class=60,
    max_rules_per_class=8,
    min_precision=0.5,
    min_wilson_precision=0.5,
    wilson_z=1.96,
    min_support_count=3,
    stability_splits=0,
    stability_fraction=0.8,
    min_stability=0.6,
    C=0.5,
    class_weight="balanced",
    seed=SEED,
)
V2_STABLE_KWARGS = dict(V2_KWARGS)
V2_STABLE_KWARGS.update({"stability_splits": 5, "min_stability": 0.6})


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _array_sha256(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def _load_dataset(name: str, aeon_name: str, cache: Path) -> dict[str, Any]:
    cache.mkdir(parents=True, exist_ok=True)
    x_raw, y_raw = load_classification(
        name=aeon_name, split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError(f"{name}: expected finite official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    n_channels = int(x_raw.shape[1])
    n_time = int(x_raw.shape[2])
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=VALIDATION_FRACTION, stratify=y, random_state=SEED
    )
    tr = np.sort(tr.astype(int))
    va = np.sort(va.astype(int))
    X_current = time_series_window_features(windows, n_fft_bands=4)
    current_names = bench._feature_names(n_channels)
    # Extract Catch24 once and slice the strict Catch22 columns.
    X_catch24, names24 = extract_catch22_features(
        windows, include_mean_std=True
    )
    keep22 = [
        ch * 24 + j
        for ch in range(n_channels)
        for j in range(22)
    ]
    X_catch22 = X_catch24[:, keep22]
    names22 = [
        names24[ch * 24 + j]
        for ch in range(n_channels)
        for j in range(22)
    ]
    if (X_current.shape != (len(y), 12 * n_channels)
            or X_catch22.shape != (len(y), 22 * n_channels)
            or X_catch24.shape != (len(y), 24 * n_channels)):
        raise AssertionError("unexpected feature matrix shape")
    return {
        "key": name,
        "aeon_name": aeon_name,
        "windows": windows,
        "y": y,
        "train_idx": tr,
        "val_idx": va,
        "classes": classes,
        "raw_shape": list(x_raw.shape),
        "n_channels": n_channels,
        "n_time": n_time,
        "features": {
            "current12": (X_current, current_names),
            "catch22": (X_catch22, names22),
            "catch24": (X_catch24, names24),
        },
    }


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    classes = np.unique(y_true)
    recalls = [
        float(np.mean(y_pred[y_true == c] == c))
        for c in classes
    ]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "worst_class_recall": float(min(recalls)) if recalls else 0.0,
    }


def _fit_baselines(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
) -> dict[str, Any]:
    out = {}
    et = ExtraTreesClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        et.fit(X_train, y_train)
    out["extra_trees"] = _classification_metrics(
        y_val, np.asarray(et.predict(X_val), dtype=int)
    )
    del et
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0, max_iter=5000, class_weight="balanced",
            random_state=SEED,
        )),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        lr.fit(X_train, y_train)
    out["logistic_regression"] = _classification_metrics(
        y_val, np.asarray(lr.predict(X_val), dtype=int)
    )
    return out


def _rule_evaluation(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    y_classes: list[int],
    is_v2: bool,
) -> dict[str, Any]:
    indicators = model.rule_indicators(X_val)
    logits = indicators.astype(np.float64) @ model.rule_weights_ + model.intercept_
    probs = model._softmax_rows(logits)
    pred_idx = np.argmax(logits, axis=1)
    pred = np.asarray(model.classes_[pred_idx], dtype=int)
    exact_err = float(np.max(np.abs(
        model.class_evidence(X_val) - logits
    )))
    metrics = _classification_metrics(y_val, pred)
    rule_classes = np.asarray(model.rule_class_indices_, dtype=int)
    accepted = np.zeros(len(X_val), dtype=bool)
    for i in range(len(X_val)):
        c = int(pred_idx[i])
        accepted[i] = bool(np.any(indicators[i] & (rule_classes == c)))
    accepted_count = int(accepted.sum())
    accuracy_accepted = (
        float(np.mean(pred[accepted] == y_val[accepted]))
        if accepted_count > 0 else None
    )
    # Confidence-based abstention at matched coverage (same model).
    conf = probs.max(axis=1)
    order = np.argsort(-conf, kind="stable")
    top = order[:accepted_count]
    confidence_acc_same_coverage = (
        float(np.mean(pred[top] == y_val[top]))
        if accepted_count > 0 else None
    )
    # Fraction of true-class examples where the class's own rules fire.
    class_cov = []
    for label in sorted(set(map(int, np.unique(y_val)))):
        mask_c = y_val == label
        if not np.any(mask_c):
            continue
        c_idx = int(model.class_index_.get(int(label), -1))
        if c_idx < 0:
            class_cov.append(0.0)
            continue
        fires = np.any(
            indicators[mask_c] & (rule_classes == c_idx), axis=1
        )
        class_cov.append(float(np.mean(fires)))
    supports = np.asarray(model.rule_train_support_, dtype=float)
    precisions = np.asarray(model.rule_train_precision_, dtype=float)
    own_weights = np.asarray([
        model.rule_weights_[rid, int(model.class_index_[int(model.rule_classes_[rid])])]
        for rid in range(model.n_rules_)
    ], dtype=float)
    n_rules_per_class = [
        int(np.sum(model.rule_classes_ == c)) for c in model.classes_
    ]
    cards = model.rule_cards()
    n_literals = [len(card["conditions"]) for card in cards]
    used_features = {
        int(cond["feature_index"])
        for card in cards for cond in card["conditions"]
    }
    result = {
        "metrics": metrics,
        "n_rules": int(model.n_rules_),
        "rules_per_class_min": int(min(n_rules_per_class)),
        "rules_per_class_max": int(max(n_rules_per_class)),
        "unique_features_used": int(len(used_features)),
        "mean_literals_per_rule": float(np.mean(n_literals)) if n_literals else None,
        "exact_decomposition_max_abs_error": exact_err,
        "rule_support_lt_0_05_fraction": float(np.mean(supports < 0.05)),
        "rule_support_lt_0_10_fraction": float(np.mean(supports < 0.10)),
        "rule_precision_mean": float(np.mean(precisions)),
        "own_weight_negative_fraction": float(np.mean(own_weights <= 0.0)),
        "own_class_rule_coverage": float(accepted.mean()),
        "accepted_count": accepted_count,
        "accuracy_on_accepted": accuracy_accepted,
        "confidence_accuracy_at_same_coverage": confidence_acc_same_coverage,
        "worst_true_class_rule_coverage": (
            float(min(class_cov)) if class_cov else None
        ),
        "mean_true_class_rule_coverage": (
            float(np.mean(class_cov)) if class_cov else None
        ),
        "all_classes_have_rule_card": bool(all(v >= 1 for v in n_rules_per_class)),
        "exact_decomposition_ok": bool(exact_err < 1e-10),
    }
    if is_v2:
        result["rule_wilson_lower_mean"] = float(
            np.mean(model.rule_wilson_lower_)
        )
        result["rule_stability_mean"] = float(np.mean(model.rule_stability_))
        result["rule_stability_min"] = float(np.min(model.rule_stability_))
        result["rule_bank_stats"] = _json_safe(model.rule_bank_stats_)
    return result


def run(
    out: Path,
    *,
    aeon_cache: Path = AEON_CACHE,
    which: list[str] | None = None,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    t_start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / PROTOCOL
    protocol_sha256 = (
        hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if protocol_path.is_file() else None
    )
    requested = set(which) if which else {k for k, _ in DATASETS}
    data = {
        key: _load_dataset(key, aeon_name, Path(aeon_cache))
        for key, aeon_name in DATASETS if key in requested
    }
    if not data:
        raise ValueError("no datasets selected")
    manifest = {
        "status": "frozen_before_internal_validation",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "seed": SEED,
        "official_test_arrays_read": False,
        "datasets": {},
    }
    for key, d in data.items():
        manifest["datasets"][key] = {
            "aeon_name": d["aeon_name"],
            "raw_shape": d["raw_shape"],
            "n_classes": len(d["classes"]),
            "split_sizes": {
                "train": int(len(d["train_idx"])),
                "val": int(len(d["val_idx"])),
            },
            "split_hashes": {
                "train_indices": _array_sha256(d["train_idx"]),
                "val_indices": _array_sha256(d["val_idx"]),
                "train_windows": _array_sha256(
                    d["windows"][d["train_idx"]]
                ),
                "val_windows": _array_sha256(
                    d["windows"][d["val_idx"]]
                ),
            },
            "feature_shapes": {
                rep: list(v[0].shape) for rep, v in d["features"].items()
            },
        }
    manifest_text = json.dumps(
        _json_safe(manifest), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"
    (out / "frozen_splits.json").write_text(manifest_text)
    manifest_sha256 = hashlib.sha256(manifest_text.encode()).hexdigest()

    report: dict[str, Any] = {
        "status": "complete",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "frozen_splits_sha256": manifest_sha256,
        "seed": SEED,
        "official_test_arrays_read": False,
        "datasets": {},
        "macro_summary": {"baselines": {}, "rules": {}},
        "wall_seconds": None,
    }
    summary_rows: list[dict[str, Any]] = []
    flat_baselines: dict[str, dict[str, dict[str, float]]] = {}
    flat_rules: dict[str, dict[str, dict[str, Any]]] = {}

    for key, d in data.items():
        t_ds = time.time()
        y = d["y"]
        tr, va = d["train_idx"], d["val_idx"]
        y_train, y_val = y[tr], y[va]
        ds_out: dict[str, Any] = {
            "aeon_name": d["aeon_name"],
            "raw_shape": d["raw_shape"],
            "n_channels": d["n_channels"],
            "n_time": d["n_time"],
            "n_classes": len(d["classes"]),
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "classes": d["classes"],
            "feature_shapes": {
                rep: list(v[0].shape) for rep, v in d["features"].items()
            },
            "baselines": {},
            "rules": {},
        }
        flat_baselines[key] = {}
        flat_rules[key] = {}
        for rep in REPRESENTATIONS:
            X, names = d["features"][rep]
            base_res = _fit_baselines(X[tr], y_train, X[va], y_val)
            ds_out["baselines"][rep] = base_res
            for model_name, metrics in base_res.items():
                mk = f"{rep}:{model_name}"
                flat_baselines[key][mk] = metrics
                summary_rows.append({
                    "dataset": key,
                    "stage": "baseline",
                    "representation": rep,
                    "method": model_name,
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "worst_class_recall": metrics["worst_class_recall"],
                    "own_class_rule_coverage": None,
                    "accuracy_on_accepted": None,
                    "n_rules": None,
                    "exact_decomposition_max_abs_error": None,
                })
            # Rule variants on each representation.
            rule_variants = {
                "v1_single_tree": (
                    RuleEvidenceArchitecture(**V1_KWARGS), False
                ),
                "v2_bank": (
                    EnsembleRuleArchitecture(**V2_KWARGS), True
                ),
                "v2_bank_stable": (
                    EnsembleRuleArchitecture(**V2_STABLE_KWARGS), True
                ),
            }
            ds_out["rules"][rep] = {}
            for rule_name, (model, is_v2) in rule_variants.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=ConvergenceWarning)
                    model.fit(X[tr], y_train, feature_names=names)
                res = _rule_evaluation(
                    model, X[va], y_val,
                    y_classes=list(map(int, d["classes"])),
                    is_v2=is_v2,
                )
                ds_out["rules"][rep][rule_name] = res
                mk = f"{rep}:{rule_name}"
                flat_rules[key][mk] = res
                metrics = res["metrics"]
                summary_rows.append({
                    "dataset": key,
                    "stage": "rule",
                    "representation": rep,
                    "method": rule_name,
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "worst_class_recall": metrics["worst_class_recall"],
                    "own_class_rule_coverage": res["own_class_rule_coverage"],
                    "accuracy_on_accepted": res["accuracy_on_accepted"],
                    "n_rules": res["n_rules"],
                    "exact_decomposition_max_abs_error":
                        res["exact_decomposition_max_abs_error"],
                })
        ds_out["elapsed_seconds"] = float(time.time() - t_ds)
        report["datasets"][key] = ds_out
        print(json.dumps({
            "dataset": key,
            "baselines": {
                rep: {m: round(v["balanced_accuracy"], 3)
                      for m, v in ds_out["baselines"][rep].items()}
                for rep in REPRESENTATIONS
            },
            "rules": {
                rep: {m: round(v["metrics"]["balanced_accuracy"], 3)
                      for m, v in ds_out["rules"][rep].items()}
                for rep in REPRESENTATIONS
            },
            "elapsed": round(float(time.time() - t_ds), 1),
        }, ensure_ascii=False), flush=True)

    # Macro summaries.
    base_keys = sorted({k for v in flat_baselines.values() for k in v})
    for mk in base_keys:
        vals = [
            flat_baselines[ds][mk] for ds in flat_baselines
            if mk in flat_baselines[ds]
        ]
        report["macro_summary"]["baselines"][mk] = {
            stat: float(np.mean([v[stat] for v in vals]))
            for stat in (
                "accuracy", "balanced_accuracy", "macro_f1",
                "worst_class_recall",
            )
        }
    rule_keys = sorted({k for v in flat_rules.values() for k in v})
    for mk in rule_keys:
        items = [
            (ds, flat_rules[ds][mk]) for ds in flat_rules
            if mk in flat_rules[ds]
        ]
        report["macro_summary"]["rules"][mk] = {
            "balanced_accuracy": float(np.mean([
                r["metrics"]["balanced_accuracy"] for _, r in items
            ])),
            "accuracy": float(np.mean([
                r["metrics"]["accuracy"] for _, r in items
            ])),
            "worst_class_recall": float(np.mean([
                r["metrics"]["worst_class_recall"] for _, r in items
            ])),
            "own_class_rule_coverage": float(np.mean([
                r["own_class_rule_coverage"] for _, r in items
            ])),
            "worst_true_class_rule_coverage": float(np.mean([
                r["worst_true_class_rule_coverage"] for _, r in items
                if r["worst_true_class_rule_coverage"] is not None
            ])),
            "accuracy_on_accepted": float(np.mean([
                r["accuracy_on_accepted"] for _, r in items
                if r["accuracy_on_accepted"] is not None
            ])),
            "n_rules_mean": float(np.mean([r["n_rules"] for _, r in items])),
            "all_exact_decomposition_ok": bool(all(
                r["exact_decomposition_ok"] for _, r in items
            )),
            "per_dataset_balanced_accuracy": {
                ds: float(r["metrics"]["balanced_accuracy"])
                for ds, r in items
            },
        }
    report["summary_rows"] = summary_rows
    report["wall_seconds"] = float(time.time() - t_start)
    report["checks"] = {
        "protocol_present": protocol_sha256 is not None,
        "protocol_sha256": protocol_sha256,
        "official_test_arrays_read": False,
        "only_official_train_split_requested": True,
        "frozen_split_manifest_written_before_fitting": True,
        "frozen_splits_sha256": manifest_sha256,
    }
    (out / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False,
                   allow_nan=False) + "\n"
    )
    if summary_rows:
        with (out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(summary_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(summary_rows)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/rule_evidence_v2_exploratory_2026_12_18"),
    )
    p.add_argument("--aeon-cache", type=Path, default=AEON_CACHE)
    p.add_argument(
        "--datasets", nargs="*", default=None,
        choices=[k for k, _ in DATASETS],
    )
    args = p.parse_args()
    run(args.out, aeon_cache=args.aeon_cache, which=args.datasets)


if __name__ == "__main__":
    main()
