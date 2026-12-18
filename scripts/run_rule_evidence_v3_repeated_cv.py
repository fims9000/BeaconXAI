#!/usr/bin/env python3
"""Exploratory repeated-split stability check for BEACON-R v3 (TRAIN only)."""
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.rule_evidence_v2 import (
    EnsembleRuleArchitecture,
    extract_catch22_features,
)
from beaconxai.rule_evidence_v3 import (
    HybridRuleArchitecture,
    extract_local_multichannel_features,
)
from scripts import run_rule_evidence_benchmark as bench
from scripts import run_rule_evidence_v2_exploratory as v2_runner
from scripts import run_rule_evidence_v3_exploratory as v3_runner

PROTOCOL = "artifacts/rule_evidence_v3_repeated_cv_protocol_2026-12-18.md"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
DATASETS = list(bench.DATASETS)
AEON_CACHE = bench.AEON_CACHE
METHODS = (
    "minirocket_2000",
    "current12:extra_trees",
    "catch24:logistic_regression",
    "local_segment:extra_trees",
    "local_segment:logistic_regression",
    "catch24:hybrid_stable",
    "local_segment:v2_bank",
    "local_segment:hybrid_bank",
    "local_segment:hybrid_stable",
)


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


def _load_raw(name: str, aeon_name: str, cache: Path) -> dict[str, Any]:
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
    X_current = time_series_window_features(windows, n_fft_bands=4)
    X_catch24, names24 = extract_catch22_features(
        windows, include_mean_std=True
    )
    local, local_names = extract_local_multichannel_features(
        windows, n_segments=4
    )
    return {
        "key": name,
        "aeon_name": aeon_name,
        "windows": windows,
        "y": y,
        "classes": classes,
        "raw_shape": list(x_raw.shape),
        "features": {
            "current12": (X_current, bench._feature_names(n_channels)),
            "catch24": (X_catch24, names24),
            "local_segment": (local, local_names),
        },
    }


def _baseline_metrics(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    kind: str,
) -> dict[str, float]:
    if kind == "extra_trees":
        clf = ExtraTreesClassifier(
            n_estimators=300, max_features="sqrt",
            min_samples_leaf=1, class_weight="balanced",
            random_state=20261219, n_jobs=-1,
        )
    elif kind == "logistic_regression":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=1.0, max_iter=5000, class_weight="balanced",
                random_state=20261219,
            )),
        ])
    else:
        raise ValueError(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        clf.fit(X_train, y_train)
        pred = np.asarray(clf.predict(X_val), dtype=int)
    return v3_runner._classification_metrics(y_val, pred)


def run(out: Path, *, aeon_cache: Path = AEON_CACHE) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / PROTOCOL
    protocol_sha256 = (
        hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if protocol_path.is_file() else None
    )
    data = {
        key: _load_raw(key, aeon_name, Path(aeon_cache))
        for key, aeon_name in DATASETS
    }
    manifest: dict[str, Any] = {
        "status": "frozen_before_repeated_validation",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "seeds": list(SEEDS),
        "official_test_arrays_read": False,
        "datasets": {},
    }
    for key, d in data.items():
        manifest["datasets"][key] = {
            "aeon_name": d["aeon_name"],
            "raw_shape": d["raw_shape"],
            "n_classes": len(d["classes"]),
            "feature_shapes": {
                rep: list(v[0].shape) for rep, v in d["features"].items()
            },
            "splits": {},
        }
    rows: list[dict[str, Any]] = []
    split_metrics: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        str(seed): {} for seed in SEEDS
    }
    for seed in SEEDS:
        for key, d in data.items():
            idx = np.arange(len(d["y"]))
            tr, va = train_test_split(
                idx, test_size=bench.VALIDATION_FRACTION,
                stratify=d["y"], random_state=seed,
            )
            tr = np.sort(tr.astype(int))
            va = np.sort(va.astype(int))
            manifest["datasets"][key]["splits"][str(seed)] = {
                "n_train": int(len(tr)),
                "n_val": int(len(va)),
                "train_indices_sha256": _array_sha256(tr),
                "val_indices_sha256": _array_sha256(va),
            }
            y = d["y"]
            y_tr, y_va = y[tr], y[va]
            split_metrics[str(seed)][key] = {}
            # Ceiling.
            ceil = v3_runner._fit_ceiling_minirocket(
                d["windows"][tr], y_tr, d["windows"][va], y_va
            )
            split_metrics[str(seed)][key]["minirocket_2000"] = {
                **ceil,
                "own_class_rule_coverage": None,
                "accuracy_on_accepted": None,
                "n_rules": None,
                "exact_decomposition_max_abs_error": None,
                "coverage": None,
            }
            # Baselines.
            for rep, model_kind in (
                ("current12", "extra_trees"),
                ("catch24", "logistic_regression"),
                ("local_segment", "extra_trees"),
                ("local_segment", "logistic_regression"),
            ):
                X, _ = d["features"][rep]
                m = _baseline_metrics(
                    X[tr], y_tr, X[va], y_va, model_kind
                )
                mk = f"{rep}:{model_kind}"
                split_metrics[str(seed)][key][mk] = {
                    **m,
                    "own_class_rule_coverage": None,
                    "accuracy_on_accepted": None,
                    "n_rules": None,
                    "exact_decomposition_max_abs_error": None,
                    "coverage": None,
                }
            # Rule/hybrid variants.
            for rep, method in (
                ("catch24", "hybrid_stable"),
                ("local_segment", "v2_bank"),
                ("local_segment", "hybrid_bank"),
                ("local_segment", "hybrid_stable"),
            ):
                X, names = d["features"][rep]
                if method == "v2_bank":
                    model = EnsembleRuleArchitecture(**v3_runner.V2_KWARGS)
                    is_hybrid = False
                elif method == "hybrid_bank":
                    model = HybridRuleArchitecture(
                        **v3_runner.HYBRID_BANK_KWARGS
                    )
                    is_hybrid = True
                elif method == "hybrid_stable":
                    model = HybridRuleArchitecture(
                        **v3_runner.HYBRID_STABLE_KWARGS
                    )
                    is_hybrid = True
                else:
                    raise ValueError(method)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=ConvergenceWarning)
                    model.fit(X[tr], y_tr, feature_names=names)
                res = v3_runner._rule_evaluation(
                    model, X[va], y_va, is_hybrid=is_hybrid
                )
                mk = f"{rep}:{method}"
                split_metrics[str(seed)][key][mk] = {
                    **res["metrics"],
                    "own_class_rule_coverage":
                        res["own_class_rule_coverage"],
                    "accuracy_on_accepted": res["accuracy_on_accepted"],
                    "n_rules": res["n_rules"],
                    "exact_decomposition_max_abs_error":
                        res["exact_decomposition_max_abs_error"],
                    "coverage": res["own_class_rule_coverage"],
                    "exact_ok": res["exact_decomposition_ok"],
                }
            for mk in METHODS:
                m = split_metrics[str(seed)][key][mk]
                rows.append({
                    "seed": int(seed), "dataset": key, "method": mk,
                    **m,
                })
        print(json.dumps({
            "seed": seed,
            "macro_ba": {
                mk: round(float(np.mean([
                    split_metrics[str(seed)][k][mk]["balanced_accuracy"]
                    for k in data
                ])), 4)
                for mk in METHODS
            },
        }, ensure_ascii=False), flush=True)

    report: dict[str, Any] = {
        "status": "complete",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "seeds": list(SEEDS),
        "official_test_arrays_read": False,
        "datasets": list(data),
        "methods": list(METHODS),
        "per_seed_dataset": split_metrics,
        "summary": {},
        "paired_comparisons": {},
        "checks": {
            "protocol_present": protocol_sha256 is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "all_exact_decomposition_ok": bool(all(
                split_metrics[str(s)][k][mk].get(
                    "exact_decomposition_max_abs_error"
                ) is None or
                split_metrics[str(s)][k][mk][
                    "exact_decomposition_max_abs_error"
                ] < 1e-10
                for s in SEEDS for k in data for mk in METHODS
            )),
            "n_splits_per_dataset": len(SEEDS),
            "wall_seconds": float(time.time() - t0),
        },
    }

    # Summaries.
    summary: dict[str, Any] = {}
    for mk in METHODS:
        macro_bas = []
        per_ds: dict[str, list[float]] = {k: [] for k in data}
        coverage = []
        acc_accepted = []
        for seed in SEEDS:
            vals = []
            for key in data:
                m = split_metrics[str(seed)][key][mk]
                per_ds[key].append(float(m["balanced_accuracy"]))
                vals.append(float(m["balanced_accuracy"]))
                if m.get("coverage") is not None:
                    coverage.append(float(m["coverage"]))
                if m.get("accuracy_on_accepted") is not None:
                    acc_accepted.append(float(m["accuracy_on_accepted"]))
            macro_bas.append(float(np.mean(vals)))
        summary[mk] = {
            "macro_ba_mean": float(np.mean(macro_bas)),
            "macro_ba_std": float(np.std(macro_bas)),
            "macro_ba_per_seed": macro_bas,
            "per_dataset_mean": {
                k: float(np.mean(v)) for k, v in per_ds.items()
            },
            "per_dataset_std": {
                k: float(np.std(v)) for k, v in per_ds.items()
            },
            "coverage_mean": float(np.mean(coverage)) if coverage else None,
            "accepted_accuracy_mean": (
                float(np.mean(acc_accepted)) if acc_accepted else None
            ),
        }
    report["summary"] = summary

    # Paired comparisons of hybrid variants vs comparators per dataset×seed.
    comps = [
        ("local_segment:hybrid_bank",
         "local_segment:logistic_regression"),
        ("local_segment:hybrid_stable",
         "local_segment:logistic_regression"),
        ("local_segment:hybrid_stable", "local_segment:v2_bank"),
        ("local_segment:hybrid_stable",
         "local_segment:extra_trees"),
        ("catch24:hybrid_stable", "catch24:logistic_regression"),
        ("local_segment:hybrid_stable", "minirocket_2000"),
    ]
    for a, b in comps:
        deltas = []
        per_ds_deltas: dict[str, list[float]] = {k: [] for k in data}
        wins = 0
        for seed in SEEDS:
            for key in data:
                da = split_metrics[str(seed)][key][a]["balanced_accuracy"]
                db = split_metrics[str(seed)][key][b]["balanced_accuracy"]
                dpp = float((da - db) * 100.0)
                deltas.append(dpp)
                per_ds_deltas[key].append(dpp)
                if dpp > 0:
                    wins += 1
        report["paired_comparisons"][f"{a} vs {b}"] = {
            "n_cells": len(deltas),
            "mean_delta_pp": float(np.mean(deltas)),
            "std_delta_pp": float(np.std(deltas)),
            "min_delta_pp": float(np.min(deltas)),
            "max_delta_pp": float(np.max(deltas)),
            "wins": int(wins),
            "per_dataset_mean_delta_pp": {
                k: float(np.mean(v)) for k, v in per_ds_deltas.items()
            },
            "per_dataset_wins": {
                k: int(sum(x > 0 for x in v))
                for k, v in per_ds_deltas.items()
            },
        }
    manifest_text = json.dumps(
        _json_safe(manifest), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"
    (out / "frozen_splits.json").write_text(manifest_text)
    report["frozen_splits_sha256"] = hashlib.sha256(
        manifest_text.encode()
    ).hexdigest()
    (out / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False,
                   allow_nan=False) + "\n"
    )
    fields = [
        "seed", "dataset", "method", "accuracy", "balanced_accuracy",
        "macro_f1", "worst_class_recall", "own_class_rule_coverage",
        "accuracy_on_accepted", "n_rules",
        "exact_decomposition_max_abs_error",
    ]
    with (out / "summary.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for row in rows:
            wr.writerow({k: row.get(k) for k in fields})
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/rule_evidence_v3_repeated_cv_2026_12_18"),
    )
    p.add_argument("--aeon-cache", type=Path, default=AEON_CACHE)
    args = p.parse_args()
    run(args.out, aeon_cache=args.aeon_cache)


if __name__ == "__main__":
    main()
