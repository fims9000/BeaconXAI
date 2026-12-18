#!/usr/bin/env python3
"""Exploratory external check on fresh multivariate datasets (TRAIN only)."""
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.rule_evidence_v2 import extract_catch22_features
from beaconxai.rule_evidence_v3 import (
    HybridRuleArchitecture,
    extract_local_multichannel_features,
)
from beaconxai.rule_evidence_v4 import (
    extract_multiscale_local_features,
    fit_shapelet_features,
)
from scripts import run_rule_evidence_benchmark as bench
from scripts import run_rule_evidence_v3_exploratory as v3_runner
from scripts import run_rule_evidence_v4_exploratory as v4_runner

PROTOCOL = "artifacts/rule_evidence_v5_external_protocol_2026-12-18.md"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
DATASETS = [
    ("cricket", "Cricket", "cache"),
    ("japanese_vowels_eq", "JapaneseVowels_eq", "bundled"),
]
AEON_CACHE = Path("/tmp/opencode/aeon_cache")
BASELINE_SPECS = [
    ("current12", "extra_trees"),
    ("catch24", "logistic_regression"),
    ("local_segment", "extra_trees"),
    ("local_segment", "logistic_regression"),
    ("local_multiscale", "extra_trees"),
    ("local_multiscale", "logistic_regression"),
    ("shapelet", "extra_trees"),
    ("local_shapelet", "extra_trees"),
    ("local_shapelet", "logistic_regression"),
]
RULE_SPECS = [
    ("local_segment", "hybrid_v3_stable"),
    ("local_segment", "compact_hybrid"),
    ("local_shapelet", "compact_hybrid"),
]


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


def _load_raw(
    key: str, aeon_name: str, source: str, cache: Path
) -> dict[str, Any]:
    cache.mkdir(parents=True, exist_ok=True)
    kwargs = dict(name=aeon_name, split="train")
    if source == "cache":
        kwargs["extract_path"] = str(cache)
    x_raw, y_raw = load_classification(**kwargs)
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError(f"{key}: expected finite equal-length TRAIN arrays")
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
    multiscale, multiscale_names = extract_multiscale_local_features(
        windows, segment_counts=(2, 4, 8), min_segment_length=8
    )
    return {
        "key": key,
        "aeon_name": aeon_name,
        "windows": windows,
        "y": y,
        "classes": classes,
        "raw_shape": list(x_raw.shape),
        "features": {
            "current12": (X_current, bench._feature_names(n_channels)),
            "catch24": (X_catch24, names24),
            "local_segment": (local, local_names),
            "local_multiscale": (multiscale, multiscale_names),
        },
    }


def run(
    out: Path,
    *,
    aeon_cache: Path = AEON_CACHE,
) -> dict[str, Any]:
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
        key: _load_raw(key, aeon_name, source, Path(aeon_cache))
        for key, aeon_name, source in DATASETS
    }
    manifest: dict[str, Any] = {
        "status": "frozen_before_external_validation",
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
            "train_sha256": _array_sha256(d["windows"]),
            "splits": {},
        }
    all_metrics: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        str(s): {} for s in SEEDS
    }
    rows: list[dict[str, Any]] = []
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
            shp = fit_shapelet_features(
                d["windows"][tr], y_tr, d["windows"][va],
                n_shapelet_samples=300, max_shapelets=30, seed=seed,
            )
            X_local, local_names = d["features"]["local_segment"]
            reps = {
                "current12": (
                    d["features"]["current12"][0][tr],
                    d["features"]["current12"][0][va],
                    d["features"]["current12"][1],
                ),
                "catch24": (
                    d["features"]["catch24"][0][tr],
                    d["features"]["catch24"][0][va],
                    d["features"]["catch24"][1],
                ),
                "local_segment": (
                    X_local[tr], X_local[va], local_names,
                ),
                "local_multiscale": (
                    d["features"]["local_multiscale"][0][tr],
                    d["features"]["local_multiscale"][0][va],
                    d["features"]["local_multiscale"][1],
                ),
                "shapelet": (shp["train"], shp["val"], shp["names"]),
                "local_shapelet": (
                    np.concatenate([X_local[tr], shp["train"]], axis=1),
                    np.concatenate([X_local[va], shp["val"]], axis=1),
                    list(local_names) + list(shp["names"]),
                ),
            }
            all_metrics[str(seed)][key] = {}
            ceil = v3_runner._fit_ceiling_minirocket(
                d["windows"][tr], y_tr, d["windows"][va], y_va
            )
            all_metrics[str(seed)][key]["minirocket_2000"] = {
                **ceil, "coverage": None, "accuracy_on_accepted": None,
                "n_rules": None, "exact_decomposition_max_abs_error": None,
            }
            for rep, kind in BASELINE_SPECS:
                Xtr, Xva, _ = reps[rep]
                m = v4_runner._fit_baseline(Xtr, y_tr, Xva, y_va, kind)
                mk = f"{rep}:{kind}"
                all_metrics[str(seed)][key][mk] = {
                    **m, "coverage": None, "accuracy_on_accepted": None,
                    "n_rules": None,
                    "exact_decomposition_max_abs_error": None,
                }
            for rep, method in RULE_SPECS:
                Xtr, Xva, names = reps[rep]
                model = v4_runner._make_hybrid(method, seed)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=ConvergenceWarning)
                    model.fit(Xtr, y_tr, feature_names=names)
                res = v4_runner._rule_result_v4(model, Xva, y_va)
                mk = f"{rep}:{method}"
                all_metrics[str(seed)][key][mk] = {
                    **res["metrics"],
                    "coverage": res["own_class_rule_coverage"],
                    "accuracy_on_accepted": res["accuracy_on_accepted"],
                    "n_rules": res["n_rules"],
                    "n_base_features": res["n_base_features"],
                    "base_features_nonzero_weight":
                        res["base_features_nonzero_weight"],
                    "rules_nonzero_weight": res["rules_nonzero_weight"],
                    "worst_true_class_rule_coverage":
                        res["worst_true_class_rule_coverage"],
                    "exact_decomposition_max_abs_error":
                        res["exact_decomposition_max_abs_error"],
                    "exact_ok": res["exact_decomposition_ok"],
                }
            for mk, m in all_metrics[str(seed)][key].items():
                rows.append({
                    "seed": seed, "dataset": key, "method": mk, **m,
                })
        print(json.dumps({
            "seed": seed,
            "macro_ba_by_dataset": {
                key: {
                    mk: round(float(
                        all_metrics[str(seed)][key][mk]["balanced_accuracy"]
                    ), 4)
                    for mk in sorted(all_metrics[str(seed)][key])
                }
                for key in data
            },
            "elapsed": round(float(time.time() - t0), 1),
        }, ensure_ascii=False), flush=True)

    methods = sorted(all_metrics[str(SEEDS[0])][next(iter(data))])
    summary: dict[str, Any] = {}
    for mk in methods:
        per_ds: dict[str, list[float]] = {k: [] for k in data}
        coverage = []
        acc_acc = []
        exact = True
        n_rules = []
        for seed in SEEDS:
            for key in data:
                m = all_metrics[str(seed)][key][mk]
                per_ds[key].append(float(m["balanced_accuracy"]))
                if m.get("coverage") is not None:
                    coverage.append(float(m["coverage"]))
                if m.get("accuracy_on_accepted") is not None:
                    acc_acc.append(float(m["accuracy_on_accepted"]))
                if m.get("n_rules") is not None:
                    n_rules.append(float(m["n_rules"]))
                err = m.get("exact_decomposition_max_abs_error")
                if err is not None and err >= 1e-10:
                    exact = False
        per_ds_mean = {k: float(np.mean(v)) for k, v in per_ds.items()}
        per_ds_std = {k: float(np.std(v)) for k, v in per_ds.items()}
        summary[mk] = {
            "macro_ba_mean": float(np.mean(list(per_ds_mean.values()))),
            "macro_ba_std": float(np.std([
                np.mean([per_ds[k][i] for k in data])
                for i in range(len(SEEDS))
            ])),
            "per_dataset_mean": per_ds_mean,
            "per_dataset_std": per_ds_std,
            "coverage_mean": float(np.mean(coverage)) if coverage else None,
            "accepted_accuracy_mean": (
                float(np.mean(acc_acc)) if acc_acc else None
            ),
            "n_rules_mean": float(np.mean(n_rules)) if n_rules else None,
            "all_exact_decomposition_ok": bool(exact),
        }
    paired = {}
    comparisons = [
        ("local_segment:extra_trees", "current12:extra_trees"),
        ("local_multiscale:extra_trees", "local_segment:extra_trees"),
        ("local_shapelet:extra_trees", "local_segment:extra_trees"),
        ("local_shapelet:extra_trees", "catch24:logistic_regression"),
        ("local_shapelet:extra_trees", "minirocket_2000"),
        ("local_shapelet:compact_hybrid",
         "local_segment:hybrid_v3_stable"),
        ("local_shapelet:compact_hybrid",
         "local_shapelet:logistic_regression"),
        ("local_shapelet:compact_hybrid",
         "local_shapelet:extra_trees"),
        ("local_shapelet:compact_hybrid", "minirocket_2000"),
    ]
    for a, b in comparisons:
        if a not in summary or b not in summary:
            continue
        deltas = []
        per_ds_delta: dict[str, list[float]] = {k: [] for k in data}
        wins = 0
        for seed in SEEDS:
            for key in data:
                da = all_metrics[str(seed)][key][a]["balanced_accuracy"]
                db = all_metrics[str(seed)][key][b]["balanced_accuracy"]
                dpp = float((da - db) * 100.0)
                deltas.append(dpp)
                per_ds_delta[key].append(dpp)
                if dpp > 0:
                    wins += 1
        paired[f"{a} vs {b}"] = {
            "mean_delta_pp": float(np.mean(deltas)),
            "std_delta_pp": float(np.std(deltas)),
            "wins": int(wins),
            "n_cells": len(deltas),
            "per_dataset_mean_delta_pp": {
                k: float(np.mean(v)) for k, v in per_ds_delta.items()
            },
            "per_dataset_wins": {
                k: int(sum(x > 0 for x in v))
                for k, v in per_ds_delta.items()
            },
        }
    manifest_text = json.dumps(
        _json_safe(manifest), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"
    (out / "frozen_splits.json").write_text(manifest_text)
    report = {
        "status": "complete",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "frozen_splits_sha256": hashlib.sha256(
            manifest_text.encode()
        ).hexdigest(),
        "seeds": list(SEEDS),
        "official_test_arrays_read": False,
        "datasets": list(data),
        "methods": methods,
        "summary": summary,
        "paired_comparisons": paired,
        "per_seed_dataset": all_metrics,
        "checks": {
            "protocol_present": protocol_sha256 is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "all_exact_decomposition_ok": bool(all(
                v["all_exact_decomposition_ok"] for v in summary.values()
            )),
            "n_splits_per_dataset": len(SEEDS),
            "wall_seconds": float(time.time() - t0),
        },
    }
    (out / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False,
                   allow_nan=False) + "\n"
    )
    fields = [
        "seed", "dataset", "method", "accuracy", "balanced_accuracy",
        "macro_f1", "worst_class_recall", "coverage",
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
        default=Path("artifacts/rule_evidence_v5_external_2026_12_18"),
    )
    p.add_argument("--aeon-cache", type=Path, default=AEON_CACHE)
    args = p.parse_args()
    run(args.out, aeon_cache=args.aeon_cache)


if __name__ == "__main__":
    main()
