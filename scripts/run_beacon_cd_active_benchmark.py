#!/usr/bin/env python3
"""BEACON-CD Active: partial-view base model with additional verification checks.

This is a separate follow-up experiment on fresh datasets.  The base model
observes only cheap time-domain window statistics; the auditor can evaluate
rule characteristics built from all features, including additional quantile /
spectral characteristics, at an explicit check budget.  The frozen BEACON-CD
protocol and artifacts are untouched.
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.class_descriptive import BeaconCD
from beaconxai.concept_adapters import time_series_window_features
from beaconxai.rule_evidence import RuleEvidenceArchitecture
from scripts import run_beacon_cd_benchmark as base_bench

SEED = 20261220
VALIDATION_FRACTION = 0.30
PROTOCOL = "artifacts/beacon_cd_active_protocol_2026-12-18.md"
AEON_CACHE = Path("data/aeon_cache")
DATASETS = [
    ("plane", "Plane"),
    ("trace", "Trace"),
    ("lsst", "LSST"),
    ("articulary_word_recognition", "ArticularyWordRecognition"),
]
BASE_KINDS = ("mean", "std", "min", "max", "rms", "mad")
EXTRA_KINDS = ("q25", "q75", "fft0", "fft1", "fft2", "fft3")
BEACON_CD_CONFIG = dict(base_bench.BEACON_CD_CONFIG)
BEACON_R_CONFIG = dict(base_bench.BEACON_R_CONFIG)
PRIMARY_BUDGET = 3
BUDGET_GRID = list(base_bench.BUDGET_GRID)
PRIMARY_METHODS = list(base_bench.PRIMARY_METHODS)


def _array_sha256(a: np.ndarray) -> str:
    return base_bench._array_sha256(a)


def _json_safe(value: Any) -> Any:
    return base_bench._json_safe(value)


def _feature_names(n_channels: int) -> list[str]:
    return base_bench._feature_names(n_channels)


def _feature_indices(n_channels: int) -> tuple[list[int], list[int]]:
    names = _feature_names(n_channels)
    base_idx = [
        i for i, name in enumerate(names)
        if name.split("_ch")[0] in BASE_KINDS
    ]
    extra_idx = [
        i for i, name in enumerate(names)
        if name.split("_ch")[0] in EXTRA_KINDS
    ]
    if not base_idx or not extra_idx or len(base_idx) + len(extra_idx) != len(names):
        raise RuntimeError("invalid base/extra feature split")
    return base_idx, extra_idx


def _load_train(name: str, aeon_name: str, cache: Path) -> dict[str, Any]:
    cache.mkdir(parents=True, exist_ok=True)
    x_raw, y_raw = load_classification(
        name=aeon_name, split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError(f"{name}: expected finite 3-D UEA TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    X = time_series_window_features(x_raw.transpose(0, 2, 1), n_fft_bands=4)
    names = _feature_names(x_raw.shape[1])
    base_idx, extra_idx = _feature_indices(x_raw.shape[1])
    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        idx, test_size=VALIDATION_FRACTION, stratify=y,
        random_state=SEED,
    )
    return {
        "key": name,
        "aeon_name": aeon_name,
        "X_train": X,
        "y_train": y,
        "train_idx": np.sort(train_idx.astype(int)),
        "val_idx": np.sort(val_idx.astype(int)),
        "feature_names": names,
        "base_feature_idx": base_idx,
        "extra_feature_idx": extra_idx,
        "classes": classes,
    }


def _load_test_features(
    name: str, aeon_name: str, cache: Path
) -> tuple[np.ndarray, np.ndarray]:
    x_raw, y_raw = load_classification(
        name=aeon_name, split="test", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError(f"{name}: expected finite 3-D UEA TEST arrays")
    X = time_series_window_features(x_raw.transpose(0, 2, 1), n_fft_bands=4)
    return X, np.asarray(y_raw).astype(str)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def run(
    out: Path,
    *,
    aeon_cache: Path = AEON_CACHE,
    mode: str = "val",
    which: list[str] | None = None,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if mode not in {"val", "test"}:
        raise ValueError("mode must be 'val' or 'test'")
    t_start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / PROTOCOL
    protocol_sha256 = (
        hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if protocol_path.is_file() else None
    )
    requested = set(which) if which else {k for k, _ in DATASETS}
    problems = {}
    for key, aeon_name in DATASETS:
        if key in requested:
            problems[key] = _load_train(key, aeon_name, Path(aeon_cache))
    if not problems:
        raise ValueError("no datasets selected")

    manifest: dict[str, Any] = {
        "status": "frozen_before_model_fit" if mode == "test"
                  else "validation_development_only",
        "mode": mode,
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "seed": SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "base_kinds": list(BASE_KINDS),
        "extra_kinds": list(EXTRA_KINDS),
        "beacon_cd_config": BEACON_CD_CONFIG,
        "beacon_r_config": BEACON_R_CONFIG,
        "primary_budget": PRIMARY_BUDGET,
        "budget_grid": BUDGET_GRID,
        "datasets": {},
    }
    raw_test_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, d in problems.items():
        base_idx = d["base_feature_idx"]
        extra_idx = d["extra_feature_idx"]
        meta: dict[str, Any] = {
            "aeon_name": d["aeon_name"],
            "n_train_official": int(len(d["y_train"])),
            "n_features": int(d["X_train"].shape[1]),
            "n_base_features": len(base_idx),
            "n_extra_features": len(extra_idx),
            "base_feature_indices": base_idx,
            "extra_feature_indices": extra_idx,
            "base_feature_names": [d["feature_names"][i] for i in base_idx],
            "extra_feature_names": [d["feature_names"][i] for i in extra_idx],
            "n_classes": int(len(d["classes"])),
            "class_names": d["classes"],
            "split_sizes": {
                "train": int(len(d["train_idx"])),
                "val": int(len(d["val_idx"])),
            },
            "split_hashes": {
                "train_indices": _array_sha256(d["train_idx"]),
                "val_indices": _array_sha256(d["val_idx"]),
                "train_features": _array_sha256(d["X_train"][d["train_idx"]]),
                "val_features": _array_sha256(d["X_train"][d["val_idx"]]),
            },
        }
        if mode == "test":
            X_test, y_test_raw = _load_test_features(
                key, d["aeon_name"], Path(aeon_cache)
            )
            mapping = {label: i for i, label in enumerate(d["classes"])}
            unknown = sorted(set(y_test_raw.tolist()) - set(mapping))
            if unknown:
                raise ValueError(f"{key}: unseen TEST class labels: {unknown}")
            y_test = np.asarray([mapping[v] for v in y_test_raw], dtype=int)
            raw_test_data[key] = (X_test, y_test)
            meta["split_sizes"]["test"] = int(len(y_test))
            meta["split_hashes"]["test_features"] = _array_sha256(X_test)
            meta["split_hashes"]["test_labels"] = _array_sha256(y_test)
            meta["official_test_arrays_read"] = True
        else:
            meta["official_test_arrays_read"] = False
        manifest["datasets"][key] = meta
    manifest_text = json.dumps(
        _json_safe(manifest), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"
    (out / "frozen_splits.json").write_text(manifest_text)
    manifest_sha256 = hashlib.sha256(manifest_text.encode()).hexdigest()

    report: dict[str, Any] = {
        "status": "complete",
        "mode": mode,
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "frozen_splits_sha256": manifest_sha256,
        "seed": SEED,
        "base_kinds": list(BASE_KINDS),
        "extra_kinds": list(EXTRA_KINDS),
        "beacon_cd_config": BEACON_CD_CONFIG,
        "beacon_r_config": BEACON_R_CONFIG,
        "primary_budget": PRIMARY_BUDGET,
        "datasets": {},
        "summary": [],
        "macro_summary": {},
        "checks": {},
        "wall_seconds": None,
    }
    summary_rows = []
    for key, d in problems.items():
        X_all = d["X_train"]
        y_all = d["y_train"]
        base_idx = np.asarray(d["base_feature_idx"], dtype=int)
        extra_idx = np.asarray(d["extra_feature_idx"], dtype=int)
        if mode == "test":
            fit_idx = np.concatenate([d["train_idx"], d["val_idx"]])
            X_test_full, y_test = raw_test_data[key]
            eval_name = "test"
        else:
            fit_idx = d["train_idx"]
            X_test_full = X_all[d["val_idx"]]
            y_test = y_all[d["val_idx"]]
            eval_name = "val"
        X_fit_full = X_all[fit_idx]
        X_fit_base = X_fit_full[:, base_idx]
        X_test_base = X_test_full[:, base_idx]
        y_fit = y_all[fit_idx]
        n2 = len(X_test_full)

        t0 = time.time()
        base = base_bench._base_model()
        base.fit(X_fit_base, y_fit)
        base_fit_s = float(time.time() - t0)
        base_proba = base.predict_proba(X_test_base)
        base_pred = base.predict(X_test_base)
        base_metrics = {
            **_metrics(y_test, base_pred),
            "n_errors": int(np.sum(base_pred != y_test)),
            "error_rate": float(np.mean(base_pred != y_test)),
        }

        all_methods: dict[str, dict[str, Any]] = {}
        all_methods["confidence"] = {
            "risk": 1.0 - np.max(base_proba, axis=1),
            "checks": 0.0, "seconds": 0.0,
        }
        p_safe = np.clip(base_proba, 1e-300, 1.0)
        all_methods["entropy"] = {
            "risk": -np.sum(base_proba * np.log(p_safe), axis=1),
            "checks": 0.0, "seconds": 0.0,
        }
        t0 = time.time()
        all_methods["trust_score"] = {
            "risk": base_bench._trust_score_risk(
                X_fit_base, y_fit, X_test_base, base_pred,
                len(d["classes"]), k=10,
            ),
            "checks": 0.0, "seconds": float(time.time() - t0),
        }
        t0 = time.time()
        ec_risk, ec_sec = base_bench._error_classifier_risk(
            X_fit_base, y_fit, base, X_test_base
        )
        all_methods["error_classifier_logistic"] = {
            "risk": ec_risk, "checks": 0.0, "seconds": ec_sec,
        }
        t0 = time.time()
        br = RuleEvidenceArchitecture(**BEACON_R_CONFIG)
        br.fit(X_fit_full, y_fit, feature_names=d["feature_names"])
        br_fit_s = float(time.time() - t0)
        t0 = time.time()
        br_ev = br.class_evidence(X_test_full)
        br_risk = np.empty(n2, dtype=float)
        for i in range(n2):
            row = br_ev[i]
            p = int(base_pred[i])
            other = row.copy()
            other[p] = -np.inf
            br_risk[i] = float(np.max(other) - row[p])
        all_methods["beacon_r"] = {
            "risk": br_risk, "checks": 0.0,
            "seconds": float(time.time() - t0),
            "fit_seconds": br_fit_s,
        }

        t0 = time.time()
        cd = BeaconCD(**BEACON_CD_CONFIG)
        cd.fit(X_fit_full, y_fit, feature_names=d["feature_names"])
        cd_fit_s = float(time.time() - t0)
        cd_results, cd_curves = base_bench._audit_beacon_cd_all(
            cd, X_test_full, base_proba, base_pred
        )
        for name, val in cd_results.items():
            val["fit_seconds"] = cd_fit_s
            all_methods[name] = val

        method_reports: dict[str, Any] = {}
        for name in PRIMARY_METHODS:
            if name not in all_methods:
                continue
            val = all_methods[name]
            fit_s = val.get("fit_seconds")
            if fit_s is None and name in {
                "beacon_cd_static", "beacon_cd_static_logistic",
                "beacon_cd_adaptive", "global_feature_selection",
                "class_specific_feature_selection",
            }:
                fit_s = cd_fit_s
            method_reports[name] = base_bench._metrics_block_from_audit(
                y_test, base_pred, val["risk"], val["checks"], val["seconds"],
                fit_seconds=fit_s,
            )
        budget_reports: dict[str, Any] = {}
        for name, curves in cd_curves.items():
            budget_reports[name] = {}
            for b, val in curves.items():
                budget_reports[name][b] = base_bench._metrics_block_from_audit(
                    y_test, base_pred, val["risk"], val["checks"],
                    val["seconds"], fit_seconds=cd_fit_s,
                )

        out_ex = cd.audit(
            X_test_full[: min(10, n2)],
            base_proba=base_proba[: min(10, n2)],
            mode="static_pairwise", return_explanations=True,
        )
        category_counts = {
            str(k): int(np.sum(out_ex["categories"] == k))
            for k in ("consistent", "ambiguous", "potential_error",
                      "insufficient_knowledge")
        }
        report["datasets"][key] = {
            "aeon_name": d["aeon_name"],
            "eval_split": eval_name,
            "n_fit": int(len(fit_idx)),
            "n_eval": int(len(y_test)),
            "n_features": int(X_fit_full.shape[1]),
            "n_base_features": int(len(base_idx)),
            "n_extra_features": int(len(extra_idx)),
            "base_feature_names": [d["feature_names"][i] for i in base_idx],
            "extra_feature_names": [d["feature_names"][i] for i in extra_idx],
            "classes": d["classes"],
            "base_model": "ExtraTreesClassifier on time-domain base features only",
            "base_fit_seconds": base_fit_s,
            "base_metrics": base_metrics,
            "beacon_cd_selection_summary": cd.selection_summary(),
            "beacon_cd_fit_seconds": cd_fit_s,
            "methods": method_reports,
            "budget_curves": budget_reports,
            "sample_audit_categories_first10": category_counts,
            "sample_audit_explanations_first10": out_ex["explanations"],
        }
        for name, met in method_reports.items():
            summary_rows.append({
                "dataset": key, "method": name, "budget": "full",
                **{k: met.get(k) for k in (
                    "n", "n_errors", "error_rate", "mean_checks",
                    "auprc_error", "aurc_error", "auroc_error",
                    "fit_seconds", "audit_seconds",
                )},
            })
        for name, curves in budget_reports.items():
            for b, met in curves.items():
                summary_rows.append({
                    "dataset": key, "method": name, "budget": b,
                    **{k: met.get(k) for k in (
                        "n", "n_errors", "error_rate", "mean_checks",
                        "auprc_error", "aurc_error", "auroc_error",
                        "fit_seconds", "audit_seconds",
                    )},
                })
        print(json.dumps({
            "dataset": key, "eval": eval_name,
            "base_accuracy": base_metrics["accuracy"],
            "base_balanced_accuracy": base_metrics["balanced_accuracy"],
            "base_errors": base_metrics["n_errors"],
            "methods": {
                name: {
                    "auprc": method_reports[name]["auprc_error"],
                    "aurc": method_reports[name]["aurc_error"],
                    "checks": method_reports[name]["mean_checks"],
                }
                for name in method_reports
            },
        }, ensure_ascii=False), flush=True)

    report["summary"] = summary_rows
    report["macro_summary"] = base_bench._macro_summary(report)
    report["wall_seconds"] = float(time.time() - t_start)
    report["checks"] = {
        "protocol_present": protocol_sha256 is not None,
        "mode": mode,
        "official_test_arrays_read": mode == "test",
        "frozen_split_manifest_written_before_model_fit": True,
        "frozen_splits_sha256": manifest_sha256,
        "primary_hypothesis_met": report["macro_summary"]["primary_hypothesis_met"],
        "base_model_uses_only_base_features": True,
        "descriptions_use_all_features": True,
    }
    (out / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    if summary_rows:
        with (out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/beacon_cd_active"))
    p.add_argument("--aeon-cache", type=Path, default=AEON_CACHE)
    p.add_argument("--mode", choices=["val", "test"], default="val")
    p.add_argument("--datasets", nargs="*", default=None,
                   choices=[k for k, _ in DATASETS])
    args = p.parse_args()
    run(args.out, aeon_cache=args.aeon_cache, mode=args.mode,
        which=args.datasets)


if __name__ == "__main__":
    main()
