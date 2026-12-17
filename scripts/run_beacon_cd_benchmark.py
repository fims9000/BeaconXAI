#!/usr/bin/env python3
"""Experimental benchmark for BEACON-CD Class-Descriptive Audit.

Tests the predeclared primary hypothesis on fresh UEA datasets:

  pairwise class-specific discriminative characteristic descriptions improve
  error detection under a limited number of characteristic checks compared
  with global feature selection and model confidence.

Only official TRAIN arrays are used during validation development; official
TEST is loaded and evaluated only in frozen TEST mode.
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
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.class_descriptive import BeaconCD
from beaconxai.concept_adapters import time_series_window_features
from beaconxai.rule_evidence import RuleEvidenceArchitecture

SEED = 20261220
VALIDATION_FRACTION = 0.30
BOOTSTRAP = 1000
PROTOCOL = "artifacts/beacon_cd_protocol_2026-12-18.md"
AEON_CACHE = Path("data/aeon_cache")
DATASETS = [
    ("ecg5000", "ECG5000"),
    ("self_regulation_scp1", "SelfRegulationSCP1"),
    ("self_regulation_scp2", "SelfRegulationSCP2"),
    ("finger_movements", "FingerMovements"),
]
FEATURE_KINDS = (
    "mean", "std", "min", "max", "rms", "mad", "q25", "q75",
    "fft0", "fft1", "fft2", "fft3",
)
BEACON_CD_CONFIG = dict(
    quantiles=(0.1, 0.25, 0.5, 0.75, 0.9),
    tree_depth_pair=2,
    tree_depth_class=3,
    min_tree_leaf=3,
    alpha=1.0,
    max_pair_features=5,
    max_class_features=5,
    max_global_features=5,
    lambda_cost=0.01,
    min_gain=0.0,
    min_support_count=3,
    pool_size=80,
    adaptive_budget=3,
    adaptive_pool_size=80,
    stability_splits=5,
    stability_fraction=0.8,
    logistic_C=1.0,
    seed=SEED,
)
PRIMARY_BUDGET = 3
BUDGET_GRID = [1, 2, 3, 5]
BEACON_R_CONFIG = dict(
    max_depth=3, min_samples_leaf=3, max_rules_per_class=8,
    min_precision=0.5, min_class_support=0.0, C=0.5, seed=SEED,
)
PRIMARY_METHODS = [
    "confidence",
    "entropy",
    "trust_score",
    "global_feature_selection",
    "class_specific_feature_selection",
    "beacon_cd_static",
    "beacon_cd_static_logistic",
    "beacon_cd_adaptive",
    "beacon_r",
    "error_classifier_logistic",
]


def _array_sha256(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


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


def _feature_names(n_channels: int) -> list[str]:
    return [
        f"{kind}_ch{ch}"
        for kind in FEATURE_KINDS
        for ch in range(n_channels)
    ]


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
        "feature_names": _feature_names(x_raw.shape[1]),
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
    # map test labels using TRAIN's class mapping later; return raw strings
    X = time_series_window_features(x_raw.transpose(0, 2, 1), n_fft_bands=4)
    return X, np.asarray(y_raw).astype(str)


def _base_model() -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=300, max_features="sqrt", min_samples_leaf=1,
        random_state=SEED, n_jobs=-1,
    )


def _error_aurc(errors: np.ndarray, risk: np.ndarray) -> float | None:
    errors = np.asarray(errors, dtype=float)
    risk = np.asarray(risk, dtype=float)
    if len(errors) == 0:
        return None
    order = np.argsort(risk, kind="stable")
    cum = np.cumsum(errors[order])
    curve = cum / np.arange(1, len(errors) + 1)
    return float(np.mean(curve))


def _risk_metrics(
    y_true: np.ndarray,
    predicted: np.ndarray,
    risk: np.ndarray,
    *,
    checks: float = 0.0,
    fit_seconds: float | None = None,
    audit_seconds: float | None = None,
    model_queries: int = 0,
) -> dict[str, Any]:
    err = (predicted != y_true).astype(int)
    risk = np.asarray(risk, dtype=float)
    n_err = int(err.sum())
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "n_errors": n_err,
        "error_rate": float(n_err / max(1, len(y_true))),
        "mean_checks": float(checks),
        "fit_seconds": fit_seconds,
        "audit_seconds": audit_seconds,
        "model_queries": int(model_queries),
        "auprc_error": (
            float(average_precision_score(err, risk))
            if 0 < n_err < len(y_true) else None
        ),
        "aurc_error": _error_aurc(err, risk) if 0 < n_err < len(y_true) else None,
        "auroc_error": (
            float(roc_auc_score(err, risk))
            if 0 < n_err < len(y_true) else None
        ),
    }
    return out


def _trust_score_risk(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_query: np.ndarray,
    pred_idx: np.ndarray,
    n_classes: int,
    k: int = 10,
) -> np.ndarray:
    """Trust-score-style kNN ratio baseline (higher risk = lower trust)."""
    scaler = StandardScaler().fit(X_fit)
    Z_fit = scaler.transform(X_fit)
    Z_q = scaler.transform(X_query)
    k_eff = max(1, min(k, len(Z_fit)))
    q_n = len(Z_q)
    d_class = np.full((q_n, n_classes), np.inf, dtype=float)
    fit_sq = np.sum(Z_fit * Z_fit, axis=1)
    for c in range(n_classes):
        mask = y_fit == c
        if not mask.any():
            continue
        Zc = Z_fit[mask]
        c_sq = fit_sq[mask]
        # chunk to bound memory
        chunk = 512
        for start in range(0, q_n, chunk):
            stop = min(q_n, start + chunk)
            Zq = Z_q[start:stop]
            d2 = (
                np.sum(Zq * Zq, axis=1)[:, None]
                + c_sq[None, :] - 2.0 * Zq @ Zc.T
            )
            d2 = np.maximum(d2, 0.0)
            d = np.sqrt(d2)
            kk = min(k_eff, d.shape[1])
            part = np.partition(d, kk - 1, axis=1)[:, :kk]
            d_class[start:stop, c] = part.mean(axis=1)
    rows = np.arange(q_n)
    d_pred = d_class[rows, pred_idx]
    d_other = d_class.copy()
    d_other[rows, pred_idx] = np.inf
    d_other_min = np.min(d_other, axis=1)
    eps = 1e-12
    return d_pred / np.maximum(d_other_min, eps)


def _error_classifier_risk(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    base_model: ExtraTreesClassifier,
    X_query: np.ndarray,
) -> tuple[np.ndarray, float]:
    t0 = time.time()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_pred = np.zeros(len(y_fit), dtype=int)
    for tr, va in skf.split(X_fit, y_fit):
        m = clone(base_model)
        m.fit(X_fit[tr], y_fit[tr])
        oof_pred[va] = m.predict(X_fit[va])
    oof_err = (oof_pred != y_fit).astype(int)
    scaler = StandardScaler().fit(X_fit)
    Z_fit = scaler.transform(X_fit)
    Z_q = scaler.transform(X_query)
    if len(np.unique(oof_err)) < 2:
        constant = float(oof_err.mean())
        return np.full(len(X_query), constant), float(time.time() - t0)
    err_clf = LogisticRegression(
        C=1.0, max_iter=5000, solver="lbfgs", random_state=SEED
    )
    err_clf.fit(Z_fit, oof_err)
    risk = err_clf.predict_proba(Z_q)[:, 1]
    return risk, float(time.time() - t0)


def _audit_beacon_cd_all(
    model: BeaconCD,
    X_query: np.ndarray,
    base_proba: np.ndarray,
    base_pred: np.ndarray,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    out = model.audit(X_query, base_proba=base_proba, mode="static_pairwise")
    results["beacon_cd_static"] = {
        "risk": out["risk"], "checks": float(out["mean_checks"]),
        "seconds": float(time.time() - t0),
    }
    t0 = time.time()
    out_log = model.audit(X_query, base_proba=base_proba,
                          mode="static_pairwise", aggregation="logistic")
    results["beacon_cd_static_logistic"] = {
        "risk": out_log["risk"], "checks": float(out_log["mean_checks"]),
        "seconds": float(time.time() - t0),
    }
    t0 = time.time()
    out_ad = model.audit(X_query, base_proba=base_proba,
                         mode="adaptive_pairwise")
    results["beacon_cd_adaptive"] = {
        "risk": out_ad["risk"], "checks": float(out_ad["mean_checks"]),
        "seconds": float(time.time() - t0),
    }
    t0 = time.time()
    out_gl = model.audit(X_query, base_proba=base_proba, mode="global")
    results["global_feature_selection"] = {
        "risk": out_gl["risk"], "checks": float(out_gl["mean_checks"]),
        "seconds": float(time.time() - t0),
    }
    t0 = time.time()
    out_cl = model.audit(X_query, base_proba=base_proba, mode="class_specific")
    results["class_specific_feature_selection"] = {
        "risk": out_cl["risk"], "checks": float(out_cl["mean_checks"]),
        "seconds": float(time.time() - t0),
    }
    budget_curves: dict[str, dict[str, Any]] = {}
    for budget in BUDGET_GRID:
        for name, mode, agg in (
            ("global_feature_selection", "global", "llr"),
            ("beacon_cd_static", "static_pairwise", "llr"),
            ("beacon_cd_adaptive", "adaptive_pairwise", "llr"),
            ("beacon_cd_static_logistic", "static_pairwise", "logistic"),
        ):
            t0 = time.time()
            out_b = model.audit(
                X_query, base_proba=base_proba, mode=mode,
                aggregation=agg, budget=budget,
            )
            budget_curves.setdefault(name, {})[str(budget)] = {
                "risk": out_b["risk"],
                "checks": float(out_b["mean_checks"]),
                "seconds": float(time.time() - t0),
            }
    return results, budget_curves


def _metrics_block_from_audit(
    y_test: np.ndarray,
    pred: np.ndarray,
    risk: np.ndarray,
    checks: float,
    audit_seconds: float,
    fit_seconds: float | None = None,
) -> dict[str, Any]:
    return _risk_metrics(
        y_test, pred, risk, checks=checks,
        fit_seconds=fit_seconds, audit_seconds=audit_seconds,
        model_queries=0,
    )


def _macro_summary(report: dict[str, Any]) -> dict[str, Any]:
    datasets = report["datasets"]
    names = list(datasets)
    B = str(PRIMARY_BUDGET)

    def get_metric(dataset: dict[str, Any], arm: str, field: str,
                   budget: int | None = None) -> list[float]:
        vals = []
        for key in names:
            d = datasets[key]
            if budget is not None and arm in d.get("budget_curves", {}):
                met = d["budget_curves"][arm].get(str(budget), {})
            else:
                met = d.get("methods", {}).get(arm, {})
            v = met.get(field)
            if v is not None:
                vals.append(float(v))
        return vals

    arm_specs = []
    for arm in PRIMARY_METHODS:
        arm_specs.append((arm, arm, None))
    for arm in (
        "global_feature_selection", "beacon_cd_static",
        "beacon_cd_adaptive", "beacon_cd_static_logistic",
    ):
        arm_specs.append((f"{arm}_b{PRIMARY_BUDGET}", arm, PRIMARY_BUDGET))
    macro_methods: dict[str, Any] = {}
    for label, arm, budget in arm_specs:
        auprc = get_metric(report["datasets"], arm, "auprc_error", budget)
        aurc = get_metric(report["datasets"], arm, "aurc_error", budget)
        checks = get_metric(report["datasets"], arm, "mean_checks", budget)
        macro_methods[label] = {
            "n_datasets_with_metric": len(auprc),
            "macro_auprc_error": float(np.mean(auprc)) if auprc else None,
            "macro_aurc_error": float(np.mean(aurc)) if aurc else None,
            "macro_mean_checks": float(np.mean(checks)) if checks else None,
        }

    conf = macro_methods["confidence"]
    glob = macro_methods[f"global_feature_selection_b{PRIMARY_BUDGET}"]
    primary_variants = {}
    for label in (
        f"beacon_cd_static_b{PRIMARY_BUDGET}",
        f"beacon_cd_adaptive_b{PRIMARY_BUDGET}",
    ):
        m = macro_methods[label]
        auprc_ok = (
            m["macro_auprc_error"] is not None
            and conf["macro_auprc_error"] is not None
            and glob["macro_auprc_error"] is not None
            and m["macro_auprc_error"] > conf["macro_auprc_error"]
            and m["macro_auprc_error"] > glob["macro_auprc_error"]
        )
        aurc_ok = (
            m["macro_aurc_error"] is not None
            and conf["macro_aurc_error"] is not None
            and glob["macro_aurc_error"] is not None
            and m["macro_aurc_error"] < conf["macro_aurc_error"]
            and m["macro_aurc_error"] < glob["macro_aurc_error"]
        )
        per_dataset_wins = 0
        for key in names:
            d = datasets[key]
            cand = d.get("budget_curves", {}).get(
                "beacon_cd_static" if "static" in label else "beacon_cd_adaptive",
                {}
            ).get(B, {})
            c_au = d["methods"]["confidence"].get("auprc_error")
            g_au = d["budget_curves"].get(
                "global_feature_selection", {}
            ).get(B, {}).get("auprc_error")
            c_ar = d["methods"]["confidence"].get("aurc_error")
            g_ar = d["budget_curves"].get(
                "global_feature_selection", {}
            ).get(B, {}).get("aurc_error")
            x_au = cand.get("auprc_error")
            x_ar = cand.get("aurc_error")
            if (
                x_au is not None and c_au is not None and g_au is not None
                and x_au > c_au and x_au > g_au
                and x_ar is not None and c_ar is not None and g_ar is not None
                and x_ar < c_ar and x_ar < g_ar
            ):
                per_dataset_wins += 1
        primary_variants[label] = {
            "auprc_above_confidence": bool(
                m["macro_auprc_error"] is not None
                and conf["macro_auprc_error"] is not None
                and m["macro_auprc_error"] > conf["macro_auprc_error"]
            ),
            "auprc_above_global_b": bool(
                m["macro_auprc_error"] is not None
                and glob["macro_auprc_error"] is not None
                and m["macro_auprc_error"] > glob["macro_auprc_error"]
            ),
            "aurc_below_confidence": bool(
                m["macro_aurc_error"] is not None
                and conf["macro_aurc_error"] is not None
                and m["macro_aurc_error"] < conf["macro_aurc_error"]
            ),
            "aurc_below_global_b": bool(
                m["macro_aurc_error"] is not None
                and glob["macro_aurc_error"] is not None
                and m["macro_aurc_error"] < glob["macro_aurc_error"]
            ),
            "wins_both_auprc_and_aurc": bool(auprc_ok and aurc_ok),
            "per_dataset_wins_count": int(per_dataset_wins),
        }
    primary_met = any(
        v["wins_both_auprc_and_aurc"] for v in primary_variants.values()
    )
    return {
        "primary_budget": PRIMARY_BUDGET,
        "methods": macro_methods,
        "primary_variants": primary_variants,
        "primary_hypothesis_met": bool(primary_met),
        "adaptive_vs_static_budget": {
            "adaptive_auprc_minus_static": (
                float(
                    macro_methods[f"beacon_cd_adaptive_b{PRIMARY_BUDGET}"]["macro_auprc_error"]
                    - macro_methods[f"beacon_cd_static_b{PRIMARY_BUDGET}"]["macro_auprc_error"]
                )
                if macro_methods[f"beacon_cd_adaptive_b{PRIMARY_BUDGET}"]["macro_auprc_error"] is not None
                and macro_methods[f"beacon_cd_static_b{PRIMARY_BUDGET}"]["macro_auprc_error"] is not None
                else None
            ),
            "adaptive_aurc_minus_static": (
                float(
                    macro_methods[f"beacon_cd_adaptive_b{PRIMARY_BUDGET}"]["macro_aurc_error"]
                    - macro_methods[f"beacon_cd_static_b{PRIMARY_BUDGET}"]["macro_aurc_error"]
                )
                if macro_methods[f"beacon_cd_adaptive_b{PRIMARY_BUDGET}"]["macro_aurc_error"] is not None
                and macro_methods[f"beacon_cd_static_b{PRIMARY_BUDGET}"]["macro_aurc_error"] is not None
                else None
            ),
        },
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
        "beacon_cd_config": BEACON_CD_CONFIG,
        "beacon_r_config": BEACON_R_CONFIG,
        "primary_budget": PRIMARY_BUDGET,
        "budget_grid": BUDGET_GRID,
        "datasets": {},
    }
    raw_test_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, d in problems.items():
        meta: dict[str, Any] = {
            "aeon_name": d["aeon_name"],
            "n_train_official": int(len(d["y_train"])),
            "n_features": int(d["X_train"].shape[1]),
            "n_classes": int(len(d["classes"])),
            "class_names": d["classes"],
            "split_sizes": {
                "train": int(len(d["train_idx"])),
                "val": int(len(d["val_idx"])),
            },
            "split_hashes": {
                "train_indices": _array_sha256(d["train_idx"]),
                "val_indices": _array_sha256(d["val_idx"]),
                "train_features": _array_sha256(
                    d["X_train"][d["train_idx"]]
                ),
                "val_features": _array_sha256(
                    d["X_train"][d["val_idx"]]
                ),
            },
        }
        if mode == "test":
            X_test, y_test_raw = _load_test_features(
                key, d["aeon_name"], Path(aeon_cache)
            )
            # map test labels using TRAIN class mapping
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
        "beacon_cd_config": BEACON_CD_CONFIG,
        "beacon_r_config": BEACON_R_CONFIG,
        "primary_budget": PRIMARY_BUDGET,
        "datasets": {},
        "summary": [],
        "checks": {},
        "wall_seconds": None,
    }
    summary_rows = []
    for key, d in problems.items():
        X_all = d["X_train"]
        y_all = d["y_train"]
        if mode == "test":
            fit_idx = np.concatenate([d["train_idx"], d["val_idx"]])
            X_test, y_test = raw_test_data[key]
            eval_name = "test"
        else:
            fit_idx = d["train_idx"]
            X_test = X_all[d["val_idx"]]
            y_test = y_all[d["val_idx"]]
            eval_name = "val"
        X_fit = X_all[fit_idx]
        y_fit = y_all[fit_idx]

        t_begin = time.time()
        base = _base_model()
        base.fit(X_fit, y_fit)
        base_fit_s = float(time.time() - t_begin)
        base_proba = base.predict_proba(X_test)
        base_pred = base.predict(X_test)
        base_acc = float(accuracy_score(y_test, base_pred))
        base_bal = float(balanced_accuracy_score(y_test, base_pred))
        base_metrics = {
            "accuracy": base_acc,
            "balanced_accuracy": base_bal,
            "n_errors": int(np.sum(base_pred != y_test)),
            "error_rate": float(np.mean(base_pred != y_test)),
        }

        n2 = len(X_test)
        all_methods: dict[str, dict[str, Any]] = {}
        budget_curves_out: dict[str, dict[str, Any]] = {}

        # Confidence and entropy baselines
        all_methods["confidence"] = {
            "risk": 1.0 - np.max(base_proba, axis=1),
            "checks": 0.0, "seconds": 0.0,
        }
        p_safe = np.clip(base_proba, 1e-300, 1.0)
        all_methods["entropy"] = {
            "risk": -np.sum(base_proba * np.log(p_safe), axis=1),
            "checks": 0.0, "seconds": 0.0,
        }
        # Trust score
        t0 = time.time()
        all_methods["trust_score"] = {
            "risk": _trust_score_risk(
                X_fit, y_fit, X_test, base_pred, len(d["classes"]), k=10
            ),
            "checks": 0.0, "seconds": float(time.time() - t0),
        }
        # Error classifier
        t0 = time.time()
        ec_risk, ec_sec = _error_classifier_risk(
            X_fit, y_fit, base, X_test
        )
        all_methods["error_classifier_logistic"] = {
            "risk": ec_risk, "checks": 0.0, "seconds": ec_sec,
        }
        # BEACON-R baseline
        t0 = time.time()
        br = RuleEvidenceArchitecture(**BEACON_R_CONFIG)
        br.fit(X_fit, y_fit, feature_names=d["feature_names"])
        br_fit_s = float(time.time() - t0)
        t0 = time.time()
        br_ev = br.class_evidence(X_test)
        br_k = len(d["classes"])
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
        # BEACON-CD descriptions
        t0 = time.time()
        cd = BeaconCD(**BEACON_CD_CONFIG)
        cd.fit(X_fit, y_fit, feature_names=d["feature_names"])
        cd_fit_s = float(time.time() - t0)
        cd_results, cd_curves = _audit_beacon_cd_all(
            cd, X_test, base_proba, base_pred
        )
        for name, val in cd_results.items():
            val["fit_seconds"] = cd_fit_s
            all_methods[name] = val
        budget_curves_out = cd_curves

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
            method_reports[name] = _metrics_block_from_audit(
                y_test, base_pred, val["risk"], val["checks"], val["seconds"],
                fit_seconds=fit_s,
            )
        budget_reports: dict[str, Any] = {}
        for name, curves in budget_curves_out.items():
            budget_reports[name] = {}
            for b, val in curves.items():
                budget_reports[name][b] = _metrics_block_from_audit(
                    y_test, base_pred, val["risk"], val["checks"],
                    val["seconds"], fit_seconds=cd_fit_s,
                )

        # Sample audit explanations and category counts on first 10 objects.
        out_ex = cd.audit(
            X_test[: min(10, n2)], base_proba=base_proba[: min(10, n2)],
            mode="static_pairwise", return_explanations=True,
        )
        category_counts = {
            str(k): int(np.sum(out_ex["categories"] == k))
            for k in ("consistent", "ambiguous", "potential_error",
                      "insufficient_knowledge")
        }
        dataset_report = {
            "aeon_name": d["aeon_name"],
            "eval_split": eval_name,
            "n_fit": int(len(fit_idx)),
            "n_eval": int(len(y_test)),
            "n_features": int(X_fit.shape[1]),
            "classes": d["classes"],
            "base_model": "ExtraTreesClassifier(n_estimators=300, max_features=sqrt, min_samples_leaf=1)",
            "base_fit_seconds": base_fit_s,
            "base_metrics": base_metrics,
            "beacon_cd_selection_summary": cd.selection_summary(),
            "beacon_cd_fit_seconds": cd_fit_s,
            "methods": method_reports,
            "budget_curves": budget_reports,
            "sample_audit_categories_first10": category_counts,
            "sample_audit_explanations_first10": out_ex["explanations"],
        }
        report["datasets"][key] = dataset_report
        for name, met in method_reports.items():
            row = {
                "dataset": key, "method": name, "budget": "full",
                **{k: met.get(k) for k in (
                    "n", "n_errors", "error_rate", "mean_checks",
                    "auprc_error", "aurc_error", "auroc_error",
                    "fit_seconds", "audit_seconds",
                )},
            }
            summary_rows.append(row)
        for name, curves in budget_reports.items():
            for b, met in curves.items():
                row = {
                    "dataset": key, "method": name, "budget": b,
                    **{k: met.get(k) for k in (
                        "n", "n_errors", "error_rate", "mean_checks",
                        "auprc_error", "aurc_error", "auroc_error",
                        "fit_seconds", "audit_seconds",
                    )},
                }
                summary_rows.append(row)
        print(json.dumps({
            "dataset": key, "eval": eval_name,
            "base_accuracy": base_acc,
            "base_balanced_accuracy": base_bal,
            "base_errors": base_metrics["n_errors"],
            "cd_selected_pairs": cd.selection_summary()["pair_set_size_mean"],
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
    report["macro_summary"] = _macro_summary(report)
    report["wall_seconds"] = float(time.time() - t_start)
    report["checks"] = {
        "protocol_present": protocol_sha256 is not None,
        "mode": mode,
        "official_test_arrays_read": mode == "test",
        "frozen_split_manifest_written_before_model_fit": True,
        "frozen_splits_sha256": manifest_sha256,
        "primary_hypothesis_met": report["macro_summary"]["primary_hypothesis_met"],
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
    p.add_argument("--out", type=Path, default=Path("results/beacon_cd"))
    p.add_argument("--aeon-cache", type=Path, default=AEON_CACHE)
    p.add_argument("--mode", choices=["val", "test"], default="val")
    p.add_argument("--datasets", nargs="*", default=None,
                   choices=[k for k, _ in DATASETS])
    args = p.parse_args()
    run(args.out, aeon_cache=args.aeon_cache, mode=args.mode,
        which=args.datasets)


if __name__ == "__main__":
    main()
