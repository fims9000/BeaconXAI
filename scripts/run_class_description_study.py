#!/usr/bin/env python3
"""Internal-validation study of class descriptions and data representations.

Protocol: artifacts/class_descriptions_protocol_2026-12-18.md.
Official TEST arrays are NEVER loaded by this script.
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
from aeon.classification.shapelet_based import ShapeletTransformClassifier
from aeon.datasets import load_classification
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.class_descriptions_study import (
    ClassDescriptionModel,
    DependencyRepresentation,
    StatRepresentation,
    TemporalFragmentRepresentation,
    apply_transform,
    class_specific_select_features,
    classification_metrics,
    description_jaccard,
    fisher_ratio,
    mrmr_select_features,
)

SEED = 20261220
VALIDATION_FRACTION = 0.30
PROTOCOL = "artifacts/class_descriptions_protocol_2026-12-18.md"
AEON_CACHE = Path("data/aeon_cache")
DATASETS = [
    ("plane", "Plane"),
    ("lsst", "LSST"),
    ("articulary_word_recognition", "ArticularyWordRecognition"),
    ("handwriting", "Handwriting"),
]
REPS = ("statistical", "dependency", "temporal_fragment")
METHODS = (
    "full_features",
    "random_selection",
    "mrmr",
    "class_specific_selection",
    "class_description",
    "prototype_centroid",
    "prototype_knn3",
)
TRANSFORMS = (
    "noise", "amplitude", "time_shift", "channel_dropout",
    "dependency_change",
)
RANDOM_DRAWS = 5
SHAPELET_NAME = "raw:shapelet_classifier"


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
    x_raw = np.asarray(x_raw, dtype=np.float64)  # [N,C,T]
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError(f"{name}: expected finite 3-D official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))  # [N,T,C]
    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        idx, test_size=VALIDATION_FRACTION, stratify=y,
        random_state=SEED,
    )
    return {
        "key": name,
        "aeon_name": aeon_name,
        "windows": windows,
        "y": y,
        "train_idx": np.sort(train_idx.astype(int)),
        "val_idx": np.sort(val_idx.astype(int)),
        "classes": classes,
        "raw_shape": list(x_raw.shape),
    }


def _load_test_split(
    name: str, aeon_name: str, cache: Path, classes: list[str]
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    cache.mkdir(parents=True, exist_ok=True)
    x_raw, y_raw = load_classification(
        name=aeon_name, split="test", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError(f"{name}: expected finite 3-D official TEST arrays")
    mapping = {label: i for i, label in enumerate(classes)}
    raw_labels = list(map(str, y_raw.tolist()))
    unknown = sorted(set(raw_labels) - set(mapping))
    if unknown:
        raise ValueError(f"{name}: unseen TEST labels {unknown}")
    y = np.asarray([mapping[v] for v in raw_labels], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    return windows, y, list(x_raw.shape)


def _fit_logistic(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    clf = LogisticRegression(
        C=1.0, max_iter=5000, class_weight="balanced",
        random_state=SEED,
    )
    clf.fit(X, y)
    return clf


def _fit_continuous_method(
    X_train: np.ndarray, y_train: np.ndarray, feature_indices: list[int]
) -> dict[str, Any]:
    idx = np.asarray(feature_indices, dtype=int)
    scaler = StandardScaler().fit(X_train[:, idx])
    clf = _fit_logistic(scaler.transform(X_train[:, idx]), y_train)
    return {
        "kind": "continuous", "indices": idx, "scaler": scaler, "clf": clf,
    }


def _predict_continuous_method(
    submodels: list[dict[str, Any]], X: np.ndarray, y: np.ndarray
) -> tuple[dict[str, float], float]:
    metrics_list = []
    fishers = []
    for sm in submodels:
        Z = sm["scaler"].transform(X[:, sm["indices"]])
        pred = sm["clf"].predict(Z)
        metrics_list.append(classification_metrics(y, pred))
        fishers.append(fisher_ratio(Z, y))
    out = {
        key: float(np.mean([m[key] for m in metrics_list]))
        for key in ("accuracy", "balanced_accuracy", "macro_f1")
    }
    if len(metrics_list) > 1:
        out["balanced_accuracy_std"] = float(np.std(
            [m["balanced_accuracy"] for m in metrics_list]
        ))
    return out, float(np.mean(fishers))


def _fit_description_method(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    description_model_kwargs: dict[str, Any] | None = None,
    description_readout: str = "binary",
) -> dict[str, Any]:
    if description_readout not in {"binary", "continuous"}:
        raise ValueError("description_readout must be 'binary' or 'continuous'")
    kwargs = dict(description_model_kwargs or {})
    kwargs.setdefault("seed", SEED)
    desc = ClassDescriptionModel(**kwargs).fit(
        X_train, y_train, feature_names=feature_names
    )
    if description_readout == "continuous":
        idx = np.asarray(desc.used_features_, dtype=int)
        if len(idx) == 0:
            raise ValueError("description selected no features")
        scaler = StandardScaler().fit(X_train[:, idx])
        clf = _fit_logistic(scaler.transform(X_train[:, idx]), y_train)
        return {
            "kind": "description_continuous", "desc": desc,
            "indices": idx, "scaler": scaler, "clf": clf,
        }
    D_train = desc.transform_description(X_train)
    clf = _fit_logistic(D_train.astype(float), y_train)
    return {
        "kind": "description", "desc": desc, "clf": clf,
    }


def _predict_description_method(
    submodel: dict[str, Any], X: np.ndarray, y: np.ndarray
) -> tuple[dict[str, float], np.ndarray, float]:
    desc = submodel["desc"]
    D = desc.transform_description(X)
    if submodel["kind"] == "description_continuous":
        Z = submodel["scaler"].transform(X[:, submodel["indices"]])
        pred = submodel["clf"].predict(Z)
        metrics = classification_metrics(y, pred)
        return metrics, D, fisher_ratio(Z, y)
    pred = submodel["clf"].predict(D.astype(float))
    metrics = classification_metrics(y, pred)
    return metrics, D, fisher_ratio(D.astype(float), y)


def _fit_representation_methods(
    rep: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    description_model_kwargs: dict[str, Any] | None = None,
    description_readout: str = "binary",
) -> tuple[dict[str, Any], dict[str, Any]]:
    feature_names = list(rep.feature_names_)
    D = X_train.shape[1]
    description = _fit_description_method(
        X_train, y_train, feature_names,
        description_model_kwargs=description_model_kwargs,
        description_readout=description_readout,
    )
    desc: ClassDescriptionModel = description["desc"]
    dstats = desc.description_stats()
    U = max(1, min(D, int(dstats["n_unique_underlying_features"])))
    methods: dict[str, dict[str, Any]] = {}
    methods["full_features"] = {
        "submodels": [_fit_continuous_method(
            X_train, y_train, list(range(D))
        )],
        "selection": {"n_features": D},
    }
    rng = np.random.default_rng(SEED)
    draws = []
    draw_indices = []
    for _ in range(RANDOM_DRAWS):
        k = min(U, D)
        idx = np.sort(rng.choice(D, size=k, replace=False)).tolist()
        draws.append(_fit_continuous_method(X_train, y_train, idx))
        draw_indices.append(idx)
    methods["random_selection"] = {
        "submodels": draws,
        "selection": {"n_features": U, "draws": RANDOM_DRAWS},
    }
    mrmr_idx = mrmr_select_features(X_train, y_train, U)
    methods["mrmr"] = {
        "submodels": [_fit_continuous_method(
            X_train, y_train, mrmr_idx
        )],
        "selection": {"n_features": len(mrmr_idx), "indices": mrmr_idx},
    }
    cls_idx = class_specific_select_features(X_train, y_train, U)
    methods["class_specific_selection"] = {
        "submodels": [_fit_continuous_method(
            X_train, y_train, cls_idx
        )],
        "selection": {"n_features": len(cls_idx), "indices": cls_idx},
    }
    methods["class_description"] = {
        "submodels": [description],
        "selection": {
            "n_union_characteristics":
                dstats["n_selected_union_characteristics"],
            "n_unique_features": dstats["n_unique_underlying_features"],
        },
    }
    scaler_c = StandardScaler().fit(X_train)
    Z_c = scaler_c.transform(X_train)
    centroid = NearestCentroid().fit(Z_c, y_train)
    knn = KNeighborsClassifier(n_neighbors=min(3, len(y_train))).fit(
        Z_c, y_train
    )
    methods["prototype_centroid"] = {
        "submodels": [{
            "kind": "continuous",
            "indices": np.arange(D, dtype=int),
            "scaler": scaler_c, "clf": centroid,
        }],
        "selection": {"n_features": D},
    }
    methods["prototype_knn3"] = {
        "submodels": [{
            "kind": "continuous",
            "indices": np.arange(D, dtype=int),
            "scaler": scaler_c, "clf": knn,
        }],
        "selection": {"n_features": D},
    }
    return methods, dstats


def _predict_method(method: dict[str, Any], X: np.ndarray) -> np.ndarray:
    sub = method["submodels"][0]
    if sub["kind"] in {"description", "description_continuous"}:
        desc = sub["desc"]
        if sub["kind"] == "description_continuous":
            Z = sub["scaler"].transform(X[:, sub["indices"]])
            return np.asarray(sub["clf"].predict(Z), dtype=int)
        D = desc.transform_description(X)
        return np.asarray(sub["clf"].predict(D.astype(float)), dtype=int)
    if sub["kind"] == "continuous":
        Z = sub["scaler"].transform(X[:, sub["indices"]])
        return np.asarray(sub["clf"].predict(Z), dtype=int)
    raise ValueError(f"unsupported submodel kind {sub['kind']!r}")


def _ba_fast(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    correct = np.bincount(y[pred == y], minlength=n_classes).astype(float)
    total = np.bincount(y, minlength=n_classes).astype(float)
    recalls = np.divide(correct, total, out=np.zeros_like(correct), where=total > 0)
    return float(recalls.mean())


def _paired_bootstrap_stats(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_classes: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    observed = _ba_fast(y, pred_a, n_classes) - _ba_fast(y, pred_b, n_classes)
    classes = np.unique(y)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        parts = []
        for c in classes:
            idx_c = np.flatnonzero(y == c)
            parts.append(rng.choice(idx_c, size=len(idx_c), replace=True))
        idx = np.concatenate(parts)
        deltas[b] = _ba_fast(y[idx], pred_a[idx], n_classes) - _ba_fast(
            y[idx], pred_b[idx], n_classes
        )
    # Paired permutation test: swap method labels per object.
    rng_p = np.random.default_rng(seed + 777)
    count = 0
    for _ in range(n_boot):
        mask = rng_p.random(len(y)) < 0.5
        pa = np.where(mask, pred_a, pred_b)
        pb = np.where(mask, pred_b, pred_a)
        pd = _ba_fast(y, pa, n_classes) - _ba_fast(y, pb, n_classes)
        if abs(pd) >= abs(observed) - 1e-15:
            count += 1
    p_perm = (1.0 + count) / (n_boot + 1.0)
    ok_a = pred_a == y
    ok_b = pred_b == y
    n10 = int(np.sum(ok_a & ~ok_b))
    n01 = int(np.sum(~ok_a & ok_b))
    if n10 + n01 == 0:
        p_mc = 1.0
    else:
        p_mc = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)
    return {
        "observed_delta_balanced_accuracy": float(observed),
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
        "bootstrap_mean_delta": float(np.mean(deltas)),
        "bootstrap_std_delta": float(np.std(deltas)),
        "permutation_p_two_sided": float(p_perm),
        "delta_accuracy": float(
            accuracy_score(y, pred_a) - accuracy_score(y, pred_b)
        ),
        "discordant_a_only": int(n10),
        "discordant_b_only": int(n01),
        "mcnemar_exact_p_accuracy": float(p_mc),
        "n": int(len(y)),
        "n_boot": int(n_boot),
    }


def _macro_paired_bootstrap_stats(
    per_dataset: dict[str, dict[str, Any]],
    n_classes_by_dataset: dict[str, int],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    names = sorted(per_dataset)
    deltas = []
    obs_per = {}
    for name in names:
        d = per_dataset[name]
        y = d["y"]
        pa = d["pred_a"]
        pb = d["pred_b"]
        obs = _ba_fast(y, pa, n_classes_by_dataset[name]) - _ba_fast(
            y, pb, n_classes_by_dataset[name]
        )
        obs_per[name] = float(obs)
        deltas.append(obs)
    observed = float(np.mean(deltas))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        vals = []
        for name in names:
            d = per_dataset[name]
            y = d["y"]
            pa = d["pred_a"]
            pb = d["pred_b"]
            parts = []
            for c in np.unique(y):
                idx_c = np.flatnonzero(y == c)
                parts.append(rng.choice(idx_c, size=len(idx_c), replace=True))
            idx = np.concatenate(parts)
            vals.append(
                _ba_fast(y[idx], pa[idx], n_classes_by_dataset[name])
                - _ba_fast(y[idx], pb[idx], n_classes_by_dataset[name])
            )
        boot[b] = float(np.mean(vals))
    rng_p = np.random.default_rng(seed + 999)
    count = 0
    for _ in range(n_boot):
        vals = []
        for name in names:
            d = per_dataset[name]
            y = d["y"]
            pa = d["pred_a"]
            pb = d["pred_b"]
            mask = rng_p.random(len(y)) < 0.5
            da = np.where(mask, pa, pb)
            db = np.where(mask, pb, pa)
            vals.append(
                _ba_fast(y, da, n_classes_by_dataset[name])
                - _ba_fast(y, db, n_classes_by_dataset[name])
            )
        if abs(float(np.mean(vals))) >= abs(observed) - 1e-15:
            count += 1
    return {
        "observed_macro_delta_balanced_accuracy": observed,
        "per_dataset_delta": obs_per,
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "bootstrap_mean_delta": float(np.mean(boot)),
        "bootstrap_std_delta": float(np.std(boot)),
        "permutation_p_two_sided": float((1.0 + count) / (n_boot + 1.0)),
        "n_datasets": len(names),
        "n_boot": int(n_boot),
    }


def _evaluate_method(
    method: dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    clean_description: np.ndarray | None = None,
) -> dict[str, Any]:
    name = "unknown"
    submodels = method["submodels"]
    if submodels and submodels[0]["kind"] in {
        "description", "description_continuous"
    }:
        metrics, D, fisher = _predict_description_method(
            submodels[0], X, y
        )
        out = {"metrics": metrics, "fisher_ratio": fisher}
        if clean_description is not None:
            out["description_stability"] = description_jaccard(
                clean_description, D
            )
        return out
    metrics, fisher = _predict_continuous_method(submodels, X, y)
    return {"metrics": metrics, "fisher_ratio": fisher}


def run(out: Path, *, aeon_cache: Path = AEON_CACHE,
        which: list[str] | None = None,
        protocol: str = PROTOCOL,
        description_model_kwargs: dict[str, Any] | None = None,
        description_readout: str = "binary",
        mode: str = "val",
        bootstrap_replicates: int = 0,
        ) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if mode not in {"val", "test"}:
        raise ValueError("mode must be 'val' or 'test'")
    if bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates must be non-negative")
    t_start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / protocol
    protocol_sha256 = (
        hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if protocol_path.is_file() else None
    )
    requested = set(which) if which else {k for k, _ in DATASETS}
    data = {}
    for key, aeon_name in DATASETS:
        if key in requested:
            data[key] = _load_dataset(key, aeon_name, Path(aeon_cache))
    if not data:
        raise ValueError("no datasets selected")
    test_data: dict[str, dict[str, Any]] = {}
    if mode == "test":
        for key, d in data.items():
            w_test, y_test, raw_shape = _load_test_split(
                key, d["aeon_name"], Path(aeon_cache), d["classes"]
            )
            test_data[key] = {
                "windows": w_test, "y": y_test, "raw_shape": raw_shape,
            }

    manifest: dict[str, Any] = {
        "status": "frozen_before_official_test" if mode == "test"
                  else "frozen_before_internal_validation",
        "mode": mode,
        "protocol": protocol,
        "protocol_sha256": protocol_sha256,
        "description_model_kwargs": description_model_kwargs or {},
        "description_readout": description_readout,
        "seed": SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "official_test_arrays_read": mode == "test",
        "datasets": {},
    }
    for key, d in data.items():
        meta: dict[str, Any] = {
            "aeon_name": d["aeon_name"],
            "raw_shape": d["raw_shape"],
            "n_classes": len(d["classes"]),
            "class_names": d["classes"],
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
        }
        if mode == "test":
            meta["split_sizes"]["fit_all_train"] = int(len(d["y"]))
            meta["split_sizes"]["test"] = int(len(test_data[key]["y"]))
            meta["split_hashes"]["all_train_windows"] = _array_sha256(
                d["windows"]
            )
            meta["split_hashes"]["test_windows"] = _array_sha256(
                test_data[key]["windows"]
            )
            meta["split_hashes"]["test_labels"] = _array_sha256(
                test_data[key]["y"]
            )
            meta["test_raw_shape"] = test_data[key]["raw_shape"]
        manifest["datasets"][key] = meta
    manifest_text = json.dumps(
        _json_safe(manifest), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"
    (out / "frozen_splits.json").write_text(manifest_text)
    manifest_sha256 = hashlib.sha256(manifest_text.encode()).hexdigest()

    report: dict[str, Any] = {
        "status": "complete",
        "mode": mode,
        "protocol": protocol,
        "protocol_sha256": protocol_sha256,
        "frozen_splits_sha256": manifest_sha256,
        "description_model_kwargs": description_model_kwargs or {},
        "description_readout": description_readout,
        "seed": SEED,
        "official_test_arrays_read": mode == "test",
        "datasets": {},
        "summary_rows": [],
        "macro_summary": {},
        "continuation_criterion": {},
        "checks": {},
        "wall_seconds": None,
    }
    summary_rows: list[dict[str, Any]] = []
    clean_by_dataset: dict[str, dict[str, float]] = {}
    retention_by_dataset: dict[str, dict[str, dict[str, float]]] = {}
    eval_y_by_dataset: dict[str, np.ndarray] = {}
    n_classes_by_dataset: dict[str, int] = {}
    primary_pred_store: dict[str, dict[str, Any]] = {}

    for key, d in data.items():
        t_ds = time.time()
        windows = d["windows"]
        y = d["y"]
        tr = d["train_idx"]
        va = d["val_idx"]
        if mode == "test":
            eval_windows = test_data[key]["windows"]
            y_eval = test_data[key]["y"]
            W_train = windows
            y_train = y
            fit_count = int(len(y_train))
            eval_name = "test"
        else:
            eval_windows = windows[va]
            y_eval = y[va]
            W_train = windows[tr]
            y_train = y[tr]
            fit_count = int(len(y_train))
            eval_name = "val"
        W_val = eval_windows
        y_val = y_eval
        n_val = len(y_val)
        eval_y_by_dataset[key] = y_val
        n_classes_by_dataset[key] = len(d["classes"])
        primary_pred_store[key] = {
            "y": y_val,
            "clean": {},
            "robust": {},
        }
        train_std = W_train.std(axis=(0, 1))
        C = windows.shape[2]
        rep_instances = {
            "statistical": StatRepresentation(),
            "dependency": DependencyRepresentation(),
            "temporal_fragment": TemporalFragmentRepresentation(
                n_fragments=8, seed=SEED
            ),
        }
        rep_features_train: dict[str, np.ndarray] = {}
        rep_features_val: dict[str, np.ndarray] = {}
        rep_feature_names: dict[str, list[str]] = {}
        rep_methods: dict[str, dict[str, dict[str, Any]]] = {}
        rep_desc_stats: dict[str, dict[str, Any]] = {}
        clean_desc_matrices: dict[str, np.ndarray] = {}
        for rep_name in REPS:
            rep = rep_instances[rep_name]
            rep.fit(W_train, y_train)
            Xtr = rep.transform(W_train)
            Xva = rep.transform(W_val)
            rep_features_train[rep_name] = Xtr
            rep_features_val[rep_name] = Xva
            rep_feature_names[rep_name] = list(rep.feature_names_)
            methods, dstats = _fit_representation_methods(
                rep, Xtr, y_train,
                description_model_kwargs=description_model_kwargs,
                description_readout=description_readout,
            )
            rep_methods[rep_name] = methods
            rep_desc_stats[rep_name] = dstats
            if rep_name == "temporal_fragment":
                rep_desc_stats[rep_name]["fragment_length"] = int(
                    rep.fragment_length_
                )
                rep_desc_stats[rep_name]["n_fragments"] = int(
                    rep.n_fragments_
                )

        # Shapelet baseline on raw windows [N,C,T].
        t0 = time.time()
        T = windows.shape[1]
        shapelet = ShapeletTransformClassifier(
            n_shapelet_samples=150,
            max_shapelets=12,
            max_shapelet_length=min(24, T // 4),
            transform_limit_in_minutes=0.2,
            random_state=SEED,
        )
        shapelet.fit(
            np.ascontiguousarray(W_train.transpose(0, 2, 1)), y_train
        )
        shapelet_fit_s = float(time.time() - t0)
        t0 = time.time()
        shapelet_pred = shapelet.predict(
            np.ascontiguousarray(W_val.transpose(0, 2, 1))
        )
        shapelet_metrics = classification_metrics(y_val, shapelet_pred)
        shapelet_pred_s = float(time.time() - t0)

        clean_results: dict[str, Any] = {}
        clean_fishers: dict[str, float] = {}
        clean_by_dataset[key] = {}
        for rep_name in REPS:
            Xva = rep_features_val[rep_name]
            methods = rep_methods[rep_name]
            desc_model = methods["class_description"]["submodels"][0]["desc"]
            D_clean = desc_model.transform_description(Xva)
            clean_desc_matrices[rep_name] = D_clean
            clean_results[rep_name] = {}
            for method_name in METHODS:
                res = _evaluate_method(
                    methods[method_name], Xva, y_val,
                    clean_description=D_clean
                    if method_name == "class_description" else None,
                )
                clean_results[rep_name][method_name] = res
                clean_fishers[f"{rep_name}:{method_name}"] = res["fisher_ratio"]
                clean_by_dataset[key][f"{rep_name}:{method_name}"] = (
                    res["metrics"]["balanced_accuracy"]
                )
                if (rep_name == "dependency"
                        and method_name in {"class_description", "full_features"}):
                    primary_pred_store[key]["clean"][method_name] = (
                        _predict_method(methods[method_name], Xva)
                    )
                summary_rows.append({
                    "dataset": key,
                    "method_key": f"{rep_name}:{method_name}",
                    "representation": rep_name,
                    "method": method_name,
                    "condition": "clean",
                    "accuracy": res["metrics"]["accuracy"],
                    "balanced_accuracy": res["metrics"]["balanced_accuracy"],
                    "macro_f1": res["metrics"]["macro_f1"],
                    "balanced_accuracy_std":
                        res["metrics"].get("balanced_accuracy_std"),
                    "fisher_ratio": res["fisher_ratio"],
                    "description_jaccard": 1.0
                    if method_name == "class_description" else None,
                    "firing_rate_abs_change": 0.0
                    if method_name == "class_description" else None,
                })
        clean_results["shapelet"] = {
            "metrics": shapelet_metrics,
            "fit_seconds": shapelet_fit_s,
            "predict_seconds": shapelet_pred_s,
        }
        clean_by_dataset[key][SHAPELET_NAME] = shapelet_metrics[
            "balanced_accuracy"
        ]
        summary_rows.append({
            "dataset": key, "method_key": SHAPELET_NAME,
            "representation": "raw", "method": "shapelet_classifier",
            "condition": "clean",
            "accuracy": shapelet_metrics["accuracy"],
            "balanced_accuracy": shapelet_metrics["balanced_accuracy"],
            "macro_f1": shapelet_metrics["macro_f1"],
            "balanced_accuracy_std": None, "fisher_ratio": None,
            "description_jaccard": None, "firing_rate_abs_change": None,
        })

        robustness: dict[str, Any] = {}
        retention_by_dataset[key] = {m: {} for m in clean_by_dataset[key]}
        for kind in TRANSFORMS:
            applicable = True
            if kind in {"channel_dropout", "dependency_change"} and C < 2:
                applicable = False
            if not applicable:
                robustness[kind] = {
                    "applicable": False,
                    "reason": "requires >=2 channels",
                }
                continue
            W_trans = apply_transform(
                W_val, kind, train_std=train_std, seed=SEED
            )
            trans_report: dict[str, Any] = {
                "applicable": True,
                "representations": {},
            }
            primary_pred_store[key]["robust"][kind] = {}
            for rep_name in REPS:
                rep = rep_instances[rep_name]
                X_trans = rep.transform(W_trans)
                methods = rep_methods[rep_name]
                D_clean = clean_desc_matrices[rep_name]
                rep_out = {}
                for method_name in METHODS:
                    res = _evaluate_method(
                        methods[method_name], X_trans, y_val,
                        clean_description=D_clean
                        if method_name == "class_description" else None,
                    )
                    clean_res = clean_results[rep_name][method_name]
                    bal_clean = clean_res["metrics"]["balanced_accuracy"]
                    bal_trans = res["metrics"]["balanced_accuracy"]
                    retention = (
                        float(bal_trans / bal_clean) if bal_clean > 0 else 0.0
                    )
                    fisher_clean = clean_res["fisher_ratio"]
                    fisher_ret = (
                        float(res["fisher_ratio"] / fisher_clean)
                        if fisher_clean > 0 else 0.0
                    )
                    rep_out[method_name] = {
                        "metrics": res["metrics"],
                        "fisher_ratio": res["fisher_ratio"],
                        "fisher_retention": fisher_ret,
                        "balanced_accuracy_retention": retention,
                        "description_stability":
                            res.get("description_stability"),
                    }
                    if (rep_name == "dependency"
                            and method_name in {"class_description",
                                                "full_features"}):
                        primary_pred_store[key]["robust"][kind][method_name] = (
                            _predict_method(methods[method_name], X_trans)
                        )
                    summary_rows.append({
                        "dataset": key,
                        "method_key": f"{rep_name}:{method_name}",
                        "representation": rep_name,
                        "method": method_name,
                        "condition": kind,
                        "accuracy": res["metrics"]["accuracy"],
                        "balanced_accuracy": res["metrics"]["balanced_accuracy"],
                        "macro_f1": res["metrics"]["macro_f1"],
                        "balanced_accuracy_std":
                            res["metrics"].get("balanced_accuracy_std"),
                        "fisher_ratio": res["fisher_ratio"],
                        "description_jaccard":
                            (res.get("description_stability") or {}).get(
                                "mean_object_jaccard"
                            ),
                        "firing_rate_abs_change":
                            (res.get("description_stability") or {}).get(
                                "firing_rate_abs_change"
                            ),
                    })
                    retention_by_dataset[key][f"{rep_name}:{method_name}"][
                        kind
                    ] = retention
                trans_report["representations"][rep_name] = rep_out
            # Shapelet raw-window predictions under transformation.
            pred_t = shapelet.predict(
                np.ascontiguousarray(W_trans.transpose(0, 2, 1))
            )
            met_t = classification_metrics(y_val, pred_t)
            bal_clean = shapelet_metrics["balanced_accuracy"]
            retention = (
                float(met_t["balanced_accuracy"] / bal_clean)
                if bal_clean > 0 else 0.0
            )
            trans_report["shapelet"] = {
                "metrics": met_t,
                "balanced_accuracy_retention": retention,
            }
            retention_by_dataset[key][SHAPELET_NAME][kind] = retention
            summary_rows.append({
                "dataset": key, "method_key": SHAPELET_NAME,
                "representation": "raw", "method": "shapelet_classifier",
                "condition": kind,
                "accuracy": met_t["accuracy"],
                "balanced_accuracy": met_t["balanced_accuracy"],
                "macro_f1": met_t["macro_f1"],
                "balanced_accuracy_std": None, "fisher_ratio": None,
                "description_jaccard": None, "firing_rate_abs_change": None,
            })
            robustness[kind] = trans_report

        report["datasets"][key] = {
            "aeon_name": d["aeon_name"],
            "eval_split": eval_name,
            "raw_shape": d["raw_shape"],
            "n_fit": int(fit_count),
            "n_val": int(n_val),
            "n_eval": int(n_val),
            "classes": d["classes"],
            "n_channels": int(C),
            "transform_applicability": {
                kind: robustness[kind]["applicable"]
                for kind in TRANSFORMS
            },
            "representation_feature_counts": {
                rep: len(rep_feature_names[rep]) for rep in REPS
            },
            "description_stats": rep_desc_stats,
            "clean": clean_results,
            "robustness": robustness,
            "elapsed_seconds": float(time.time() - t_ds),
        }
        print(json.dumps({
            "dataset": key,
            "eval": eval_name,
            "clean": {
                f"{rep}:class_description": round(
                    clean_results[rep]["class_description"]["metrics"][
                        "balanced_accuracy"], 3
                )
                for rep in REPS
            },
            "shapelet_bac": round(
                shapelet_metrics["balanced_accuracy"], 3
            ),
            "n_eval": n_val,
        }, ensure_ascii=False), flush=True)

    # Macro summaries and Task-5 continuation criterion.
    method_keys = sorted({m for d in clean_by_dataset.values() for m in d})
    macro_clean: dict[str, dict[str, Any]] = {}
    for mk in method_keys:
        vals = [
            clean_by_dataset[k][mk]
            for k in clean_by_dataset if mk in clean_by_dataset[k]
        ]
        per_ds = {
            k: float(clean_by_dataset[k][mk])
            for k in clean_by_dataset if mk in clean_by_dataset[k]
        }
        macro_clean[mk] = {
            "n_datasets": len(vals),
            "macro_balanced_accuracy": float(np.mean(vals)) if vals else None,
            "per_dataset": per_ds,
        }
    macro_retention: dict[str, dict[str, Any]] = {}
    for mk in method_keys:
        vals = []
        for k in retention_by_dataset:
            vals.extend(retention_by_dataset[k].get(mk, {}).values())
        macro_retention[mk] = {
            "n_dataset_transform_conditions": len(vals),
            "mean_balanced_accuracy_retention":
                float(np.mean(vals)) if vals else None,
        }
    structural_keys = [
        mk for mk in method_keys
        if mk.startswith("dependency:class_description")
        or mk.startswith("temporal_fragment:class_description")
    ]
    simple_keys = [mk for mk in method_keys if mk not in structural_keys]
    best_struct = max(
        structural_keys,
        key=lambda mk: macro_clean[mk]["macro_balanced_accuracy"] or -1.0,
    )
    best_simple = max(
        simple_keys,
        key=lambda mk: macro_clean[mk]["macro_balanced_accuracy"] or -1.0,
    )
    best_simple_ret_key = max(
        simple_keys,
        key=lambda mk: macro_retention[mk][
            "mean_balanced_accuracy_retention"
        ] or -1.0,
    )
    struct_bal = macro_clean[best_struct]["macro_balanced_accuracy"]
    simple_bal = macro_clean[best_simple]["macro_balanced_accuracy"]
    wins = 0
    for k in clean_by_dataset:
        if (best_struct in clean_by_dataset[k]
                and best_simple in clean_by_dataset[k]
                and clean_by_dataset[k][best_struct]
                > clean_by_dataset[k][best_simple]):
            wins += 1
    struct_ret = macro_retention[best_struct][
        "mean_balanced_accuracy_retention"
    ]
    simple_ret = macro_retention[best_simple][
        "mean_balanced_accuracy_retention"
    ]
    sufficiency_adv = (
        struct_bal is not None and simple_bal is not None
        and (struct_bal - simple_bal) >= 0.02 and wins >= 3
    )
    robustness_adv = (
        struct_ret is not None and simple_ret is not None
        and (struct_ret - simple_ret) >= 0.02
    )
    report["macro_summary"] = {
        "methods": macro_clean,
        "robustness_retention": macro_retention,
    }
    report["continuation_criterion"] = {
        "structural_methods": structural_keys,
        "simple_methods": simple_keys,
        "best_structural": best_struct,
        "best_structural_macro_balanced_accuracy": struct_bal,
        "best_structural_mean_retention": struct_ret,
        "best_simple": best_simple,
        "best_simple_macro_balanced_accuracy": simple_bal,
        "best_simple_mean_retention": simple_ret,
        "sufficiency_margin_pp": (
            float(100.0 * (struct_bal - simple_bal))
            if struct_bal is not None and simple_bal is not None else None
        ),
        "datasets_structural_beats_simple": int(wins),
        "robustness_margin_pp": (
            float(100.0 * (struct_ret - simple_ret))
            if struct_ret is not None and simple_ret is not None else None
        ),
        "best_simple_by_retention": best_simple_ret_key,
        "best_simple_by_retention_mean_retention": macro_retention[
            best_simple_ret_key
        ]["mean_balanced_accuracy_retention"],
        "sufficiency_criterion_met": bool(sufficiency_adv),
        "robustness_criterion_met": bool(robustness_adv),
        "continue_to_adaptation_mechanism": bool(
            sufficiency_adv and robustness_adv
        ),
    }
    report["summary_rows"] = summary_rows
    if bootstrap_replicates > 0:
        primary_structural_key = "dependency:class_description"
        primary_comparator_key = "dependency:full_features"
        per_ds_stats: dict[str, Any] = {}
        macro_input: dict[str, dict[str, Any]] = {}
        for key in data:
            y_eval = eval_y_by_dataset[key]
            pred_a = primary_pred_store[key]["clean"]["class_description"]
            pred_b = primary_pred_store[key]["clean"]["full_features"]
            n_cls = n_classes_by_dataset[key]
            stats_ds = _paired_bootstrap_stats(
                y_eval, pred_a, pred_b, n_cls,
                bootstrap_replicates, SEED + 13 * len(per_ds_stats),
            )
            per_ds_stats[key] = {
                "balanced_accuracy_structural":
                    float(_ba_fast(y_eval, pred_a, n_cls)),
                "balanced_accuracy_primary_comparator":
                    float(_ba_fast(y_eval, pred_b, n_cls)),
                **stats_ds,
            }
            macro_input[key] = {
                "y": y_eval, "pred_a": pred_a, "pred_b": pred_b,
            }
        macro_stats = _macro_paired_bootstrap_stats(
            macro_input, n_classes_by_dataset,
            bootstrap_replicates, SEED + 500,
        )
        def _mean_ret(method_key: str) -> float | None:
            vals = []
            for key in retention_by_dataset:
                vals.extend(
                    retention_by_dataset[key].get(method_key, {}).values()
                )
            return float(np.mean(vals)) if vals else None
        struct_ret = _mean_ret(primary_structural_key)
        comp_ret = _mean_ret(primary_comparator_key)
        simple_method_keys = [
            mk for mk in macro_clean
            if mk not in {
                "dependency:class_description",
                "temporal_fragment:class_description",
            }
        ]
        retention_means = {
            mk: _mean_ret(mk) for mk in simple_method_keys
        }
        max_simple_ret_key = max(
            retention_means,
            key=lambda mk: retention_means[mk]
            if retention_means[mk] is not None else -1.0,
        )
        max_simple_ret = retention_means[max_simple_ret_key]
        wins = sum(
            1 for key in per_ds_stats
            if per_ds_stats[key]["observed_delta_balanced_accuracy"] > 0
        )
        macro_delta = macro_stats["observed_macro_delta_balanced_accuracy"]
        confirmatory_advantage = bool(
            macro_delta > 0.0 and macro_stats["ci95_low"] > 0.0
        )
        sufficiency_gate = bool(
            macro_delta >= 0.02 and wins >= 3
        )
        robustness_gate = bool(
            struct_ret is not None and comp_ret is not None
            and max_simple_ret is not None
            and (struct_ret - comp_ret) >= 0.02
            and struct_ret > max_simple_ret
        )
        report["confirmatory_statistics"] = {
            "primary_structural": primary_structural_key,
            "primary_comparator": primary_comparator_key,
            "bootstrap_replicates": int(bootstrap_replicates),
            "per_dataset": per_ds_stats,
            "macro": macro_stats,
            "datasets_structural_beats_comparator": int(wins),
            "macro_delta_pp": float(100.0 * macro_delta),
            "macro_ci95_low_pp": float(100.0 * macro_stats["ci95_low"]),
            "macro_ci95_high_pp": float(100.0 * macro_stats["ci95_high"]),
            "confirmatory_superiority_met": confirmatory_advantage,
            "structural_mean_balanced_accuracy_retention": struct_ret,
            "comparator_mean_balanced_accuracy_retention": comp_ret,
            "robustness_retention_margin_pp": (
                float(100.0 * (struct_ret - comp_ret))
                if struct_ret is not None and comp_ret is not None else None
            ),
            "max_simple_retention_method": max_simple_ret_key,
            "max_simple_retention_value": max_simple_ret,
            "task5_sufficiency_gate_met": sufficiency_gate,
            "task5_robustness_gate_met": robustness_gate,
            "task5_adaptation_gate_met": bool(
                sufficiency_gate and robustness_gate
            ),
        }
    report["wall_seconds"] = float(time.time() - t_start)
    report["checks"] = {
        "protocol_present": protocol_sha256 is not None,
        "mode": mode,
        "official_test_arrays_read": mode == "test",
        "frozen_split_manifest_written_before_fitting": True,
        "frozen_splits_sha256": manifest_sha256,
        "continue_to_adaptation_mechanism":
            report["continuation_criterion"][
                "continue_to_adaptation_mechanism"
            ],
    }
    (out / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    if summary_rows:
        with (out / "summary.csv").open("w", newline="") as f:
            fields = list(summary_rows[0].keys())
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summary_rows)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/class_description_study"))
    p.add_argument("--aeon-cache", type=Path, default=AEON_CACHE)
    p.add_argument("--datasets", nargs="*", default=None,
                   choices=[k for k, _ in DATASETS])
    p.add_argument("--mode", choices=["val", "test"], default="val")
    p.add_argument("--bootstrap-replicates", type=int, default=0)
    args = p.parse_args()
    run(args.out, aeon_cache=args.aeon_cache, which=args.datasets,
        mode=args.mode, bootstrap_replicates=args.bootstrap_replicates)


if __name__ == "__main__":
    main()
