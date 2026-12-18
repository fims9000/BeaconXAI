#!/usr/bin/env python3
"""Exploratory v4 study: implement and compare the proposed improvement options.

Options:
1. multi-scale/local dependency representation;
2. supervised temporal fragments + relations;
3. bootstrap stability selection for descriptions;
4. transformation-augmented (invariant) description training;
5. quantile-binned class descriptions;
6. power-planning helpers (official TEST untouched);
7. paired bootstrap CIs for validation comparisons.

Only official TRAIN arrays are loaded; internal 70/30 validation evaluation.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.class_descriptions_study import (
    ClassDescriptionModel,
    DependencyRepresentation,
    StatRepresentation,
    TemporalFragmentRepresentation,
    apply_transform,
    classification_metrics,
    description_jaccard,
    fisher_ratio,
)
from beaconxai.class_descriptions_v4 import (
    BinnedQuantileDescriptionModel,
    MultiScaleDependencyRepresentation,
    SupervisedTemporalFragmentRepresentation,
)
from beaconxai.power import sample_multiplier_for_power, two_sided_power
from scripts import run_class_description_study as base_runner

SEED = 20261220
VALIDATION_FRACTION = 0.30
PROTOCOL = "artifacts/class_descriptions_v4_protocol_2026-12-18.md"
AEON_CACHE = Path("data/aeon_cache")
DATASETS = list(base_runner.DATASETS)
TRANSFORMS = list(base_runner.TRANSFORMS)
REPRESENTATIONS = (
    "statistical",
    "dependency",
    "dependency_multiscale",
    "temporal_fragment",
    "temporal_fragment_supervised",
)
DESCRIPTION_METHODS = (
    "v3_baseline",
    "stability_selection",
    "invariant_training",
    "binned_onehot",
    "binned_continuous",
)
METHODS = ("full_features",) + DESCRIPTION_METHODS

V3_KWARGS = dict(
    quantiles=(0.25, 0.5, 0.75),
    max_features_per_class=10,
    lambda_cost=0.0,
    stability_weight=0.05,
    min_gain=0.0,
    min_support_count=3,
    pool_size=80,
    alpha=1.0,
    stability_splits=5,
    stability_fraction=0.8,
    selection_stability_splits=3,
    use_tree_conjunctions=False,
    complexity_penalty="bic",
    bic_multiplier=1.0,
)
STABILITY_KWARGS = dict(V3_KWARGS)
STABILITY_KWARGS.update({
    "stability_selection_splits": 5,
    "stability_selection_threshold": 0.6,
})
BINNED_KWARGS = dict(
    n_bins=5,
    max_features_per_class=10,
    bic_multiplier=1.0,
    stability_weight=0.05,
    pool_size=80,
    alpha=1.0,
    min_bin_count=2,
    stability_splits=5,
    stability_fraction=0.8,
    selection_stability_splits=3,
    seed=SEED,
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
    return base_runner._array_sha256(a)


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
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=VALIDATION_FRACTION, stratify=y, random_state=SEED
    )
    return {
        "key": name, "aeon_name": aeon_name, "windows": windows, "y": y,
        "train_idx": np.sort(tr.astype(int)),
        "val_idx": np.sort(va.astype(int)),
        "classes": classes, "raw_shape": list(x_raw.shape),
    }


def _fit_binned_description(
    binned: BinnedQuantileDescriptionModel,
    X_train: np.ndarray,
    y_train: np.ndarray,
    readout: str,
) -> dict[str, Any]:
    if readout == "onehot":
        Z = binned.transform_onehot(X_train)
        clf = base_runner._fit_logistic(Z, y_train)
        return {"kind": "binned_onehot", "model": binned, "clf": clf}
    if readout == "continuous":
        idx = np.asarray(binned.used_features_, dtype=int)
        scaler = StandardScaler().fit(X_train[:, idx])
        clf = base_runner._fit_logistic(scaler.transform(X_train[:, idx]), y_train)
        return {
            "kind": "binned_continuous", "model": binned,
            "indices": idx, "scaler": scaler, "clf": clf,
        }
    raise ValueError("unknown binned readout")


def _predict_v4_method(sub: dict[str, Any], X: np.ndarray) -> np.ndarray:
    kind = sub["kind"]
    if kind == "binned_onehot":
        Z = sub["model"].transform_onehot(X)
        return np.asarray(sub["clf"].predict(Z), dtype=int)
    if kind == "binned_continuous":
        Z = sub["scaler"].transform(X[:, sub["indices"]])
        return np.asarray(sub["clf"].predict(Z), dtype=int)
    if kind == "description_continuous":
        Z = sub["scaler"].transform(X[:, sub["indices"]])
        return np.asarray(sub["clf"].predict(Z), dtype=int)
    if kind == "description":
        D = sub["desc"].transform_description(X)
        return np.asarray(sub["clf"].predict(D.astype(float)), dtype=int)
    if kind == "continuous":
        Z = sub["scaler"].transform(X[:, sub["indices"]])
        return np.asarray(sub["clf"].predict(Z), dtype=int)
    raise ValueError(f"unsupported submodel kind {kind!r}")


def _evaluate_v4_method(
    sub: dict[str, Any], X: np.ndarray, y: np.ndarray,
    clean_description: np.ndarray | None = None,
) -> dict[str, Any]:
    kind = sub["kind"]
    if kind == "binned_onehot":
        Z = sub["model"].transform_onehot(X)
        pred = sub["clf"].predict(Z)
        metrics = classification_metrics(y, pred)
        D = (Z > 0).astype(np.int8)
        out = {"metrics": metrics, "fisher_ratio": fisher_ratio(Z, y), "predictions": pred}
        if clean_description is not None:
            out["description_stability"] = description_jaccard(
                clean_description, D
            )
        return out
    if kind == "binned_continuous":
        Z = sub["scaler"].transform(X[:, sub["indices"]])
        pred = sub["clf"].predict(Z)
        metrics = classification_metrics(y, pred)
        D = sub["model"].transform_onehot(X)
        out = {"metrics": metrics, "fisher_ratio": fisher_ratio(Z, y), "predictions": pred}
        if clean_description is not None:
            out["description_stability"] = description_jaccard(
                clean_description, (D > 0).astype(np.int8)
            )
        return out
    # v3/stability/invariant description or continuous full feature
    if "desc" in sub:
        desc = sub["desc"]
        D = desc.transform_description(X)
        if sub["kind"] == "description_continuous":
            Z = sub["scaler"].transform(X[:, sub["indices"]])
            pred = sub["clf"].predict(Z)
            metrics = classification_metrics(y, pred)
            fisher = fisher_ratio(Z, y)
        else:
            pred = sub["clf"].predict(D.astype(float))
            metrics = classification_metrics(y, pred)
            fisher = fisher_ratio(D.astype(float), y)
        out = {"metrics": metrics, "fisher_ratio": fisher, "predictions": pred}
        if clean_description is not None:
            out["description_stability"] = description_jaccard(
                clean_description, D
            )
        return out
    # continuous full_features
    Z = sub["scaler"].transform(X[:, sub["indices"]])
    pred = sub["clf"].predict(Z)
    return {
        "metrics": classification_metrics(y, pred),
        "fisher_ratio": fisher_ratio(Z, y),
        "predictions": pred,
    }


def _fit_invariant_description(
    rep: Any,
    rep_name: str,
    W_train: np.ndarray,
    y_train: np.ndarray,
    train_std: np.ndarray,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    C = W_train.shape[2]
    X_views = [rep.transform(W_train)]
    for kind in TRANSFORMS:
        if kind in {"channel_dropout", "dependency_change"} and C < 2:
            continue
        W_aug = apply_transform(W_train, kind, train_std=train_std, seed=SEED)
        X_views.append(rep.transform(W_aug))
    X_aug = np.vstack(X_views)
    y_aug = np.tile(y_train, len(X_views))
    kw = dict(kwargs)
    kw["seed"] = SEED
    desc = ClassDescriptionModel(**kw).fit(
        X_aug, y_aug, feature_names=list(rep.feature_names_)
    )
    idx = np.asarray(desc.used_features_, dtype=int)
    scaler = StandardScaler().fit(X_aug[:, idx])
    clf = base_runner._fit_logistic(scaler.transform(X_aug[:, idx]), y_aug)
    return {
        "kind": "description_continuous", "desc": desc,
        "indices": idx, "scaler": scaler, "clf": clf,
    }


def _paired_bootstrap_ba(
    y: np.ndarray, pa: np.ndarray, pb: np.ndarray,
    n_classes: int, n_boot: int, seed: int,
) -> dict[str, float]:
    return base_runner._paired_bootstrap_stats(
        y, pa, pb, n_classes, n_boot, seed
    )


def run(out: Path, *, aeon_cache: Path = AEON_CACHE,
        which: list[str] | None = None,
        bootstrap_replicates: int = 200) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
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
    manifest: dict[str, Any] = {
        "status": "frozen_before_internal_validation",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "seed": SEED,
        "official_test_arrays_read": False,
        "representations": list(REPRESENTATIONS),
        "methods": list(METHODS),
        "v3_kwargs": V3_KWARGS,
        "stability_kwargs": STABILITY_KWARGS,
        "binned_kwargs": BINNED_KWARGS,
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
        "macro_summary": {},
        "bootstrap_comparisons": {},
        "power_analysis": {},
        "wall_seconds": None,
    }
    summary_rows: list[dict[str, Any]] = []
    clean_ba: dict[str, dict[str, float]] = {}
    retention_ba: dict[str, dict[str, dict[str, float]]] = {}
    clean_preds: dict[str, dict[str, np.ndarray]] = {}

    for key, d in data.items():
        t_ds = time.time()
        windows = d["windows"]
        y = d["y"]
        W_train = windows[d["train_idx"]]
        W_val = windows[d["val_idx"]]
        y_train = y[d["train_idx"]]
        y_val = y[d["val_idx"]]
        train_std = W_train.std(axis=(0, 1))
        C = windows.shape[2]
        n_classes = len(d["classes"])
        clean_ba[key] = {}
        retention_ba[key] = {}
        clean_preds[key] = {}
        rep_instances = {
            "statistical": StatRepresentation(),
            "dependency": DependencyRepresentation(),
            "dependency_multiscale": MultiScaleDependencyRepresentation(
                n_segments=3
            ),
            "temporal_fragment": TemporalFragmentRepresentation(
                n_fragments=8, seed=SEED
            ),
            "temporal_fragment_supervised":
                SupervisedTemporalFragmentRepresentation(
                    n_fragments=8, max_candidates=160,
                    max_score_windows=120, seed=SEED,
                ),
        }
        rep_methods: dict[str, dict[str, dict[str, Any]]] = {}
        rep_desc_stats: dict[str, dict[str, Any]] = {}
        rep_clean_desc: dict[str, np.ndarray] = {}
        rep_feature_counts: dict[str, int] = {}
        for rep_name in REPRESENTATIONS:
            rep = rep_instances[rep_name]
            rep.fit(W_train, y_train)
            Xtr = rep.transform(W_train)
            Xva = rep.transform(W_val)
            rep_feature_counts[rep_name] = int(Xtr.shape[1])
            methods: dict[str, dict[str, Any]] = {}
            stats: dict[str, Any] = {}
            # Full continuous baseline.
            full_sub = base_runner._fit_continuous_method(
                Xtr, y_train, list(range(Xtr.shape[1]))
            )
            methods["full_features"] = {"submodels": [full_sub]}
            # v3 baseline description.
            kw = dict(V3_KWARGS)
            kw["seed"] = SEED
            desc_v3 = ClassDescriptionModel(**kw).fit(
                Xtr, y_train, feature_names=list(rep.feature_names_)
            )
            idx = np.asarray(desc_v3.used_features_, dtype=int)
            scaler = StandardScaler().fit(Xtr[:, idx])
            clf = base_runner._fit_logistic(scaler.transform(Xtr[:, idx]), y_train)
            methods["v3_baseline"] = {"submodels": [{
                "kind": "description_continuous", "desc": desc_v3,
                "indices": idx, "scaler": scaler, "clf": clf,
            }]}
            stats["v3_baseline"] = desc_v3.description_stats()
            rep_clean_desc["v3_baseline"] = desc_v3.transform_description(Xva)
            # Stability selection description.
            kw_s = dict(STABILITY_KWARGS)
            kw_s["seed"] = SEED
            desc_ss = ClassDescriptionModel(**kw_s).fit(
                Xtr, y_train, feature_names=list(rep.feature_names_)
            )
            idx = np.asarray(desc_ss.used_features_, dtype=int)
            scaler = StandardScaler().fit(Xtr[:, idx])
            clf = base_runner._fit_logistic(scaler.transform(Xtr[:, idx]), y_train)
            methods["stability_selection"] = {"submodels": [{
                "kind": "description_continuous", "desc": desc_ss,
                "indices": idx, "scaler": scaler, "clf": clf,
            }]}
            stats["stability_selection"] = desc_ss.description_stats()
            rep_clean_desc["stability_selection"] = desc_ss.transform_description(Xva)
            # Invariant augmented description training.
            sub_inv = _fit_invariant_description(
                rep, rep_name, W_train, y_train, train_std, V3_KWARGS
            )
            methods["invariant_training"] = {"submodels": [sub_inv]}
            stats["invariant_training"] = sub_inv["desc"].description_stats()
            rep_clean_desc["invariant_training"] = sub_inv["desc"].transform_description(Xva)
            # Quantile-binned descriptions.
            binned = BinnedQuantileDescriptionModel(**BINNED_KWARGS).fit(
                Xtr, y_train, feature_names=list(rep.feature_names_)
            )
            methods["binned_onehot"] = {"submodels": [
                _fit_binned_description(binned, Xtr, y_train, "onehot")
            ]}
            methods["binned_continuous"] = {"submodels": [
                _fit_binned_description(binned, Xtr, y_train, "continuous")
            ]}
            rep_clean_desc["binned_onehot"] = (
                binned.transform_onehot(Xva) > 0
            ).astype(np.int8)
            rep_clean_desc["binned_continuous"] = rep_clean_desc[
                "binned_onehot"
            ]
            stats["binned"] = binned.description_stats()
            rep_methods[rep_name] = methods
            rep_desc_stats[rep_name] = stats
            # Clean evaluation.
            for method_name in METHODS:
                sub = methods[method_name]["submodels"][0]
                clean_desc = rep_clean_desc.get(method_name)
                res = _evaluate_v4_method(
                    sub, Xva, y_val,
                    clean_description=clean_desc
                    if method_name in DESCRIPTION_METHODS else None,
                )
                clean_ba[key][f"{rep_name}:{method_name}"] = (
                    res["metrics"]["balanced_accuracy"]
                )
                clean_preds[key][f"{rep_name}:{method_name}"] = res["predictions"]
                summary_rows.append({
                    "dataset": key,
                    "method_key": f"{rep_name}:{method_name}",
                    "representation": rep_name,
                    "method": method_name,
                    "condition": "clean",
                    "accuracy": res["metrics"]["accuracy"],
                    "balanced_accuracy": res["metrics"]["balanced_accuracy"],
                    "macro_f1": res["metrics"]["macro_f1"],
                    "fisher_ratio": res["fisher_ratio"],
                    "description_jaccard": 1.0
                    if method_name in DESCRIPTION_METHODS else None,
                })
            # Robustness transformations.
            retention_ba[key].update({
                f"{rep_name}:{m}": {} for m in METHODS
            })
            for kind in TRANSFORMS:
                if kind in {"channel_dropout", "dependency_change"} and C < 2:
                    continue
                W_trans = apply_transform(
                    W_val, kind, train_std=train_std, seed=SEED
                )
                X_trans = rep.transform(W_trans)
                for method_name in METHODS:
                    sub = methods[method_name]["submodels"][0]
                    clean_desc = rep_clean_desc.get(method_name)
                    res = _evaluate_v4_method(
                        sub, X_trans, y_val,
                        clean_description=clean_desc
                        if method_name in DESCRIPTION_METHODS else None,
                    )
                    bal_clean = clean_ba[key][f"{rep_name}:{method_name}"]
                    bal_trans = res["metrics"]["balanced_accuracy"]
                    retention = (
                        float(bal_trans / bal_clean) if bal_clean > 0 else 0.0
                    )
                    retention_ba[key][f"{rep_name}:{method_name}"][kind] = retention
                    summary_rows.append({
                        "dataset": key,
                        "method_key": f"{rep_name}:{method_name}",
                        "representation": rep_name,
                        "method": method_name,
                        "condition": kind,
                        "accuracy": res["metrics"]["accuracy"],
                        "balanced_accuracy": bal_trans,
                        "macro_f1": res["metrics"]["macro_f1"],
                        "fisher_ratio": res["fisher_ratio"],
                        "description_jaccard":
                            (res.get("description_stability") or {}).get(
                                "mean_object_jaccard"
                            ),
                    })
        report["datasets"][key] = {
            "aeon_name": d["aeon_name"],
            "raw_shape": d["raw_shape"],
            "n_fit": int(len(d["train_idx"])),
            "n_val": int(len(d["val_idx"])),
            "classes": d["classes"],
            "n_channels": int(C),
            "representation_feature_counts": rep_feature_counts,
            "description_stats": rep_desc_stats,
            "clean": clean_ba[key],
            "elapsed_seconds": float(time.time() - t_ds),
        }
        print(json.dumps({
            "dataset": key,
            "clean": {
                mk: round(clean_ba[key][mk], 3)
                for mk in sorted(clean_ba[key])
                if ":v3_baseline" in mk or ":dependency_multiscale:"
                in mk
            },
            "elapsed": round(float(time.time() - t_ds), 1),
        }, ensure_ascii=False), flush=True)

    # Macro summary.
    all_keys = sorted(clean_ba[next(iter(data))].keys())
    macro_clean = {}
    for mk in all_keys:
        vals = [clean_ba[k][mk] for k in clean_ba if mk in clean_ba[k]]
        macro_clean[mk] = {
            "macro_balanced_accuracy": float(np.mean(vals)),
            "per_dataset": {
                k: float(clean_ba[k][mk]) for k in clean_ba if mk in clean_ba[k]
            },
        }
    macro_ret = {}
    for mk in all_keys:
        vals = []
        for k in retention_ba:
            vals.extend(retention_ba[k].get(mk, {}).values())
        macro_ret[mk] = float(np.mean(vals)) if vals else None
    report["macro_summary"] = {
        "clean": macro_clean,
        "mean_robustness_retention": macro_ret,
    }
    # Option 7: paired bootstrap comparisons vs full features and v3 baseline
    # (limited replicates here for exploratory validation).
    if bootstrap_replicates > 0:
        comp = {}
        for k in data:
            y_val = data[k]["y"][data[k]["val_idx"]]
            n_classes = len(data[k]["classes"])
            comp[k] = {}
            for mk in all_keys:
                rep_name, method_name = mk.split(":", 1)
                if method_name == "full_features":
                    continue
                pa = clean_preds[k][mk]
                for ref in ("full_features", "v3_baseline"):
                    ref_key = f"{rep_name}:{ref}"
                    if ref_key not in clean_preds[k] or ref_key == mk:
                        continue
                    pb = clean_preds[k][ref_key]
                    st = base_runner._paired_bootstrap_stats(
                        y_val, pa, pb, n_classes,
                        bootstrap_replicates, SEED + 17 * len(comp[k]),
                    )
                    comp[k].setdefault(mk, {})[ref] = {
                        "delta_balanced_accuracy": st[
                            "observed_delta_balanced_accuracy"
                        ],
                        "ci95_low": st["ci95_low"],
                        "ci95_high": st["ci95_high"],
                        "permutation_p_two_sided": st[
                            "permutation_p_two_sided"
                        ],
                    }
        report["bootstrap_comparisons"] = comp
    # Option 6: power planning summary using observed validation SE (approximate
    # from per-dataset bootstrap SD for dependency full/v3 description).
    power = {}
    for k in data:
        y_val = data[k]["y"][data[k]["val_idx"]]
        n_classes = len(data[k]["classes"])
        if "dependency:v3_baseline" in clean_preds[k] and \
                "dependency:full_features" in clean_preds[k]:
            st = base_runner._paired_bootstrap_stats(
                y_val, clean_preds[k]["dependency:v3_baseline"],
                clean_preds[k]["dependency:full_features"],
                n_classes, max(50, bootstrap_replicates), SEED + 5,
            )
            se = float(st["bootstrap_std_delta"])
            if se <= 1e-12:
                power[k] = {
                    "validation_delta_pp": float(
                        100.0 * st["observed_delta_balanced_accuracy"]
                    ),
                    "validation_bootstrap_se_pp": float(100.0 * se),
                    "power_at_2pp_effect": None,
                    "sample_multiplier_for_2pp_80power": None,
                    "note": "degenerate_zero_se",
                }
            else:
                power[k] = {
                    "validation_delta_pp": float(
                        100.0 * st["observed_delta_balanced_accuracy"]
                    ),
                    "validation_bootstrap_se_pp": float(100.0 * se),
                    "power_at_2pp_effect": float(two_sided_power(0.02, se)),
                    "sample_multiplier_for_2pp_80power": float(
                        sample_multiplier_for_power(se, 0.02)
                    ),
                }
    report["power_analysis"] = power
    report["summary_rows"] = summary_rows
    report["wall_seconds"] = float(time.time() - t_start)
    report["checks"] = {
        "protocol_present": protocol_sha256 is not None,
        "protocol_sha256": protocol_sha256,
        "official_test_arrays_read": False,
        "only_official_train_split_requested": True,
        "frozen_split_manifest_written_before_fitting": True,
        "frozen_splits_sha256": manifest_sha256,
        "n_bootstrap_replicates": int(bootstrap_replicates),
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
    p.add_argument("--out", type=Path, default=Path("results/class_descriptions_v4"))
    p.add_argument("--aeon-cache", type=Path, default=AEON_CACHE)
    p.add_argument("--datasets", nargs="*", default=None,
                   choices=[k for k, _ in DATASETS])
    p.add_argument("--bootstrap-replicates", type=int, default=200)
    args = p.parse_args()
    run(args.out, aeon_cache=args.aeon_cache, which=args.datasets,
        bootstrap_replicates=args.bootstrap_replicates)


if __name__ == "__main__":
    main()
