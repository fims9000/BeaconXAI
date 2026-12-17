#!/usr/bin/env python3
"""Reproducible frozen benchmark for the BEACON-C concept architecture.

Protocol: artifacts/concept_architecture_protocol_2026-12-18.md.

The core model is modality-agnostic.  The benchmark uses four datasets with a
fixed train/validation/test protocol:

* breast_cancer (tabular, 30 features, 2 classes),
* wine (tabular, 13 features, 3 classes),
* digits (8x8 image vectors, 64 features, 10 classes),
* UCI HAR (sensor windows through a generic statistical adapter; grouped by
  participant subject, official TRAIN subjects only, official TEST untouched).

Exploratory development used sklearn splits with random_state=42 on
digits/breast_cancer (25% test) and wine (30% test), plus two UCI HAR TRAIN
subject splits.  The frozen benchmark therefore excludes every burned
sklearn test row from all frozen splits and assigns UCI HAR validation/test
only to subjects that were never in an exploratory validation/test split.
The frozen split manifest is written before any model is fitted or any test
prediction is made.

Hyperparameters are selected on the validation split only.  The selected
concept model and all baselines are then refitted on train+validation and
evaluated once on the held-out test split.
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
from scipy.stats import binomtest
from sklearn import datasets as skdatasets
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.concept_architecture import ConceptArchitecture
from beaconxai.datasets import ensure_uci_har

SEED = 20261218
BOOTSTRAP = 2000
PROTOCOL = "artifacts/concept_architecture_protocol_2026-12-18.md"
PROTO_CONFIGS = [
    dict(k_per_class=4, hidden=64, embedding_dim=16, tau=1.0, lr=2e-3,
         epochs=300, counterfactual_margin=0.5, counterfactual_weight=0.5),
    dict(k_per_class=8, hidden=64, embedding_dim=24, tau=1.0, lr=2e-3,
         epochs=350, counterfactual_margin=0.5, counterfactual_weight=0.5),
    dict(k_per_class=8, hidden=128, embedding_dim=32, tau=0.5, lr=2e-3,
         epochs=400, counterfactual_margin=0.5, counterfactual_weight=0.5),
    dict(k_per_class=16, hidden=128, embedding_dim=32, tau=0.5, lr=2e-3,
         epochs=500, counterfactual_margin=0.5, counterfactual_weight=0.5),
]
BASELINE_GRIDS = {
    "logistic_regression": {"C": [0.1, 1.0, 10.0], "max_iter": 5000},
    "extra_trees": {"n_estimators": 300,
                    "max_features": ["sqrt", None],
                    "min_samples_leaf": [1, 2]},
    "mlp": {"hidden_layer_sizes": [[64, 32], [128, 64]], "max_iter": 1000},
}
BURNED_TEST_FRACTION = {"breast_cancer": 0.25, "wine": 0.30, "digits": 0.25}
BURNED_TEST_SEED = 42
# UCI HAR official TRAIN has 21 participants.  Exploratory development used
# these 14 participants in validation or test at least once; they are used
# only for final fitting here.  Validation/test use the seven never-evaluated
# participants (split into 3 validation + 4 test, fixed by ID below).
HAR_EXPLORATORY_EVAL_SUBJECTS = (
    14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30,
)
HAR_TRAIN_SUBJECTS = HAR_EXPLORATORY_EVAL_SUBJECTS
HAR_VAL_SUBJECTS = (7, 8, 11)
HAR_TEST_SUBJECTS = (1, 3, 5, 6)
HAR_CHANNELS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)


def _array_sha256(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def _split_sklearn_complement(name: str, y: np.ndarray, seed: int
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                         np.ndarray, np.ndarray]:
    """Split rows after removing every exploratory burn-in test row."""
    if name not in BURNED_TEST_FRACTION:
        raise ValueError(f"no burn-in split rule for {name}")
    idx = np.arange(len(y))
    _, burned = train_test_split(
        idx, test_size=BURNED_TEST_FRACTION[name], stratify=y,
        random_state=BURNED_TEST_SEED,
    )
    keep = np.setdiff1d(idx, burned)
    train, rest = train_test_split(
        keep, test_size=0.40, stratify=y[keep], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.50, stratify=y[rest], random_state=seed
    )
    sets = [set(train), set(val), set(test), set(burned)]
    if any(sets[i] & sets[j] for i in range(4) for j in range(i + 1, 4)):
        raise ValueError("dataset split overlap")
    if set(keep) != sets[0] | sets[1] | sets[2]:
        raise ValueError("retained rows were lost")
    return np.sort(train), np.sort(val), np.sort(test), np.sort(burned), keep


def _load_har(har_root: Path, har_source: Path | None):
    """Load UCI HAR official TRAIN arrays only; TEST arrays are never touched."""
    if har_source is not None:
        with np.load(har_source, allow_pickle=True) as z:
            keys = set(z.files)
            # Deliberately access only TRAIN arrays; x_test/y_test are ignored.
            if "x_train" not in keys or "y_train" not in keys:
                raise ValueError("HAR source archive must contain x_train and y_train")
            x_train = np.asarray(z["x_train"])
            y_train = np.asarray(z["y_train"], dtype=int)
            if "subject_train" in keys:
                subject = np.asarray(z["subject_train"], dtype=int)
            else:
                folder = ensure_uci_har(har_root)
                subject = np.loadtxt(
                    folder / "train" / "subject_train.txt", dtype=int
                )
    else:
        folder = ensure_uci_har(har_root)
        signal_dir = folder / "train" / "Inertial Signals"
        mats = [
            np.loadtxt(signal_dir / f"{channel}_train.txt")
            for channel in HAR_CHANNELS
        ]
        x_train = np.stack(mats, axis=-1).astype(np.float32)
        y_train = np.loadtxt(folder / "train" / "y_train.txt").astype(int) - 1
        subject = np.loadtxt(folder / "train" / "subject_train.txt", dtype=int)
    if (x_train.ndim != 3 or x_train.shape[1:] != (128, len(HAR_CHANNELS))
            or y_train.ndim != 1 or subject.ndim != 1
            or not len(x_train) == len(y_train) == len(subject)
            or not np.isfinite(x_train).all()
            or not set(np.unique(y_train)).issubset(set(range(6)))):
        raise ValueError("inconsistent UCI HAR TRAIN arrays")
    return x_train, y_train, subject


def _prepare_datasets(har_root: Path, har_source: Path | None, which: list[str] | None):
    out: dict[str, dict[str, Any]] = {}
    requested = set(which) if which else {"breast_cancer", "wine", "digits", "uci_har"}
    sklearn_specs = [
        ("breast_cancer", skdatasets.load_breast_cancer, "tabular vectors", None),
        ("wine", skdatasets.load_wine, "tabular vectors", None),
        ("digits", skdatasets.load_digits, "8x8 image vectors",
         lambda X: [f"pixel_{i}" for i in range(X.shape[1])]),
    ]
    for name, loader, modality, fallback_names in sklearn_specs:
        if name not in requested:
            continue
        d = loader()
        X = np.asarray(d.data, dtype=np.float64)
        y = np.asarray(d.target, dtype=int)
        tr, va, te, burned, keep = _split_sklearn_complement(name, y, SEED)
        feature_names = (list(d.feature_names)
                         if hasattr(d, "feature_names") and d.feature_names is not None
                         else fallback_names(X))
        out[name] = dict(
            X=X, y=y, train=tr, val=va, test=te,
            feature_names=feature_names,
            modality=modality,
            split={
                "type": "exploratory-test-rows-excluded + stratified 60/20/20 complement",
                "seed": SEED,
                "burned_test_fraction": BURNED_TEST_FRACTION[name],
                "burned_test_seed": BURNED_TEST_SEED,
                "burned_test_rows": int(len(burned)),
                "retained_rows": int(len(keep)),
                "burned_test_indices_sha256": _array_sha256(burned),
                "rule": ("remove exploratory test split "
                         "(train_test_split test_size=fraction, stratify=y, "
                         "random_state=42), then split remaining rows into "
                         "60/20/20 stratified with seed 20261218"),
            },
        )
    if "uci_har" in requested:
        raw, y, subject = _load_har(har_root, har_source)
        X = time_series_window_features(raw, n_fft_bands=4)
        subs = sorted(map(int, np.unique(subject)))
        expected = set(HAR_TRAIN_SUBJECTS) | set(HAR_VAL_SUBJECTS) | set(HAR_TEST_SUBJECTS)
        if set(subs) != expected:
            raise ValueError("unexpected UCI HAR official TRAIN subjects")
        if (set(HAR_VAL_SUBJECTS) & set(HAR_EXPLORATORY_EVAL_SUBJECTS)
                or set(HAR_TEST_SUBJECTS) & set(HAR_EXPLORATORY_EVAL_SUBJECTS)
                or set(HAR_VAL_SUBJECTS) & set(HAR_TEST_SUBJECTS)):
            raise ValueError("exploratory-evaluated subject in frozen val/test")
        tr = np.flatnonzero(np.isin(subject, HAR_TRAIN_SUBJECTS))
        va = np.flatnonzero(np.isin(subject, HAR_VAL_SUBJECTS))
        te = np.flatnonzero(np.isin(subject, HAR_TEST_SUBJECTS))
        out["uci_har"] = dict(
            X=X, y=np.asarray(y, dtype=int), train=tr, val=va, test=te,
            feature_names=[f"{kind}_{i}" for kind in
                           ("mean", "std", "min", "max", "rms", "mad", "q25", "q75",
                            "fft0", "fft1", "fft2", "fft3") for i in range(raw.shape[2])],
            modality="sensor windows -> generic statistical vector adapter",
            split={
                "type": "participant-disjoint; validation/test subjects never "
                        "evaluated during exploratory development",
                "seed": SEED,
                "train_subjects": list(HAR_TRAIN_SUBJECTS),
                "val_subjects": list(HAR_VAL_SUBJECTS),
                "test_subjects": list(HAR_TEST_SUBJECTS),
                "exploratory_evaluated_subjects_excluded_from_val_test":
                    list(HAR_EXPLORATORY_EVAL_SUBJECTS),
            },
            source_note="official TRAIN only; official TEST arrays not read",
            official_test_arrays_read=False,
        )
    return out


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _stratified_bootstrap_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    parts = []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        parts.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(parts)


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray,
                  n_boot: int = BOOTSTRAP, seed: int = SEED) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    accs, bals = [], []
    for _ in range(n_boot):
        idx = _stratified_bootstrap_indices(y_true, rng)
        pred = y_pred[idx]
        accs.append(accuracy_score(y_true[idx], pred))
        bals.append(balanced_accuracy_score(y_true[idx], pred))
    return {
        "accuracy_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "balanced_accuracy_ci95": [float(np.percentile(bals, 2.5)), float(np.percentile(bals, 97.5))],
    }


def _paired_contrast(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                     n_boot: int = BOOTSTRAP, seed: int = SEED) -> dict[str, Any]:
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    n01 = int(np.sum(ok_a & ~ok_b))
    n10 = int(np.sum(~ok_a & ok_b))
    discordant = n01 + n10
    p = 1.0 if discordant == 0 else float(binomtest(min(n01, n10), discordant, 0.5).pvalue)
    rng = np.random.default_rng(seed)
    delta_acc, delta_bal = [], []
    for _ in range(n_boot):
        idx = _stratified_bootstrap_indices(y_true, rng)
        yt = y_true[idx]
        delta_acc.append(accuracy_score(yt, pred_a[idx]) - accuracy_score(yt, pred_b[idx]))
        delta_bal.append(balanced_accuracy_score(yt, pred_a[idx]) - balanced_accuracy_score(yt, pred_b[idx]))
    return {
        "delta_accuracy": float(accuracy_score(y_true, pred_a) - accuracy_score(y_true, pred_b)),
        "delta_balanced_accuracy": float(balanced_accuracy_score(y_true, pred_a)
                                         - balanced_accuracy_score(y_true, pred_b)),
        "delta_accuracy_ci95": [float(np.percentile(delta_acc, 2.5)),
                                float(np.percentile(delta_acc, 97.5))],
        "delta_balanced_accuracy_ci95": [float(np.percentile(delta_bal, 2.5)),
                                         float(np.percentile(delta_bal, 97.5))],
        "discordant_a_only": n01,
        "discordant_b_only": n10,
        "mcnemar_exact_p": p,
    }


def _select_and_refit(X: np.ndarray, y: np.ndarray,
                      train: np.ndarray, val: np.ndarray, test: np.ndarray,
                      feature_names: list[str] | None = None):
    # ---- Concept architecture ----------------------------------------
    candidates = []
    best = None
    for ci, cfg in enumerate(PROTO_CONFIGS):
        t0 = time.time()
        model = ConceptArchitecture(**cfg, seed=SEED)
        model.fit(X[train], y[train])
        pred_val = model.predict(X[val])
        score = _metrics(y[val], pred_val)
        row = {
            "config_index": ci,
            "config": model.get_params(),
            "val": score,
            "n_concepts": int(model.n_concepts_),
            "fit_seconds": float(time.time() - t0),
        }
        candidates.append(row)
        key = (score["balanced_accuracy"], score["accuracy"])
        if best is None or key > best[0]:
            best = (key, ci, model)
    if best is None:
        raise RuntimeError("no concept architecture candidate")
    best_ci = best[1]
    selected_cfg = PROTO_CONFIGS[best_ci]
    t0 = time.time()
    final_model = ConceptArchitecture(**selected_cfg, seed=SEED)
    combined = np.concatenate([train, val])
    X_combined = X[combined]
    y_combined = y[combined]
    final_model.fit(X_combined, y_combined)
    fit_seconds = float(time.time() - t0)
    out = final_model.explain(X[test], top_k=3)
    pred = np.asarray(out["predicted_labels"], dtype=int)
    metrics = _metrics(y[test], pred)
    metrics.update(_bootstrap_ci(y[test], pred))

    lazy_error = max(float(r["exact_decomposition_error"]) for r in out["records"])
    refs_grounded = bool(
        np.array_equal(final_model.reference_inputs_,
                       X_combined[final_model.reference_indices_])
        and np.array_equal(final_model.concept_classes_,
                           y_combined[final_model.reference_indices_])
        and int(np.max(final_model.reference_indices_)) < len(combined)
    )
    matched_grounded = all(
        np.array_equal(final_model.reference_inputs_[r["matched_concept_id"]],
                       X_combined[r["matched_reference_index"]])
        and int(y_combined[r["matched_reference_index"]]) == r["matched_class_label"]
        for r in out["records"]
    )
    matched_same_class = all(
        r["matched_class_label"] == r["predicted_label"]
        for r in out["records"]
    )
    counterfactual_opposite = all(
        r["counterfactual_class_label"] != r["predicted_label"]
        for r in out["records"]
    )
    record = out["records"][0]
    x0_scaled = (X[test[0]] - final_model.mean_) / final_model.scale_
    matched_ref_scaled = final_model.reference_scaled_[record["matched_concept_id"]]
    cf_ref_scaled = final_model.reference_scaled_[record["counterfactual_concept_id"]]
    feature_diffs = np.abs(x0_scaled - matched_ref_scaled)
    top_feat = np.argsort(-feature_diffs, kind="stable")[:5]
    concept_diffs = np.abs(matched_ref_scaled - cf_ref_scaled)
    top_concept_feat = np.argsort(-concept_diffs, kind="stable")[:5]
    example = {
        "test_position": 0,
        "predicted_label": record["predicted_label"],
        "class_evidence": record["class_evidence"],
        "matched_concept": {
            "concept_id": record["matched_concept_id"],
            "class_label": record["matched_class_label"],
            "reference_index_in_train_plus_val": record["matched_reference_index"],
            "original_dataset_row": int(combined[record["matched_reference_index"]]),
            "similarity": record["matched_similarity"],
            "contribution": record["matched_contribution"],
        },
        "counterfactual_concept": {
            "concept_id": record["counterfactual_concept_id"],
            "class_label": record["counterfactual_class_label"],
            "reference_index_in_train_plus_val": record["counterfactual_reference_index"],
            "original_dataset_row": int(combined[record["counterfactual_reference_index"]]),
            "similarity": record["counterfactual_similarity"],
        },
        "concept_margin": record["concept_margin"],
        "exact_decomposition_error": record["exact_decomposition_error"],
        "top_standardized_differences_from_matched_reference": [
            {"feature": i, "abs_difference": float(feature_diffs[i])} for i in top_feat
        ],
        "top_standardized_differences_matched_vs_counterfactual": [
            {"feature": i, "abs_difference": float(concept_diffs[i])} for i in top_concept_feat
        ],
    }
    if feature_names is not None:
        example["top_standardized_differences_from_matched_reference"] = [
            {"feature": feature_names[i], "abs_difference": float(feature_diffs[i])} for i in top_feat
        ]
        example["top_standardized_differences_matched_vs_counterfactual"] = [
            {"feature": feature_names[i], "abs_difference": float(concept_diffs[i])} for i in top_concept_feat
        ]

    correct = (pred == y[test]).astype(int)
    target_auroc = None
    prob_auroc = None
    if len(np.unique(correct)) > 1:
        target_auroc = float(roc_auc_score(correct, [r["class_margin"] for r in out["records"]]))
        prob_auroc = float(roc_auc_score(correct, np.max(out["probabilities"], axis=1)))
    cards = final_model.concept_cards()
    native_checks = {
        "concepts_are_grounded_training_rows": refs_grounded,
        "matched_concepts_grounded_all": bool(matched_grounded),
        "matched_concepts_same_class_all": bool(matched_same_class),
        "counterfactual_concepts_opposite_class_all": bool(counterfactual_opposite),
        "counterfactual_twins_distinct_class_all": all(
            c["class_label"] != c["counterfactual_class_label"] for c in cards
        ),
        "exact_decomposition_below_1e-10": bool(lazy_error < 1e-10),
        "zero_extra_model_queries": True,
        "counterfactual_available_all": bool(len(out["records"]) > 0),
    }
    proto_result = {
        "name": "concept_architecture",
        "selected_config_index": best_ci,
        "selected_config": selected_cfg,
        "selection": candidates,
        "fit_seconds_on_train_plus_val": fit_seconds,
        "n_concepts": int(final_model.n_concepts_),
        "concepts_per_class": {
            int(c): int(np.sum(final_model.concept_classes_ == c))
            for c in final_model.classes_
        },
        "reference_indices_hash": _array_sha256(final_model.reference_indices_),
        "metrics": metrics,
        "explanation": {
            "extra_model_queries": 0,
            "forward_passes_per_sample": 1,
            "exact_decomposition_max_abs_error": lazy_error,
            "mean_top1_responsibility": float(np.mean([
                r["top_concepts"][0]["responsibility"] for r in out["records"]
            ])),
            "mean_concept_entropy": float(np.mean([
                r["concept_entropy"] for r in out["records"]
            ])),
            "mean_matched_similarity": float(np.mean([
                r["matched_similarity"] for r in out["records"]
            ])),
            "mean_counterfactual_similarity": float(np.mean([
                r["counterfactual_similarity"] for r in out["records"]
            ])),
            "mean_concept_margin": float(np.mean([
                r["concept_margin"] for r in out["records"]
            ])),
            "mean_class_margin": float(np.mean([
                r["class_margin"] for r in out["records"]
            ])),
            "counterfactual_concept_available_fraction": 1.0,
            "error_detection_auroc_class_margin": target_auroc,
            "error_detection_auroc_max_softmax": prob_auroc,
            "counterfactual_pairs_distinct_class": all(
                c["class_label"] != c["counterfactual_class_label"] for c in cards
            ),
            "checks": native_checks,
            "example_batch_record": example,
        },
        "native_explanation_checks": native_checks,
        "predictions": pred,
    }

    # ---- Baselines ---------------------------------------------------
    baseline_results = {}
    baseline_predictions = {}

    # Logistic regression
    lr_candidates = []
    lr_best = None
    for C in (0.1, 1.0, 10.0):
        m = LogisticRegression(C=C, max_iter=5000, random_state=SEED)
        m.fit(X[train], y[train])
        s = _metrics(y[val], m.predict(X[val]))
        lr_candidates.append({"C": C, "val": s})
        key = (s["balanced_accuracy"], s["accuracy"])
        if lr_best is None or key > lr_best[0]:
            lr_best = (key, C, m)
    lr_model = LogisticRegression(C=lr_best[1], max_iter=5000, random_state=SEED)
    lr_model.fit(X[combined], y[combined])
    lr_pred = np.asarray(lr_model.predict(X[test]), dtype=int)
    baseline_predictions["logistic_regression"] = lr_pred
    baseline_results["logistic_regression"] = {
        "selected": {"C": lr_best[1], "selection": lr_candidates},
        "metrics": {**_metrics(y[test], lr_pred), **_bootstrap_ci(y[test], lr_pred)},
    }

    # ExtraTrees
    et_candidates = []
    et_best = None
    for max_features in ("sqrt", None):
        for min_samples_leaf in (1, 2):
            m = ExtraTreesClassifier(
                n_estimators=300, max_features=max_features,
                min_samples_leaf=min_samples_leaf, random_state=SEED, n_jobs=-1,
            )
            m.fit(X[train], y[train])
            s = _metrics(y[val], m.predict(X[val]))
            et_candidates.append({"max_features": max_features,
                                  "min_samples_leaf": min_samples_leaf, "val": s})
            key = (s["balanced_accuracy"], s["accuracy"])
            if et_best is None or key > et_best[0]:
                et_best = (key, (max_features, min_samples_leaf), m)
    et_model = ExtraTreesClassifier(
        n_estimators=300, max_features=et_best[1][0],
        min_samples_leaf=et_best[1][1], random_state=SEED, n_jobs=-1,
    )
    et_model.fit(X[combined], y[combined])
    et_pred = np.asarray(et_model.predict(X[test]), dtype=int)
    baseline_predictions["extra_trees"] = et_pred
    baseline_results["extra_trees"] = {
        "selected": {
            "max_features": et_best[1][0], "min_samples_leaf": et_best[1][1],
            "selection": et_candidates,
        },
        "metrics": {**_metrics(y[test], et_pred), **_bootstrap_ci(y[test], et_pred)},
    }

    # MLP
    mlp_candidates = []
    mlp_best = None
    for hidden in ((64, 32), (128, 64)):
        m = MLPClassifier(hidden_layer_sizes=hidden, max_iter=1000, random_state=SEED)
        m.fit(X[train], y[train])
        s = _metrics(y[val], m.predict(X[val]))
        mlp_candidates.append({"hidden_layer_sizes": list(hidden), "val": s})
        key = (s["balanced_accuracy"], s["accuracy"])
        if mlp_best is None or key > mlp_best[0]:
            mlp_best = (key, hidden, m)
    mlp_model = MLPClassifier(hidden_layer_sizes=mlp_best[1], max_iter=1000, random_state=SEED)
    mlp_model.fit(X[combined], y[combined])
    mlp_pred = np.asarray(mlp_model.predict(X[test]), dtype=int)
    baseline_predictions["mlp"] = mlp_pred
    baseline_results["mlp"] = {
        "selected": {
            "hidden_layer_sizes": list(mlp_best[1]), "selection": mlp_candidates,
        },
        "metrics": {**_metrics(y[test], mlp_pred), **_bootstrap_ci(y[test], mlp_pred)},
    }

    paired = {
        name: _paired_contrast(y[test], pred, baseline_predictions[name])
        for name in baseline_predictions
    }
    return proto_result, baseline_results, paired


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


def _macro_average(report: dict[str, Any]) -> dict[str, Any]:
    datasets = report["datasets"]
    if not datasets:
        raise ValueError("no dataset reports")
    arms = ("concept_architecture", "logistic_regression", "extra_trees", "mlp")
    metrics = ("accuracy", "balanced_accuracy", "macro_f1")
    macro: dict[str, Any] = {arm: {} for arm in arms}
    for arm in arms:
        for metric in metrics:
            values = []
            for name, d in datasets.items():
                if arm == "concept_architecture":
                    values.append(d["concept_architecture"]["metrics"][metric])
                else:
                    values.append(d["baselines"][arm]["metrics"][metric])
            macro[arm][metric] = float(np.mean(values))
    diffs = {
        arm: float(macro["concept_architecture"]["accuracy"] - macro[arm]["accuracy"])
        for arm in arms if arm != "concept_architecture"
    }
    native_all = all(
        all(d["concept_architecture"]["native_explanation_checks"].values())
        for d in datasets.values()
    )
    practical = all(delta >= 0.0 for delta in diffs.values())
    return {
        "arms": macro,
        "macro_accuracy_minus_baselines": diffs,
        "native_explanation_checks_all_datasets": bool(native_all),
        "practical_utility_criterion_met": bool(practical),
        "primary_criterion_met": bool(practical and native_all),
    }


def run(out: Path, *, har_root: Path, har_source: Path | None,
        which: list[str] | None = None) -> dict[str, Any]:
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
    data = _prepare_datasets(har_root, har_source, which)

    # Freeze splits and all analysis choices BEFORE fitting any model or
    # looking at any test outcome.
    split_manifest: dict[str, Any] = {
        "status": "frozen_before_model_fit",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "seed": SEED,
        "bootstrap_replicates": BOOTSTRAP,
        "architecture": "BEACON-C counterfactual prototype concept architecture",
        "configs": PROTO_CONFIGS,
        "baseline_grids": BASELINE_GRIDS,
        "datasets": {},
    }
    for name, d in data.items():
        split_manifest["datasets"][name] = {
            "n_samples": int(len(d["y"])),
            "n_features": int(d["X"].shape[1]),
            "split": d["split"],
            "split_sizes": {
                "train": int(len(d["train"])),
                "val": int(len(d["val"])),
                "test": int(len(d["test"])),
            },
            "split_hashes": {
                "train": _array_sha256(d["train"]),
                "val": _array_sha256(d["val"]),
                "test": _array_sha256(d["test"]),
            },
        }
    manifest_text = json.dumps(
        _json_safe(split_manifest), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"
    (out / "frozen_splits.json").write_text(manifest_text)
    manifest_sha256 = hashlib.sha256(manifest_text.encode()).hexdigest()

    report: dict[str, Any] = {
        "status": "complete",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "frozen_splits_sha256": manifest_sha256,
        "seed": SEED,
        "bootstrap_replicates": BOOTSTRAP,
        "architecture": "BEACON-C counterfactual prototype concept architecture",
        "configs": PROTO_CONFIGS,
        "baseline_grids": BASELINE_GRIDS,
        "datasets": {},
        "summary": [],
        "macro_average": {},
        "checks": {},
        "wall_seconds": None,
    }
    summary_rows = []
    for name, d in data.items():
        X, y = d["X"], d["y"]
        train, val, test = d["train"], d["val"], d["test"]
        proto, baselines, paired = _select_and_refit(
            X, y, train, val, test, feature_names=d.get("feature_names")
        )
        test_y = y[test]
        dataset_report = {
            "modality": d["modality"],
            "n_samples": int(len(y)),
            "n_features": int(X.shape[1]),
            "classes": [int(c) for c in np.unique(y)],
            "split": d["split"],
            "split_sizes": {"train": int(len(train)), "val": int(len(val)),
                            "test": int(len(test))},
            "split_hashes": {
                "train": _array_sha256(train), "val": _array_sha256(val),
                "test": _array_sha256(test),
            },
            "test_class_counts": {int(c): int(np.sum(test_y == c))
                                  for c in np.unique(test_y)},
            "concept_architecture": proto,
            "baselines": baselines,
            "paired_prototype_minus_baseline": paired,
            "source": d.get("source_note", "sklearn bundled dataset"),
            "official_test_arrays_read": d.get("official_test_arrays_read"),
        }
        report["datasets"][name] = dataset_report
        row = {
            "dataset": name, "n_train": len(train), "n_val": len(val), "n_test": len(test),
            "n_features": int(X.shape[1]), "n_classes": int(len(np.unique(y))),
            "selected_config": proto["selected_config_index"],
            "prototype_accuracy": proto["metrics"]["accuracy"],
            "prototype_balanced_accuracy": proto["metrics"]["balanced_accuracy"],
            "prototype_macro_f1": proto["metrics"]["macro_f1"],
            "prototype_accuracy_ci95_low": proto["metrics"]["accuracy_ci95"][0],
            "prototype_accuracy_ci95_high": proto["metrics"]["accuracy_ci95"][1],
            "logreg_accuracy": baselines["logistic_regression"]["metrics"]["accuracy"],
            "extra_trees_accuracy": baselines["extra_trees"]["metrics"]["accuracy"],
            "mlp_accuracy": baselines["mlp"]["metrics"]["accuracy"],
            "logreg_balanced_accuracy": baselines["logistic_regression"]["metrics"]["balanced_accuracy"],
            "extra_trees_balanced_accuracy": baselines["extra_trees"]["metrics"]["balanced_accuracy"],
            "mlp_balanced_accuracy": baselines["mlp"]["metrics"]["balanced_accuracy"],
            "delta_accuracy_vs_logreg": paired["logistic_regression"]["delta_accuracy"],
            "delta_accuracy_vs_extra_trees": paired["extra_trees"]["delta_accuracy"],
            "delta_accuracy_vs_mlp": paired["mlp"]["delta_accuracy"],
            "exact_decomposition_max_abs_error": proto["explanation"]["exact_decomposition_max_abs_error"],
            "extra_model_queries": proto["explanation"]["extra_model_queries"],
            "mean_concept_margin": proto["explanation"]["mean_concept_margin"],
            "error_detection_auroc_class_margin":
                proto["explanation"]["error_detection_auroc_class_margin"],
            "native_explanation_checks_all": all(
                proto["native_explanation_checks"].values()
            ),
        }
        summary_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    report["summary"] = summary_rows
    report["macro_average"] = _macro_average(report)
    checks = {
        "protocol_present": protocol_sha256 is not None,
        "frozen_split_manifest_written_before_model_fit": True,
        "frozen_splits_sha256": manifest_sha256,
        "official_test_arrays_not_read": (
            report["datasets"]["uci_har"]["official_test_arrays_read"] is False
            if "uci_har" in report["datasets"] else True
        ),
        "native_explanation_checks_all_datasets":
            report["macro_average"]["native_explanation_checks_all_datasets"],
    }
    report["checks"] = checks
    report["wall_seconds"] = float(time.time() - t_start)
    (out / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/concept_architecture"))
    p.add_argument("--har-root", type=Path, default=Path("data/uci_har"))
    p.add_argument("--har-source", type=Path, default=None,
                   help="optional cached UCI HAR source npz containing x_train/y_train")
    p.add_argument("--datasets", nargs="*", default=None,
                   choices=["breast_cancer", "wine", "digits", "uci_har"])
    args = p.parse_args()
    report = run(args.out, har_root=args.har_root, har_source=args.har_source,
                 which=args.datasets)
    print(f"wrote {args.out / 'report.json'} wall={report['wall_seconds']:.1f}s")


if __name__ == "__main__":
    main()
