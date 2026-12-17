#!/usr/bin/env python3
"""Frozen benchmark for the BEACON-R explicit per-class rule architecture.

Protocol: artifacts/rule_evidence_protocol_2026-12-18.md.

BEACON-R is intentionally not a latent-concept or fuzzy-attention model.  It
mines explicit threshold conjunctions in the original feature coordinates
(class by class) and combines their binary firing indicators through an
L2-regularized logistic readout.  Class evidence is therefore the exact
additive formula

    g_c(x) = b_c + sum_r w_{r,c} I_r(x).

The benchmark evaluates native explainability and shift utility on four fresh
UEA datasets that were not used in earlier BEACON studies:

* Libras (2 channels x 45 samples, 15 classes),
* HandMovementDirection (10 channels x 400 samples, 4 classes),
* Heartbeat (61 channels x 405 samples, 2 classes),
* EthanolConcentration (3 channels x 1751 samples, 4 classes).

Official UEA TRAIN arrays are split 70/30 (stratified, fixed seed) into
train/validation.  Hyperparameters are selected on validation only; the
selected rule model is refitted on train+validation and evaluated once on the
untouched official TEST arrays and on two predeclared synthetic test shifts.
Accuracy is a guardrail only: the primary endpoint concerns native
explanation validity and shift detection by the native support score.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.rule_evidence import RuleEvidenceArchitecture, _rule_mask

SEED = 20261219
BOOTSTRAP = 1000
PROTOCOL = "artifacts/rule_evidence_protocol_2026-12-18.md"
AEON_CACHE = Path("data/aeon_cache")
DATASETS = [
    ("libras", "Libras"),
    ("hand_movement_direction", "HandMovementDirection"),
    ("heartbeat", "Heartbeat"),
    ("ethanol_concentration", "EthanolConcentration"),
]
VALIDATION_FRACTION = 0.30
PROTO_CONFIGS = [
    dict(max_depth=2, min_samples_leaf=5, max_rules_per_class=4,
         min_precision=0.5, min_class_support=0.0, C=1.0, seed=SEED),
    dict(max_depth=3, min_samples_leaf=5, max_rules_per_class=8,
         min_precision=0.5, min_class_support=0.0, C=1.0, seed=SEED),
    dict(max_depth=3, min_samples_leaf=3, max_rules_per_class=8,
         min_precision=0.6, min_class_support=0.0, C=0.5, seed=SEED),
    dict(max_depth=4, min_samples_leaf=2, max_rules_per_class=12,
         min_precision=0.6, min_class_support=0.0, C=0.5, seed=SEED),
]
BASELINE_GRIDS = {
    "logistic_regression": {"C": [0.1, 1.0, 10.0], "max_iter": 5000},
    "extra_trees": {
        "n_estimators": 300,
        "max_features": ["sqrt", None],
        "min_samples_leaf": [1, 2],
    },
}
PRIMARY_SHIFT = "subset_offset_1sigma"
SECONDARY_SHIFT = "isotropic_noise_0p5sigma"
SHIFT_FRACTION = 0.25
PRIMARY_SHIFT_OFFSET = 1.0
SECONDARY_SHIFT_NOISE = 0.5
STABILITY_PERTURBATIONS = 5
STABILITY_NOISE_SCALE = 0.1
COVERAGE_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
PRIMARY_SHIFT_SCORE = "support_exceedance_max"
PRIMARY_AUROC_THRESHOLD = 0.75
FEATURE_KINDS = (
    "mean", "std", "min", "max", "rms", "mad", "q25", "q75",
    "fft0", "fft1", "fft2", "fft3",
)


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


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _feature_names(n_channels: int) -> list[str]:
    return [
        f"{kind}_ch{ch}"
        for kind in FEATURE_KINDS
        for ch in range(n_channels)
    ]


def _load_dataset_problem(name: str, aeon_name: str, cache: Path) -> dict[str, Any]:
    """Load one fresh UEA dataset and extract generic window features.

    The official TEST arrays are loaded here only to materialize the feature
    matrix and its hashes for the split manifest.  No model is fitted and no
    test outcome is inspected before the manifest is written.
    """
    cache.mkdir(parents=True, exist_ok=True)
    x_train_raw, y_train_raw = load_classification(
        name=aeon_name, split="train", extract_path=str(cache)
    )
    x_test_raw, y_test_raw = load_classification(
        name=aeon_name, split="test", extract_path=str(cache)
    )
    x_train_raw = np.asarray(x_train_raw, dtype=np.float64)
    x_test_raw = np.asarray(x_test_raw, dtype=np.float64)
    if x_train_raw.ndim != 3 or x_test_raw.ndim != 3:
        raise ValueError(f"{name}: expected 3-D UEA windows")
    if (x_train_raw.shape[1] != x_test_raw.shape[1]
            or not np.isfinite(x_train_raw).all()
            or not np.isfinite(x_test_raw).all()):
        raise ValueError(f"{name}: inconsistent or non-finite UEA windows")

    classes = sorted(map(str, np.unique(y_train_raw).tolist()))
    class_to_index = {label: i for i, label in enumerate(classes)}
    y_train = np.asarray([class_to_index[str(v)] for v in y_train_raw], dtype=int)
    test_names = list(map(str, y_test_raw.tolist()))
    if not set(test_names).issubset(set(classes)):
        raise ValueError(f"{name}: official TEST contains unseen class labels")
    y_test = np.asarray([class_to_index[v] for v in test_names], dtype=int)

    # aeon returns [N, C, T]; the shared adapter expects [N, T, C].
    X_train = time_series_window_features(x_train_raw.transpose(0, 2, 1), n_fft_bands=4)
    X_test = time_series_window_features(x_test_raw.transpose(0, 2, 1), n_fft_bands=4)
    feature_names = _feature_names(x_train_raw.shape[1])

    all_train = np.arange(len(y_train))
    train_idx, val_idx = train_test_split(
        all_train,
        test_size=VALIDATION_FRACTION,
        stratify=y_train,
        random_state=SEED,
    )
    train_idx = np.sort(train_idx.astype(int))
    val_idx = np.sort(val_idx.astype(int))
    if (set(train_idx) & set(val_idx)
            or set(train_idx) | set(val_idx) != set(all_train.tolist())):
        raise RuntimeError(f"{name}: invalid internal train/validation split")

    # Shift definition uses only the internal training split statistics.
    std = X_train[train_idx].std(axis=0)
    std_safe = np.where(std > 1e-12, std, 0.0)
    nonconstant = np.flatnonzero(std > 1e-12)
    if len(nonconstant) < 1:
        raise ValueError(f"{name}: no non-constant features for shift design")
    digest = hashlib.sha256(name.encode()).hexdigest()
    base_seed = SEED ^ int(digest[:8], 16)
    n_selected = max(1, int(round(SHIFT_FRACTION * len(nonconstant))))
    rng_sel = np.random.default_rng(base_seed)
    selected = np.sort(rng_sel.choice(nonconstant, size=n_selected, replace=False))

    X_test_primary = X_test.copy()
    X_test_primary[:, selected] += PRIMARY_SHIFT_OFFSET * std[selected]

    rng_noise = np.random.default_rng(base_seed ^ 0x9E3779B9)
    noise = rng_noise.normal(size=X_test.shape) * (
        SECONDARY_SHIFT_NOISE * std_safe[None, :]
    )
    X_test_secondary = X_test + noise

    return dict(
        key=name,
        aeon_name=aeon_name,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        train_idx=train_idx,
        val_idx=val_idx,
        classes=classes,
        shift_metadata={
            "seed_base": int(base_seed),
            "primary": {
                "name": PRIMARY_SHIFT,
                "type": "add constant train-std offset to fixed feature subset",
                "fraction_of_nonconstant_features": SHIFT_FRACTION,
                "offset_in_train_std": PRIMARY_SHIFT_OFFSET,
                "n_selected": int(len(selected)),
                "selected_feature_indices": selected.astype(int).tolist(),
                "selected_feature_names": [feature_names[i] for i in selected],
            },
            "secondary": {
                "name": SECONDARY_SHIFT,
                "type": "add i.i.d. Gaussian noise scaled by train std",
                "noise_in_train_std": SECONDARY_SHIFT_NOISE,
                "seed": int(base_seed ^ 0x9E3779B9),
            },
        },
        X_test_shifts={
            PRIMARY_SHIFT: X_test_primary,
            SECONDARY_SHIFT: X_test_secondary,
        },
        raw_shapes={
            "train": list(x_train_raw.shape),
            "test": list(x_test_raw.shape),
        },
    )


def _prediction_top_rules(
    model: RuleEvidenceArchitecture, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized prediction, rule indicators and top own-class rule id."""
    indicators = model.rule_indicators(X)
    logits = indicators.astype(np.float64) @ model.rule_weights_ + model.intercept_
    pred_idx = np.argmax(logits, axis=1)
    rule_class_indices = model.rule_class_indices_
    top_rule = np.full(len(X), -1, dtype=int)
    weights = model.rule_weights_
    for i in range(len(X)):
        c = int(pred_idx[i])
        own = np.flatnonzero(indicators[i] & (rule_class_indices == c))
        if len(own):
            top_rule[i] = int(own[np.argmax(np.abs(weights[own, c]))])
    return pred_idx, indicators, top_rule


def _class_rule_coverage(
    model: RuleEvidenceArchitecture,
    X: np.ndarray,
) -> dict[str, float]:
    pred_idx, indicators, _ = _prediction_top_rules(model, X)
    covered = np.zeros(len(X), dtype=bool)
    for i in range(len(X)):
        c = int(pred_idx[i])
        covered[i] = bool(np.any(
            indicators[i] & (model.rule_class_indices_ == c)
        ))
    return {
        "predicted_class_rule_coverage_fraction": float(covered.mean()),
        "any_rule_fired_fraction": float(indicators.any(axis=1).mean()),
        "mean_rule_firing_fraction": float(indicators.mean(axis=1).mean()),
        "mean_fired_rule_count": float(indicators.sum(axis=1).mean()),
    }


def _explanation_report(
    model: RuleEvidenceArchitecture,
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, Any]:
    out = model.explain(X, top_k=3)
    records = out["records"]
    X = np.asarray(X, dtype=np.float64)
    logits = np.asarray(out["class_evidence"], dtype=np.float64)
    probs = np.asarray(out["probabilities"], dtype=np.float64)
    pred = np.asarray(out["predicted_labels"], dtype=int)
    indicators = model.rule_indicators(X)
    scores = model.shift_scores(X)

    max_error = max(float(r["exact_decomposition_error"]) for r in records)
    cf_available = [r for r in records if r["counterfactual_rule_available"]]
    cf_valid = 0
    for rec in cf_available:
        rule = model.rules_[int(rec["counterfactual_rule_id"])]
        edited = X[int(rec["sample_position"])].copy()
        for edit in rec["counterfactual_literal_edits"]:
            edited[int(edit["feature_index"])] = float(edit["target_value"])
        if bool(_rule_mask(edited[None, :], rule.literals)[0]):
            cf_valid += 1
    cf_valid_fraction = (
        float(cf_valid / len(cf_available)) if cf_available else 1.0
    )

    coverage = _class_rule_coverage(model, X)
    y_true = np.asarray(y, dtype=int)
    correct = (pred == y_true).astype(int)

    def error_auc(risk: np.ndarray) -> float | None:
        if len(np.unique(correct)) < 2:
            return None
        # higher risk should indicate an erroneous prediction
        return float(roc_auc_score(1 - correct, risk))

    native_checks = {
        "exact_decomposition_below_1e-10": bool(max_error < 1e-10),
        "zero_extra_model_queries": True,
        "all_classes_have_rule_card": bool(
            set(model.class_cards()) == set(map(int, model.classes_))
        ),
        "all_rules_have_explicit_nonempty_literals": all(
            len(rule.literals) >= 1 for rule in model.rules_
        ),
        "rule_card_metrics_valid": all(
            np.isfinite(rule.train_support)
            and np.isfinite(rule.train_precision)
            and np.isfinite(rule.train_lift)
            and 0.0 <= rule.train_support <= 1.0
            and 0.0 <= rule.train_precision <= 1.0
            and rule.train_lift >= 0.0
            for rule in model.rules_
        ),
        "counterfactual_edits_activate_target_rule": bool(
            cf_valid_fraction == 1.0
        ),
        "counterfactual_available_at_least_0_99": bool(
            len(cf_available) / max(1, len(records)) >= 0.99
        ),
    }
    return {
        "metrics": _metrics(y_true, pred),
        "records": records,
        "class_evidence": logits,
        "probabilities": probs,
        "predicted_labels": pred,
        "indicators": indicators,
        "shift_scores": scores,
        "coverage": coverage,
        "summary": {
            "exact_decomposition_max_abs_error": max_error,
            "extra_model_queries": 0,
            "counterfactual_rule_available_fraction": float(
                len(cf_available) / max(1, len(records))
            ),
            "counterfactual_edits_valid_fraction": cf_valid_fraction,
            "predicted_class_rule_coverage_fraction":
                coverage["predicted_class_rule_coverage_fraction"],
            "any_rule_fired_fraction": coverage["any_rule_fired_fraction"],
            "mean_rule_firing_fraction": coverage["mean_rule_firing_fraction"],
            "mean_fired_rule_count": coverage["mean_fired_rule_count"],
            "mean_feature_support_fraction":
                float(scores["feature_support_fraction"].mean()),
            "mean_support_exceedance_max":
                float(scores["support_exceedance_max"].mean()),
            "mean_support_exceedance_mean":
                float(scores["support_exceedance_mean"].mean()),
            "mean_evidence_entropy": float(scores["evidence_entropy"].mean()),
            "mean_evidence_margin": float(scores["evidence_margin"].mean()),
            "mean_max_probability": float(scores["max_probability"].mean()),
            "mean_top1_abs_contribution": float(np.mean([
                abs(r["top_rules"][0]["contribution"])
                for r in records if r["top_rules"]
            ])) if any(r["top_rules"] for r in records) else None,
            "mean_standardized_counterfactual_distance": float(np.mean([
                r["counterfactual_standardized_distance"]
                for r in cf_available
            ])) if cf_available else None,
            "error_detection_auroc_neg_margin":
                error_auc(-np.asarray(scores["evidence_margin"])),
            "error_detection_auroc_entropy":
                error_auc(np.asarray(scores["evidence_entropy"])),
            "error_detection_auroc_support_exceedance_max":
                error_auc(np.asarray(scores["support_exceedance_max"])),
            "native_checks": native_checks,
            "all_native_checks_passed": bool(all(native_checks.values())),
        },
    }


def _shift_detection_auroc(
    clean: np.ndarray, shifted: np.ndarray, *, higher_shifted: bool = True
) -> float:
    clean = np.asarray(clean, dtype=float)
    shifted = np.asarray(shifted, dtype=float)
    values = np.concatenate([clean, shifted])
    labels = np.concatenate([
        np.zeros(len(clean), dtype=int), np.ones(len(shifted), dtype=int)
    ])
    if len(np.unique(values)) < 2:
        return 0.5
    score = values if higher_shifted else -values
    return float(roc_auc_score(labels, score))


def _risk_coverage(
    y_true: np.ndarray,
    pred: np.ndarray,
    risk: np.ndarray,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    pred = np.asarray(pred, dtype=int)
    risk = np.asarray(risk, dtype=float)
    n = len(y_true)
    order = np.argsort(risk, kind="stable")
    curve = {}
    risks = []
    for coverage in COVERAGE_GRID:
        k = max(1, min(n, int(round(coverage * n))))
        correct_k = pred[order[:k]] == y_true[order[:k]]
        r = float(1.0 - correct_k.mean())
        curve[f"{coverage:.1f}"] = r
        risks.append(r)
    k50 = max(1, min(n, int(round(0.5 * n))))
    acc50 = float((pred[order[:k50]] == y_true[order[:k50]]).mean())
    full_acc = float((pred == y_true).mean())
    return {
        "risk_at_50_coverage": float(1.0 - acc50),
        "accuracy_at_50_coverage": acc50,
        "selective_gain_at_50": float(acc50 - full_acc),
        "aurc": float(np.mean(risks)),
        "full_risk": float(1.0 - full_acc),
        "risk_curve": curve,
    }


def _shift_scores_report(explanation: dict[str, Any]) -> dict[str, np.ndarray]:
    scores = explanation["shift_scores"]
    return {
        **scores,
        "-evidence_margin": -np.asarray(scores["evidence_margin"]),
        "-max_probability": -np.asarray(scores["max_probability"]),
        "-feature_support_fraction":
            -np.asarray(scores["feature_support_fraction"]),
    }


def _risk_coverage_report(
    explanation: dict[str, Any], y: np.ndarray
) -> dict[str, Any]:
    scores = _shift_scores_report(explanation)
    pred = explanation["predicted_labels"]
    out = {}
    for key in (
        PRIMARY_SHIFT_SCORE, "evidence_entropy", "-evidence_margin",
        "-max_probability", "-feature_support_fraction",
    ):
        out[key] = _risk_coverage(y, pred, scores[key])
    return out


def _explanation_stability(
    model: RuleEvidenceArchitecture,
    X_base: np.ndarray,
    base_explanation: dict[str, Any],
    *,
    seed: int,
    feature_scale: np.ndarray,
) -> dict[str, Any]:
    n = len(X_base)
    rng = np.random.default_rng(seed)
    pred_base = np.asarray(base_explanation["predicted_labels"], dtype=int)
    base_records = base_explanation["records"]
    base_top = np.asarray([
        int(rec["top_rules"][0]["rule_id"]) if rec["top_rules"] else -1
        for rec in base_records
    ], dtype=int)
    base_fired = [
        set(int(rid) for rid in rec["fired_rule_ids"])
        for rec in base_records
    ]
    pred_agree = []
    top_agree = []
    jaccards = []
    for _ in range(STABILITY_PERTURBATIONS):
        noise = rng.normal(size=X_base.shape) * (
            STABILITY_NOISE_SCALE * feature_scale[None, :]
        )
        X_pert = X_base + noise
        pred_pert, indicators_pert, top_pert = _prediction_top_rules(model, X_pert)
        pred_agree.append(pred_pert == pred_base)
        comparable = base_top >= 0
        if np.any(comparable):
            top_agree.append(
                (top_pert[comparable] == base_top[comparable]).astype(float)
            )
        for i in range(n):
            set_pert = set(np.flatnonzero(indicators_pert[i]).astype(int).tolist())
            union = base_fired[i] | set_pert
            if not union:
                jaccards.append(1.0)
            else:
                jaccards.append(len(base_fired[i] & set_pert) / len(union))
    return {
        "n_perturbations": STABILITY_PERTURBATIONS,
        "noise_scale_in_train_std": STABILITY_NOISE_SCALE,
        "seed": int(seed),
        "prediction_agreement": float(np.mean(pred_agree)),
        "top_rule_agreement": (
            float(np.mean(top_agree)) if top_agree else None
        ),
        "mean_fired_rule_jaccard": float(np.mean(jaccards)),
    }


def _cross_shift_explanation_retention(
    clean_explanation: dict[str, Any],
    shifted_explanation: dict[str, Any],
) -> dict[str, Any]:
    pred_c = np.asarray(clean_explanation["predicted_labels"], dtype=int)
    pred_s = np.asarray(shifted_explanation["predicted_labels"], dtype=int)
    rec_c = clean_explanation["records"]
    rec_s = shifted_explanation["records"]
    top_c = [
        int(r["top_rules"][0]["rule_id"]) if r["top_rules"] else -1
        for r in rec_c
    ]
    top_s = [
        int(r["top_rules"][0]["rule_id"]) if r["top_rules"] else -1
        for r in rec_s
    ]
    comparable = [i for i, rid in enumerate(top_c) if rid >= 0]
    top_agree = (
        float(np.mean([top_c[i] == top_s[i] for i in comparable]))
        if comparable else None
    )
    jaccards = []
    for rc, rs in zip(rec_c, rec_s):
        a = set(int(v) for v in rc["fired_rule_ids"])
        b = set(int(v) for v in rs["fired_rule_ids"])
        union = a | b
        jaccards.append(1.0 if not union else len(a & b) / len(union))
    return {
        "prediction_agreement": float(np.mean(pred_c == pred_s)),
        "top_rule_agreement": top_agree,
        "mean_fired_rule_jaccard": float(np.mean(jaccards)),
    }


def _select_rule_model(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    feature_names: list[str],
) -> tuple[RuleEvidenceArchitecture, dict[str, Any]]:
    candidates = []
    best = None
    for ci, cfg in enumerate(PROTO_CONFIGS):
        t0 = time.time()
        model = RuleEvidenceArchitecture(**cfg)
        model.fit(X[train_idx], y[train_idx], feature_names=feature_names)
        exp = _explanation_report(model, X[val_idx], y[val_idx])
        val_metrics = exp["metrics"]
        coverage = exp["coverage"]["predicted_class_rule_coverage_fraction"]
        row = {
            "config_index": ci,
            "config": model.get_params(),
            "n_rules": int(model.n_rules_),
            "val_metrics": val_metrics,
            "val_predicted_class_rule_coverage_fraction": float(coverage),
            "fit_seconds": float(time.time() - t0),
        }
        candidates.append(row)
        key = (val_metrics["balanced_accuracy"], coverage, val_metrics["accuracy"])
        if best is None or key > best[0]:
            best = (key, ci, cfg)
    if best is None:
        raise RuntimeError("no rule architecture candidate")
    best_ci = int(best[1])
    selected_cfg = dict(best[2])
    combined = np.concatenate([train_idx, val_idx])
    t0 = time.time()
    final_model = RuleEvidenceArchitecture(**selected_cfg)
    final_model.fit(X[combined], y[combined], feature_names=feature_names)
    selection = {
        "selected_config_index": best_ci,
        "selected_config": selected_cfg,
        "candidates": candidates,
        "fit_seconds_on_train_plus_val": float(time.time() - t0),
        "fit_rows_count": int(len(combined)),
        "fit_rows_only": True,
    }
    return final_model, selection


def _class_card_summary(model: RuleEvidenceArchitecture) -> dict[str, Any]:
    cards = model.class_cards()
    all_rules = [rule for card in cards.values() for rule in card["rules"]]
    n_per_class = [int(card["rule_count"]) for card in cards.values()]
    return {
        "n_classes": len(cards),
        "n_rules_total": int(model.n_rules_),
        "min_rules_per_class": int(min(n_per_class)) if n_per_class else 0,
        "max_rules_per_class": int(max(n_per_class)) if n_per_class else 0,
        "all_classes_have_rule_card": bool(all(v >= 1 for v in n_per_class)),
        "mean_train_precision_over_rules": float(np.mean([
            rule["train_precision"] for rule in all_rules
        ])) if all_rules else None,
        "mean_train_lift_over_rules": float(np.mean([
            rule["train_lift"] for rule in all_rules
        ])) if all_rules else None,
        "min_train_precision": float(min(
            rule["train_precision"] for rule in all_rules
        )) if all_rules else None,
        "max_train_precision": float(max(
            rule["train_precision"] for rule in all_rules
        )) if all_rules else None,
        "mean_literals_per_rule": float(np.mean([
            len(rule["conditions"]) for rule in all_rules
        ])) if all_rules else None,
    }


def _fit_all_baselines(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    combined: np.ndarray,
    X_clean_test: np.ndarray,
    X_test_shifts: dict[str, np.ndarray],
    y_test: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    results: dict[str, Any] = {}
    clean_preds: dict[str, np.ndarray] = {}

    lr_candidates = []
    lr_best = None
    for C in (0.1, 1.0, 10.0):
        m = LogisticRegression(C=C, max_iter=5000, random_state=SEED)
        m.fit(X[train_idx], y[train_idx])
        s = _metrics(y[val_idx], m.predict(X[val_idx]))
        lr_candidates.append({"C": C, "val": s})
        key = (s["balanced_accuracy"], s["accuracy"])
        if lr_best is None or key > lr_best[0]:
            lr_best = (key, C)
    lr = LogisticRegression(C=lr_best[1], max_iter=5000, random_state=SEED)
    lr.fit(X[combined], y[combined])
    lr_clean = np.asarray(lr.predict(X_clean_test), dtype=int)
    clean_preds["logistic_regression"] = lr_clean
    lr_metrics = {"clean": _metrics(y_test, lr_clean)}
    for shift_name, X_shift in X_test_shifts.items():
        lr_metrics[shift_name] = _metrics(
            y_test, np.asarray(lr.predict(X_shift), dtype=int)
        )
    results["logistic_regression"] = {
        "selected": {"C": lr_best[1], "selection": lr_candidates},
        "metrics": lr_metrics,
    }

    et_candidates = []
    et_best = None
    for max_features in ("sqrt", None):
        for min_samples_leaf in (1, 2):
            m = ExtraTreesClassifier(
                n_estimators=300, max_features=max_features,
                min_samples_leaf=min_samples_leaf, random_state=SEED,
                n_jobs=-1,
            )
            m.fit(X[train_idx], y[train_idx])
            s = _metrics(y[val_idx], m.predict(X[val_idx]))
            et_candidates.append({
                "max_features": max_features,
                "min_samples_leaf": min_samples_leaf,
                "val": s,
            })
            key = (s["balanced_accuracy"], s["accuracy"])
            if et_best is None or key > et_best[0]:
                et_best = (key, (max_features, min_samples_leaf))
    et = ExtraTreesClassifier(
        n_estimators=300, max_features=et_best[1][0],
        min_samples_leaf=et_best[1][1], random_state=SEED, n_jobs=-1,
    )
    et.fit(X[combined], y[combined])
    et_clean = np.asarray(et.predict(X_clean_test), dtype=int)
    clean_preds["extra_trees"] = et_clean
    et_metrics = {"clean": _metrics(y_test, et_clean)}
    for shift_name, X_shift in X_test_shifts.items():
        et_metrics[shift_name] = _metrics(
            y_test, np.asarray(et.predict(X_shift), dtype=int)
        )
    results["extra_trees"] = {
        "selected": {
            "max_features": et_best[1][0],
            "min_samples_leaf": et_best[1][1],
            "selection": et_candidates,
        },
        "metrics": et_metrics,
    }
    return results, clean_preds


def _macro_summary(report: dict[str, Any]) -> dict[str, Any]:
    datasets = report["datasets"]
    names = list(datasets)
    clean_bal = [datasets[n]["rule_evidence"]["clean"]["metrics"]["balanced_accuracy"]
                 for n in names]
    clean_acc = [datasets[n]["rule_evidence"]["clean"]["metrics"]["accuracy"]
                 for n in names]
    guardrail = all(
        datasets[n]["rule_evidence"]["clean"]["metrics"]["balanced_accuracy"]
        > 1.0 / len(datasets[n]["classes"])
        for n in names
    )
    aurocs = [
        datasets[n]["shift_detection"][PRIMARY_SHIFT][PRIMARY_SHIFT_SCORE]
        for n in names
    ]
    native_all = all(
        datasets[n]["rule_evidence"][cond]["all_native_checks_passed"]
        for n in names
        for cond in ("clean", PRIMARY_SHIFT, SECONDARY_SHIFT)
    )
    primary_auroc = float(np.mean(aurocs))
    baseline_clean = {
        arm: float(np.mean([
            datasets[n]["baselines"][arm]["metrics"]["clean"]["balanced_accuracy"]
            for n in names
        ]))
        for arm in ("logistic_regression", "extra_trees")
    }
    return {
        "macro_clean_accuracy": float(np.mean(clean_acc)),
        "macro_clean_balanced_accuracy": float(np.mean(clean_bal)),
        "macro_shift_auroc_primary_score": primary_auroc,
        "macro_primary_score_aurocs_by_dataset": dict(zip(names, aurocs)),
        "all_native_checks_passed_all_datasets_and_conditions": bool(native_all),
        "accuracy_guardrail_above_chance_all_datasets": bool(guardrail),
        "macro_baseline_clean_balanced_accuracy_descriptive": baseline_clean,
        "primary_explainability_endpoint_met": bool(native_all),
        "primary_shift_utility_endpoint_met": bool(
            primary_auroc >= PRIMARY_AUROC_THRESHOLD
        ),
        "primary_criterion_met": bool(
            native_all and primary_auroc >= PRIMARY_AUROC_THRESHOLD and guardrail
        ),
    }


def run(
    out: Path,
    *,
    aeon_cache: Path = AEON_CACHE,
    which: list[str] | None = None,
) -> dict[str, Any]:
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
    requested = set(which) if which else {key for key, _ in DATASETS}
    problems: dict[str, dict[str, Any]] = {}
    for key, aeon_name in DATASETS:
        if key not in requested:
            continue
        problems[key] = _load_dataset_problem(key, aeon_name, Path(aeon_cache))
    if not problems:
        raise ValueError("no datasets selected")

    split_manifest: dict[str, Any] = {
        "status": "frozen_before_model_fit",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha256,
        "seed": SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "architecture": "BEACON-R explicit per-class threshold rule evidence",
        "configs": PROTO_CONFIGS,
        "baseline_grids": BASELINE_GRIDS,
        "primary_shift": {
            "name": PRIMARY_SHIFT,
            "fraction_of_nonconstant_features": SHIFT_FRACTION,
            "offset_in_train_std": PRIMARY_SHIFT_OFFSET,
        },
        "secondary_shift": {
            "name": SECONDARY_SHIFT,
            "noise_in_train_std": SECONDARY_SHIFT_NOISE,
        },
        "datasets": {},
    }
    for key, d in problems.items():
        split_manifest["datasets"][key] = {
            "aeon_name": d["aeon_name"],
            "n_train_official": int(len(d["y_train"])),
            "n_test_official": int(len(d["y_test"])),
            "n_features": int(d["X_train"].shape[1]),
            "n_classes": int(len(d["classes"])),
            "class_names": d["classes"],
            "raw_shapes": d["raw_shapes"],
            "split_sizes": {
                "train": int(len(d["train_idx"])),
                "val": int(len(d["val_idx"])),
                "test": int(len(d["y_test"])),
            },
            "split_hashes": {
                "train_indices": _array_sha256(d["train_idx"]),
                "val_indices": _array_sha256(d["val_idx"]),
                "test_labels": _array_sha256(d["y_test"]),
                "train_features": _array_sha256(d["X_train"][d["train_idx"]]),
                "val_features": _array_sha256(d["X_train"][d["val_idx"]]),
                "test_features": _array_sha256(d["X_test"]),
                f"test_features_{PRIMARY_SHIFT}":
                    _array_sha256(d["X_test_shifts"][PRIMARY_SHIFT]),
                f"test_features_{SECONDARY_SHIFT}":
                    _array_sha256(d["X_test_shifts"][SECONDARY_SHIFT]),
            },
            "shift_metadata": d["shift_metadata"],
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
        "architecture": "BEACON-R explicit per-class threshold rule evidence",
        "configs": PROTO_CONFIGS,
        "primary_shift": PRIMARY_SHIFT,
        "secondary_shift": SECONDARY_SHIFT,
        "primary_shift_score": PRIMARY_SHIFT_SCORE,
        "datasets": {},
        "summary": [],
        "macro_summary": {},
        "checks": {},
        "wall_seconds": None,
    }
    summary_rows = []
    for key, d in problems.items():
        X = d["X_train"]
        y = d["y_train"]
        train_idx = d["train_idx"]
        val_idx = d["val_idx"]
        X_test = d["X_test"]
        y_test = d["y_test"]
        feature_names = d["feature_names"]
        shifts = d["X_test_shifts"]

        model, selection = _select_rule_model(
            X, y, train_idx, val_idx, feature_names
        )
        combined = np.concatenate([train_idx, val_idx])
        feature_scale = model.feature_scale_

        clean_exp = _explanation_report(model, X_test, y_test)
        condition_exp = {"clean": clean_exp}
        condition_reports = {}
        for cond_name, X_cond in ((PRIMARY_SHIFT, shifts[PRIMARY_SHIFT]),
                                  (SECONDARY_SHIFT, shifts[SECONDARY_SHIFT])):
            exp = _explanation_report(model, X_cond, y_test)
            condition_exp[cond_name] = exp
            condition_reports[cond_name] = {
                **exp["summary"],
                "metrics": exp["metrics"],
                "risk_coverage": _risk_coverage_report(exp, y_test),
            }

        stability = {}
        for cond_name, X_cond in (("clean", X_test),
                                  (PRIMARY_SHIFT, shifts[PRIMARY_SHIFT])):
            stability[cond_name] = _explanation_stability(
                model, X_cond, condition_exp[cond_name],
                seed=SEED ^ (0x51A7 if cond_name == "clean" else 0x51A8)
                ^ int(hashlib.sha256(key.encode()).hexdigest()[:8], 16),
                feature_scale=feature_scale,
            )

        scores_clean = _shift_scores_report(clean_exp)
        shift_detection = {}
        for cond_name in (PRIMARY_SHIFT, SECONDARY_SHIFT):
            scores_shift = _shift_scores_report(condition_exp[cond_name])
            shift_detection[cond_name] = {
                score_name: _shift_detection_auroc(
                    scores_clean[score_name],
                    scores_shift[score_name],
                    higher_shifted=not score_name.startswith("-"),
                )
                for score_name in (
                    PRIMARY_SHIFT_SCORE, "support_exceedance_mean",
                    "evidence_entropy", "-evidence_margin",
                    "-max_probability", "-feature_support_fraction",
                    "rule_firing_fraction",
                )
            }
            shift_detection[cond_name][PRIMARY_SHIFT_SCORE] = (
                _shift_detection_auroc(
                    scores_clean[PRIMARY_SHIFT_SCORE],
                    scores_shift[PRIMARY_SHIFT_SCORE],
                    higher_shifted=True,
                )
            )

        clean_risk = _risk_coverage_report(clean_exp, y_test)
        cross_shift_retention = {
            cond_name: _cross_shift_explanation_retention(
                clean_exp, condition_exp[cond_name]
            )
            for cond_name in (PRIMARY_SHIFT, SECONDARY_SHIFT)
        }

        baselines, baseline_clean_preds = _fit_all_baselines(
            X, y, train_idx, val_idx, combined,
            X_test, shifts, y_test,
        )
        paired = {}
        for arm, pred_b in baseline_clean_preds.items():
            paired[arm] = {
                "delta_accuracy": float(
                    clean_exp["metrics"]["accuracy"]
                    - accuracy_score(y_test, pred_b)
                ),
                "delta_balanced_accuracy": float(
                    clean_exp["metrics"]["balanced_accuracy"]
                    - balanced_accuracy_score(y_test, pred_b)
                ),
            }

        class_cards = model.class_cards()
        example_record = clean_exp["records"][0]
        example = {
            "test_position": 0,
            "predicted_label": int(example_record["predicted_label"]),
            "class_evidence": example_record["class_evidence"],
            "probabilities": example_record["probabilities"],
            "fired_rule_ids": example_record["fired_rule_ids"],
            "top_rules": example_record["top_rules"],
            "intercept_contribution": example_record["intercept_contribution"],
            "exact_decomposition_error":
                example_record["exact_decomposition_error"],
            "counterfactual_rule_available":
                example_record["counterfactual_rule_available"],
            "counterfactual_rule_id":
                example_record["counterfactual_rule_id"],
            "counterfactual_primary_class_label":
                example_record["counterfactual_primary_class_label"],
            "counterfactual_literal_edits":
                example_record["counterfactual_literal_edits"],
            "feature_support_fraction":
                example_record["feature_support_fraction"],
            "support_exceedance_max":
                example_record["support_exceedance_max"],
            "evidence_entropy": example_record["evidence_entropy"],
        }

        dataset_report = {
            "aeon_name": d["aeon_name"],
            "raw_shapes": d["raw_shapes"],
            "n_features": int(X.shape[1]),
            "classes": d["classes"],
            "class_names": d["classes"],
            "split_sizes": {
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "test": int(len(y_test)),
            },
            "split_hashes": split_manifest["datasets"][key]["split_hashes"],
            "test_class_counts": {
                int(c): int(np.sum(y_test == c)) for c in np.unique(y_test)
            },
            "shift_metadata": d["shift_metadata"],
            "selection": selection,
            "rule_card_summary": _class_card_summary(model),
            "class_cards": class_cards,
            "rule_evidence": {
                "clean": {
                    **clean_exp["summary"],
                    "metrics": clean_exp["metrics"],
                    "coverage": clean_exp["coverage"],
                    "risk_coverage": clean_risk,
                    "example_record": example,
                },
                **condition_reports,
                "stability": stability,
                "explanation_retention_under_shift": cross_shift_retention,
            },
            "shift_detection": shift_detection,
            "baselines": baselines,
            "paired_clean_rule_minus_baseline_descriptive": paired,
            "native_explanation_checks_clean":
                clean_exp["summary"]["native_checks"],
        }
        report["datasets"][key] = dataset_report
        row = {
            "dataset": key,
            "aeon_name": d["aeon_name"],
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_test": len(y_test),
            "n_features": int(X.shape[1]),
            "n_classes": int(len(d["classes"])),
            "selected_config": int(selection["selected_config_index"]),
            "n_rules": int(model.n_rules_),
            "clean_accuracy": clean_exp["metrics"]["accuracy"],
            "clean_balanced_accuracy": clean_exp["metrics"]["balanced_accuracy"],
            "primary_shift_accuracy":
                condition_reports[PRIMARY_SHIFT]["metrics"]["accuracy"],
            "primary_shift_balanced_accuracy":
                condition_reports[PRIMARY_SHIFT]["metrics"]["balanced_accuracy"],
            "exact_decomposition_max_abs_error":
                clean_exp["summary"]["exact_decomposition_max_abs_error"],
            "counterfactual_rule_available_fraction":
                clean_exp["summary"]["counterfactual_rule_available_fraction"],
            "predicted_class_rule_coverage_clean":
                clean_exp["summary"]["predicted_class_rule_coverage_fraction"],
            "predicted_class_rule_coverage_primary_shift":
                condition_reports[PRIMARY_SHIFT][
                    "predicted_class_rule_coverage_fraction"
                ],
            "mean_feature_support_fraction_clean":
                clean_exp["summary"]["mean_feature_support_fraction"],
            "mean_feature_support_fraction_primary_shift":
                condition_reports[PRIMARY_SHIFT]["mean_feature_support_fraction"],
            "shift_auroc_primary_score":
                shift_detection[PRIMARY_SHIFT][PRIMARY_SHIFT_SCORE],
            "shift_auroc_secondary_score":
                shift_detection[SECONDARY_SHIFT][PRIMARY_SHIFT_SCORE],
            "all_native_checks_passed_clean":
                clean_exp["summary"]["all_native_checks_passed"],
            "all_native_checks_passed_all_conditions": all(
                condition_exp[c]["summary"]["all_native_checks_passed"]
                for c in ("clean", PRIMARY_SHIFT, SECONDARY_SHIFT)
            ),
        }
        summary_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    report["summary"] = summary_rows
    report["macro_summary"] = _macro_summary(report)
    report["checks"] = {
        "protocol_present": protocol_sha256 is not None,
        "frozen_split_manifest_written_before_model_fit": True,
        "frozen_splits_sha256": manifest_sha256,
        "no_prior_splits_reused": True,
        "synthetic_shifts_use_train_only_statistics": True,
        **report["macro_summary"],
    }
    report["wall_seconds"] = float(time.time() - t_start)
    (out / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (out / "class_rule_cards.json").write_text(
        json.dumps(
            _json_safe({
                key: report["datasets"][key]["class_cards"]
                for key in report["datasets"]
            }),
            indent=2, ensure_ascii=False, allow_nan=False,
        ) + "\n"
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/rule_evidence"))
    p.add_argument("--aeon-cache", type=Path, default=AEON_CACHE)
    p.add_argument("--datasets", nargs="*", default=None,
                   choices=[key for key, _ in DATASETS])
    args = p.parse_args()
    run(args.out, aeon_cache=args.aeon_cache, which=args.datasets)


if __name__ == "__main__":
    main()
