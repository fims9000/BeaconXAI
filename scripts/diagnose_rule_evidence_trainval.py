#!/usr/bin/env python3
"""Exploratory train/validation diagnostics for the frozen BEACON-R model.

This script uses ONLY the official UEA TRAIN arrays of the four datasets from
the frozen BEACON-R protocol.  Official TEST arrays are never loaded.  It does
not change the frozen protocol, model or reported test result; it quantifies
failure modes on internal train/validation for scientific follow-up.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from aeon.datasets import load_classification
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.rule_evidence import RuleEvidenceArchitecture
from scripts import run_rule_evidence_benchmark as bench


def _load_train_only(name: str, aeon_name: str, cache: Path) -> dict[str, Any]:
    cache.mkdir(parents=True, exist_ok=True)
    x_raw, y_raw = load_classification(
        name=aeon_name, split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    X = time_series_window_features(x_raw.transpose(0, 2, 1), n_fft_bands=4)
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=bench.VALIDATION_FRACTION, stratify=y,
        random_state=bench.SEED,
    )
    return {
        "X": X,
        "y": y,
        "train": np.sort(tr.astype(int)),
        "val": np.sort(va.astype(int)),
        "feature_names": bench._feature_names(x_raw.shape[1]),
        "classes": classes,
    }


def _card_stats(model: RuleEvidenceArchitecture) -> dict[str, Any]:
    cards = model.class_cards()
    rules = []
    intercepts = []
    features: set[int] = set()
    n_literals = 0
    for label, card in cards.items():
        intercepts.append(float(card["intercept"]))
        for r in card["rules"]:
            own_weight = float(r["weights"][int(label)])
            rules.append((own_weight, float(r["train_support"]),
                          float(r["train_precision"])))
            for cond in r["conditions"]:
                features.add(int(cond["feature_index"]))
                n_literals += 1
    weights = np.asarray([r[0] for r in rules])
    supports = np.asarray([r[1] for r in rules])
    precisions = np.asarray([r[2] for r in rules])
    return {
        "n_rules": int(len(rules)),
        "n_classes": int(len(cards)),
        "unique_features_used": int(len(features)),
        "n_literals": int(n_literals),
        "intercept_abs_mean": float(np.mean(np.abs(intercepts))),
        "intercept_abs_max": float(np.max(np.abs(intercepts))),
        "own_weight_negative_fraction": float(np.mean(weights <= 0.0)),
        "own_weight_abs_mean": float(np.mean(np.abs(weights))),
        "own_weight_abs_max": float(np.max(np.abs(weights))),
        "rules_support_lt_0_05_fraction": float(np.mean(supports < 0.05)),
        "rules_support_lt_0_10_fraction": float(np.mean(supports < 0.10)),
        "support_median": float(np.median(supports)),
        "precision_mean": float(precisions.mean()),
    }


def _val_diagnostics(
    model: RuleEvidenceArchitecture,
    X_val: np.ndarray,
    y_val: np.ndarray,
    selected_shift_features: np.ndarray,
) -> dict[str, Any]:
    exp = bench._explanation_report(model, X_val, y_val)
    records = exp["records"]
    pred = np.asarray([r["predicted_label"] for r in records], dtype=int)
    pred_idx = np.asarray([r["predicted_class_index"] for r in records], dtype=int)
    any_fire = np.asarray([len(r["fired_rule_ids"]) > 0 for r in records])
    own_fire = np.asarray([
        any(int(model.rule_classes_[rid]) == int(pred_idx[i])
            for rid in r["fired_rule_ids"])
        for i, r in enumerate(records)
    ])
    multi_class_fire = np.asarray([
        len({int(model.rule_classes_[rid]) for rid in r["fired_rule_ids"]}) > 1
        for r in records
    ])
    covered_acc = (
        float((pred[own_fire] == y_val[own_fire]).mean())
        if own_fire.any() else None
    )
    cf_rival = [
        r["counterfactual_primary_class_label"] == r["rival_class_label"]
        for r in records if r["counterfactual_rule_available"]
    ]
    scales = model.feature_scale_
    literal_margins = []
    for i, r in enumerate(records):
        for rid in r["fired_rule_ids"]:
            if int(model.rule_classes_[rid]) != int(pred_idx[i]):
                continue
            for lit in model.rules_[rid].literals:
                value = float(X_val[i, lit.feature])
                threshold = float(lit.threshold)
                margin = (threshold - value) if lit.op == "<=" else (value - threshold)
                literal_margins.append(max(0.0, margin) / scales[lit.feature])
    literal_margins_arr = np.asarray(literal_margins, dtype=float)

    low = model.support_low_
    high = model.support_high_
    X_shift = X_val.copy()
    X_shift[:, selected_shift_features] += (
        bench.PRIMARY_SHIFT_OFFSET * scales[selected_shift_features]
    )
    scores_clean = model.shift_scores(X_val)
    scores_shift = model.shift_scores(X_shift)
    auroc = bench._shift_detection_auroc(
        scores_clean[bench.PRIMARY_SHIFT_SCORE],
        scores_shift[bench.PRIMARY_SHIFT_SCORE],
    )
    sel = selected_shift_features
    exceed_clean = ((X_val[:, sel] < low[sel]) | (X_val[:, sel] > high[sel])).any(axis=1)
    exceed_shift = ((X_shift[:, sel] < low[sel]) | (X_shift[:, sel] > high[sel])).any(axis=1)
    return {
        "n_val": int(len(y_val)),
        "val_accuracy": float(exp["metrics"]["accuracy"]),
        "val_balanced_accuracy": float(exp["metrics"]["balanced_accuracy"]),
        "own_class_rule_coverage": float(own_fire.mean()),
        "any_rule_fired": float(any_fire.mean()),
        "no_rule_fired_fraction": float(1.0 - any_fire.mean()),
        "multi_class_rules_fired_fraction": float(multi_class_fire.mean()),
        "accuracy_on_own_rule_covered": covered_acc,
        "mean_fired_rules": float(exp["coverage"]["mean_fired_rule_count"]),
        "cf_targets_rival_fraction": (
            float(np.mean(cf_rival)) if cf_rival else None
        ),
        "literal_inside_margin_std_lt_0_1_fraction": (
            float(np.mean(literal_margins_arr < 0.1))
            if len(literal_margins_arr) else None
        ),
        "literal_inside_margin_std_lt_0_25_fraction": (
            float(np.mean(literal_margins_arr < 0.25))
            if len(literal_margins_arr) else None
        ),
        "literal_margin_std_median": (
            float(np.median(literal_margins_arr))
            if len(literal_margins_arr) else None
        ),
        "val_shift_auroc_support_max": float(auroc),
        "val_clean_support_exceed_any_selected_fraction": float(exceed_clean.mean()),
        "val_shift_support_exceed_any_selected_fraction": float(exceed_shift.mean()),
        "mean_support_exceed_clean": float(
            scores_clean[bench.PRIMARY_SHIFT_SCORE].mean()
        ),
        "mean_support_exceed_shift": float(
            scores_shift[bench.PRIMARY_SHIFT_SCORE].mean()
        ),
    }


def run(cache: Path, report_path: Path, out: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text())
    result: dict[str, Any] = {
        "status": "exploratory_train_val_only",
        "official_test_arrays_read": False,
        "note": ("Diagnostics on internal train/validation only; not a new "
                 "frozen confirmation result and does not alter BEACON-R TEST."),
        "datasets": {},
    }
    for idx, (key, aeon_name) in enumerate(bench.DATASETS):
        d = _load_train_only(key, aeon_name, cache)
        selected_cfg_idx = int(
            report["datasets"][key]["selection"]["selected_config_index"]
        )
        cfg = bench.PROTO_CONFIGS[selected_cfg_idx]
        X, y = d["X"], d["y"]
        train_idx, val_idx = d["train"], d["val"]

        train_model = RuleEvidenceArchitecture(**cfg)
        train_model.fit(X[train_idx], y[train_idx],
                        feature_names=d["feature_names"])
        shift_meta = report["datasets"][key]["shift_metadata"]["primary"]
        selected_shift = np.asarray(
            shift_meta["selected_feature_indices"], dtype=int
        )
        val_stats = _val_diagnostics(
            train_model, X[val_idx], y[val_idx], selected_shift
        )

        combined = np.concatenate([train_idx, val_idx])
        final_model = RuleEvidenceArchitecture(**cfg)
        final_model.fit(X[combined], y[combined],
                        feature_names=d["feature_names"])
        result["datasets"][key] = {
            "selected_config_index": selected_cfg_idx,
            "selected_config": cfg,
            "n_features": int(X.shape[1]),
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "train_per_class": {
                int(c): int(np.sum(y[train_idx] == c))
                for c in np.unique(y[train_idx])
            },
            "n_shift_selected_features": int(len(selected_shift)),
            "val_fitted_on_train_only": val_stats,
            "final_trainval_card_stats": _card_stats(final_model),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aeon-cache", type=Path, default=bench.AEON_CACHE)
    p.add_argument("--report", type=Path,
                   default=Path("artifacts/rule_evidence_2026_12_18/report.json"))
    p.add_argument("--out", type=Path,
                   default=Path("artifacts/rule_evidence_diagnostics_trainval_2026_12_18.json"))
    args = p.parse_args()
    run(args.aeon_cache, args.report, args.out)


if __name__ == "__main__":
    main()
