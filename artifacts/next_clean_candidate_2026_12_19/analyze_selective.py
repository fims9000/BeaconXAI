#!/usr/bin/env python3
"""Selective evaluation on working-only independent card features (TRAIN only).

Reads blocks under artifacts/next_clean_candidate_2026_12_19/features/,
computes leak-free development metrics for simple policies (W thresholds,
seed-stratified top-25% by W / gate-free margin scores), and nested
leave-one-seed-out cross-fitted logistic/isotonic models on independent
features (SC-core, SC-full). Writes report.json + compact summary tables.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_OUT = HERE
SEEDS = (20262101, 20262102, 20262103, 20262104, 20262105)
C_GRID = (0.03, 0.1, 0.3, 1.0)
Q_GRID = tuple(k / 12.0 for k in range(1, 13))
COVERAGE_GRID = (1 / 12, 2 / 12, 3 / 12, 4 / 12, 6 / 12, 9 / 12, 1.0)
THRESHOLD_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)


def _wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"low": float(max(0.0, center - half)), "high": float(min(1.0, center + half))}


def _build_matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    X = np.full((len(rows), len(names)), np.nan, dtype=float)
    for i, r in enumerate(rows):
        fd = r["features"]
        for j, name in enumerate(names):
            v = fd.get(name)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                X[i, j] = fv
    return X


def _prep_fit(X: np.ndarray, y: np.ndarray, C: float):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    if X.ndim != 2 or len(X) == 0:
        return {"constant": float(np.clip(y.mean() if len(y) else 0.5, 0.01, 0.99))}
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf = np.where(np.isfinite(X), X, med[None, :])
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    keep = sd > 1e-8
    if not keep.any() or len(np.unique(y)) < 2:
        return {"constant": float(np.clip(y.mean() if len(y) else 0.5, 0.01, 0.99))}
    Xs = (Xf[:, keep] - mu[keep]) / sd[keep]
    clf = LogisticRegression(C=float(C), max_iter=2000, solver="lbfgs", random_state=0)
    clf.fit(Xs, y)
    return {"med": med, "mu": mu, "sd": sd, "keep": keep, "clf": clf}


def _predict(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if "constant" in model:
        return np.full(len(X), float(model["constant"]))
    med = model["med"]
    Xf = np.where(np.isfinite(X), X, med[None, :])
    keep = model["keep"]
    Xs = (Xf[:, keep] - model["mu"][keep]) / model["sd"][keep]
    return np.asarray(model["clf"].predict_proba(Xs)[:, 1], dtype=float)


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _topq_per_seed(score: np.ndarray, y: np.ndarray, issued: np.ndarray,
                   seeds: list[int], q: float,
                   classes: list[int] | None = None,
                   true_classes: np.ndarray | None = None) -> dict[str, Any]:
    score = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=int)
    n = len(y)
    sel = np.zeros(n, dtype=bool)
    per_seed = {}
    for s in sorted(set(seeds)):
        idx = np.asarray([i for i in range(n) if seeds[i] == s], dtype=int)
        k = int(math.ceil(q * len(idx))) if len(idx) else 0
        order = idx[np.argsort(-score[idx], kind="stable")]
        chosen = order[:min(k, len(idx))]
        sel[chosen] = True
        kk = len(chosen)
        hh = int(y[chosen].sum()) if kk else 0
        per_seed[str(s)] = {
            "k": kk, "hits": hh,
            "precision": (hh / kk) if kk else None,
            "coverage": (kk / len(idx)) if len(idx) else None,
        }
    k = int(sel.sum())
    hits = int(y[sel].sum())
    prec = hits / k if k else None
    precs = [v["precision"] for v in per_seed.values() if v["precision"] is not None]
    hits_by_class = {}
    sel_by_class = {}
    if true_classes is not None:
        for c in sorted(set(int(v) for v in true_classes)):
            cm = sel & (true_classes == c)
            sel_by_class[str(c)] = int(cm.sum())
            hits_by_class[str(c)] = int(y[cm].sum())
    return {
        "q": float(q),
        "coverage": k / n if n else None,
        "k": k,
        "hits": hits,
        "precision": prec,
        "precision_wilson_95": _wilson(hits, k),
        "recall": hits / int(y.sum()) if int(y.sum()) else None,
        "selected_issued": int(issued[sel].sum()),
        "per_seed": per_seed,
        "per_seed_precision_mean": float(np.mean(precs)) if precs else None,
        "per_seed_precision_min": float(np.min(precs)) if precs else None,
        "per_seed_precision_max": float(np.max(precs)) if precs else None,
        "n_seeds_ge_0_80": int(sum(1 for v in precs if v >= 0.80 - 1e-12)),
        "n_seeds_ge_2of3": int(sum(1 for v in precs if v >= (2 / 3) - 1e-12)),
        "hits_by_true_class": hits_by_class,
        "selected_by_true_class": sel_by_class,
        "n_true_classes_with_hits": int(sum(1 for v in hits_by_class.values() if v > 0)),
    }


def _threshold_metrics(score: np.ndarray, y: np.ndarray, issued: np.ndarray,
                       tau: float, seeds: list[int],
                       true_classes: np.ndarray | None = None) -> dict[str, Any]:
    score = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=int)
    sel = issued & (score >= tau - 1e-12)
    k = int(sel.sum())
    hits = int(y[sel].sum())
    per_seed = {}
    for s in sorted(set(seeds)):
        m = np.asarray([i for i in range(len(y)) if seeds[i] == s and sel[i]], dtype=int)
        denom = int(sum(1 for i in range(len(y)) if seeds[i] == s))
        hh = int(y[m].sum()) if len(m) else 0
        per_seed[str(s)] = {
            "selected": int(len(m)), "hits": hh,
            "coverage": len(m) / denom if denom else None,
            "precision": (hh / len(m)) if len(m) else None,
        }
    precs = [v["precision"] for v in per_seed.values() if v["precision"] is not None and v["selected"] > 0]
    hits_by_class = {}
    if true_classes is not None:
        for c in sorted(set(int(v) for v in true_classes)):
            cm = sel & (true_classes == c)
            hits_by_class[str(c)] = int(y[cm].sum())
    return {
        "tau": float(tau), "selected": k, "hits": hits,
        "coverage": k / len(y) if len(y) else None,
        "precision": hits / k if k else None,
        "precision_wilson_95": _wilson(hits, k),
        "recall": hits / int(y.sum()) if int(y.sum()) else None,
        "per_seed": per_seed,
        "per_seed_precision_mean": float(np.mean(precs)) if precs else None,
        "n_seeds_ge_0_80": int(sum(1 for v in precs if v >= 0.80 - 1e-12)),
        "hits_by_true_class": hits_by_class,
        "n_true_classes_with_hits": int(sum(1 for v in hits_by_class.values() if v > 0)),
    }


def _pooled_top25(score: np.ndarray, y: np.ndarray, issued: np.ndarray) -> dict[str, Any]:
    n = len(y)
    k = int(math.ceil(0.25 * n))
    order = np.argsort(-score, kind="stable")
    sel = np.zeros(n, dtype=bool)
    sel[order[:k]] = True
    hits = int(y[sel].sum())
    return {
        "k": k, "coverage": k / n if n else None, "hits": hits,
        "precision": hits / k if k else None,
        "precision_wilson_95": _wilson(hits, k),
        "selected_issued": int(issued[sel].sum()),
    }


def _metrics_for_scores(score: np.ndarray, y: np.ndarray, issued: np.ndarray,
                        seeds: list[int], true_classes: np.ndarray,
                        label_name: str) -> dict[str, Any]:
    ap = auc = brier = ll = None
    if issued.any() and 0 < y[issued].sum() < issued.sum():
        ap = float(average_precision_score(y[issued], score[issued]))
        auc = float(roc_auc_score(y[issued], score[issued]))
    if issued.any():
        p = np.clip(score[issued], 0.0, 1.0)
        brier = float(np.mean((p - y[issued]) ** 2))
        ll = _log_loss(y[issued], np.clip(score[issued], 1e-6, 1 - 1e-6))
    top25 = _topq_per_seed(score, y, issued, seeds, 0.25, true_classes=true_classes)
    curve = {
        f"{q:.4f}": _topq_per_seed(score, y, issued, seeds, q, true_classes=true_classes)
        for q in COVERAGE_GRID
    }
    # Oracle max coverage at point precision >=0.80 over q grid (seed-stratified)
    best = {"min_precision": 0.80, "coverage": 0.0, "q": 0.0, "hits": 0, "k": 0, "precision": None}
    for q in Q_GRID:
        m = _topq_per_seed(score, y, issued, seeds, q, true_classes=true_classes)
        if m["precision"] is not None and m["precision"] >= 0.80 - 1e-12:
            if m["coverage"] >= best["coverage"] - 1e-12:
                best = {
                    "min_precision": 0.80, "coverage": m["coverage"], "q": m["q"],
                    "hits": m["hits"], "k": m["k"], "precision": m["precision"],
                }
    return {
        "label": label_name,
        "n_pairs": int(len(y)),
        "label_count": int(y.sum()),
        "label_rate": float(y.mean()) if len(y) else None,
        "label_rate_wilson_95": _wilson(int(y.sum()), int(len(y))),
        "issued_count": int(issued.sum()),
        "label_rate_among_issued": float(y[issued].mean()) if issued.any() else None,
        "average_precision_among_issued": ap,
        "roc_auc_among_issued": auc,
        "brier_among_issued": brier,
        "log_loss_among_issued": ll,
        "top25_seed_stratified": top25,
        "top25_pooled": _pooled_top25(score, y, issued),
        "risk_coverage_seed_stratified": curve,
        "oracle_max_coverage_at_0_80_seed_stratified": best,
    }


def crossfit_loso(
    rows: list[dict[str, Any]], feature_names: list[str], label_name: str,
) -> dict[str, Any]:
    """Nested leave-one-seed-out logistic with inner C selection and nested
    coverage q policy; cross-fitted isotonic on inner OOF scores secondary."""
    X = _build_matrix(rows, feature_names)
    y_all = np.asarray([int(r["labels"][label_name]) for r in rows], dtype=int)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], dtype=bool)
    seeds = [int(r["seed"]) for r in rows]
    true_classes = np.asarray([int(r["true_class"]) for r in rows], dtype=int)
    outer_seeds = sorted(set(seeds))
    score = np.full(len(rows), -1.0, dtype=float)
    iso_score = np.full(len(rows), -1.0, dtype=float)
    nested_selected = np.zeros(len(rows), dtype=bool)
    folds = []

    for os_ in outer_seeds:
        test_idx = np.asarray([i for i, s in enumerate(seeds) if s == os_], dtype=int)
        train_all_idx = np.asarray([i for i, s in enumerate(seeds) if s != os_], dtype=int)
        inner_seeds = sorted(set(seeds[i] for i in train_all_idx))
        C_ll = {}
        inner_scores_by_c = {}
        for C in C_GRID:
            pred = np.full(len(train_all_idx), -1.0, dtype=float)
            ll_vals = []
            for ig in inner_seeds:
                in_test_mask = np.asarray([seeds[i] == ig for i in train_all_idx], dtype=bool)
                in_test_global = train_all_idx[in_test_mask]
                in_train_global = train_all_idx[~in_test_mask]
                tr_iss = in_train_global[issued[in_train_global]]
                model = _prep_fit(X[tr_iss], y_all[tr_iss], C)
                pr = _predict(model, X[in_test_global])
                pr = np.where(issued[in_test_global], pr, -1.0)
                pos = {int(g): j for j, g in enumerate(train_all_idx)}
                for j, g in enumerate(in_test_global):
                    pred[pos[int(g)]] = pr[j]
                if issued[in_test_global].any():
                    ll_vals.append(_log_loss(
                        y_all[in_test_global][issued[in_test_global]],
                        np.clip(pr[issued[in_test_global]], 1e-6, 1 - 1e-6),
                    ))
            C_ll[float(C)] = float(np.mean(ll_vals)) if ll_vals else 1e9
            inner_scores_by_c[float(C)] = pred
        best_C = float(min(C_GRID, key=lambda c: (C_ll[float(c)], c)))
        inner_scores = inner_scores_by_c[best_C]
        inner_issued = issued[train_all_idx]
        inner_y = y_all[train_all_idx]
        inner_seeds_list = [seeds[i] for i in train_all_idx]
        # Nested coverage q on inner OOF.
        best_q = None
        best_key = None
        best_inner = None
        for q in Q_GRID:
            m = _topq_per_seed(inner_scores, inner_y, inner_issued,
                               inner_seeds_list, q)
            p = m["precision"]
            if p is not None and p >= 0.80 - 1e-12:
                key = (m["coverage"], p, q)
                if best_key is None or key > best_key:
                    best_key = key
                    best_q = float(q)
                    best_inner = {
                        "coverage": m["coverage"], "precision": p,
                        "k": m["k"], "hits": m["hits"],
                    }
        fallback = best_q is None
        if fallback:
            best_q = 0.25
        # Outer model.
        tr_iss = train_all_idx[issued[train_all_idx]]
        model_outer = _prep_fit(X[tr_iss], y_all[tr_iss], best_C)
        pred_test = _predict(model_outer, X[test_idx])
        pred_test = np.where(issued[test_idx], pred_test, -1.0)
        score[test_idx] = pred_test
        # Isotonic on inner OOF scores (issued only), applied to outer score.
        try:
            iso_in_iss = inner_issued
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            if inner_y[iso_in_iss].sum() > 0 and inner_y[iso_in_iss].sum() < iso_in_iss.sum():
                iso.fit(inner_scores[iso_in_iss], inner_y[iso_in_iss])
                iso_pred = np.asarray(iso.predict(np.clip(pred_test, 0.0, 1.0)), dtype=float)
                iso_score[test_idx] = np.where(issued[test_idx], np.clip(iso_pred, 1e-6, 1 - 1e-6), -1.0)
            else:
                iso_score[test_idx] = np.where(issued[test_idx], np.clip(pred_test, 1e-6, 1 - 1e-6), -1.0)
        except Exception:
            iso_score[test_idx] = np.where(issued[test_idx], np.clip(pred_test, 1e-6, 1 - 1e-6), -1.0)
        # Select top ceil(best_q * len(test_idx)) within held-out seed.
        k = int(math.ceil(best_q * len(test_idx)))
        if k > 0:
            order = test_idx[np.argsort(-score[test_idx], kind="stable")]
            nested_selected[order[:min(k, len(test_idx))]] = True
        folds.append({
            "outer_seed": int(os_),
            "n_test": int(len(test_idx)),
            "n_train_issued": int(issued[train_all_idx].sum()),
            "n_train_positive": int(y_all[train_all_idx][issued[train_all_idx]].sum()),
            "chosen_C": best_C,
            "inner_log_loss_by_C": {str(k): float(v) for k, v in C_ll.items()},
            "nested_q": float(best_q),
            "nested_fallback_q25": bool(fallback),
            "nested_inner": best_inner,
            "outer_scores": [float(v) for v in pred_test],
            "outer_true_classes": [int(v) for v in true_classes[test_idx]],
        })

    metrics = _metrics_for_scores(score, y_all, issued, seeds, true_classes, label_name)
    # Nested coverage policy metrics
    k = int(nested_selected.sum())
    hits = int(y_all[nested_selected].sum())
    metrics["nested_coverage_policy"] = {
        "selected": k, "hits": hits,
        "coverage": k / len(rows) if rows else None,
        "precision": hits / k if k else None,
        "precision_wilson_95": _wilson(hits, k),
        "hits_by_true_class": {
            str(c): int(y_all[nested_selected & (true_classes == c)].sum())
            for c in sorted(set(int(v) for v in true_classes))
        },
    }
    metrics["thresholds_probability"] = {
        f"{tau:.1f}": _threshold_metrics(score, y_all, issued, tau, seeds, true_classes)
        for tau in THRESHOLD_GRID
    }
    # Isotonic calibrated thresholds (ranking identical to raw score)
    iso_metrics = _metrics_for_scores(iso_score, y_all, issued, seeds, true_classes, label_name)
    metrics["isotonic_sensitivity"] = {
        "top25_seed_stratified": iso_metrics["top25_seed_stratified"],
        "thresholds_probability": {
            f"{tau:.1f}": _threshold_metrics(iso_score, y_all, issued, tau, seeds, true_classes)
            for tau in THRESHOLD_GRID
        },
        "brier_among_issued": iso_metrics["brier_among_issued"],
        "log_loss_among_issued": iso_metrics["log_loss_among_issued"],
    }
    metrics["outer_scores"] = [float(v) for v in score]
    metrics["folds"] = folds
    return metrics


def crossfit_window_grouped(
    rows: list[dict[str, Any]], feature_names: list[str], label_name: str,
) -> dict[str, Any]:
    """Honesty sensitivity: GroupKFold by original TRAIN window index so the
    same window (which can recur across split seeds) is never in both training
    and held-out folds. Nested C selection and coverage q use inner GroupKFold."""
    from sklearn.model_selection import GroupKFold

    X = _build_matrix(rows, feature_names)
    y_all = np.asarray([int(r["labels"][label_name]) for r in rows], dtype=int)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], dtype=bool)
    seeds = [int(r["seed"]) for r in rows]
    true_classes = np.asarray([int(r["true_class"]) for r in rows], dtype=int)
    groups = np.asarray([int(r["va_index"]) for r in rows], dtype=int)
    n_groups = len(set(groups.tolist()))
    n_splits = min(5, max(2, n_groups))
    outer = GroupKFold(n_splits=n_splits)
    score = np.full(len(rows), -1.0, dtype=float)
    iso_score = np.full(len(rows), -1.0, dtype=float)
    nested_selected = np.zeros(len(rows), dtype=bool)
    folds = []
    for fi, (tr_idx, te_idx) in enumerate(outer.split(X, y_all, groups)):
        tr_idx = np.asarray(tr_idx, dtype=int)
        te_idx = np.asarray(te_idx, dtype=int)
        inner_groups = groups[tr_idx]
        n_inner_groups = len(set(inner_groups.tolist()))
        n_inner = min(4, max(2, n_inner_groups))
        inner_split = list(GroupKFold(n_splits=n_inner).split(tr_idx, y_all[tr_idx], inner_groups))
        C_ll = {}
        inner_scores_by_c = {}
        for C in C_GRID:
            pred = np.full(len(tr_idx), -1.0, dtype=float)
            ll_vals = []
            for in_tr_local, in_te_local in inner_split:
                in_tr = tr_idx[in_tr_local]
                in_te = tr_idx[in_te_local]
                tr_iss = in_tr[issued[in_tr]]
                model = _prep_fit(X[tr_iss], y_all[tr_iss], C)
                pr = _predict(model, X[in_te])
                pr = np.where(issued[in_te], pr, -1.0)
                pred[in_te_local] = pr
                if issued[in_te].any():
                    ll_vals.append(_log_loss(
                        y_all[in_te][issued[in_te]],
                        np.clip(pr[issued[in_te]], 1e-6, 1 - 1e-6),
                    ))
            C_ll[float(C)] = float(np.mean(ll_vals)) if ll_vals else 1e9
            inner_scores_by_c[float(C)] = pred
        best_C = float(min(C_GRID, key=lambda c: (C_ll[float(c)], c)))
        inner_scores = inner_scores_by_c[best_C]
        inner_y = y_all[tr_idx]
        inner_issued = issued[tr_idx]
        inner_seeds = [seeds[i] for i in tr_idx]
        best_q = None
        best_key = None
        for q in Q_GRID:
            m = _topq_per_seed(inner_scores, inner_y, inner_issued, inner_seeds, q)
            p = m["precision"]
            if p is not None and p >= 0.80 - 1e-12:
                key = (m["coverage"], p, q)
                if best_key is None or key > best_key:
                    best_key = key
                    best_q = float(q)
        if best_q is None:
            best_q = 0.25
        tr_iss = tr_idx[issued[tr_idx]]
        model_outer = _prep_fit(X[tr_iss], y_all[tr_iss], best_C)
        pr = _predict(model_outer, X[te_idx])
        score[te_idx] = np.where(issued[te_idx], pr, -1.0)
        # Isotonic on inner grouped OOF scores (issued only).
        try:
            in_iss = issued[tr_idx]
            if y_all[tr_idx][in_iss].sum() > 0 and y_all[tr_idx][in_iss].sum() < in_iss.sum():
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                iso.fit(inner_scores[in_iss], y_all[tr_idx][in_iss])
                ip = np.asarray(iso.predict(np.clip(score[te_idx], 0.0, 1.0)), dtype=float)
                iso_score[te_idx] = np.where(issued[te_idx], np.clip(ip, 1e-6, 1 - 1e-6), -1.0)
            else:
                iso_score[te_idx] = np.where(issued[te_idx], np.clip(score[te_idx], 1e-6, 1 - 1e-6), -1.0)
        except Exception:
            iso_score[te_idx] = np.where(issued[te_idx], np.clip(score[te_idx], 1e-6, 1 - 1e-6), -1.0)
        # Per-seed nested selection inside held-out fold.
        for s in sorted(set(seeds[i] for i in te_idx)):
            idx = np.asarray([i for i in te_idx if seeds[i] == s], dtype=int)
            k = int(math.ceil(best_q * len(idx)))
            if k > 0:
                order = idx[np.argsort(-score[idx], kind="stable")]
                nested_selected[order[:min(k, len(idx))]] = True
        folds.append({
            "fold": fi,
            "n_test": int(len(te_idx)),
            "test_windows": sorted(set(int(groups[i]) for i in te_idx)),
            "n_train_issued": int(issued[tr_idx].sum()),
            "chosen_C": best_C,
            "nested_q": float(best_q),
            "inner_log_loss_by_C": {str(k): float(v) for k, v in C_ll.items()},
        })
    metrics = _metrics_for_scores(score, y_all, issued, seeds, true_classes, label_name)
    k = int(nested_selected.sum())
    hits = int(y_all[nested_selected].sum())
    metrics["nested_coverage_policy"] = {
        "selected": k, "hits": hits,
        "coverage": k / len(rows) if rows else None,
        "precision": hits / k if k else None,
        "precision_wilson_95": _wilson(hits, k),
    }
    metrics["thresholds_probability"] = {
        f"{tau:.1f}": _threshold_metrics(score, y_all, issued, tau, seeds, true_classes)
        for tau in THRESHOLD_GRID
    }
    iso_metrics = _metrics_for_scores(iso_score, y_all, issued, seeds, true_classes, label_name)
    metrics["isotonic_sensitivity"] = {
        "top25_seed_stratified": iso_metrics["top25_seed_stratified"],
        "thresholds_probability": {
            f"{tau:.1f}": _threshold_metrics(iso_score, y_all, issued, tau, seeds, true_classes)
            for tau in THRESHOLD_GRID
        },
        "brier_among_issued": iso_metrics["brier_among_issued"],
        "log_loss_among_issued": iso_metrics["log_loss_among_issued"],
    }
    metrics["n_outer_folds"] = n_splits
    metrics["n_unique_windows"] = n_groups
    metrics["folds"] = folds
    metrics["outer_scores"] = [float(v) for v in score]
    return metrics


def analyze_block(payload: dict[str, Any]) -> dict[str, Any]:
    rows = payload["rows"]
    n = len(rows)
    labels_l3 = np.asarray([int(r["labels"]["L3"]) for r in rows], dtype=int)
    labels_l4 = np.asarray([int(r["labels"]["L4"]) for r in rows], dtype=int)
    labels_l5 = np.asarray([int(r["labels"]["L5"]) for r in rows], dtype=int)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], dtype=bool)
    seeds = [int(r["seed"]) for r in rows]
    true_classes = np.asarray([int(r["true_class"]) for r in rows], dtype=int)
    w = np.asarray([
        float(r["baseline_W"]) if issued[i] else -1.0 for i, r in enumerate(rows)
    ], dtype=float)
    feats = [r["features"] for r in rows]

    def score_from(key: str, transform: Callable = None) -> np.ndarray:
        s = []
        for i, r in enumerate(rows):
            v = r["features"].get(key)
            if not issued[i] or v is None:
                s.append(-1.0)
            else:
                fv = float(v)
                s.append(transform(fv) if transform else (fv if math.isfinite(fv) else -1.0))
        return np.asarray(s, dtype=float)

    p_target_after = score_from("p_target_after")
    target_margin_after = score_from("target_margin_after")
    gf_min_margin = np.asarray([
        -1.0 if not issued[i] or rows[i]["features"].get("selected_min_target_margin_working") is None
        or rows[i]["features"].get("target_margin_after") is None
        else float(min(
            float(rows[i]["features"]["selected_min_target_margin_working"]),
            float(rows[i]["features"]["target_margin_after"]),
        ))
        for i in range(n)
    ], dtype=float)

    per_class = {}
    for c in sorted(set(true_classes.tolist())):
        m = true_classes == c
        per_class[str(c)] = {
            "n": int(m.sum()),
            "issued": int(issued[m].sum()),
            "L3": int(labels_l3[m].sum()),
            "L4": int(labels_l4[m].sum()),
            "L5": int(labels_l5[m].sum()),
        }
    failure_counts = {}
    for r in rows:
        fr = r["labels"]["failure_reason"]
        failure_counts[fr] = failure_counts.get(fr, 0) + 1
    model_info = payload.get("model_info", [])
    out: dict[str, Any] = {
        "block_key": payload["block_key"],
        "dataset": payload["dataset"],
        "aeon_name": payload["aeon_name"],
        "model": payload["model"],
        "config_name": payload["config_name"],
        "candidate_selection": payload.get("candidate_selection", "length_balanced"),
        "target_selection": payload.get("target_selection", "working"),
        "T": payload["T"],
        "C": payload.get("C"),
        "n_train_official": payload["n_train_official"],
        "classes": payload["classes"],
        "class_counts_train": payload.get("class_counts_train"),
        "config": payload["config"],
        "n_pairs": n,
        "n_unique_train_windows": int(len(set(int(r["va_index"]) for r in rows))),
        "window_reuse_max": int(max(
            sum(1 for r in rows if int(r["va_index"]) == w)
            for w in set(int(r["va_index"]) for r in rows)
        )) if rows else 0,
        "issued_count": int(issued.sum()),
        "issued_rate": float(issued.mean()) if n else None,
        "L3_count": int(labels_l3.sum()),
        "L3_rate": float(labels_l3.mean()) if n else None,
        "L3_wilson_95": _wilson(int(labels_l3.sum()), n),
        "L4_count": int(labels_l4.sum()),
        "L4_rate": float(labels_l4.mean()) if n else None,
        "L4_wilson_95": _wilson(int(labels_l4.sum()), n),
        "L5_count": int(labels_l5.sum()),
        "L5_rate": float(labels_l5.mean()) if n else None,
        "L5_wilson_95": _wilson(int(labels_l5.sum()), n),
        "level_distribution": {
            str(lv): int(sum(1 for r in rows if (int(r["labels"]["level"]) if r["labels"]["issued"] or int(r["labels"]["level"]) == 0 else 0) == lv))
            for lv in range(6)
        },
        "failure_reason_counts": failure_counts,
        "per_class": per_class,
        "model_accuracy": {
            "val_accuracy_mean": float(np.mean([m["val_accuracy"] for m in model_info])) if model_info else None,
            "donor_accuracy_mean": float(np.mean([m["donor_accuracy"] for m in model_info])) if model_info else None,
            "fit_seconds_mean": float(np.mean([m["fit_seconds"] for m in model_info])) if model_info else None,
        },
        "mean_model_calls": float(np.mean([r["model_calls"] for r in rows])) if rows else None,
        "mean_seconds_per_card": float(np.mean([r["seconds"] for r in rows])) if rows else None,
        "wall_seconds": payload.get("wall_seconds"),
        "w_thresholds": {
            "L3": {f"{tau:.2f}": _threshold_metrics(w, labels_l3, issued, tau, seeds, true_classes)
                   for tau in (0.5, 0.75, 1.0)},
            "L4": {f"{tau:.2f}": _threshold_metrics(w, labels_l4, issued, tau, seeds, true_classes)
                   for tau in (0.5, 0.75, 1.0)},
        },
        "simple_scores": {},
    }
    simple = {
        "W": w,
        "p_target_after": p_target_after,
        "target_margin_after": target_margin_after,
        "gf_min_margin": gf_min_margin,
    }
    for name, sc in simple.items():
        out["simple_scores"][name] = {
            "L3": _metrics_for_scores(sc, labels_l3, issued, seeds, true_classes, "L3"),
            "L4": _metrics_for_scores(sc, labels_l4, issued, seeds, true_classes, "L4"),
        }
    out["crossfit"] = {}
    out["crossfit_window_grouped"] = {}
    for fname, feature_names in (
        ("SC_core", payload["feature_groups"]["SC_core"]),
        ("SC_full", payload["feature_groups"]["SC_full"]),
    ):
        out["crossfit"][fname] = {
            "L3": crossfit_loso(rows, feature_names, "L3"),
            "L4": crossfit_loso(rows, feature_names, "L4"),
        }
        out["crossfit_window_grouped"][fname] = {
            "L3": crossfit_window_grouped(rows, feature_names, "L3"),
            "L4": crossfit_window_grouped(rows, feature_names, "L4"),
        }
    # Gate eligibility check (pre-specified): L3 rate >=30% and a selective
    # policy with precision>=80% @ coverage>=25%, stable>=3/5 seeds, >=2 classes.
    def policy_ok(prefix: str, m: dict[str, Any]) -> bool:
        top = m["top25_seed_stratified"]
        ok = (
            m["label_rate"] is not None and m["label_rate"] >= 0.30 - 1e-12
            and top["coverage"] is not None and top["coverage"] >= 0.25 - 1e-12
            and top["precision"] is not None and top["precision"] >= 0.80 - 1e-12
            and top["n_seeds_ge_0_80"] >= 3
            and top["n_true_classes_with_hits"] >= 2
        )
        return ok
    policies = {
        "W_ge_1.0": ("threshold", out["w_thresholds"]["L3"]["1.00"]),
        "W_ge_0.75": ("threshold", out["w_thresholds"]["L3"]["0.75"]),
        "top25_W": ("top25", out["simple_scores"]["W"]["L3"]),
        "top25_p_target_after": ("top25", out["simple_scores"]["p_target_after"]["L3"]),
        "top25_target_margin_after": ("top25", out["simple_scores"]["target_margin_after"]["L3"]),
        "top25_gf_min_margin": ("top25", out["simple_scores"]["gf_min_margin"]["L3"]),
        "crossfit_SC_core_L3": ("top25", out["crossfit"]["SC_core"]["L3"]),
        "crossfit_SC_full_L3": ("top25", out["crossfit"]["SC_full"]["L3"]),
    }
    gate_checks = {}
    for pname, (kind, m) in policies.items():
        if kind == "top25":
            top = m["top25_seed_stratified"]
            ok = (
                out["L3_rate"] >= 0.30 - 1e-12
                and top["precision"] is not None and top["precision"] >= 0.80 - 1e-12
                and top["coverage"] >= 0.25 - 1e-12
                and top["n_seeds_ge_0_80"] >= 3
                and top["n_true_classes_with_hits"] >= 2
            )
            gate_checks[pname] = {
                "pass": bool(ok),
                "precision": top["precision"], "coverage": top["coverage"],
                "n_seeds_ge_0_80": top["n_seeds_ge_0_80"],
                "n_true_classes_with_hits": top["n_true_classes_with_hits"],
                "wilson": top["precision_wilson_95"],
            }
        else:
            sel = m["selected"]
            denom = n
            ok = (
                out["L3_rate"] >= 0.30 - 1e-12
                and m["precision"] is not None and m["precision"] >= 0.80 - 1e-12
                and m["coverage"] is not None and m["coverage"] >= 0.25 - 1e-12
                and m["n_seeds_ge_0_80"] >= 3
                and m["n_true_classes_with_hits"] >= 2
            )
            gate_checks[pname] = {
                "pass": bool(ok),
                "precision": m["precision"], "coverage": m["coverage"],
                "n_seeds_ge_0_80": m["n_seeds_ge_0_80"],
                "n_true_classes_with_hits": m["n_true_classes_with_hits"],
                "wilson": m["precision_wilson_95"],
            }
    out["gate_checks"] = gate_checks
    out["any_gate_pass"] = bool(any(v["pass"] for v in gate_checks.values()))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--features-dir", type=Path, default=None)
    p.add_argument("--report-name", default="report.json")
    args = p.parse_args()
    out = Path(args.out)
    feat_dir = Path(args.features_dir) if args.features_dir else out / "features"
    files = sorted(feat_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"no feature files in {feat_dir}")
    blocks = {}
    compact = []
    for fp in files:
        payload = json.loads(fp.read_text())
        key = payload["block_key"]
        res = analyze_block(payload)
        blocks[key] = res
        wl3 = res["w_thresholds"]["L3"]["1.00"]
        top_w = res["simple_scores"]["W"]["L3"]["top25_seed_stratified"]
        top_gf = res["simple_scores"]["gf_min_margin"]["L3"]["top25_seed_stratified"]
        top_cc = res["crossfit"]["SC_core"]["L3"]["top25_seed_stratified"]
        top_cf = res["crossfit"]["SC_full"]["L3"]["top25_seed_stratified"]
        wg_cc = res["crossfit_window_grouped"]["SC_core"]["L3"]["top25_seed_stratified"]
        wg_cf = res["crossfit_window_grouped"]["SC_full"]["L3"]["top25_seed_stratified"]
        compact.append({
            "block_key": key,
            "dataset": res["dataset"],
            "model": res["model"],
            "config_name": res["config_name"],
            "candidate_selection": res["candidate_selection"],
            "issued": res["issued_count"],
            "L3": res["L3_count"], "L3_rate": res["L3_rate"],
            "L4": res["L4_count"], "L4_rate": res["L4_rate"],
            "L5": res["L5_count"],
            "val_acc": res["model_accuracy"]["val_accuracy_mean"],
            "donor_acc": res["model_accuracy"]["donor_accuracy_mean"],
            "W1_cov": wl3["coverage"], "W1_prec": wl3["precision"],
            "W1_hits": wl3["hits"], "W1_n": wl3["selected"],
            "top25_W": [top_w["hits"], top_w["k"], top_w["n_seeds_ge_0_80"]],
            "top25_gf": [top_gf["hits"], top_gf["k"], top_gf["n_seeds_ge_0_80"]],
            "top25_SCcore": [top_cc["hits"], top_cc["k"], top_cc["n_seeds_ge_0_80"]],
            "top25_SCfull": [top_cf["hits"], top_cf["k"], top_cf["n_seeds_ge_0_80"]],
            "top25_wg_SCcore": [wg_cc["hits"], wg_cc["k"], wg_cc["n_seeds_ge_0_80"]],
            "top25_wg_SCfull": [wg_cf["hits"], wg_cf["k"], wg_cf["n_seeds_ge_0_80"]],
            "n_unique_windows": res["n_unique_train_windows"],
            "any_gate_pass": res["any_gate_pass"],
            "mean_calls": res["mean_model_calls"],
            "mean_s": res["mean_seconds_per_card"],
        })
        print(json.dumps(compact[-1]), flush=True)
    report = {
        "protocol": "artifacts/next_clean_candidate_2026_12_19/protocol.md",
        "official_test_arrays_read": False,
        "loader_rejects_non_train": True,
        "n_blocks": len(blocks),
        "compact": compact,
        "blocks": blocks,
    }
    (out / args.report_name).write_text(
        json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(json.dumps({"wrote": str(out / args.report_name), "n_blocks": len(blocks)}))


if __name__ == "__main__":
    main()
