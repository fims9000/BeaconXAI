#!/usr/bin/env python3
"""Fixed-recipe selective evaluation on replication candidate TRAIN blocks.

Official TRAIN only. Reads feature JSONs produced by run_dev.py under
artifacts/replication_candidate_2026_12_19/features/.
Evaluates every block independently with the frozen SC-core recipe:
12 working-only features -> median impute + z-score -> L2 logistic C=0.03
-> isotonic calibration -> threshold 0.50 plus top-up to ceil(0.25*n).
No C/threshold/feature tuning. Reports LOSO and window-grouped cross-fit,
simple W=1/top-25% policies, basic L3+/L4+/L5+ endpoints, per-seed/class,
accuracy, and gate flags. Writes report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_FEATURES = HERE / "features"
DEFAULT_OUT = HERE

C_FIXED = 0.03
THRESHOLD = 0.5
MIN_COVERAGE = 0.25
Q_GRID = tuple(k / 12.0 for k in range(1, 13))
COVERAGE_GRID = (3 / 12, 6 / 12, 9 / 12, 12 / 12)
THRESHOLD_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)

SC_CORE = [
    "p_max_before",
    "margin_top1_top2_before",
    "p_target_before",
    "p_target_after",
    "margin_top1_top2_after",
    "selected_min_target_margin_working",
    "cand_margin_mean",
    "log1p_n_working_candidates",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
]


def _wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {
        "low": float(max(0.0, center - half)),
        "high": float(min(1.0, center + half)),
    }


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
        idx = np.asarray([i for i in range(len(y)) if seeds[i] == s], dtype=int)
        m = idx[sel[idx]]
        denom = len(idx)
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
        "n_seeds_ge_2of3": int(sum(1 for v in precs if v >= (2 / 3) - 1e-12)),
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


def _selection_metrics(sel: np.ndarray, labels: dict[str, np.ndarray],
                       seeds: list[int], true_classes: np.ndarray) -> dict[str, Any]:
    n = len(true_classes)
    k = int(sel.sum())
    per_seed = {}
    for s in sorted(set(seeds)):
        idx = np.asarray([i for i in range(n) if seeds[i] == s], dtype=int)
        m = idx[sel[idx]]
        h3 = int(labels["L3"][m].sum()) if len(m) else 0
        per_seed[str(s)] = {
            "selected": int(len(m)),
            "hits_L3": h3,
            "precision_L3": (h3 / len(m)) if len(m) else None,
            "coverage": len(m) / len(idx) if len(idx) else None,
        }
    out: dict[str, Any] = {
        "selected": k,
        "coverage": k / n if n else None,
        "L3_hits": int(labels["L3"][sel].sum()),
        "L3_precision": (int(labels["L3"][sel].sum()) / k) if k else None,
        "L3_precision_wilson_95": _wilson(int(labels["L3"][sel].sum()), k),
        "L3_recall": (int(labels["L3"][sel].sum()) / int(labels["L3"].sum())) if int(labels["L3"].sum()) else None,
        "L4_hits": int(labels["L4"][sel].sum()),
        "L4_precision": (int(labels["L4"][sel].sum()) / k) if k else None,
        "L5_hits": int(labels["L5"][sel].sum()),
        "L5_precision": (int(labels["L5"][sel].sum()) / k) if k else None,
        "per_seed": per_seed,
        "hits_by_true_class": {},
        "selected_by_true_class": {},
    }
    for c in sorted(set(int(v) for v in true_classes)):
        cm = sel & (true_classes == c)
        out["selected_by_true_class"][str(c)] = int(cm.sum())
        out["hits_by_true_class"][str(c)] = int(labels["L3"][cm].sum())
    out["n_true_classes_with_hits"] = int(sum(1 for v in out["hits_by_true_class"].values() if v > 0))
    precs = [v["precision_L3"] for v in per_seed.values() if v["precision_L3"] is not None]
    out["n_seeds_ge_0_80"] = int(sum(1 for v in precs if v >= 0.80 - 1e-12))
    out["n_seeds_ge_2of3"] = int(sum(1 for v in precs if v >= (2 / 3) - 1e-12))
    return out


def _select_threshold_topup(iso_score: np.ndarray, issued: np.ndarray,
                            labels: dict[str, np.ndarray], seeds: list[int],
                            true_classes: np.ndarray,
                            tau: float = THRESHOLD,
                            min_coverage: float = MIN_COVERAGE) -> dict[str, Any]:
    n = len(iso_score)
    score = np.asarray(iso_score, dtype=float)
    issued = np.asarray(issued, dtype=bool)
    threshold_sel = issued & (score >= tau - 1e-12)
    n_threshold = int(threshold_sel.sum())
    k_min = int(math.ceil(min_coverage * n))
    sel = threshold_sel.copy()
    topup_added = 0
    topup_indices: list[int] = []
    if int(sel.sum()) < k_min:
        remaining = np.asarray([i for i in range(n) if not sel[i]], dtype=int)
        order = remaining[np.argsort(-score[remaining], kind="stable")]
        need = min(k_min - int(sel.sum()), len(order))
        chosen = order[:need]
        sel[chosen] = True
        topup_added = int(need)
        topup_indices = [int(i) for i in chosen]
    metrics = _selection_metrics(sel, labels, seeds, true_classes)
    metrics.update({
        "tau": float(tau),
        "min_coverage": float(min_coverage),
        "k_min_ceil_0.25n": int(k_min),
        "threshold_selected_count": int(n_threshold),
        "topup_used": bool(topup_added > 0),
        "topup_added": int(topup_added),
        "topup_row_indices": topup_indices,
        "unissued_selected": int((~issued & sel).sum()),
    })
    return metrics


def _fixed_c_crossfit(
    rows: list[dict[str, Any]], names: list[str], label: str,
    C: float, mode: str,
) -> dict[str, Any]:
    """Exact frozen fixed-C cross-fit (finalize_policy.py logic) plus top-up."""
    X = _build_matrix(rows, names)
    y_all = np.asarray([int(r["labels"][label]) for r in rows], dtype=int)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], dtype=bool)
    seeds = [int(r["seed"]) for r in rows]
    true_classes = np.asarray([int(r["true_class"]) for r in rows], dtype=int)
    win_groups = np.asarray([int(r["va_index"]) for r in rows], dtype=int)
    labels_all = {
        "L3": np.asarray([int(r["labels"]["L3"]) for r in rows], dtype=int),
        "L4": np.asarray([int(r["labels"]["L4"]) for r in rows], dtype=int),
        "L5": np.asarray([int(r["labels"]["L5"]) for r in rows], dtype=int),
    }
    outer_groups = np.asarray(seeds, dtype=int) if mode == "loso" else win_groups
    n_splits = min(5, max(2, len(set(outer_groups.tolist()))))
    splits = list(GroupKFold(n_splits=n_splits).split(X, y_all, outer_groups))
    score = np.full(len(rows), -1.0, dtype=float)
    iso_score = np.full(len(rows), -1.0, dtype=float)
    folds = []
    for fi, (tr, te) in enumerate(splits):
        tr = np.asarray(tr, dtype=int)
        te = np.asarray(te, dtype=int)
        inner_groups = np.asarray(seeds, dtype=int)[tr] if mode == "loso" else win_groups[tr]
        n_inner = min(4, max(2, len(set(inner_groups.tolist()))))
        inner_splits = list(GroupKFold(n_splits=n_inner).split(X[tr], y_all[tr], inner_groups))
        oof = np.full(len(tr), -1.0, dtype=float)
        for itr, ite in inner_splits:
            gtr, gte = tr[itr], tr[ite]
            iss = gtr[issued[gtr]]
            m = _prep_fit(X[iss], y_all[iss], C)
            pr = _predict(m, X[gte])
            oof[ite] = np.where(issued[gte], pr, -1.0)
        iss_tr = issued[tr]
        if y_all[tr][iss_tr].sum() > 0 and y_all[tr][iss_tr].sum() < iss_tr.sum():
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(oof[iss_tr], y_all[tr][iss_tr])
        else:
            iso = None
        iss = tr[issued[tr]]
        model = _prep_fit(X[iss], y_all[iss], C)
        pr = _predict(model, X[te])
        pr = np.where(issued[te], pr, -1.0)
        score[te] = pr
        if iso is not None:
            ip = np.asarray(iso.predict(np.clip(pr, 0.0, 1.0)), dtype=float)
            iso_score[te] = np.where(issued[te], np.clip(ip, 1e-6, 1 - 1e-6), -1.0)
        else:
            iso_score[te] = np.where(issued[te], np.clip(pr, 1e-6, 1 - 1e-6), -1.0)
        folds.append({
            "fold": fi,
            "n_test": int(len(te)),
            "n_train_issued": int(issued[tr].sum()),
            "n_train_positive": int(y_all[tr][issued[tr]].sum()),
            "test_seeds": sorted(set(int(seeds[i]) for i in te)),
            "test_windows": sorted(set(int(win_groups[i]) for i in te)),
        })
    raw_top25 = _topq_per_seed(score, y_all, issued, seeds, 0.25, true_classes=true_classes)
    iso_top25 = _topq_per_seed(iso_score, y_all, issued, seeds, 0.25, true_classes=true_classes)
    iso05 = _threshold_metrics(iso_score, y_all, issued, THRESHOLD, seeds, true_classes)
    iso05_topup = _select_threshold_topup(iso_score, issued, labels_all, seeds, true_classes)
    raw06 = _threshold_metrics(score, y_all, issued, 0.6, seeds, true_classes)
    thresholds_iso = {
        f"{tau:.1f}": _threshold_metrics(iso_score, y_all, issued, tau, seeds, true_classes)
        for tau in THRESHOLD_GRID
    }
    ap = auc = brier = ll = None
    if issued.any() and 0 < y_all[issued].sum() < issued.sum():
        ap = float(average_precision_score(y_all[issued], score[issued]))
        auc = float(roc_auc_score(y_all[issued], score[issued]))
    if issued.any():
        p = np.clip(iso_score[issued], 0.0, 1.0)
        brier = float(np.mean((p - y_all[issued]) ** 2))
        ll = _log_loss(y_all[issued], np.clip(iso_score[issued], 1e-6, 1 - 1e-6))
    return {
        "mode": mode,
        "C": float(C),
        "coverage_estimate": "leave-one-seed-out" if mode == "loso" else "GroupKFold-by-train-window",
        "n_outer_folds": n_splits,
        "n_unique_windows": int(len(set(win_groups.tolist()))),
        "top25_seed_stratified": raw_top25,
        "isotonic_top25_seed_stratified": iso_top25,
        "isotonic_threshold_0.5_raw": iso05,
        "isotonic_threshold_0.5_topup": iso05_topup,
        "raw_threshold_0.6": raw06,
        "isotonic_threshold_grid": thresholds_iso,
        "average_precision_among_issued": ap,
        "roc_auc_among_issued": auc,
        "brier_iso_among_issued": brier,
        "log_loss_iso_among_issued": ll,
        "folds": folds,
        "outer_scores_raw": [float(v) for v in score],
        "outer_scores_iso": [float(v) for v in iso_score],
    }


def analyze_block(payload: dict[str, Any]) -> dict[str, Any]:
    rows = payload["rows"]
    n = len(rows)
    labels = {
        "L3": np.asarray([int(r["labels"]["L3"]) for r in rows], dtype=int),
        "L4": np.asarray([int(r["labels"]["L4"]) for r in rows], dtype=int),
        "L5": np.asarray([int(r["labels"]["L5"]) for r in rows], dtype=int),
    }
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], dtype=bool)
    seeds = [int(r["seed"]) for r in rows]
    true_classes = np.asarray([int(r["true_class"]) for r in rows], dtype=int)
    w = np.asarray([
        float(r["baseline_W"]) if issued[i] else -1.0 for i, r in enumerate(rows)
    ], dtype=float)
    K = len(set(int(v) for v in true_classes))

    def score_from(key: str) -> np.ndarray:
        s = []
        for i, r in enumerate(rows):
            v = r["features"].get(key)
            if not issued[i] or v is None:
                s.append(-1.0)
            else:
                fv = float(v)
                s.append(fv if math.isfinite(fv) else -1.0)
        return np.asarray(s, dtype=float)

    p_target_after = score_from("p_target_after")
    target_margin_after = score_from("target_margin_after")
    gf_min_margin = np.asarray([
        -1.0 if not issued[i]
        or rows[i]["features"].get("selected_min_target_margin_working") is None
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
            "L3": int(labels["L3"][m].sum()),
            "L4": int(labels["L4"][m].sum()),
            "L5": int(labels["L5"][m].sum()),
            "L3_rate": float(labels["L3"][m].mean()) if m.any() else None,
        }
    per_seed_labels = {}
    for s in sorted(set(seeds)):
        m = np.asarray([i for i in range(n) if seeds[i] == s], dtype=int)
        per_seed_labels[str(s)] = {
            "n": int(len(m)),
            "issued": int(issued[m].sum()),
            "L3": int(labels["L3"][m].sum()),
            "L4": int(labels["L4"][m].sum()),
            "L5": int(labels["L5"][m].sum()),
            "L3_rate": float(labels["L3"][m].mean()) if len(m) else None,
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
        "issued_count": int(issued.sum()),
        "issued_rate": float(issued.mean()) if n else None,
        "L3_count": int(labels["L3"].sum()),
        "L3_rate": float(labels["L3"].mean()) if n else None,
        "L3_wilson_95": _wilson(int(labels["L3"].sum()), n),
        "L4_count": int(labels["L4"].sum()),
        "L4_rate": float(labels["L4"].mean()) if n else None,
        "L4_wilson_95": _wilson(int(labels["L4"].sum()), n),
        "L5_count": int(labels["L5"].sum()),
        "L5_rate": float(labels["L5"].mean()) if n else None,
        "L5_wilson_95": _wilson(int(labels["L5"].sum()), n),
        "level_distribution": {
            str(lv): int(sum(
                1 for r in rows
                if (int(r["labels"]["level"]) if r["labels"]["issued"] or int(r["labels"]["level"]) == 0 else 0) == lv
            ))
            for lv in range(6)
        },
        "failure_reason_counts": failure_counts,
        "per_class": per_class,
        "per_seed": per_seed_labels,
        "model_accuracy": {
            "val_accuracy_mean": float(np.mean([m["val_accuracy"] for m in model_info])) if model_info else None,
            "donor_accuracy_mean": float(np.mean([m["donor_accuracy"] for m in model_info])) if model_info else None,
            "fit_seconds_mean": float(np.mean([m["fit_seconds"] for m in model_info])) if model_info else None,
            "per_seed": [
                {
                    "seed": int(m["seed"]),
                    "donor_accuracy": float(m["donor_accuracy"]),
                    "val_accuracy": float(m["val_accuracy"]),
                }
                for m in model_info
            ],
        },
        "mean_model_calls": float(np.mean([r["model_calls"] for r in rows])) if rows else None,
        "mean_seconds_per_card": float(np.mean([r["seconds"] for r in rows])) if rows else None,
        "wall_seconds": payload.get("wall_seconds"),
        "w_thresholds": {
            "L3": {
                f"{tau:.2f}": _threshold_metrics(w, labels["L3"], issued, tau, seeds, true_classes)
                for tau in (0.5, 0.75, 1.0)
            },
            "L4": {
                f"{tau:.2f}": _threshold_metrics(w, labels["L4"], issued, tau, seeds, true_classes)
                for tau in (0.5, 0.75, 1.0)
            },
        },
        "simple_scores": {},
        "fixed_recipe": {},
        "gate": {},
    }
    simple = {
        "W": w,
        "p_target_after": p_target_after,
        "target_margin_after": target_margin_after,
        "gf_min_margin": gf_min_margin,
    }
    for name, s in simple.items():
        t25 = _topq_per_seed(s, labels["L3"], issued, seeds, 0.25, true_classes=true_classes)
        t25_l4 = _topq_per_seed(s, labels["L4"], issued, seeds, 0.25, true_classes=true_classes)
        out["simple_scores"][name] = {
            "L3_top25_seed_stratified": t25,
            "L3_top25_pooled": _pooled_top25(s, labels["L3"], issued),
            "L4_top25_seed_stratified": t25_l4,
        }
    for label in ("L3", "L4"):
        out["simple_scores"][f"W__{label}"] = {
            "thresholds": {
                f"{tau:.2f}": _threshold_metrics(w, labels[label], issued, tau, seeds, true_classes)
                for tau in (0.5, 0.75, 1.0)
            }
        }

    loso = _fixed_c_crossfit(rows, SC_CORE, "L3", C_FIXED, "loso")
    wg = _fixed_c_crossfit(rows, SC_CORE, "L3", C_FIXED, "wg")
    out["fixed_recipe"] = {
        "feature_names": SC_CORE,
        "C": C_FIXED,
        "threshold": THRESHOLD,
        "topup_min_coverage": MIN_COVERAGE,
        "loso": loso,
        "window_grouped": wg,
    }

    def gate_pass(cf: dict[str, Any]) -> dict[str, Any]:
        t = cf["isotonic_threshold_0.5_topup"]
        return {
            "precision": t["L3_precision"],
            "coverage": t["coverage"],
            "hits": t["L3_hits"],
            "selected": t["selected"],
            "wilson": t["L3_precision_wilson_95"],
            "n_seeds_ge_0_80": t["n_seeds_ge_0_80"],
            "n_seeds_ge_2of3": t["n_seeds_ge_2of3"],
            "n_true_classes_with_hits": t["n_true_classes_with_hits"],
            "passes_precision_coverage": bool(
                t["L3_precision"] is not None
                and t["L3_precision"] >= 0.80 - 1e-12
                and t["coverage"] is not None
                and t["coverage"] >= 0.25 - 1e-12
            ),
        }

    gl = gate_pass(loso)
    gw = gate_pass(wg)
    l3_rate = out["L3_rate"]
    rate_ok = bool(l3_rate is not None and l3_rate >= 0.30 - 1e-12)
    primary_gate = bool(rate_ok and gl["passes_precision_coverage"] and gw["passes_precision_coverage"])
    robust_gate = bool(
        primary_gate
        and gl["n_seeds_ge_0_80"] >= 3
        and gw["n_seeds_ge_0_80"] >= 3
        and gl["n_true_classes_with_hits"] >= min(2, K)
        and gw["n_true_classes_with_hits"] >= min(2, K)
    )
    out["gate"] = {
        "L3_rate_ge_0.30": rate_ok,
        "loso_precision_coverage_pass": gl["passes_precision_coverage"],
        "wg_precision_coverage_pass": gw["passes_precision_coverage"],
        "primary_crossfit_both_cv": primary_gate,
        "robust_seed_class_both_cv": robust_gate,
        "loso": gl,
        "window_grouped": gw,
        "criteria": {
            "L3_rate_min": 0.30,
            "selective_precision_min": 0.80,
            "selective_coverage_min": 0.25,
            "seed_robust_min_seeds_ge80_of_5": 3,
            "class_robust_min_classes_with_hits": min(2, K),
        },
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    files = sorted(Path(args.features).glob("*.json"))
    blocks = []
    for f in files:
        raw = f.read_bytes()
        payload = json.loads(raw)
        # Sanity checks: only TRAIN-only feature payloads from our strict loader.
        if payload.get("official_test_arrays_read") is not False:
            raise ValueError(f"unexpected official_test_arrays_read in {f}")
        if payload.get("loader_rejects_non_train") is not True:
            raise ValueError(f"loader guard missing in {f}")
        if payload.get("candidate_selection") != "length_balanced":
            raise ValueError(f"wrong candidate_selection in {f}")
        if payload.get("target_selection") != "working":
            raise ValueError(f"wrong target_selection in {f}")
        res = analyze_block(payload)
        res["feature_file"] = str(f.relative_to(ROOT))
        res["feature_file_sha256"] = hashlib.sha256(raw).hexdigest()
        blocks.append(res)
        print(json.dumps({
            "block": res["block_key"],
            "L3": f"{res['L3_count']}/{res['n_pairs']}",
            "L4": f"{res['L4_count']}/{res['n_pairs']}",
            "L5": f"{res['L5_count']}/{res['n_pairs']}",
            "loso_topup": {
                "sel": res["fixed_recipe"]["loso"]["isotonic_threshold_0.5_topup"]["selected"],
                "hits": res["fixed_recipe"]["loso"]["isotonic_threshold_0.5_topup"]["L3_hits"],
                "prec": res["fixed_recipe"]["loso"]["isotonic_threshold_0.5_topup"]["L3_precision"],
                "cov": res["fixed_recipe"]["loso"]["isotonic_threshold_0.5_topup"]["coverage"],
            },
            "wg_topup": {
                "sel": res["fixed_recipe"]["window_grouped"]["isotonic_threshold_0.5_topup"]["selected"],
                "hits": res["fixed_recipe"]["window_grouped"]["isotonic_threshold_0.5_topup"]["L3_hits"],
                "prec": res["fixed_recipe"]["window_grouped"]["isotonic_threshold_0.5_topup"]["L3_precision"],
                "cov": res["fixed_recipe"]["window_grouped"]["isotonic_threshold_0.5_topup"]["coverage"],
            },
            "gate_primary": res["gate"]["primary_crossfit_both_cv"],
            "gate_robust": res["gate"]["robust_seed_class_both_cv"],
        }), flush=True)
    report = {
        "protocol": "artifacts/replication_candidate_2026_12_19/protocol.md",
        "official_test_arrays_read": False,
        "loader_rejects_non_train": True,
        "fixed_recipe": {
            "feature_names": SC_CORE,
            "C": C_FIXED,
            "threshold": THRESHOLD,
            "topup_min_coverage": MIN_COVERAGE,
            "calibration": "IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1) fitted on inner-OOF issued training scores",
            "crossfit_modes": ["loso", "window_grouped"],
        },
        "n_blocks": len(blocks),
        "blocks": blocks,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(json.dumps({"BLOCKS": len(blocks), "report": str(out / "report.json")}))


if __name__ == "__main__":
    main()
