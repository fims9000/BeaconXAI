#!/usr/bin/env python3
"""Cross-fitted selective confidence analysis on official TRAIN features.

Reads block feature files produced by extract_features.py, runs nested
leave-one-seed-out (LOSO) and leave-one-dataset-out (LODO) calibration,
computes risk-coverage / selective-precision metrics against current W, and
writes report.json + compact CSV.

Cross-fitted scores from different outer folds come from different fitted
models and can have fold-specific intercept/scale shifts. The primary top-25%
and risk-coverage metrics are therefore evaluated per held-out split-seed
batch (top k=ceil(q*12) cards within each seed, pooled across 5 seeds = 15/60
at q=0.25). Raw pooled OOF ranking at 25% is also reported for transparency.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_OUT = Path("artifacts/selective_calibration_2026_12_19")
PROTOCOL = "artifacts/selective_calibration_2026_12_19/protocol.md"
C_GRID = (0.03, 0.1, 0.3, 1.0)
COVERAGE_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 1.0)
BATCH_Q_GRID = tuple(k / 12.0 for k in range(1, 13))
THRESHOLD_GRID = (0.5, 0.75, 0.80, 1.0)
BOOT_R = 1000
BOOT_SEED = 20261219


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return {
        "level": 0.95,
        "low": float(max(0.0, center - half)),
        "high": float(min(1.0, center + half)),
    }


def _feature_dict(row: dict[str, Any], source: str) -> dict[str, Any]:
    if source == "pretransport":
        return row["pretransport_card"]["features"]
    return row["features"]


def _labels(row: dict[str, Any], source: str) -> dict[str, Any]:
    if source == "pretransport":
        return row["pretransport_card"]["labels"]
    return row["labels"]


def _baseline_w(row: dict[str, Any], source: str) -> float:
    if source == "pretransport":
        return float(row["pretransport_card"]["baseline_W"])
    return float(row["baseline_W"])


def _build_matrix(
    rows: list[dict[str, Any]], feature_names: list[str], source: str,
) -> np.ndarray:
    X = np.full((len(rows), len(feature_names)), np.nan, dtype=float)
    for i, row in enumerate(rows):
        fd = _feature_dict(row, source)
        for j, name in enumerate(feature_names):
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
        return {"constant": float(np.clip(y.mean() if len(y) else 0.5,
                                          0.01, 0.99))}
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf = np.where(np.isfinite(X), X, med[None, :])
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    keep = sd > 1e-8
    if not keep.any() or len(np.unique(y)) < 2:
        return {"constant": float(np.clip(y.mean(), 0.01, 0.99))}
    Xs = (Xf[:, keep] - mu[keep]) / sd[keep]
    clf = LogisticRegression(
        C=float(C), max_iter=2000, solver="lbfgs", random_state=0,
    )
    clf.fit(Xs, y)
    return {
        "med": med, "mu": mu, "sd": sd, "keep": keep, "clf": clf,
    }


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


def _canon_group(g: Any) -> Any:
    if isinstance(g, list):
        return tuple(g)
    return g


def _select_top_per_group(
    score: np.ndarray, groups: list[Any], q: float,
) -> np.ndarray:
    """Select top ceil(q * group_size) cards inside each group."""
    score = np.asarray(score, dtype=float)
    n = len(score)
    sel = np.zeros(n, dtype=bool)
    group_map: dict[Any, list[int]] = {}
    for i, g in enumerate(groups):
        group_map.setdefault(_canon_group(g), []).append(i)
    for g in sorted(group_map.keys(), key=lambda v: str(v)):
        idx = np.asarray(group_map[g], dtype=int)
        if len(idx) == 0:
            continue
        k = int(math.ceil(q * len(idx)))
        if k <= 0:
            continue
        order = idx[np.argsort(-score[idx], kind="stable")]
        sel[order[:min(k, len(idx))]] = True
    return sel


def _topk_pooled(
    score: np.ndarray, y: np.ndarray, issued: np.ndarray, q: float,
) -> dict[str, Any]:
    n = len(y)
    k = int(math.ceil(q * n)) if n else 0
    order = np.argsort(-score, kind="stable")
    sel = np.zeros(n, dtype=bool)
    if k > 0:
        sel[order[:min(k, n)]] = True
    hits = int(y[sel].sum())
    n_pos = int(y.sum())
    return {
        "q": float(q), "k": int(k), "coverage": (k / n) if n else None,
        "hits": hits, "precision": (hits / k) if k else None,
        "precision_wilson_95": _wilson_ci(hits, k),
        "recall": (hits / n_pos) if n_pos else None,
        "selected_issued": int(issued[sel].sum()),
    }


def _topq_batch_stratified(
    score: np.ndarray, y: np.ndarray, issued: np.ndarray,
    batch_groups: list[Any], q: float,
) -> dict[str, Any]:
    n = len(y)
    sel = _select_top_per_group(score, batch_groups, q)
    k = int(sel.sum())
    hits = int(y[sel].sum())
    n_pos = int(y.sum())
    return {
        "q": float(q), "k": int(k), "coverage": (k / n) if n else None,
        "hits": hits, "precision": (hits / k) if k else None,
        "precision_wilson_95": _wilson_ci(hits, k),
        "recall": (hits / n_pos) if n_pos else None,
        "selected_issued": int(issued[sel].sum()),
    }


def _threshold_metrics(
    score: np.ndarray, y: np.ndarray, issued: np.ndarray, tau: float,
) -> dict[str, Any]:
    n = len(y)
    sel = issued & (score >= tau - 1e-12)
    k = int(sel.sum())
    hits = int(y[sel].sum())
    n_pos = int(y.sum())
    return {
        "tau": float(tau), "selected": k, "hits": hits,
        "coverage": k / n if n else None,
        "precision": (hits / k) if k else None,
        "precision_wilson_95": _wilson_ci(hits, k),
        "recall": (hits / n_pos) if n_pos else None,
    }


def _oracle_max_coverage_batch(
    score: np.ndarray, y: np.ndarray, issued: np.ndarray,
    batch_groups: list[Any], min_precision: float = 0.80,
) -> dict[str, Any]:
    best = {
        "min_precision": float(min_precision),
        "coverage": 0.0, "q": 0.0, "k": 0, "hits": 0, "precision": None,
    }
    for q in BATCH_Q_GRID:
        m = _topq_batch_stratified(score, y, issued, batch_groups, q)
        if m["precision"] is not None and m["precision"] >= min_precision - 1e-12:
            if m["coverage"] >= best["coverage"] - 1e-12:
                best = {
                    "min_precision": float(min_precision),
                    "coverage": m["coverage"], "q": m["q"],
                    "k": m["k"], "hits": m["hits"],
                    "precision": m["precision"],
                }
    return best


def _seed_bootstrap_batch_top25(
    score: np.ndarray, y: np.ndarray, batch_groups: list[Any],
) -> dict[str, Any]:
    canon = [_canon_group(g) for g in batch_groups]
    unique_batches = sorted(set(canon), key=lambda v: str(v))
    if not unique_batches:
        return {"R": 0}
    by_batch: dict[Any, list[int]] = {b: [] for b in unique_batches}
    for i, b in enumerate(canon):
        by_batch[b].append(i)
    by_batch_idx = [
        np.asarray(by_batch[b], dtype=int) for b in unique_batches
    ]
    rng = np.random.default_rng(BOOT_SEED)
    vals = []
    for _ in range(BOOT_R):
        picks = rng.integers(0, len(by_batch_idx), size=len(by_batch_idx))
        hits = 0
        nsel = 0
        for p in picks:
            idx = by_batch_idx[p]
            k = max(1, int(math.ceil(0.25 * len(idx))))
            order = idx[np.argsort(-score[idx], kind="stable")]
            hits += int(y[order[:k]].sum())
            nsel += k
        vals.append(hits / nsel if nsel else 0.0)
    arr = np.asarray(vals)
    return {
        "R": int(BOOT_R),
        "resample_unit": "seed-batch (12 cards)",
        "top25_precision_mean": float(arr.mean()),
        "top25_precision_p2_5": float(np.percentile(arr, 2.5)),
        "top25_precision_p97_5": float(np.percentile(arr, 97.5)),
        "note": (
            "seed-cluster bootstrap reuses overlapping TRAIN windows; "
            "marginal/optimistic uncertainty"
        ),
    }


def _metrics(
    score: np.ndarray,
    y: np.ndarray,
    issued: np.ndarray,
    batch_groups: list[Any],
    *,
    nested_selected: np.ndarray | None = None,
) -> dict[str, Any]:
    n = len(y)
    n_pos = int(y.sum())
    nit = int(issued.sum())
    issued_scores = score[issued]
    issued_y = y[issued]
    ap = None
    auc = None
    if nit > 0 and 0 < issued_y.sum() < nit:
        ap = float(average_precision_score(issued_y, issued_scores))
        auc = float(roc_auc_score(issued_y, issued_scores))
    brier = None
    logloss = None
    if nit > 0:
        p = np.clip(issued_scores, 0.0, 1.0)
        brier = float(np.mean((p - issued_y) ** 2))
        logloss = _log_loss(issued_y, np.clip(issued_scores, 1e-6, 1 - 1e-6))
    # Primary: seed-stratified top-25% (top 3 of 12 per seed).
    top25_batch = _topq_batch_stratified(
        score, y, issued, batch_groups, 0.25
    )
    top25_pooled = _topk_pooled(score, y, issued, 0.25)
    curve = {
        f"{q:.2f}": _topq_batch_stratified(
            score, y, issued, batch_groups, q
        )
        for q in COVERAGE_GRID
    }
    per_batch = {}
    canon_groups = [_canon_group(v) for v in batch_groups]
    for g in sorted(set(canon_groups), key=lambda v: str(v)):
        mask = np.asarray([v == g for v in canon_groups], dtype=bool)
        m = _topq_batch_stratified(
            score[mask], y[mask], issued[mask],
            [g] * int(mask.sum()),
            0.25,
        )
        m["batch"] = list(g) if isinstance(g, tuple) else g
        per_batch[str(g)] = m
    batch_precs = [
        float(v["precision"]) for v in per_batch.values()
        if v["precision"] is not None
    ]
    fold_summary = {
        "n_batches": len(per_batch),
        "top25_precision_mean": float(np.mean(batch_precs)) if batch_precs else None,
        "top25_precision_min": float(np.min(batch_precs)) if batch_precs else None,
        "top25_precision_max": float(np.max(batch_precs)) if batch_precs else None,
        "top25_precision_std": float(np.std(batch_precs)) if batch_precs else None,
        "n_batches_top25_ge_0_80": int(sum(
            1 for v in batch_precs if v >= 0.80 - 1e-12
        )),
        "per_batch": per_batch,
    }
    out: dict[str, Any] = {
        "n_pairs": n,
        "label_count": n_pos,
        "label_rate": n_pos / n if n else None,
        "issued_count": nit,
        "label_rate_among_issued": (
            float(issued_y.mean()) if nit else None
        ),
        "average_precision_among_issued": ap,
        "roc_auc_among_issued": auc,
        "brier_among_issued": brier,
        "log_loss_among_issued": logloss,
        "top25_seed_stratified": top25_batch,
        "top25_pooled_raw_oof": top25_pooled,
        "thresholds_probability": {
            f"{tau:.2f}": _threshold_metrics(score, y, issued, tau)
            for tau in THRESHOLD_GRID
        },
        "risk_coverage_seed_stratified": curve,
        "oracle_max_coverage_at_precision_0_80_seed_stratified": (
            _oracle_max_coverage_batch(score, y, issued, batch_groups, 0.80)
        ),
        "per_seed_folds": fold_summary,
        "seed_cluster_bootstrap_top25": _seed_bootstrap_batch_top25(
            score, y, batch_groups
        ),
    }
    if nested_selected is not None:
        sel = np.asarray(nested_selected, dtype=bool)
        k = int(sel.sum())
        hits = int(y[sel].sum())
        out["nested_coverage_policy"] = {
            "selected": k,
            "hits": hits,
            "coverage": k / n if n else None,
            "precision": hits / k if k else None,
            "precision_wilson_95": _wilson_ci(hits, k),
            "recall": hits / n_pos if n_pos else None,
            "issued_in_selected": int(issued[sel].sum()),
        }
    return out


def crossfit_blocks(
    rows: list[dict[str, Any]],
    feature_names: list[str],
    label_name: str,
    *,
    source: str,
    outer_group_fn: Callable[[dict[str, Any]], Any],
    inner_group_fn: Callable[[dict[str, Any]], Any],
    batch_group_fn: Callable[[dict[str, Any]], Any] | None = None,
    Cs: tuple[float, ...] = C_GRID,
) -> dict[str, Any]:
    """Nested cross-fitted logistic scores with nested coverage policy."""
    n = len(rows)
    if n == 0:
        return {
            "scores": np.zeros(0), "nested_selected": np.zeros(0, bool),
            "labels": np.zeros(0, int), "issued": np.zeros(0, bool),
            "folds": [], "batch_groups": [],
        }
    if batch_group_fn is None:
        batch_group_fn = lambda r: (r["block_key"], int(r["seed"]))
    X = _build_matrix(rows, feature_names, source)
    labels_meta = [_labels(r, source) for r in rows]
    y = np.asarray([int(m[label_name]) for m in labels_meta], dtype=int)
    issued = np.asarray([bool(m["issued"]) for m in labels_meta], dtype=bool)
    outer_groups = np.asarray([outer_group_fn(r) for r in rows], dtype=object)
    inner_groups = np.asarray([inner_group_fn(r) for r in rows], dtype=object)
    batch_groups_list = [
        tuple(batch_group_fn(r)) if isinstance(batch_group_fn(r), list)
        else batch_group_fn(r) for r in rows
    ]
    score = np.full(n, -1.0, dtype=float)
    nested_selected = np.zeros(n, dtype=bool)
    folds: list[dict[str, Any]] = []

    for og in sorted(set(outer_groups.tolist()), key=lambda v: str(v)):
        test_idx = np.flatnonzero(outer_groups == og)
        train_all_idx = np.flatnonzero(outer_groups != og)
        train_issued_idx = train_all_idx[issued[train_all_idx]]
        y_train = y[train_issued_idx]
        X_train = X[train_issued_idx]
        train_groups_inner = sorted(
            set(inner_groups[train_all_idx].tolist()), key=lambda v: str(v)
        )
        inner_scores_by_c: dict[float, np.ndarray] = {}
        inner_ll_by_c: dict[float, float] = {}
        inner_ll_folds_by_c: dict[float, list[float]] = {}
        for C in Cs:
            pred_all = np.full(len(train_all_idx), -1.0, dtype=float)
            pos_map = {int(idx): pos for pos, idx in enumerate(train_all_idx)}
            fold_lls = []
            for ig in train_groups_inner:
                in_test_mask = inner_groups[train_all_idx] == ig
                in_test_idx = train_all_idx[in_test_mask]
                in_train_idx = train_all_idx[~in_test_mask]
                in_train_issued = in_train_idx[issued[in_train_idx]]
                model = _prep_fit(
                    X[in_train_issued], y[in_train_issued], C
                )
                pred = _predict(model, X[in_test_idx])
                p_all = np.where(issued[in_test_idx], pred, -1.0)
                for local_j, global_j in enumerate(in_test_idx):
                    pred_all[pos_map[int(global_j)]] = p_all[local_j]
                test_issued = issued[in_test_idx]
                if test_issued.any():
                    fold_lls.append(_log_loss(
                        y[in_test_idx][test_issued],
                        np.clip(pred[test_issued], 1e-6, 1 - 1e-6),
                    ))
            inner_scores_by_c[C] = pred_all
            inner_ll_folds_by_c[C] = fold_lls
            inner_ll_by_c[C] = float(np.mean(fold_lls)) if fold_lls else 1e9
        chosen_C = float(min(Cs, key=lambda c: (inner_ll_by_c[c], c)))
        inner_scores = inner_scores_by_c[chosen_C]
        inner_y = y[train_all_idx]
        inner_issued = issued[train_all_idx]
        inner_batch_groups = [
            batch_groups_list[int(global_j)] for global_j in train_all_idx
        ]
        # Nested coverage policy: largest per-batch q with inner OOF point
        # precision >= 0.80; fallback q=0.25.
        best_q = None
        best_key = None
        best_inner_metrics = None
        for q in BATCH_Q_GRID:
            m = _topq_batch_stratified(
                inner_scores, inner_y, inner_issued,
                inner_batch_groups, q,
            )
            prec = m["precision"]
            if prec is not None and prec >= 0.80 - 1e-12:
                key = (m["coverage"], prec, q)
                if best_key is None or key > best_key:
                    best_key = key
                    best_q = float(q)
                    best_inner_metrics = {
                        "selected": m["k"], "hits": m["hits"],
                        "coverage": m["coverage"], "precision": prec,
                    }
        fallback = False
        if best_q is None:
            fallback = True
            best_q = 0.25
        # Final outer model.
        model_outer = _prep_fit(X_train, y_train, chosen_C)
        pred_test = _predict(model_outer, X[test_idx])
        test_issued = issued[test_idx]
        score_test = np.where(test_issued, pred_test, -1.0)
        score[test_idx] = score_test
        test_batches = [batch_groups_list[int(j)] for j in test_idx]
        sel_local = _select_top_per_group(score_test, test_batches, best_q)
        nested_selected[test_idx] = sel_local
        folds.append({
            "outer_group": str(og),
            "n_test": int(len(test_idx)),
            "n_train_issued": int(len(train_issued_idx)),
            "n_train_positive": int(y_train.sum()),
            "chosen_C": chosen_C,
            "inner_log_loss_by_C": {
                f"{c:g}": float(inner_ll_by_c[c]) for c in Cs
            },
            "inner_log_loss_per_fold_by_C": {
                f"{c:g}": [float(v) for v in inner_ll_folds_by_c[c]]
                for c in Cs
            },
            "nested_coverage_q": float(best_q),
            "nested_coverage_inner": best_inner_metrics,
            "fallback_q25": bool(fallback),
        })
    return {
        "scores": score,
        "nested_selected": nested_selected,
        "labels": y,
        "issued": issued,
        "folds": folds,
        "batch_groups": batch_groups_list,
    }


def _model_specs(block_feature_groups: dict[str, list[str]]) -> dict[str, Any]:
    core = list(block_feature_groups["independent_core"])
    full = list(block_feature_groups["independent_full"])
    gates_work = list(block_feature_groups["gate_proxy_working"])
    gates_direct = list(block_feature_groups["gate_direct_label_oracle"])
    oracle_gates = [
        "lg_transport_pass", "g_seam_pass", "g_seam_max_ratio_q99",
        "g_range_out_values", "lg_specificity_calibrated",
        "lg_minimal", "lg_seam_pass", "lg_noise_stable",
        "lg_delay_pass_unchanged", "g_spec_final", "g_noise_stable",
    ]
    return {
        "SC-core": {"features": core, "kind": "crossfit"},
        "SC-full": {"features": full, "kind": "crossfit"},
        "W+SC-core": {"features": core + ["W"], "kind": "crossfit"},
        "GateProxy_core": {
            "features": list(dict.fromkeys(core + gates_work)),
            "kind": "crossfit",
        },
        "GateProxy_full": {
            "features": list(dict.fromkeys(full + gates_work)),
            "kind": "crossfit",
        },
        "OracleGates_diagnostic": {
            "features": list(dict.fromkeys(
                core + gates_work + gates_direct + oracle_gates
            )),
            "kind": "crossfit",
            "note": "includes direct L3/L4 label gates; diagnostic only",
        },
    }


def _baseline_scores(
    rows: list[dict[str, Any]], label_name: str, source: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Any]]:
    y = np.asarray([
        int(_labels(r, source)[label_name]) for r in rows
    ], dtype=int)
    issued = np.asarray([
        bool(_labels(r, source)["issued"]) for r in rows
    ], dtype=bool)
    w = np.asarray([
        _baseline_w(r, source) if issued[i] else -1.0
        for i, r in enumerate(rows)
    ], dtype=float)
    batches = [(r["block_key"], int(r["seed"])) for r in rows]
    return w, y, issued, batches


def _compact_result(
    m: dict[str, Any], folds: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    out = {
        "n_pairs": m["n_pairs"],
        "label_count": m["label_count"],
        "label_rate": m["label_rate"],
        "issued_count": m["issued_count"],
        "label_rate_among_issued": m["label_rate_among_issued"],
        "average_precision_among_issued": m["average_precision_among_issued"],
        "roc_auc_among_issued": m["roc_auc_among_issued"],
        "brier_among_issued": m["brier_among_issued"],
        "log_loss_among_issued": m["log_loss_among_issued"],
        "top25_seed_stratified": m["top25_seed_stratified"],
        "top25_pooled_raw_oof": m["top25_pooled_raw_oof"],
        "thresholds_probability": m["thresholds_probability"],
        "oracle_max_coverage_at_precision_0_80_seed_stratified": (
            m["oracle_max_coverage_at_precision_0_80_seed_stratified"]
        ),
        "per_seed_folds": {
            k: v for k, v in m["per_seed_folds"].items()
            if k != "per_batch"
        },
        "per_seed_batch_top25": m["per_seed_folds"]["per_batch"],
        "seed_cluster_bootstrap_top25": m["seed_cluster_bootstrap_top25"],
        "risk_coverage_seed_stratified": m["risk_coverage_seed_stratified"],
    }
    if "nested_coverage_policy" in m:
        out["nested_coverage_policy"] = m["nested_coverage_policy"]
    if folds is not None:
        out["folds"] = folds
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    out = Path(args.out)
    feat_dir = out / "features"
    files = sorted(feat_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"no feature files in {feat_dir}")
    blocks: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    sanity: dict[str, Any] = {}
    for fp in files:
        d = json.loads(fp.read_text())
        key = d["block_key"]
        blocks[key] = d
        all_rows.extend(d["rows"])
        if d.get("sanity_check_vs_existing_report") is not None:
            sanity[key] = d["sanity_check_vs_existing_report"]
    first = next(iter(blocks.values()))
    feature_sets = first["feature_groups"]
    model_specs = _model_specs(feature_sets)
    labels = ("L3", "L4")

    print(json.dumps({
        "blocks": len(blocks), "rows": len(all_rows),
        "sanity_checks": len(sanity),
        "sanity_material_all_matched": all(
            v.get("matched_on_labels_gates_level_W_probs_counts")
            for v in sanity.values()
        ),
        "sanity_failure_reason_mismatches": sum(
            int(v.get("failure_reason_mismatch_count", 0))
            for v in sanity.values()
        ),
    }), flush=True)

    report: dict[str, Any] = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "metric_notes": {
            "primary_top25": (
                "top25_seed_stratified: within each held-out split seed "
                "(12 cards) select top k=ceil(0.25*12)=3 by cross-fitted "
                "score; hit if target label true; pooled over 5 seeds = "
                "15 selected / 60 pairs (coverage 25%). Invariant to "
                "fold-specific logistic intercept/scale shifts. "
                "top25_pooled_raw_oof ranks all 60 raw OOF scores and is "
                "reported for transparency/benchmark comparability."
            ),
            "nested_policy": (
                "nested_coverage_policy: inner OOF per-batch ranking chooses "
                "largest coverage q with inner point precision >=0.80 "
                "(fallback q=0.25); q then applied to held-out outer batch."
            ),
            "oracle": (
                "oracle max coverage at point precision >=0.80 is computed "
                "on the pooled seed-stratified OOF curve and is descriptive/"
                "oracle, not a deployable threshold estimate."
            ),
        },
        "official_test_arrays_read": False,
        "n_blocks": len(blocks),
        "n_rows": len(all_rows),
        "block_keys": sorted(blocks.keys()),
        "feature_sets": feature_sets,
        "model_specs": {
            k: {"n_features": len(v["features"]),
                "features": v["features"],
                **({kk: vv for kk, vv in v.items() if kk != "features"})}
            for k, v in model_specs.items()
        },
        "sanity_check_vs_existing_reports": sanity,
        "baseline_W": {"blocks": {}},
        "loso": {"blocks": {}},
        "lodo": {"blocks": {}},
        "pretransport_loso": {"blocks": {}},
    }

    for bkey, block in blocks.items():
        rows = block["rows"]
        report["baseline_W"]["blocks"][bkey] = {}
        for label in labels:
            w, y, issued, batches = _baseline_scores(rows, label, "features")
            m = _metrics(w, y, issued, batches)
            report["baseline_W"]["blocks"][bkey][label] = {
                "W": _compact_result(m, None)
            }

    pre_models = {"SC-core", "SC-full", "W+SC-core", "GateProxy_core"}
    for bkey, block in blocks.items():
        rows = block["rows"]
        report["loso"]["blocks"][bkey] = {}
        report["pretransport_loso"]["blocks"][bkey] = {}
        for label in labels:
            report["loso"]["blocks"][bkey][label] = {}
            for mname, spec in model_specs.items():
                cf = crossfit_blocks(
                    rows, spec["features"], label,
                    source="features",
                    outer_group_fn=lambda r: int(r["seed"]),
                    inner_group_fn=lambda r: int(r["seed"]),
                )
                m = _metrics(
                    cf["scores"], cf["labels"], cf["issued"],
                    cf["batch_groups"],
                    nested_selected=cf["nested_selected"],
                )
                report["loso"]["blocks"][bkey][label][mname] = (
                    _compact_result(m, cf["folds"])
                )
                print(json.dumps({
                    "stage": "loso", "block": bkey, "label": label,
                    "model": mname,
                    "top25_seed": m["top25_seed_stratified"]["precision"],
                    "ap": m["average_precision_among_issued"],
                }), flush=True)
            report["pretransport_loso"]["blocks"][bkey][label] = {}
            for mname in sorted(pre_models):
                spec = model_specs[mname]
                cf = crossfit_blocks(
                    rows, spec["features"], label,
                    source="pretransport",
                    outer_group_fn=lambda r: int(r["seed"]),
                    inner_group_fn=lambda r: int(r["seed"]),
                )
                m = _metrics(
                    cf["scores"], cf["labels"], cf["issued"],
                    cf["batch_groups"],
                    nested_selected=cf["nested_selected"],
                )
                entry = _compact_result(m, cf["folds"])
                entry["n_cases_same_target_as_original"] = int(sum(
                    1 for r in rows if r["pretransport_same_target"]
                ))
                report["pretransport_loso"]["blocks"][bkey][label][mname] = entry
            w, y, issued, batches = _baseline_scores(
                rows, label, "pretransport"
            )
            m = _metrics(w, y, issued, batches)
            report["pretransport_loso"]["blocks"][bkey][label]["W_baseline"] = (
                _compact_result(m, None)
            )

    # LODO across datasets (global). Outer model trained without held-out
    # dataset; nested inner CV holds out one training dataset per fold.
    lodo_models = ["SC-core", "SC-full", "W+SC-core", "GateProxy_core",
                   "GateProxy_full"]
    for mname in lodo_models:
        spec = model_specs[mname]
        for label in labels:
            cf = crossfit_blocks(
                all_rows, spec["features"], label,
                source="features",
                outer_group_fn=lambda r: str(r["dataset"]),
                inner_group_fn=lambda r: str(r["dataset"]),
            )
            score = cf["scores"]
            nested = cf["nested_selected"]
            offset = 0
            per_block_slices = {}
            for bkey in sorted(blocks.keys()):
                n_b = len(blocks[bkey]["rows"])
                per_block_slices[bkey] = (offset, offset + n_b)
                offset += n_b
            for bkey in sorted(blocks.keys()):
                rows = blocks[bkey]["rows"]
                lo, hi = per_block_slices[bkey]
                batches = [(r["block_key"], int(r["seed"])) for r in rows]
                m = _metrics(
                    score[lo:hi], cf["labels"][lo:hi],
                    cf["issued"][lo:hi], batches,
                    nested_selected=nested[lo:hi],
                )
                report["lodo"]["blocks"].setdefault(bkey, {}).setdefault(
                    label, {}
                )[mname] = _compact_result(m, None)
            report["lodo"].setdefault("fold_meta", {}).setdefault(
                label, {}
            )[mname] = cf["folds"]
        print(json.dumps({"stage": "lodo", "model": mname}), flush=True)

    (out / "report.json").write_text(json.dumps(
        report, indent=2, ensure_ascii=False, allow_nan=False,
    ) + "\n")

    csv_rows = []

    def add_rows(section: str, block_key: str, label: str, model: str,
                 m: dict[str, Any]):
        v = m["top25_seed_stratified"]
        p = m.get("top25_pooled_raw_oof") or {}
        ncp = m.get("nested_coverage_policy") or {}
        csv_rows.append({
            "section": section, "block": block_key, "label": label,
            "model": model,
            "coverage": v.get("coverage"),
            "selected": v.get("k"),
            "hits": v.get("hits"),
            "precision": v.get("precision"),
            "wilson_low": (v.get("precision_wilson_95") or {}).get("low"),
            "wilson_high": (v.get("precision_wilson_95") or {}).get("high"),
            "precision_pooled_raw_oof": p.get("precision"),
            "ap": m.get("average_precision_among_issued"),
            "auc": m.get("roc_auc_among_issued"),
            "brier": m.get("brier_among_issued"),
            "log_loss": m.get("log_loss_among_issued"),
            "oracle_max_cov_prec80": (
                m.get("oracle_max_coverage_at_precision_0_80_seed_stratified")
                or {}
            ).get("coverage"),
            "nested_precision": ncp.get("precision"),
            "nested_coverage": ncp.get("coverage"),
        })

    for section, key in [
        ("baseline_W", "baseline_W"),
        ("loso", "loso"),
        ("lodo", "lodo"),
        ("pretransport_loso", "pretransport_loso"),
    ]:
        for bkey, by_label in report[key]["blocks"].items():
            for label, by_model in by_label.items():
                for model, m in by_model.items():
                    add_rows(section, bkey, label, model, m)
    with (out / "risk_coverage_metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(json.dumps({
        "report": str(out / "report.json"),
        "csv": str(out / "risk_coverage_metrics.csv"),
        "csv_rows": len(csv_rows),
    }), flush=True)


if __name__ == "__main__":
    main()
