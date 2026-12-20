#!/usr/bin/env python3
"""Systematic selective-confidence policy evaluation on saved official-TRAIN
working-only BEACON feature blocks.

Reads only saved JSON feature artifacts; never imports aeon and never loads
official TEST data. New files only under this directory. Deterministic; run
with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.

Usage:
  python analyze_policy.py            # primary clean blocks, LOSO + WG
  python analyze_policy.py --old      # leakage-marked old sensitivity blocks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEXT_DIR = ROOT / "artifacts/next_clean_candidate_2026_12_19/features"
REP_DIR = ROOT / "artifacts/replication_candidate_2026_12_19/features"
OLD_DIR = ROOT / "artifacts/selective_calibration_2026_12_19/features"

MIN_PRECISION = 0.80
MIN_COVERAGE = 0.25
Q_GRID = tuple(k / 12.0 for k in range(1, 13))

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
SC6 = [
    "p_target_after",
    "margin_top1_top2_after",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
]
SC4 = [
    "margin_top1_top2_after",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
]
SC4_AFTER = [
    "p_target_after",
    "margin_top1_top2_after",
    "entropy_after",
    "interval_len_frac",
]
SC6_RANKAVG_SIGNS = {
    "p_target_after": 1.0,
    "margin_top1_top2_after": 1.0,
    "interval_len_frac": -1.0,
    "dist_work_ratio_bank": 1.0,
    "donor_p_target_work_mean": 1.0,
    "target_pool_frac_correct": 1.0,
}
W_COMPONENTS = ["g_spec_rank", "g_seam_work", "g_minimal", "g_noise_rank_count"]

FORMULA_SINGLE = {
    # name: (feature, sign); W handled specially
    "W": ("W", 1.0),
    "p_target_after": ("p_target_after", 1.0),
    "margin_top1_top2_after": ("margin_top1_top2_after", 1.0),
    "neg_entropy_after": ("entropy_after", -1.0),
    "neg_interval_len_frac": ("interval_len_frac", -1.0),
    "dist_work_ratio_bank": ("dist_work_ratio_bank", 1.0),
    "dist_work_ratio_target_pool": ("dist_work_ratio_target_pool", 1.0),
    "donor_p_target_work_mean": ("donor_p_target_work_mean", 1.0),
    "target_pool_frac_correct": ("target_pool_frac_correct", 1.0),
    "cand_margin_mean": ("cand_margin_mean", 1.0),
    "selected_min_target_margin_working": (
        "selected_min_target_margin_working", 1.0
    ),
    # circular working-gate proxy diagnostics
    "g_spec_rank": ("g_spec_rank", 1.0),
    "g_seam_work": ("g_seam_work", 1.0),
    "g_minimal": ("g_minimal", 1.0),
    "g_noise_rank_count": ("g_noise_rank_count", 1.0),
}

POLICY_NAMES = [
    "top25_pooled",
    "top25_seed",
    "iso_tau05_raw",
    "iso_tau05_topup",
    "empq25_topup",
    "nested_prec_q",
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


def _f(x) -> float:
    if x is None:
        return math.nan
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def get_feature(row: dict[str, Any], name: str) -> float:
    """Read a clean or old/pretransport feature without any TEST access."""
    fd = row.get("features") or {}
    if name == "W":
        v = row.get("baseline_W")
        if v is None:
            v = fd.get("W")
        return _f(v)
    if name in W_COMPONENTS:
        wd = row.get("working_gate_diagnostics") or {}
        if name in wd:
            return _f(wd.get(name))
        return _f(fd.get(name))
    return _f(fd.get(name))


def feature_matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.asarray(
        [[get_feature(r, name) for name in names] for r in rows],
        dtype=float,
    )


def load_clean_blocks() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load next-clean + replication, dedupe identical overlapping blocks."""
    by_tag: dict[str, dict[str, dict[str, Any]]] = {"next": {}, "rep": {}}
    for tag, d in (("next", NEXT_DIR), ("rep", REP_DIR)):
        for fp in sorted(d.glob("*.json")):
            payload = json.loads(fp.read_text())
            key = payload["block_key"]
            by_tag[tag][key] = {"payload": payload, "path": str(fp)}
    duplicates = sorted(set(by_tag["next"]) & set(by_tag["rep"]))
    dup_report = []
    for key in duplicates:
        a = by_tag["next"][key]["payload"]
        b = by_tag["rep"][key]["payload"]
        row_equal_fields = True
        fields = [
            "seed", "validation_position", "va_index", "source_id",
            "true_class", "predicted_class", "target_class",
            "features", "labels", "gates", "baseline_W",
        ]
        diffs = []
        for i, (ra, rb) in enumerate(zip(a["rows"], b["rows"])):
            for k in fields:
                if ra.get(k) != rb.get(k):
                    diffs.append([i, k])
        if len(a["rows"]) != len(b["rows"]) or diffs:
            row_equal_fields = False
        dup_report.append({
            "block_key": key,
            "n_rows_next": len(a["rows"]),
            "n_rows_rep": len(b["rows"]),
            "identical_features_labels_gates_target_W": row_equal_fields,
            "n_row_field_diffs": len(diffs),
            "diff_sample": diffs[:5],
            "next_sha256": hashlib.sha256(
                Path(by_tag["next"][key]["path"]).read_bytes()
            ).hexdigest(),
            "rep_sha256": hashlib.sha256(
                Path(by_tag["rep"][key]["path"]).read_bytes()
            ).hexdigest(),
        })
    blocks: dict[str, dict[str, Any]] = {}
    # Prefer next-clean file for duplicates.
    for tag in ("next", "rep"):
        for key, entry in by_tag[tag].items():
            if key in blocks:
                continue
            payload = entry["payload"]
            if (
                payload.get("target_selection") != "working"
                or payload.get("candidate_selection") != "length_balanced"
            ):
                continue
            blocks[key] = {
                "key": key,
                "source": tag,
                "path": entry["path"],
                "payload": payload,
            }
    return blocks, {
        "n_next": len(by_tag["next"]),
        "n_rep": len(by_tag["rep"]),
        "n_duplicate_keys": len(duplicates),
        "duplicates": dup_report,
        "n_unique_clean_blocks": len(blocks),
    }


def load_old_blocks() -> dict[str, dict[str, Any]]:
    blocks = {}
    for fp in sorted(OLD_DIR.glob("*.json")):
        payload = json.loads(fp.read_text())
        key = payload["block_key"]
        blocks[key] = {
            "key": key,
            "source": "old_leakage",
            "path": str(fp),
            "payload": payload,
        }
    return blocks


def _prepare_old_rows(
    rows: list[dict[str, Any]], use_pretransport: bool
) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        if not use_pretransport:
            cr = dict(r)
        else:
            pt = r.get("pretransport_card")
            if pt is None:
                continue
            cr = {
                "seed": r["seed"],
                "validation_position": r["validation_position"],
                "va_index": r["va_index"],
                "source_id": r["source_id"],
                "true_class": r["true_class"],
                "predicted_class": pt.get("predicted_class", r["predicted_class"]),
                "target_class": pt.get("target_class", r["target_class"]),
                "features": pt["features"],
                "labels": pt["labels"],
                "baseline_W": pt.get("baseline_W"),
                "gates": r.get("gates", {}),
            }
        out.append(cr)
    return out


# ---------------------------------------------------------------------------
# Score specification helpers


def formula_score_array(rows: list[dict[str, Any]], feature: str, sign: float):
    vals = np.asarray(
        [sign * get_feature(r, feature) for r in rows], dtype=float
    )
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    vals = np.where(issued & np.isfinite(vals), vals, -np.inf)
    return vals


class LogisticModel:
    def __init__(self, names: list[str], med, mu, sd, keep, clf, constant):
        self.names = names
        self.med = med
        self.mu = mu
        self.sd = sd
        self.keep = keep
        self.clf = clf
        self.constant = constant


def fit_logistic(
    rows: list[dict[str, Any]],
    names: list[str],
    label: str,
    C: float,
) -> LogisticModel:
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    X = feature_matrix(rows, names)
    if len(rows) == 0 or not issued.any():
        return LogisticModel(
            names, np.zeros(len(names)), np.zeros(len(names)),
            np.ones(len(names)), np.zeros(len(names), bool), None,
            float(np.clip(0.5, 0.01, 0.99)),
        )
    Xiss = X[issued]
    y = np.asarray(
        [int(r["labels"][label]) for r in rows if r["labels"]["issued"]], int
    )
    med = np.nanmedian(Xiss, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf = np.where(np.isfinite(Xiss), Xiss, med[None, :])
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    keep = sd > 1e-8
    if (not keep.any()) or len(np.unique(y)) < 2:
        return LogisticModel(
            names, med, mu, sd, keep, None,
            float(np.clip(y.mean() if len(y) else 0.5, 0.01, 0.99)),
        )
    Xs = (Xf[:, keep] - mu[keep]) / sd[keep]
    clf = LogisticRegression(
        C=float(C), max_iter=2000, solver="lbfgs", random_state=0
    )
    clf.fit(Xs, y)
    return LogisticModel(names, med, mu, sd, keep, clf, None)


def predict_logistic(model: LogisticModel, rows: list[dict[str, Any]]):
    X = feature_matrix(rows, model.names)
    if model.clf is None:
        return np.full(len(rows), float(model.constant), dtype=float)
    Xf = np.where(np.isfinite(X), X, model.med[None, :])
    Xs = (Xf[:, model.keep] - model.mu[model.keep]) / model.sd[model.keep]
    return np.asarray(model.clf.predict_proba(Xs)[:, 1], dtype=float)


def rankavg_transform(
    rows: list[dict[str, Any]],
    signs: dict[str, float],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
):
    """Equal-weight average of training-ECDF percentiles (oriented)."""
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    tr_iss = tr_idx[issued[tr_idx]]
    names = list(signs.keys())
    X = feature_matrix(rows, names)
    refs = []
    for j, name in enumerate(names):
        vals = X[tr_iss, j]
        vals = vals[np.isfinite(vals)]
        refs.append(np.sort(vals))
    def transform(idx):
        out = np.zeros(len(idx), dtype=float)
        cnt = np.zeros(len(idx), dtype=float)
        for j, name in enumerate(names):
            ref = refs[j]
            col = X[idx, j]
            if len(ref) == 0:
                continue
            pc = np.searchsorted(ref, col, side="right") / float(len(ref))
            out += signs[name] * pc
            cnt += 1.0
        out = out / np.maximum(cnt, 1.0)
        return out
    return transform(tr_idx), transform(te_idx)


def outer_splits(rows: list[dict[str, Any]], mode: str):
    n = len(rows)
    seeds = np.asarray([int(r["seed"]) for r in rows], dtype=int)
    windows = np.asarray([int(r["va_index"]) for r in rows], dtype=int)
    groups = seeds if mode == "loso" else windows
    n_groups = len(set(groups.tolist()))
    n_splits = min(5, max(2, n_groups))
    gkf = GroupKFold(n_splits=n_splits)
    splits = []
    # sklearn GroupKFold ignores y ordering; provide dummy y.
    dummy = np.zeros(n, dtype=int)
    for tr, te in gkf.split(np.zeros((n, 1)), dummy, groups):
        splits.append((np.asarray(tr, int), np.asarray(te, int)))
    return splits


def inner_splits_for(rows: list[dict[str, Any]], tr: np.ndarray, mode: str):
    seeds = np.asarray([int(r["seed"]) for r in rows], dtype=int)
    windows = np.asarray([int(r["va_index"]) for r in rows], dtype=int)
    groups = seeds[tr] if mode == "loso" else windows[tr]
    n_groups = len(set(groups.tolist()))
    if n_groups < 2:
        return [(np.arange(len(tr)), np.arange(len(tr)))]
    n_splits = min(4, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(len(tr), dtype=int)
    splits = []
    for itr, ite in gkf.split(np.zeros((len(tr), 1)), dummy, groups):
        splits.append((np.asarray(itr, int), np.asarray(ite, int)))
    return splits


def fit_isotonic_apply(
    inner_scores: np.ndarray,
    inner_issued: np.ndarray,
    inner_y: np.ndarray,
    outer_scores: np.ndarray,
    outer_issued: np.ndarray,
) -> np.ndarray:
    """Fit isotonic on inner issued scores; map outer issued score."""
    out = np.full(len(outer_scores), -np.inf, dtype=float)
    mask = inner_issued & np.isfinite(inner_scores)
    if not mask.any():
        p = np.full(len(outer_scores), 0.0, dtype=float)
    else:
        xs = inner_scores[mask]
        ys = inner_y[mask].astype(float)
        if len(np.unique(ys)) < 2:
            p = np.full(len(outer_scores), float(ys.mean()), dtype=float)
        else:
            iso = IsotonicRegression(
                out_of_bounds="clip", y_min=0.0, y_max=1.0
            )
            iso.fit(xs, ys)
            oi = outer_issued & np.isfinite(outer_scores)
            p = np.full(len(outer_scores), 0.0, dtype=float)
            if oi.any():
                p[oi] = np.asarray(
                    iso.predict(np.clip(outer_scores[oi], xs.min(), xs.max()))
                    if xs.min() <= xs.max() else np.full(oi.sum(), ys.mean()),
                    dtype=float,
                )
            p = np.clip(p, 1e-6, 1.0 - 1e-6)
    oi = outer_issued & np.isfinite(outer_scores)
    out[oi] = p[oi]
    return out


def compute_emp_tau25(inner_scores: np.ndarray, inner_issued: np.ndarray,
                      n_total_inner: int) -> float:
    """Threshold selecting ~25% of all inner training cards (label-free)."""
    issued_scores = np.sort(inner_scores[inner_issued & np.isfinite(inner_scores)])[::-1]
    if len(issued_scores) == 0:
        return float("inf")
    k_target = int(math.ceil(0.25 * n_total_inner))
    if k_target <= 0:
        return float("inf")
    if k_target >= len(issued_scores):
        return float("-inf")
    return float(issued_scores[k_target - 1])


def choose_nested_q(
    inner_scores: np.ndarray,
    inner_issued: np.ndarray,
    inner_y: np.ndarray,
    inner_batches: np.ndarray,
) -> dict[str, Any]:
    best_q = None
    best_key = None
    best_metrics = None
    m = len(inner_scores)
    for q in Q_GRID:
        sel = np.zeros(m, dtype=bool)
        for b in sorted(set(inner_batches.tolist())):
            idx = np.where(inner_batches == b)[0]
            cand = idx[inner_issued[idx]]
            if len(cand) == 0:
                continue
            k = int(math.ceil(q * len(idx)))
            k = min(k, len(cand))
            order = cand[np.argsort(-inner_scores[cand], kind="stable")]
            sel[order[:k]] = True
        ksel = int(sel.sum())
        hits = int((sel & inner_y.astype(bool)).sum())
        prec = (hits / ksel) if ksel > 0 else None
        if ksel > 0 and prec is not None and prec >= MIN_PRECISION - 1e-12:
            key = (ksel, prec, q)
            if best_key is None or key > best_key:
                best_key = key
                best_q = float(q)
                best_metrics = {
                    "q": float(q),
                    "selected": ksel,
                    "hits": hits,
                    "precision": float(prec),
                    "coverage": float(ksel / m),
                }
    if best_q is None:
        return {
            "q": 0.25, "fallback": True, "inner": None,
        }
    return {"q": float(best_q), "fallback": False, "inner": best_metrics}


def select_top_k(score: np.ndarray, issued: np.ndarray, k: int) -> np.ndarray:
    sel = np.zeros(len(score), dtype=bool)
    cand = np.where(issued & np.isfinite(score))[0]
    if len(cand) == 0 or k <= 0:
        return sel
    order = cand[np.argsort(-score[cand], kind="stable")]
    sel[order[: min(k, len(order))]] = True
    return sel


def select_top25_seed(
    score: np.ndarray, issued: np.ndarray, seeds: np.ndarray
) -> np.ndarray:
    sel = np.zeros(len(score), dtype=bool)
    for s in sorted(set(seeds.tolist())):
        idx = np.where(seeds == s)[0]
        k = int(math.ceil(0.25 * len(idx)))
        cand = idx[issued[idx] & np.isfinite(score[idx])]
        if len(cand) == 0:
            continue
        order = cand[np.argsort(-score[cand], kind="stable")]
        sel[order[: min(k, len(order))]] = True
    return sel


def topup_selection(
    mask: np.ndarray, score: np.ndarray, issued: np.ndarray, k_min: int
) -> np.ndarray:
    sel = mask & issued
    n_sel = int(sel.sum())
    if n_sel >= k_min:
        return sel
    remaining = np.where(issued & ~sel & np.isfinite(score))[0]
    if len(remaining) == 0:
        return sel
    order = remaining[np.argsort(-score[remaining], kind="stable")]
    need = min(k_min - n_sel, len(order))
    sel[order[:need]] = True
    return sel


def selection_metrics(
    sel: np.ndarray,
    rows: list[dict[str, Any]],
    label: str = "L3",
) -> dict[str, Any]:
    n = len(rows)
    sel = np.asarray(sel, dtype=bool)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    y = np.asarray([int(r["labels"][label]) for r in rows], dtype=int)
    y4 = np.asarray([int(r["labels"]["L4"]) for r in rows], dtype=int)
    k = int(sel.sum())
    hits = int((sel & y.astype(bool)).sum())
    hits4 = int((sel & y4.astype(bool)).sum())
    prec = hits / k if k > 0 else None
    prec4 = hits4 / k if k > 0 else None
    seeds = np.asarray([int(r["seed"]) for r in rows], dtype=int)
    per_seed_prec = []
    for s in sorted(set(seeds.tolist())):
        si = seeds == s
        kk = int((sel & si).sum())
        hh = int((sel & si & y.astype(bool)).sum())
        if kk > 0:
            per_seed_prec.append(hh / kk)
    classes = np.asarray([int(r["true_class"]) for r in rows], dtype=int)
    hits_by_class = {}
    selected_by_class = {}
    for c in sorted(set(classes.tolist())):
        ci = classes == c
        selected_by_class[str(c)] = int((sel & ci).sum())
        hits_by_class[str(c)] = int((sel & ci & y.astype(bool)).sum())
    return {
        "selected": k,
        "coverage": float(k / n) if n else None,
        "L3_hits": hits,
        "L3_precision": float(prec) if prec is not None else None,
        "L3_wilson_95": _wilson(hits, k) if k > 0 else None,
        "L4_hits": hits4,
        "L4_precision": float(prec4) if prec4 is not None else None,
        "L4_wilson_95": _wilson(hits4, k) if k > 0 else None,
        "pass_L3": bool(
            k > 0
            and prec is not None
            and prec >= MIN_PRECISION - 1e-12
            and (k / n) >= MIN_COVERAGE - 1e-12
        ),
        "pass_L4": bool(
            k > 0
            and prec4 is not None
            and prec4 >= MIN_PRECISION - 1e-12
            and (k / n) >= MIN_COVERAGE - 1e-12
        ),
        "unissued_selected": int((sel & ~issued).sum()),
        "n_seeds_prec_ge_0.80": int(
            sum(1 for p in per_seed_prec if p >= MIN_PRECISION - 1e-12)
        ),
        "per_seed_precision_mean": (
            float(np.mean(per_seed_prec)) if per_seed_prec else None
        ),
        "hits_by_true_class": hits_by_class,
        "selected_by_true_class": selected_by_class,
    }


def ranking_metrics(
    score: np.ndarray, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    y3 = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
    y4 = np.asarray([int(r["labels"]["L4"]) for r in rows], int)
    mask = issued & np.isfinite(score)
    s = score[mask]
    out = {}
    for tag, y in (("L3", y3), ("L4", y4)):
        yy = y[mask]
        if len(yy) > 1 and len(set(yy.tolist())) == 2 and len(set(s.tolist())) > 1:
            out[f"auc_among_issued_{tag}"] = float(roc_auc_score(yy, s))
            out[f"ap_among_issued_{tag}"] = float(
                average_precision_score(yy, s)
            )
        else:
            out[f"auc_among_issued_{tag}"] = None
            out[f"ap_among_issued_{tag}"] = None
    out["n_issued_scored"] = int(mask.sum())
    return out


def eval_score_mode(
    rows: list[dict[str, Any]],
    spec: dict[str, Any],
    mode: str,
    label: str = "L3",
) -> dict[str, Any]:
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    y_all = {
        lab: np.asarray([int(r["labels"][lab]) for r in rows], int)
        for lab in ("L3", "L4")
    }
    seeds = np.asarray([int(r["seed"]) for r in rows], int)
    splits = outer_splits(rows, mode)
    outer_raw = np.full(n, -np.inf, dtype=float)
    iso_score = np.full(n, -np.inf, dtype=float)
    sel_emp = np.zeros(n, dtype=bool)
    sel_nested = np.zeros(n, dtype=bool)
    fold_infos = []
    kind = spec["kind"]
    formula_all = None
    if kind == "formula":
        formula_all = formula_score_array(
            rows, spec["feature"], spec["sign"]
        )
    for fi, (tr, te) in enumerate(splits):
        inner_splits = inner_splits_for(rows, tr, mode)
        inner_batches = np.zeros(len(tr), dtype=int)
        for bi, (itr, ite) in enumerate(inner_splits):
            inner_batches[ite] = bi
        if kind == "formula":
            outer_raw[te] = formula_all[te]
            inner_oof = formula_all[tr]
        elif kind == "rankavg":
            s_tr, s_te = rankavg_transform(
                rows, spec["signs"], tr, te
            )
            outer_raw[te] = np.where(
                issued[te] & np.isfinite(s_te), s_te, -np.inf
            )
            inner_oof = np.where(
                issued[tr] & np.isfinite(s_tr), s_tr, -np.inf
            )
        elif kind == "logistic":
            inner_oof = np.full(len(tr), -np.inf, dtype=float)
            for itr, ite in inner_splits:
                tr_idx = tr[itr]
                te_idx = tr[ite]
                model_in = fit_logistic(
                    [rows[i] for i in tr_idx], spec["features"], label, spec["C"]
                )
                pred_in = predict_logistic(
                    model_in, [rows[i] for i in te_idx]
                )
                inner_oof[ite] = np.where(
                    issued[te_idx] & np.isfinite(pred_in), pred_in, -np.inf
                )
            model_out = fit_logistic(
                [rows[i] for i in tr], spec["features"], label, spec["C"]
            )
            pred_out = predict_logistic(
                model_out, [rows[i] for i in te]
            )
            outer_raw[te] = np.where(
                issued[te] & np.isfinite(pred_out), pred_out, -np.inf
            )
        else:
            raise ValueError(kind)
        # inner labels (only used for calibration on outer-train)
        y_tr = y_all[label][tr]
        issued_tr = issued[tr]
        # Isotonic calibrated outer scores
        p_te = fit_isotonic_apply(
            inner_oof, issued_tr, y_tr, outer_raw[te], issued[te]
        )
        iso_score[te] = p_te
        # Empirical 25% threshold from inner OOF
        tau = compute_emp_tau25(inner_oof, issued_tr, len(tr))
        sel_emp_te = (
            issued[te]
            & np.isfinite(outer_raw[te])
            & (outer_raw[te] >= tau - 1e-12)
            if np.isfinite(tau)
            else (issued[te] & (tau == float("-inf")))
        )
        if tau == float("inf"):
            sel_emp_te = np.zeros(len(te), dtype=bool)
        sel_emp[te] = sel_emp_te
        # Nested precision q chosen on inner OOF only
        nq = choose_nested_q(inner_oof, issued_tr, y_tr, inner_batches)
        q = nq["q"]
        k_out = int(math.ceil(q * len(te)))
        cand = te[issued[te] & np.isfinite(outer_raw[te])]
        if len(cand) > 0 and k_out > 0:
            order = cand[np.argsort(-outer_raw[cand], kind="stable")]
            sel_nested[order[: min(k_out, len(order))]] = True
        fold_infos.append({
            "fold": fi,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "n_train_issued": int(issued[tr].sum()),
            "n_train_positive": int(y_all[label][tr][issued[tr]].sum()),
            "test_seeds": sorted(set(int(x) for x in seeds[te].tolist())),
            "test_windows": sorted(
                set(int(rows[i]["va_index"]) for i in te)
            ),
            "n_test_windows": len(set(int(rows[i]["va_index"]) for i in te)),
            "train_test_window_overlap": len(
                set(int(rows[i]["va_index"]) for i in tr)
                & set(int(rows[i]["va_index"]) for i in te)
            ),
            "emp_tau25": float(tau) if np.isfinite(tau) else (
                "inf" if tau == float("inf") else "-inf"
            ),
            "emp_selected_outer_fold": int(sel_emp_te.sum()),
            "nested_q": float(q),
            "nested_fallback": bool(nq["fallback"]),
            "nested_inner": nq.get("inner"),
            "nested_selected_outer_fold": int(
                (sel_nested[te]).sum()
            ),
        })

    # selections / masks
    masks = {}
    masks["top25_pooled"] = select_top_k(
        outer_raw, issued, int(math.ceil(0.25 * n))
    )
    masks["top25_seed"] = select_top25_seed(outer_raw, issued, seeds)
    masks["iso_tau05_raw"] = (
        issued & np.isfinite(iso_score) & (iso_score >= 0.5 - 1e-12)
    )
    masks["iso_tau05_topup"] = topup_selection(
        masks["iso_tau05_raw"], iso_score, issued,
        int(math.ceil(0.25 * n)),
    )
    masks["empq25_topup"] = topup_selection(
        sel_emp, outer_raw, issued, int(math.ceil(0.25 * n))
    )
    masks["nested_prec_q"] = sel_nested & issued

    policy_metrics = {
        p: selection_metrics(masks[p], rows, label)
        for p in POLICY_NAMES
    }
    rank_raw = ranking_metrics(outer_raw, rows)
    rank_iso = ranking_metrics(iso_score, rows)
    return {
        "policy_metrics": policy_metrics,
        "ranking_raw": rank_raw,
        "ranking_iso": rank_iso,
        "folds": fold_infos,
        "selected_counts": {
            p: int(masks[p].sum()) for p in POLICY_NAMES
        },
    }


def build_score_specs() -> list[dict[str, Any]]:
    specs = []
    for name, (feat, sign) in FORMULA_SINGLE.items():
        specs.append({
            "name": name, "kind": "formula", "feature": feat,
            "sign": sign, "family": "formula",
        })
    specs.append({
        "name": "SC12_C0.03", "kind": "logistic", "features": SC_CORE,
        "C": 0.03, "family": "logistic_simple",
    })
    specs.append({
        "name": "SC12_C0.3", "kind": "logistic", "features": SC_CORE,
        "C": 0.3, "family": "logistic_simple",
    })
    specs.append({
        "name": "SC6_C0.03", "kind": "logistic", "features": SC6,
        "C": 0.03, "family": "logistic_simple",
    })
    specs.append({
        "name": "SC4_C0.03", "kind": "logistic", "features": SC4,
        "C": 0.03, "family": "logistic_simple",
    })
    specs.append({
        "name": "SC4_after_C0.03", "kind": "logistic", "features": SC4_AFTER,
        "C": 0.03, "family": "logistic_simple",
    })
    all_ind = None
    # Populated in main from first block feature keys (56 independent).
    return specs


def add_full_and_special_specs(specs, all_independent_features):
    specs.append({
        "name": "SCfull_C0.01", "kind": "logistic",
        "features": list(all_independent_features), "C": 0.01,
        "family": "logistic_wide",
    })
    specs.append({
        "name": "SCfull_C0.1", "kind": "logistic",
        "features": list(all_independent_features), "C": 0.1,
        "family": "logistic_wide",
    })
    specs.append({
        "name": "W_plus_SC4_C0.03", "kind": "logistic",
        "features": ["W"] + SC4, "C": 0.03,
        "family": "circular_diagnostic",
    })
    specs.append({
        "name": "GateComponents_C0.03", "kind": "logistic",
        "features": W_COMPONENTS, "C": 0.03,
        "family": "circular_diagnostic",
    })
    specs.append({
        "name": "SC6_rankavg", "kind": "rankavg",
        "signs": dict(SC6_RANKAVG_SIGNS), "family": "rank_based",
    })
    return specs


def block_summary(block: dict[str, Any]) -> dict[str, Any]:
    payload = block["payload"]
    rows = payload["rows"]
    issued = sum(1 for r in rows if r["labels"]["issued"])
    l3 = sum(1 for r in rows if r["labels"]["L3"])
    l4 = sum(1 for r in rows if r["labels"]["L4"])
    l5 = sum(1 for r in rows if r["labels"]["L5"])
    wins = sorted(set(int(r["va_index"]) for r in rows))
    seeds = sorted(set(int(r["seed"]) for r in rows))
    per_seed = {}
    for s in seeds:
        sr = [r for r in rows if int(r["seed"]) == s]
        per_seed[str(s)] = {
            "n": len(sr),
            "issued": sum(1 for r in sr if r["labels"]["issued"]),
            "L3": sum(1 for r in sr if r["labels"]["L3"]),
            "L4": sum(1 for r in sr if r["labels"]["L4"]),
            "unique_windows": len(set(int(r["va_index"]) for r in sr)),
        }
    feat_names = sorted({
        k for r in rows for k, v in r["features"].items()
        if v is not None
    })
    return {
        "block_key": block["key"],
        "source": block["source"],
        "feature_file": str(Path(block["path"]).relative_to(ROOT)),
        "dataset": payload.get("dataset"),
        "aeon_name": payload.get("aeon_name"),
        "model": payload.get("model"),
        "config_name": payload.get("config_name"),
        "candidate_selection": payload.get("candidate_selection"),
        "target_selection": payload.get("target_selection"),
        "T": payload.get("T"),
        "C": payload.get("C"),
        "n_train_official": payload.get("n_train_official"),
        "n_pairs": len(rows),
        "seeds": seeds,
        "n_unique_train_windows": len(wins),
        "issued_count": issued,
        "issued_rate": issued / len(rows),
        "L3_count": l3,
        "L3_rate": l3 / len(rows),
        "L4_count": l4,
        "L4_rate": l4 / len(rows),
        "L5_count": l5,
        "eligible_L3_rate_ge_0.30": bool(l3 / len(rows) >= 0.30),
        "feasible_L3_count_ge_12": bool(l3 >= 12),
        "per_seed": per_seed,
        "n_features_nonnull": len(feat_names),
    }


def run_primary(out_dir: Path, mode_list=("loso", "window_grouped")):
    t0 = time.time()
    blocks, load_report = load_clean_blocks()
    print(f"loaded {len(blocks)} clean blocks", flush=True)
    # all independent feature names: exclude W/gate diagnostics absent from features
    # Clean feature lists: SC_full is stored per payload; intersect across blocks.
    full_sets = []
    for b in blocks.values():
        fg = b["payload"].get("feature_groups", {})
        names = fg.get("SC_full") or fg.get("independent_full") or []
        names = [n for n in names if n not in W_COMPONENTS and n != "W"]
        full_sets.append(set(names))
    common_full = sorted(set.intersection(*full_sets)) if full_sets else []
    specs = build_score_specs()
    specs = add_full_and_special_specs(specs, common_full)
    specs_by_name = {s["name"]: s for s in specs}
    print(f"specs: {len(specs)}; independent features: {len(common_full)}", flush=True)

    report: dict[str, Any] = {
        "protocol": "artifacts/selective_policy_improvement_2026_12_20/protocol.md",
        "official_test_arrays_read": False,
        "no_aeon_import_or_test_loader": True,
        "modes": list(mode_list),
        "primary_clean_blocks": len(blocks),
        "load_report": load_report,
        "score_specs": specs,
        "thresholds": {
            "min_precision": MIN_PRECISION,
            "min_coverage": MIN_COVERAGE,
            "k_min_coverage_60": 15,
        },
        "blocks": {k: block_summary(v) for k, v in blocks.items()},
        "results": {},
        "runtime_seconds": None,
    }
    for bi, (bkey, block) in enumerate(sorted(blocks.items())):
        rows = block["payload"]["rows"]
        report["results"][bkey] = {}
        for mode in mode_list:
            report["results"][bkey][mode] = {}
            for spec in specs:
                sname = spec["name"]
                try:
                    res = eval_score_mode(rows, spec, mode)
                except Exception as e:
                    print(f"ERROR {bkey} {mode} {sname}: {e}", flush=True)
                    raise
                report["results"][bkey][mode][sname] = res
        if (bi + 1) % 5 == 0 or bi + 1 == len(blocks):
            print(f"done {bi+1}/{len(blocks)} blocks ({time.time()-t0:.1f}s)",
                  flush=True)
    report["runtime_seconds"] = time.time() - t0
    report_path = out_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(f"wrote {report_path} ({report_path.stat().st_size} bytes)", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--old", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.old:
        raise SystemExit("old sensitivity handled by analyze_old.py")
    run_primary(out_dir)


if __name__ == "__main__":
    main()
