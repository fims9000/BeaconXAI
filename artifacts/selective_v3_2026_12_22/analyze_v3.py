#!/usr/bin/env python3
"""Selective confidence policy v3 — focused pre-specified evaluation.

Reads ONLY saved official-TRAIN feature JSON artifacts under
artifacts/next_clean_candidate_2026_12_19/features and
artifacts/replication_candidate_2026_12_19/features. Never imports aeon and
never requests/loads official TEST rows. New files are written only under
artifacts/selective_v3_2026_12_22/. No existing repository file is modified.

Produces:
  feature_diagnostics.json     within-block feature signal diagnostics
  report.json                  full per-block/aggregate results + LODO
  per_block_pass_table.csv     flat per-block pass table
  logs/run.log                 concise run log
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEXT_DIR = ROOT / "artifacts/next_clean_candidate_2026_12_19/features"
REP_DIR = ROOT / "artifacts/replication_candidate_2026_12_19/features"

MIN_PRECISION = 0.80
MIN_COVERAGE = 0.25
L3_ELIGIBLE_RATE = 0.30

T_FEATURES = [
    "selected_min_target_margin_working",
    "margin_top1_top2_after",
    "p_target_after",
    "cand_margin_std",
    "dist_work_ratio_target_pool",
]
SC6_FEATURES = [
    "p_target_after",
    "margin_top1_top2_after",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
]
SC6_SIGNS = [1, 1, -1, 1, 1, 1]

SCORE_SPECS: list[dict[str, Any]] = [
    {
        "name": "H1_rankavg_W_disttp",
        "family": "new_hypothesis",
        "kind": "rankavg",
        "features": ["W", "dist_work_ratio_target_pool"],
        "signs": [1, 1],
        "note": "Primary hypothesis: W (specificity proxy) + distance ratio to target pool.",
    },
    {
        "name": "H2_rankavg_disttp_donor",
        "family": "new_hypothesis",
        "kind": "rankavg",
        "features": ["dist_work_ratio_target_pool", "donor_p_target_work_mean"],
        "signs": [1, 1],
        "note": "Gate-free distance + donor probability blend.",
    },
    {
        "name": "H3_rankavg_disttp_selmax_ptbefore",
        "family": "new_hypothesis",
        "kind": "rankavg",
        "features": [
            "dist_work_ratio_target_pool",
            "selected_margin_is_cand_max",
            "p_target_before",
        ],
        "signs": [1, -1, -1],
        "note": "Gate-free distance + selected-margin indicator + pre-edit target prob.",
    },
    {
        "name": "H4_decomp_T_W",
        "family": "new_hypothesis",
        "kind": "decomp_T_W",
        "features": T_FEATURES,
        "C": 0.1,
        "note": "In-fold logistic P(transport_pass) on 5 working features + rank(W).",
    },
    {
        "name": "H5_rankavg_W_disttp_gapmax",
        "family": "new_hypothesis",
        "kind": "rankavg",
        "features": [
            "W",
            "dist_work_ratio_target_pool",
            "cand_margin_sel_gap_max",
        ],
        "signs": [1, 1, 1],
        "note": "Three-feature W + distance + candidate-margin gap blend.",
    },
    {
        "name": "SC6_rankavg",
        "family": "comparator",
        "kind": "rankavg",
        "features": SC6_FEATURES,
        "signs": SC6_SIGNS,
        "note": "Prior best simple pre-specified score (selective_policy_improvement_2026_12_20).",
    },
    {
        "name": "W_single",
        "family": "comparator",
        "kind": "formula",
        "feature": "W",
        "sign": 1,
        "note": "Existing working confidence baseline (specificity proxy).",
    },
    {
        "name": "disttp_single",
        "family": "comparator",
        "kind": "formula",
        "feature": "dist_work_ratio_target_pool",
        "sign": 1,
        "note": "Best single gate-free L3 feature from diagnostics.",
    },
    {
        "name": "donor_single",
        "family": "comparator",
        "kind": "formula",
        "feature": "donor_p_target_work_mean",
        "sign": 1,
        "note": "Single donor probability feature.",
    },
]

POLICY_NAMES = [
    "top25_pooled",
    "top25_seed",
    "empq25_topup",
    "iso_tau05_topup",
    "top30_pooled",
    "top35_pooled",
]

LODO_SCORES = [
    "H1_rankavg_W_disttp",
    "H2_rankavg_disttp_donor",
    "H3_rankavg_disttp_selmax_ptbefore",
    "H4_decomp_T_W",
    "H5_rankavg_W_disttp_gapmax",
    "SC6_rankavg",
]


# ---------------------------------------------------------------------------
# Basic helpers


def _f(x: Any) -> float:
    if x is None:
        return math.nan
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def get_feature(row: dict[str, Any], name: str) -> float:
    if name == "W":
        return _f(row.get("baseline_W"))
    fd = row.get("features") or {}
    return _f(fd.get(name))


def feature_matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.asarray(
        [[get_feature(r, name) for name in names] for r in rows],
        dtype=float,
    )


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> dict[str, float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return {
        "low": float(max(0.0, center - half)),
        "high": float(min(1.0, center + half)),
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Loading (strictly saved TRAIN-only clean blocks)


def load_clean_blocks() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    by_tag: dict[str, dict[str, dict[str, Any]]] = {"next": {}, "rep": {}}
    files_read: list[dict[str, Any]] = []
    for tag, d in (("next", NEXT_DIR), ("rep", REP_DIR)):
        for fp in sorted(d.glob("*.json")):
            payload = json.loads(fp.read_text())
            if payload.get("official_test_arrays_read") is not False:
                raise RuntimeError(f"unexpected official_test_arrays_read in {fp}")
            if payload.get("loader_rejects_non_train") is not True:
                raise RuntimeError(f"missing loader_rejects_non_train in {fp}")
            key = payload["block_key"]
            by_tag[tag][key] = {"payload": payload, "path": str(fp)}
            files_read.append({
                "path": str(fp),
                "sha256": sha256(fp),
                "block_key": key,
                "source": tag,
                "official_test_arrays_read": payload.get("official_test_arrays_read"),
            })
    duplicates = sorted(set(by_tag["next"]) & set(by_tag["rep"]))
    dup_report = []
    for key in duplicates:
        a = by_tag["next"][key]["payload"]
        b = by_tag["rep"][key]["payload"]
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
        dup_report.append({
            "block_key": key,
            "n_rows_next": len(a["rows"]),
            "n_rows_rep": len(b["rows"]),
            "identical_rows_on_key_fields": (len(a["rows"]) == len(b["rows"]) and not diffs),
            "n_diffs": len(diffs),
        })
    blocks: dict[str, dict[str, Any]] = {}
    for tag in ("next", "rep"):
        for key, entry in by_tag[tag].items():
            if key in blocks:
                continue
            payload = entry["payload"]
            if payload.get("target_selection") != "working":
                continue
            if payload.get("candidate_selection") != "length_balanced":
                continue
            blocks[key] = {
                "key": key,
                "source": tag,
                "path": entry["path"],
                "payload": payload,
            }
    return blocks, {
        "n_next_files": len(by_tag["next"]),
        "n_rep_files": len(by_tag["rep"]),
        "n_duplicate_keys": len(duplicates),
        "duplicates": dup_report,
        "n_unique_clean_blocks": len(blocks),
        "official_test_arrays_read": False,
        "files_read": files_read,
    }


# ---------------------------------------------------------------------------
# Cross-fitting splits and metrics


def outer_splits(rows: list[dict[str, Any]], mode: str):
    n = len(rows)
    seeds = np.asarray([int(r["seed"]) for r in rows], dtype=int)
    windows = np.asarray([int(r["va_index"]) for r in rows], dtype=int)
    groups = seeds if mode == "loso" else windows
    n_groups = len(set(groups.tolist()))
    n_splits = min(5, max(2, n_groups))
    dummy = np.zeros(n, dtype=int)
    splits = []
    for tr, te in GroupKFold(n_splits=n_splits).split(
        np.zeros((n, 1)), dummy, groups
    ):
        splits.append((np.asarray(tr, int), np.asarray(te, int)))
    return splits


def inner_local_splits(sub_rows: list[dict[str, Any]], mode: str):
    n = len(sub_rows)
    seeds = np.asarray([int(r["seed"]) for r in sub_rows], dtype=int)
    windows = np.asarray([int(r["va_index"]) for r in sub_rows], dtype=int)
    groups = seeds if mode == "loso" else windows
    n_groups = len(set(groups.tolist()))
    n_splits = min(4, max(2, n_groups))
    dummy = np.zeros(n, dtype=int)
    splits = []
    for tr, te in GroupKFold(n_splits=n_splits).split(
        np.zeros((n, 1)), dummy, groups
    ):
        splits.append((np.asarray(tr, int), np.asarray(te, int)))
    return splits


def ecdf_percentile(ref_vals: np.ndarray, vals: np.ndarray) -> np.ndarray:
    ref = np.sort(ref_vals[np.isfinite(ref_vals)])
    if len(ref) == 0:
        return np.zeros(len(vals), dtype=float)
    med = float(np.median(ref))
    v = np.where(np.isfinite(vals), vals, med)
    return np.searchsorted(ref, v, side="right") / float(len(ref))


def average_rank01(x: np.ndarray) -> np.ndarray:
    """Tie-aware average ranks normalized to [0, 1]."""
    n = len(x)
    if n <= 1:
        return np.zeros(n, dtype=float)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0
        i = j
    return ranks / float(n - 1)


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
        sel[order[: min(k, len(cand))]] = True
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
    sel: np.ndarray, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    n = len(rows)
    sel = np.asarray(sel, dtype=bool)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    y3 = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
    y4 = np.asarray([int(r["labels"]["L4"]) for r in rows], int)
    k = int(sel.sum())
    hits = int((sel & (y3 > 0)).sum())
    hits4 = int((sel & (y4 > 0)).sum())
    prec = hits / k if k > 0 else None
    prec4 = hits4 / k if k > 0 else None
    seeds = np.asarray([int(r["seed"]) for r in rows], int)
    per_seed_prec = []
    for s in sorted(set(seeds.tolist())):
        si = seeds == s
        kk = int((sel & si).sum())
        hh = int((sel & si & (y3 > 0)).sum())
        if kk > 0:
            per_seed_prec.append(hh / kk)
    classes = np.asarray([int(r["true_class"]) for r in rows], int)
    hits_by_class = {}
    selected_by_class = {}
    for c in sorted(set(classes.tolist())):
        ci = classes == c
        selected_by_class[str(c)] = int((sel & ci).sum())
        hits_by_class[str(c)] = int((sel & ci & (y3 > 0)).sum())
    return {
        "selected": k,
        "coverage": float(k / n) if n else None,
        "unissued_selected": int((sel & ~issued).sum()),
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
        "n_seeds_prec_ge_0.80": int(
            sum(1 for p in per_seed_prec if p >= MIN_PRECISION - 1e-12)
        ),
        "per_seed_precision_mean": (
            float(np.mean(per_seed_prec)) if per_seed_prec else None
        ),
        "hits_by_true_class": hits_by_class,
        "selected_by_true_class": selected_by_class,
    }


# ---------------------------------------------------------------------------
# Score functions


class TransportLogistic:
    def __init__(self, names, med, mu, sd, keep, clf, constant):
        self.names = names
        self.med = med
        self.mu = mu
        self.sd = sd
        self.keep = keep
        self.clf = clf
        self.constant = constant


def fit_transport_logistic(
    rows: list[dict[str, Any]],
    tr_idx: np.ndarray,
    names: list[str],
    C: float,
) -> TransportLogistic:
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    tr = tr_idx[issued[tr_idx]]
    X = feature_matrix(rows, names)
    y = np.asarray(
        [
            int(r["gates"]["transport_pass"]) if r["labels"]["issued"] else 0
            for r in rows
        ],
        dtype=int,
    )
    if len(tr) == 0:
        return TransportLogistic(
            names, np.zeros(len(names)), np.zeros(len(names)),
            np.ones(len(names)), np.zeros(len(names), bool), None, 0.5,
        )
    Xtr = X[tr]
    ytr = y[tr]
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med[None, :])
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    keep = sd > 1e-8
    if (not keep.any()) or len(set(ytr.tolist())) < 2:
        return TransportLogistic(
            names, med, mu, sd, keep, None,
            float(np.clip(ytr.mean() if len(ytr) else 0.5, 0.01, 0.99)),
        )
    clf = LogisticRegression(
        C=float(C), max_iter=2000, solver="lbfgs", random_state=0
    )
    clf.fit((Xtr[:, keep] - mu[keep]) / sd[keep], ytr)
    return TransportLogistic(names, med, mu, sd, keep, clf, None)


def predict_transport(model: TransportLogistic, rows: list[dict[str, Any]]):
    if model.clf is None:
        return np.full(len(rows), float(model.constant), dtype=float)
    X = feature_matrix(rows, model.names)
    Xf = np.where(np.isfinite(X), X, model.med[None, :])
    Xs = (Xf[:, model.keep] - model.mu[model.keep]) / model.sd[model.keep]
    return np.asarray(model.clf.predict_proba(Xs)[:, 1], dtype=float)


def score_block(
    rows: list[dict[str, Any]],
    tr_idx: np.ndarray,
    spec: dict[str, Any],
) -> np.ndarray:
    """Return score for every row in `rows`, fit on issued rows of tr_idx only."""
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    tr_iss = tr_idx[issued[tr_idx]]
    kind = spec["kind"]
    if kind == "formula":
        return np.asarray(
            [spec["sign"] * get_feature(r, spec["feature"]) for r in rows],
            dtype=float,
        )
    if kind == "rankavg":
        names = spec["features"]
        signs = spec["signs"]
        X = feature_matrix(rows, names)
        out = np.zeros(n, dtype=float)
        for j, name in enumerate(names):
            ref = X[tr_iss, j]
            pc = ecdf_percentile(ref, X[:, j])
            out += pc if signs[j] > 0 else (1.0 - pc)
        return out / float(len(names))
    if kind == "decomp_T_W":
        model = fit_transport_logistic(rows, tr_idx, spec["features"], spec["C"])
        pt = predict_transport(model, rows)
        W = np.asarray([get_feature(r, "W") for r in rows], dtype=float)
        return average_rank01(pt) + average_rank01(W)
    raise ValueError(kind)


def rank_lodo_score(
    target_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    spec: dict[str, Any],
) -> np.ndarray:
    """LODO score: ECDF refs / logistic fit from other datasets only."""
    kind = spec["kind"]
    train_issued_rows = [r for r in train_rows if r["labels"]["issued"]]
    if kind == "rankavg":
        names = spec["features"]
        signs = spec["signs"]
        X_tar = feature_matrix(target_rows, names)
        X_tr = feature_matrix(train_issued_rows, names)
        out = np.zeros(len(target_rows), dtype=float)
        for j in range(len(names)):
            pc = ecdf_percentile(X_tr[:, j], X_tar[:, j])
            out += pc if signs[j] > 0 else (1.0 - pc)
        return out / float(len(names))
    if kind == "decomp_T_W":
        issued_tr = np.asarray(
            [bool(r["labels"]["issued"]) for r in train_rows], bool
        )
        tr_idx = np.where(issued_tr)[0]
        model = fit_transport_logistic(
            train_rows, tr_idx, spec["features"], spec["C"]
        )
        pt = predict_transport(model, target_rows)
        W = np.asarray([get_feature(r, "W") for r in target_rows], dtype=float)
        return average_rank01(pt) + average_rank01(W)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Full evaluation per score / mode


def inner_oof_scores(
    rows: list[dict[str, Any]],
    tr_idx: np.ndarray,
    mode: str,
    spec: dict[str, Any],
) -> np.ndarray:
    """Honest inner-OOF scores on outer-train rows only (length len(rows))."""
    n = len(rows)
    out = np.full(n, np.nan, dtype=float)
    sub_rows = [rows[i] for i in tr_idx]
    for itr, ite in inner_local_splits(sub_rows, mode):
        local_scores = score_block(sub_rows, itr, spec)
        out[tr_idx[ite]] = local_scores[ite]
    return out


def eval_score_mode(
    rows: list[dict[str, Any]],
    spec: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    seeds = np.asarray([int(r["seed"]) for r in rows], int)
    y3 = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
    splits = outer_splits(rows, mode)

    outer_raw = np.full(n, -np.inf, dtype=float)
    iso_score = np.full(n, -np.inf, dtype=float)
    sel_emp = np.zeros(n, dtype=bool)
    fold_infos: list[dict[str, Any]] = []

    for fi, (tr, te) in enumerate(splits):
        # Outer-fold scores: fit transform/model on outer-train issued rows only.
        full_scores = score_block(rows, tr, spec)
        te_scores = np.where(
            issued[te] & np.isfinite(full_scores[te]), full_scores[te], -np.inf
        )
        outer_raw[te] = te_scores

        # Inner-OOF scores on outer-train rows (for calibration thresholds).
        inner_full = inner_oof_scores(rows, tr, mode, spec)
        tr_issued = issued[tr]
        inner_scores = np.where(
            tr_issued & np.isfinite(inner_full[tr]), inner_full[tr], -np.inf
        )
        y_tr = y3[tr]

        # Empirical 25% threshold from inner OOF (label-free).
        iss_scores = inner_scores[tr_issued & np.isfinite(inner_scores)]
        k_target = int(math.ceil(0.25 * len(tr)))
        if len(iss_scores) == 0:
            tau = float("inf")
        elif k_target <= 0:
            tau = float("inf")
        elif k_target >= len(iss_scores):
            tau = float("-inf")
        else:
            srt = np.sort(iss_scores)[::-1]
            tau = float(srt[k_target - 1])
        if tau == float("inf"):
            sel_emp_te = np.zeros(len(te), dtype=bool)
        elif tau == float("-inf"):
            sel_emp_te = issued[te] & np.isfinite(outer_raw[te])
        else:
            sel_emp_te = (
                issued[te]
                & np.isfinite(outer_raw[te])
                & (outer_raw[te] >= tau - 1e-12)
            )
        sel_emp[te] = sel_emp_te

        # Inner isotonic calibration on outer-train; outer probability mapping.
        mask_in = tr_issued & np.isfinite(inner_scores)
        p_te = np.full(len(te), -np.inf, dtype=float)
        if not mask_in.any():
            p_te[issued[te]] = 0.0
        else:
            xs = inner_scores[mask_in]
            ys = y_tr[mask_in].astype(float)
            if len(set(ys.tolist())) < 2:
                p_te[issued[te]] = float(ys.mean())
            else:
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                iso.fit(xs, ys)
                oi_te = issued[te] & np.isfinite(outer_raw[te])
                if oi_te.any():
                    if xs.min() <= xs.max():
                        pred = iso.predict(
                            np.clip(outer_raw[te][oi_te], xs.min(), xs.max())
                        )
                    else:
                        pred = np.full(int(oi_te.sum()), float(ys.mean()))
                    p_te[oi_te] = np.clip(np.asarray(pred, float), 1e-6, 1.0 - 1e-6)
        iso_score[te] = p_te
        fold_infos.append({
            "fold": fi,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "n_train_issued": int(tr_issued.sum()),
            "n_train_positive_L3": int(y_tr[tr_issued].sum()),
            "test_seeds": sorted({int(x) for x in seeds[te].tolist()}),
            "test_windows": sorted({int(rows[i]["va_index"]) for i in te}),
            "n_test_windows": len({int(rows[i]["va_index"]) for i in te}),
            "train_test_window_overlap": len(
                {int(rows[i]["va_index"]) for i in tr}
                & {int(rows[i]["va_index"]) for i in te}
            ),
            "emp_tau25": (
                float(tau) if np.isfinite(tau)
                else ("inf" if tau == float("inf") else "-inf")
            ),
            "emp_selected_outer_fold": int(sel_emp_te.sum()),
        })

    masks: dict[str, np.ndarray] = {}
    masks["top25_pooled"] = select_top_k(outer_raw, issued, 15)
    masks["top25_seed"] = select_top25_seed(outer_raw, issued, seeds)
    masks["empq25_topup"] = topup_selection(sel_emp, outer_raw, issued, 15)
    iso_raw = issued & np.isfinite(iso_score) & (iso_score >= 0.5 - 1e-12)
    masks["iso_tau05_topup"] = topup_selection(iso_raw, iso_score, issued, 15)
    masks["top30_pooled"] = select_top_k(outer_raw, issued, 18)
    masks["top35_pooled"] = select_top_k(outer_raw, issued, 21)

    policy_metrics = {
        p: selection_metrics(masks[p], rows) for p in POLICY_NAMES
    }
    # AUC of OOF score among issued vs L3/L4
    rank_diag = {}
    mask = issued & np.isfinite(outer_raw)
    for tag, y in (("L3", y3), ("L4", np.asarray([int(r["labels"]["L4"]) for r in rows], int))):
        yy = y[mask]
        ss = outer_raw[mask]
        if len(yy) > 1 and len(set(yy.tolist())) == 2 and len(set(ss.tolist())) > 1:
            rank_diag[f"auc_among_issued_{tag}"] = float(roc_auc_score(yy, ss))
        else:
            rank_diag[f"auc_among_issued_{tag}"] = None
    return {
        "policy_metrics": policy_metrics,
        "ranking_oof": rank_diag,
        "folds": fold_infos,
    }


# ---------------------------------------------------------------------------
# Feature diagnostics


def compute_feature_diagnostics(
    blocks: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    first = next(iter(blocks.values()))["payload"]
    base_feats = list(first["feature_groups"]["SC_full"])
    if "W" not in base_feats:
        base_feats.append("W")
    gate_names = [
        "g_spec_rank", "g_seam_work", "g_minimal", "g_noise_rank_count",
    ]
    block_keys = sorted(blocks)

    def getter(name: str):
        if name in gate_names:
            def g(r):
                wd = r.get("working_gate_diagnostics") or {}
                if name in wd:
                    return _f(wd.get(name))
                return _f((r.get("features") or {}).get(name))
            return g
        return lambda r, n=name: get_feature(r, n)

    def label_val(r: dict[str, Any], target: str) -> int | None:
        if not r["labels"]["issued"]:
            return None
        if target in ("L3", "L4"):
            return int(r["labels"][target])
        return int(r["gates"][target])

    diagnostics: dict[str, Any] = {
        "protocol": "within-block AUC among issued cards; diagnostics only",
        "n_blocks": len(block_keys),
        "features": {},
    }

    for name in base_feats + gate_names:
        g = getter(name)
        feat_entry: dict[str, Any] = {"per_block_auc": {}}
        for target in ("L3", "transport_pass", "specificity_calibrated"):
            aucs = {}
            for bk in block_keys:
                rows = blocks[bk]["payload"]["rows"]
                rows = [r for r in rows if r["labels"]["issued"]]
                y = np.asarray([label_val(r, target) for r in rows], dtype=float)
                x = np.asarray([g(r) for r in rows], dtype=float)
                ok = np.isfinite(x) & np.isfinite(y)
                x = x[ok]
                y = y[ok]
                if len(y) < 3 or len(set(y.tolist())) < 2 or len(set(x.tolist())) < 2:
                    continue
                aucs[bk] = float(roc_auc_score(y, x))
            if aucs:
                arr = np.asarray(list(aucs.values()), dtype=float)
                raw_mean = float(arr.mean())
                orient = 1 if raw_mean >= 0.5 else -1
                ori = arr if orient == 1 else 1.0 - arr
                datasets = sorted({blocks[bk]["payload"]["dataset"] for bk in aucs})
                per_ds = {}
                for ds in datasets:
                    vals = [
                        float(aucs[bk] if orient == 1 else 1.0 - aucs[bk])
                        for bk in aucs
                        if blocks[bk]["payload"]["dataset"] == ds
                    ]
                    per_ds[ds] = float(np.mean(vals))
                feat_entry[target] = {
                    "n_blocks": int(len(arr)),
                    "raw_mean_auc": raw_mean,
                    "orientation": int(orient),
                    "oriented_mean_auc": float(ori.mean()),
                    "oriented_median_auc": float(np.median(ori)),
                    "oriented_q25_auc": float(np.quantile(ori, 0.25)),
                    "oriented_min_auc": float(ori.min()),
                    "oriented_max_auc": float(ori.max()),
                    "frac_blocks_oriented_gt_0.5": float((ori > 0.5).mean()),
                    "per_dataset_oriented_mean_auc": per_ds,
                    "per_block_raw_auc": {k: float(v) for k, v in aucs.items()},
                }
        # store L3 per-block raw AUC at top level for convenience
        if "L3" in feat_entry:
            feat_entry["per_block_auc_L3_raw"] = feat_entry["L3"]["per_block_raw_auc"]
        diagnostics["features"][name] = feat_entry

    # W / gate circularity crosstabs
    rows_all = [r for bk in block_keys for r in blocks[bk]["payload"]["rows"]]
    issued_rows = [r for r in rows_all if r["labels"]["issued"]]
    crosstab = {}
    for gate_name, gate_key in (
        ("g_spec_rank", "specificity_calibrated"),
        ("g_seam_work", "seam_pass"),
        ("g_minimal", "minimal"),
    ):
        counts: dict[str, int] = {}
        for r in issued_rows:
            wd = r.get("working_gate_diagnostics") or {}
            key = f"g={int(wd.get(gate_name, 0))},gate={int(bool(r['gates'].get(gate_key)))}"
            counts[key] = counts.get(key, 0) + 1
        crosstab[gate_name] = counts
    noise_counts: dict[str, int] = {}
    for r in issued_rows:
        wd = r.get("working_gate_diagnostics") or {}
        key = f"noise={int(wd.get('g_noise_rank_count', 0))},noise_stable={int(bool(r['gates'].get('noise_stable')))}"
        noise_counts[key] = noise_counts.get(key, 0) + 1
    crosstab["g_noise_rank_count"] = noise_counts
    diagnostics["gate_crosstabs_issued"] = crosstab
    diagnostics["counts"] = {
        "n_blocks": len(block_keys),
        "n_cards": len(rows_all),
        "n_issued": len(issued_rows),
        "n_L3": int(sum(int(r["labels"]["L3"]) for r in issued_rows)),
        "n_L4": int(sum(int(r["labels"]["L4"]) for r in issued_rows)),
        "n_L5": int(sum(int(r["labels"]["L5"]) for r in issued_rows)),
        "n_eligible_L3_rate_ge_0.30": int(
            sum(
                1
                for bk in block_keys
                if sum(int(r["labels"]["L3"]) for r in blocks[bk]["payload"]["rows"]) / 60.0
                >= L3_ELIGIBLE_RATE - 1e-12
            )
        ),
    }
    return diagnostics


# ---------------------------------------------------------------------------
# Aggregation helpers


def summarize_block_rows(
    blocks: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out = {}
    for bk in sorted(blocks):
        rows = blocks[bk]["payload"]["rows"]
        p = blocks[bk]["payload"]
        n = len(rows)
        l3 = sum(int(r["labels"]["L3"]) for r in rows)
        l4 = sum(int(r["labels"]["L4"]) for r in rows)
        issued = sum(int(r["labels"]["issued"]) for r in rows)
        out[bk] = {
            "dataset": p["dataset"],
            "model": p["model"],
            "config_name": p["config_name"],
            "source": blocks[bk]["source"],
            "n_cards": n,
            "n_issued": issued,
            "n_L3": l3,
            "n_L4": l4,
            "L3_rate": float(l3 / n),
            "L4_rate": float(l4 / n),
            "eligible_L3_rate_ge_0.30": bool(l3 / n >= L3_ELIGIBLE_RATE - 1e-12),
            "feasible_12_L3": bool(l3 >= 12),
            "max_achievable_L3_precision_at_15": float(min(l3, 15) / 15.0),
        }
    return out


def aggregate_metric_list(
    per_block: dict[str, Any],
    block_meta: dict[str, Any],
    field: str = "pass_L3",
) -> dict[str, Any]:
    keys = sorted(per_block)
    pass_blocks = [bk for bk in keys if per_block[bk][field]]
    eligible_keys = [
        bk for bk in keys if block_meta[bk]["eligible_L3_rate_ge_0.30"]
    ]
    eligible_pass = [bk for bk in eligible_keys if per_block[bk][field]]
    datasets = sorted({block_meta[bk]["dataset"] for bk in pass_blocks})
    models = sorted({block_meta[bk]["model"] for bk in pass_blocks})
    configs = sorted({block_meta[bk]["config_name"] for bk in pass_blocks})
    return {
        "n_blocks": len(keys),
        "pass_count": len(pass_blocks),
        "pass_rate": float(len(pass_blocks) / len(keys)) if keys else None,
        "eligible_n": len(eligible_keys),
        "eligible_pass_count": len(eligible_pass),
        "eligible_pass_rate": (
            float(len(eligible_pass) / len(eligible_keys)) if eligible_keys else None
        ),
        "pass_blocks": pass_blocks,
        "eligible_pass_blocks": eligible_pass,
        "datasets_passed": datasets,
        "n_datasets_passed": len(datasets),
        "models_passed": models,
        "n_models_passed": len(models),
        "configs_passed": configs,
        "mean_selected": float(np.mean([per_block[bk]["selected"] for bk in keys])),
        "mean_L3_precision": float(
            np.mean([per_block[bk]["L3_precision"] for bk in keys if per_block[bk]["L3_precision"] is not None])
        ),
        "mean_L3_hits": float(np.mean([per_block[bk]["L3_hits"] for bk in keys])),
        "L4_pass_count": int(sum(1 for bk in keys if per_block[bk]["pass_L4"])),
        "L4_eligible_pass_count": int(
            sum(1 for bk in eligible_keys if per_block[bk]["pass_L4"])
        ),
    }


# ---------------------------------------------------------------------------
# Main


def main() -> int:
    t0 = time.time()
    (HERE / "logs").mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    blocks, load_report = load_clean_blocks()
    if len(blocks) != 42:
        raise RuntimeError(f"expected 42 clean blocks, got {len(blocks)}")
    log(f"loaded {len(blocks)} unique clean blocks; official_test_arrays_read=False")
    block_meta = summarize_block_rows(blocks)
    n_eligible = sum(1 for v in block_meta.values() if v["eligible_L3_rate_ge_0.30"])
    log(f"eligible blocks (L3+ rate >= 30%): {n_eligible}/42")

    # Diagnostics
    log("computing feature diagnostics ...")
    diagnostics = compute_feature_diagnostics(blocks)
    diagnostics["block_meta"] = block_meta
    (HERE / "feature_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=1)
    )
    log("wrote feature_diagnostics.json")

    # Primary LOSO / WG evaluation
    results: dict[str, Any] = {}
    for spec in SCORE_SPECS:
        name = spec["name"]
        results[name] = {"spec": spec, "modes": {}}
        for mode in ("loso", "wg"):
            per_block = {}
            per_block_folds = {}
            per_block_rank = {}
            for bk in sorted(blocks):
                rows = blocks[bk]["payload"]["rows"]
                out = eval_score_mode(rows, spec, mode)
                per_block[bk] = out["policy_metrics"]
                per_block_folds[bk] = out["folds"]
                per_block_rank[bk] = out["ranking_oof"]
            results[name]["modes"][mode] = {
                "per_block": per_block,
                "folds": per_block_folds,
                "ranking_oof": per_block_rank,
            }
        log(f"evaluated {name} in LOSO and WG")

    # Aggregates
    aggregates: dict[str, Any] = {}
    for spec in SCORE_SPECS:
        name = spec["name"]
        aggregates[name] = {"policy": {}}
        for policy in POLICY_NAMES:
            entry: dict[str, Any] = {}
            pass_sets = {}
            for mode in ("loso", "wg"):
                pb = {
                    bk: results[name]["modes"][mode]["per_block"][bk][policy]
                    for bk in sorted(blocks)
                }
                entry[mode] = aggregate_metric_list(pb, block_meta, "pass_L3")
                entry[mode]["L4"] = {
                    "pass_count": entry[mode]["L4_pass_count"],
                    "eligible_pass_count": entry[mode]["L4_eligible_pass_count"],
                    "pass_blocks": [
                        bk for bk in sorted(blocks) if pb[bk]["pass_L4"]
                    ],
                }
                pass_sets[mode] = set(entry[mode]["pass_blocks"])
            both = pass_sets["loso"] & pass_sets["wg"]
            both_l4 = set(entry["loso"]["L4"]["pass_blocks"]) & set(
                entry["wg"]["L4"]["pass_blocks"]
            )
            both_eligible = [
                bk for bk in sorted(both) if block_meta[bk]["eligible_L3_rate_ge_0.30"]
            ]
            both_eligible_l4 = [
                bk for bk in sorted(both_l4) if block_meta[bk]["eligible_L3_rate_ge_0.30"]
            ]
            entry["both_modes"] = {
                "pass_count": len(both),
                "pass_rate": float(len(both) / len(blocks)),
                "pass_blocks": sorted(both),
                "eligible_pass_count": len(both_eligible),
                "eligible_pass_rate": float(len(both_eligible) / n_eligible),
                "eligible_pass_blocks": both_eligible,
                "datasets_passed": sorted({block_meta[bk]["dataset"] for bk in both}),
                "n_datasets_passed": len({block_meta[bk]["dataset"] for bk in both}),
                "models_passed": sorted({block_meta[bk]["model"] for bk in both}),
                "n_models_passed": len({block_meta[bk]["model"] for bk in both}),
                "configs_passed": sorted({block_meta[bk]["config_name"] for bk in both}),
                "L4_pass_count": len(both_l4),
                "L4_pass_blocks": sorted(both_l4),
                "L4_eligible_pass_count": len(both_eligible_l4),
                "L4_datasets_passed": sorted({block_meta[bk]["dataset"] for bk in both_l4}),
                "L4_models_passed": sorted({block_meta[bk]["model"] for bk in both_l4}),
            }
            aggregates[name]["policy"][policy] = entry

    # LODO secondary
    log("evaluating LODO secondary ...")
    datasets = sorted({block_meta[bk]["dataset"] for bk in blocks})
    lodo: dict[str, Any] = {}
    for spec in SCORE_SPECS:
        name = spec["name"]
        if name not in LODO_SCORES:
            continue
        per_block = {}
        for bk in sorted(blocks):
            target_ds = block_meta[bk]["dataset"]
            target_rows = blocks[bk]["payload"]["rows"]
            train_rows = [
                r
                for other_bk, b in blocks.items()
                if block_meta[other_bk]["dataset"] != target_ds
                for r in b["payload"]["rows"]
            ]
            scores = rank_lodo_score(target_rows, train_rows, spec)
            issued = np.asarray(
                [bool(r["labels"]["issued"]) for r in target_rows], bool
            )
            score_masked = np.where(
                issued & np.isfinite(scores), scores, -np.inf
            )
            sel = select_top_k(score_masked, issued, 15)
            m = selection_metrics(sel, target_rows)
            per_block[bk] = m
        lodo[name] = {
            "top25_pooled": aggregate_metric_list(per_block, block_meta, "pass_L3"),
            "per_block": per_block,
        }

    # Save detailed report
    report: dict[str, Any] = {
        "protocol": "selective_v3_2026_12_22 — focused pre-specified; official TRAIN only",
        "official_test_arrays_read": False,
        "no_aeon_import_or_test_loader": True,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env": {
            "python": sys.version,
            "numpy": np.__version__,
        },
        "load_report": load_report,
        "block_meta": block_meta,
        "score_specs": SCORE_SPECS,
        "policy_names": POLICY_NAMES,
        "results": results,
        "aggregates": aggregates,
        "lodo": lodo,
        "diagnostics_summary": {
            "counts": diagnostics["counts"],
            "gate_crosstabs_issued": diagnostics["gate_crosstabs_issued"],
            "top_L3_oriented_features": sorted(
                [
                    {
                        "feature": f,
                        "orientation": d["L3"]["orientation"],
                        "oriented_mean_auc": d["L3"]["oriented_mean_auc"],
                        "frac_blocks_oriented_gt_0.5": d["L3"]["frac_blocks_oriented_gt_0.5"],
                        "per_dataset_oriented_mean_auc": d["L3"]["per_dataset_oriented_mean_auc"],
                    }
                    for f, d in diagnostics["features"].items()
                    if "L3" in d
                ],
                key=lambda z: -z["oriented_mean_auc"],
            ),
            "key_transport_specificity_auc": {
                f: {
                    "transport_pass": diagnostics["features"][f].get("transport_pass", {}).get("oriented_mean_auc"),
                    "specificity_calibrated": diagnostics["features"][f].get("specificity_calibrated", {}).get("oriented_mean_auc"),
                    "L3": diagnostics["features"][f].get("L3", {}).get("oriented_mean_auc"),
                    "transport_orientation": diagnostics["features"][f].get("transport_pass", {}).get("orientation"),
                    "specificity_orientation": diagnostics["features"][f].get("specificity_calibrated", {}).get("orientation"),
                }
                for f in [
                    "W", "dist_work_ratio_target_pool", "dist_work_max",
                    "margin_top1_top2_after", "p_target_after",
                    "selected_min_target_margin_working",
                    "donor_p_target_work_mean", "cand_margin_sel_gap_max",
                    "p_target_before", "selected_margin_is_cand_max",
                ]
                if f in diagnostics["features"]
            },
        },
        "runtime_seconds": time.time() - t0,
    }
    (HERE / "report.json").write_text(json.dumps(report, indent=1))
    log("wrote report.json")

    # Flat per-block pass table CSV
    csv_path = HERE / "per_block_pass_table.csv"
    fieldnames = [
        "score", "policy", "mode", "block_key", "dataset", "model", "config",
        "L3_total", "L4_total", "issued_total", "eligible",
        "selected", "coverage", "L3_hits", "L3_precision", "L3_wilson_low",
        "L3_wilson_high", "pass_L3", "L4_hits", "L4_precision",
        "L4_wilson_low", "L4_wilson_high", "pass_L4",
        "n_seeds_prec_ge_0.80", "per_seed_precision_mean",
        "unissued_selected", "score_auc_among_issued_L3",
    ]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for spec in SCORE_SPECS:
            name = spec["name"]
            for mode in ("loso", "wg"):
                for bk in sorted(blocks):
                    pm = results[name]["modes"][mode]["per_block"][bk]
                    rk = results[name]["modes"][mode]["ranking_oof"][bk]
                    meta = block_meta[bk]
                    for policy in POLICY_NAMES:
                        m = pm[policy]
                        writer.writerow({
                            "score": name,
                            "policy": policy,
                            "mode": mode,
                            "block_key": bk,
                            "dataset": meta["dataset"],
                            "model": meta["model"],
                            "config": meta["config_name"],
                            "L3_total": meta["n_L3"],
                            "L4_total": meta["n_L4"],
                            "issued_total": meta["n_issued"],
                            "eligible": int(meta["eligible_L3_rate_ge_0.30"]),
                            "selected": m["selected"],
                            "coverage": m["coverage"],
                            "L3_hits": m["L3_hits"],
                            "L3_precision": m["L3_precision"],
                            "L3_wilson_low": (m["L3_wilson_95"] or {}).get("low"),
                            "L3_wilson_high": (m["L3_wilson_95"] or {}).get("high"),
                            "pass_L3": int(m["pass_L3"]),
                            "L4_hits": m["L4_hits"],
                            "L4_precision": m["L4_precision"],
                            "L4_wilson_low": (m["L4_wilson_95"] or {}).get("low"),
                            "L4_wilson_high": (m["L4_wilson_95"] or {}).get("high"),
                            "pass_L4": int(m["pass_L4"]),
                            "n_seeds_prec_ge_0.80": m["n_seeds_prec_ge_0.80"],
                            "per_seed_precision_mean": m["per_seed_precision_mean"],
                            "unissued_selected": m["unissued_selected"],
                            "score_auc_among_issued_L3": rk.get("auc_among_issued_L3"),
                        })
    log(f"wrote {csv_path.name}")

    # Concise console summary
    log("\n=== Primary aggregates (top25_pooled) ===")
    for spec in SCORE_SPECS:
        name = spec["name"]
        a = aggregates[name]["policy"]["top25_pooled"]
        b = a["both_modes"]
        log(
            f"{name:40s} LOSO {a['loso']['pass_count']:2d}/42 (el {a['loso']['eligible_pass_count']:2d}/21)"
            f" | WG {a['wg']['pass_count']:2d}/42 (el {a['wg']['eligible_pass_count']:2d}/21)"
            f" | BOTH {b['pass_count']:2d}/42 (el {b['eligible_pass_count']:2d}/21 = {b['eligible_pass_rate']:.1%})"
            f" | ds {b['n_datasets_passed']} {b['datasets_passed']}"
            f" | models {b['n_models_passed']}"
            f" | L4both {b['L4_pass_count']}"
        )
    log("\n=== All policies both-mode pass counts (score: policy total/eligible) ===")
    for spec in SCORE_SPECS:
        name = spec["name"]
        parts = []
        for policy in POLICY_NAMES:
            b = aggregates[name]["policy"][policy]["both_modes"]
            parts.append(f"{policy}={b['pass_count']}/{b['eligible_pass_count']}")
        log(f"{name:40s} " + " ".join(parts))

    (HERE / "logs" / "run.log").write_text("\n".join(log_lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
