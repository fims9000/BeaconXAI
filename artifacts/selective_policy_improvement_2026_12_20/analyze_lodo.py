#!/usr/bin/env python3
"""Leave-one-dataset-out (LODO) transportability evaluation for selected
pre-specified selective scores, on saved official-TRAIN clean blocks only.

All calibration thresholds/isotonic maps for a held-out dataset use labels
from OTHER datasets only. For logistic models, calibration predictions for
other datasets come from nested models that additionally exclude the held-out
dataset (honest leave-one-other-dataset-out calibration). No TEST data loaded.
Writes lodo_report.json.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

import analyze_policy as ap

HERE = Path(__file__).resolve().parent
C_GRID = (0.03,)


def _fit_model_rows(Xall: np.ndarray, y: np.ndarray, issued: np.ndarray, C: float):
    """Fit median/z-score logistic on issued rows of Xall."""
    Xiss = Xall[issued]
    yiss = y[issued]
    med = np.nanmedian(Xiss, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf = np.where(np.isfinite(Xiss), Xiss, med[None, :])
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    keep = sd > 1e-8
    if (not keep.any()) or len(np.unique(yiss)) < 2:
        const = float(np.clip(yiss.mean() if len(yiss) else 0.5, 0.01, 0.99))
        return {"constant": const, "med": med, "mu": mu, "sd": sd,
                "keep": keep, "clf": None}
    clf = LogisticRegression(
        C=float(C), max_iter=2000, solver="lbfgs", random_state=0
    )
    clf.fit((Xf[:, keep] - mu[keep]) / sd[keep], yiss)
    return {"constant": None, "med": med, "mu": mu, "sd": sd,
            "keep": keep, "clf": clf}


def _predict_model(model, X: np.ndarray):
    if model["clf"] is None:
        return np.full(len(X), float(model["constant"]), dtype=float)
    Xf = np.where(np.isfinite(X), X, model["med"][None, :])
    Xs = (Xf[:, model["keep"]] - model["mu"][model["keep"]]) / model["sd"][model["keep"]]
    return np.asarray(model["clf"].predict_proba(Xs)[:, 1], dtype=float)


def _isotonic_map(cal_scores, cal_issued, cal_y, scores, issued):
    out = np.full(len(scores), -np.inf, dtype=float)
    mask = cal_issued & np.isfinite(cal_scores)
    xs = cal_scores[mask]
    ys = cal_y[mask]
    oi = issued & np.isfinite(scores)
    if len(xs) == 0 or len(np.unique(ys)) < 2:
        const = float(np.clip(ys.mean() if len(ys) else 0.0, 0.0, 1.0))
        vals = np.full(oi.sum(), const)
    else:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(xs, ys.astype(float))
        lo, hi = float(xs.min()), float(xs.max())
        vals = np.asarray(
            iso.predict(np.clip(scores[oi], lo, hi)) if lo <= hi
            else np.full(oi.sum(), float(ys.mean())),
            dtype=float,
        )
    vals = np.clip(vals, 1e-6, 1.0 - 1e-6)
    out[oi] = vals
    return out


def _tau25_cards(scores, issued, n_cards):
    """Threshold selecting top 25% of n_cards from calibration score pool."""
    vals = np.sort(scores[issued & np.isfinite(scores)])[::-1]
    if len(vals) == 0:
        return float("inf")
    k = int(math.ceil(0.25 * n_cards))
    if k <= 0:
        return float("inf")
    if k >= len(vals):
        return float("-inf")
    return float(vals[k - 1])


def _choose_q_lodo(scores, issued, y, blocks_ids):
    """Choose largest q with pooled per-block top-q precision >= 0.80."""
    best_q = None
    best_key = None
    best_meta = None
    for q in ap.Q_GRID:
        sel = np.zeros(len(scores), dtype=bool)
        for bid in sorted(set(blocks_ids.tolist())):
            idx = np.where(blocks_ids == bid)[0]
            cand = idx[issued[idx] & np.isfinite(scores[idx])]
            if len(cand) == 0:
                continue
            k = min(int(math.ceil(q * len(idx))), len(cand))
            order = cand[np.argsort(-scores[cand], kind="stable")]
            sel[order[:k]] = True
        ksel = int(sel.sum())
        hits = int((sel & y.astype(bool)).sum())
        if ksel == 0:
            continue
        prec = hits / ksel
        if prec >= ap.MIN_PRECISION - 1e-12:
            key = (ksel, prec, q)
            if best_key is None or key > best_key:
                best_key = key
                best_q = float(q)
                best_meta = {"q": float(q), "selected": ksel,
                             "hits": hits, "precision": float(prec)}
    if best_q is None:
        return {"q": 0.25, "fallback": True, "calibration": None}
    return {"q": float(best_q), "fallback": False,
            "calibration": best_meta}


def _score_specs():
    specs = []
    names = [
        "W", "p_target_after", "margin_top1_top2_after",
        "neg_entropy_after", "neg_interval_len_frac",
        "dist_work_ratio_bank", "dist_work_ratio_target_pool",
        "donor_p_target_work_mean", "target_pool_frac_correct",
        "cand_margin_mean", "selected_min_target_margin_working",
        "g_spec_rank",
    ]
    for nm in names:
        feat, sign = ap.FORMULA_SINGLE[nm]
        specs.append({"name": nm, "kind": "formula",
                      "feature": feat, "sign": sign})
    specs.extend([
        {"name": "SC12_C0.03", "kind": "logistic",
         "features": ap.SC_CORE, "C": 0.03},
        {"name": "SC6_C0.03", "kind": "logistic",
         "features": ap.SC6, "C": 0.03},
        {"name": "SC4_C0.03", "kind": "logistic",
         "features": ap.SC4, "C": 0.03},
        {"name": "SC6_rankavg", "kind": "rankavg",
         "signs": dict(ap.SC6_RANKAVG_SIGNS)},
    ])
    return specs


def main():
    t0 = time.time()
    blocks, load_report = ap.load_clean_blocks()
    by_ds: dict[str, list[str]] = {}
    for bk, b in blocks.items():
        by_ds.setdefault(b["payload"]["dataset"], []).append(bk)
    datasets = sorted(by_ds)
    specs = _score_specs()
    # Precompute rows/matrices per block for needed feature sets.
    all_ind = sorted({
        f for b in blocks.values()
        for f in (b["payload"].get("feature_groups", {}).get("SC_full") or [])
        if f not in ap.W_COMPONENTS and f != "W"
    })
    feature_cache: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}
    def getX(bk, names):
        key = (bk, tuple(names))
        if key not in feature_cache:
            feature_cache[key] = ap.feature_matrix(blocks[bk]["payload"]["rows"], names)
        return feature_cache[key]

    report = {
        "protocol": "LODO secondary transportability evaluation",
        "official_test_arrays_read": False,
        "n_blocks": len(blocks),
        "datasets": datasets,
        "specs": [s["name"] for s in specs],
        "results": {s["name"]: {} for s in specs},
    }
    for spec in specs:
        sname = spec["name"]
        kind = spec["kind"]
        # Precompute OOF-like outer scores and calibration pools per target dataset.
        for d in datasets:
            target_bks = sorted(by_ds[d])
            other_ds = [x for x in datasets if x != d]
            # Build calibration pool from other datasets.
            if kind == "formula":
                cal_scores = []
                cal_issued = []
                cal_y = []
                cal_rows = []
                cal_block_ids = []
                cal_n_cards = 0
                for d2 in other_ds:
                    for bk in sorted(by_ds[d2]):
                        rows = blocks[bk]["payload"]["rows"]
                        sc = ap.formula_score_array(rows, spec["feature"], spec["sign"])
                        iss = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                        yy = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
                        cal_scores.append(sc); cal_issued.append(iss); cal_y.append(yy)
                        cal_rows.extend(rows)
                        cal_block_ids.extend([f"{d2}::{bk}"] * len(rows))
                        cal_n_cards += len(rows)
                cal_scores = np.concatenate(cal_scores)
                cal_issued = np.concatenate(cal_issued)
                cal_y = np.concatenate(cal_y)
                cal_block_ids = np.asarray(cal_block_ids)
                tau25 = _tau25_cards(cal_scores, cal_issued, cal_n_cards)
                nq = _choose_q_lodo(cal_scores, cal_issued, cal_y, cal_block_ids)
                results_d = {}
                for bk in target_bks:
                    rows = blocks[bk]["payload"]["rows"]
                    n = len(rows)
                    iss = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                    raw = ap.formula_score_array(rows, spec["feature"], spec["sign"])
                    iso = _isotonic_map(cal_scores, cal_issued, cal_y, raw, iss)
                    masks = {}
                    masks["top25_pooled"] = ap.select_top_k(raw, iss, 15)
                    seeds = np.asarray([int(r["seed"]) for r in rows], int)
                    masks["top25_seed"] = ap.select_top25_seed(raw, iss, seeds)
                    masks["iso_tau05_raw"] = iss & np.isfinite(iso) & (iso >= 0.5 - 1e-12)
                    masks["iso_tau05_topup"] = ap.topup_selection(
                        masks["iso_tau05_raw"], iso, iss, 15)
                    sel_emp = iss & np.isfinite(raw) & (raw >= tau25 - 1e-12) if np.isfinite(tau25) else (iss if tau25 == float("-inf") else np.zeros(n, bool))
                    masks["empq25_topup"] = ap.topup_selection(sel_emp, raw, iss, 15)
                    q = nq["q"]
                    k = int(math.ceil(q * n))
                    cand = np.where(iss & np.isfinite(raw))[0]
                    sel_n = np.zeros(n, bool)
                    if len(cand) > 0 and k > 0:
                        order = cand[np.argsort(-raw[cand], kind="stable")]
                        sel_n[order[:min(k, len(order))]] = True
                    masks["nested_prec_q"] = sel_n
                    results_d[bk] = {
                        "policies": {
                            p: ap.selection_metrics(masks[p], rows, "L3")
                            for p in ap.POLICY_NAMES
                        },
                        "ranking_raw": ap.ranking_metrics(raw, rows),
                    }
                report["results"][sname][d] = {
                    "calibration": {
                        "kind": "other_dataset_pooled_raw_scores",
                        "n_other_datasets": len(other_ds),
                        "n_cal_cards": int(cal_n_cards),
                        "tau25": tau25 if np.isfinite(tau25) else str(tau25),
                        "nested_q": nq,
                    },
                    "blocks": results_d,
                }
            elif kind == "rankavg":
                # Fit ECDF reference on pooled issued rows of OTHER datasets.
                names = list(spec["signs"].keys())
                # Build reference arrays from other datasets only.
                ref_vals = []
                for d2 in other_ds:
                    for bk in sorted(by_ds[d2]):
                        rows = blocks[bk]["payload"]["rows"]
                        iss = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                        X = getX(bk, names)
                        ref_vals.append(X[iss])
                ref_all = np.vstack(ref_vals)
                refs = [
                    np.sort(ref_all[np.isfinite(ref_all[:, j]), j])
                    for j in range(len(names))
                ]
                # For calibration scores on other datasets, transform each block
                # using refs; pool.
                cal_scores = []; cal_issued = []; cal_y = []; cal_block_ids = []
                cal_n_cards = 0
                def transform_rows(bk):
                    rows = blocks[bk]["payload"]["rows"]
                    X = getX(bk, names)
                    out = np.zeros(len(rows), dtype=float)
                    cnt = np.zeros(len(rows), dtype=float)
                    for j, nm in enumerate(names):
                        ref = refs[j]
                        if len(ref) == 0:
                            continue
                        col = X[:, j]
                        filled = np.where(np.isfinite(col), col, np.median(ref))
                        pc = np.searchsorted(ref, filled, side="right") / len(ref)
                        out += spec["signs"][nm] * pc
                        cnt += 1
                    return out / np.maximum(cnt, 1.0)
                for d2 in other_ds:
                    for bk in sorted(by_ds[d2]):
                        rows = blocks[bk]["payload"]["rows"]
                        raw = transform_rows(bk)
                        iss = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                        yy = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
                        cal_scores.append(raw); cal_issued.append(iss); cal_y.append(yy)
                        cal_block_ids.extend([f"{d2}::{bk}"] * len(rows))
                        cal_n_cards += len(rows)
                cal_scores = np.concatenate(cal_scores)
                cal_issued = np.concatenate(cal_issued)
                cal_y = np.concatenate(cal_y)
                cal_block_ids = np.asarray(cal_block_ids)
                tau25 = _tau25_cards(cal_scores, cal_issued, cal_n_cards)
                nq = _choose_q_lodo(cal_scores, cal_issued, cal_y, cal_block_ids)
                results_d = {}
                for bk in target_bks:
                    rows = blocks[bk]["payload"]["rows"]
                    n = len(rows)
                    raw0 = transform_rows(bk)
                    iss = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                    raw = np.where(iss & np.isfinite(raw0), raw0, -np.inf)
                    iso = _isotonic_map(cal_scores, cal_issued, cal_y, raw, iss)
                    seeds = np.asarray([int(r["seed"]) for r in rows], int)
                    masks = {
                        "top25_pooled": ap.select_top_k(raw, iss, 15),
                        "top25_seed": ap.select_top25_seed(raw, iss, seeds),
                    }
                    masks["iso_tau05_raw"] = iss & np.isfinite(iso) & (iso >= 0.5 - 1e-12)
                    masks["iso_tau05_topup"] = ap.topup_selection(masks["iso_tau05_raw"], iso, iss, 15)
                    sel_emp = iss & np.isfinite(raw) & (raw >= tau25 - 1e-12) if np.isfinite(tau25) else (iss if tau25 == float("-inf") else np.zeros(n, bool))
                    masks["empq25_topup"] = ap.topup_selection(sel_emp, raw, iss, 15)
                    q = nq["q"]; k = int(math.ceil(q * n))
                    cand = np.where(iss & np.isfinite(raw))[0]
                    sel_n = np.zeros(n, bool)
                    if len(cand) > 0 and k > 0:
                        order = cand[np.argsort(-raw[cand], kind="stable")]
                        sel_n[order[:min(k, len(order))]] = True
                    masks["nested_prec_q"] = sel_n
                    results_d[bk] = {
                        "policies": {p: ap.selection_metrics(masks[p], rows, "L3")
                                     for p in ap.POLICY_NAMES},
                        "ranking_raw": ap.ranking_metrics(raw, rows),
                    }
                report["results"][sname][d] = {
                    "calibration": {"kind": "other_dataset_pooled_ecdf_rankavg",
                                    "n_other_datasets": len(other_ds),
                                    "n_cal_cards": int(cal_n_cards),
                                    "tau25": tau25 if np.isfinite(tau25) else str(tau25),
                                    "nested_q": nq},
                    "blocks": results_d,
                }
            else:  # logistic
                names = list(spec["features"])
                # Outer predictions for target dataset d using model on other datasets.
                Xtr = np.vstack([
                    getX(bk, names) for d2 in other_ds for bk in sorted(by_ds[d2])
                ])
                ytr = np.concatenate([
                    np.asarray([int(r["labels"]["L3"]) for r in blocks[bk]["payload"]["rows"]], int)
                    for d2 in other_ds for bk in sorted(by_ds[d2])
                ])
                itr = np.concatenate([
                    np.asarray([bool(r["labels"]["issued"]) for r in blocks[bk]["payload"]["rows"]], bool)
                    for d2 in other_ds for bk in sorted(by_ds[d2])
                ])
                outer_model = _fit_model_rows(Xtr, ytr, itr, spec["C"])
                outer_scores = {}
                for bk in target_bks:
                    rows = blocks[bk]["payload"]["rows"]
                    iss = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                    p = _predict_model(outer_model, getX(bk, names))
                    outer_scores[bk] = np.where(iss & np.isfinite(p), p, -np.inf)
                # Nested calibration predictions on other datasets (exclude d,d2).
                cal_scores = []; cal_issued = []; cal_y = []; cal_block_ids = []
                cal_n_cards = 0
                for d2 in other_ds:
                    train_ds = [x for x in other_ds if x != d2]
                    if not train_ds:
                        continue
                    Xc = np.vstack([getX(bk, names) for d3 in train_ds for bk in sorted(by_ds[d3])])
                    yc = np.concatenate([
                        np.asarray([int(r["labels"]["L3"]) for r in blocks[bk]["payload"]["rows"]], int)
                        for d3 in train_ds for bk in sorted(by_ds[d3])
                    ])
                    ic = np.concatenate([
                        np.asarray([bool(r["labels"]["issued"]) for r in blocks[bk]["payload"]["rows"]], bool)
                        for d3 in train_ds for bk in sorted(by_ds[d3])
                    ])
                    m_in = _fit_model_rows(Xc, yc, ic, spec["C"])
                    for bk in sorted(by_ds[d2]):
                        rows = blocks[bk]["payload"]["rows"]
                        iss = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                        p = _predict_model(m_in, getX(bk, names))
                        cal_scores.append(np.where(iss & np.isfinite(p), p, -np.inf))
                        cal_issued.append(iss)
                        cal_y.append(np.asarray([int(r["labels"]["L3"]) for r in rows], int))
                        cal_block_ids.extend([f"{d2}::{bk}"] * len(rows))
                        cal_n_cards += len(rows)
                cal_scores = np.concatenate(cal_scores)
                cal_issued = np.concatenate(cal_issued)
                cal_y = np.concatenate(cal_y)
                cal_block_ids = np.asarray(cal_block_ids)
                tau25 = _tau25_cards(cal_scores, cal_issued, cal_n_cards)
                nq = _choose_q_lodo(cal_scores, cal_issued, cal_y, cal_block_ids)
                results_d = {}
                for bk in target_bks:
                    rows = blocks[bk]["payload"]["rows"]
                    n = len(rows)
                    iss = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                    raw = outer_scores[bk]
                    iso = _isotonic_map(cal_scores, cal_issued, cal_y, raw, iss)
                    seeds = np.asarray([int(r["seed"]) for r in rows], int)
                    masks = {
                        "top25_pooled": ap.select_top_k(raw, iss, 15),
                        "top25_seed": ap.select_top25_seed(raw, iss, seeds),
                    }
                    masks["iso_tau05_raw"] = iss & np.isfinite(iso) & (iso >= 0.5 - 1e-12)
                    masks["iso_tau05_topup"] = ap.topup_selection(masks["iso_tau05_raw"], iso, iss, 15)
                    sel_emp = iss & np.isfinite(raw) & (raw >= tau25 - 1e-12) if np.isfinite(tau25) else (iss if tau25 == float("-inf") else np.zeros(n, bool))
                    masks["empq25_topup"] = ap.topup_selection(sel_emp, raw, iss, 15)
                    q = nq["q"]; k = int(math.ceil(q * n))
                    cand = np.where(iss & np.isfinite(raw))[0]
                    sel_n = np.zeros(n, bool)
                    if len(cand) > 0 and k > 0:
                        order = cand[np.argsort(-raw[cand], kind="stable")]
                        sel_n[order[:min(k, len(order))]] = True
                    masks["nested_prec_q"] = sel_n
                    results_d[bk] = {
                        "policies": {p: ap.selection_metrics(masks[p], rows, "L3")
                                     for p in ap.POLICY_NAMES},
                        "ranking_raw": ap.ranking_metrics(raw, rows),
                    }
                report["results"][sname][d] = {
                    "calibration": {
                        "kind": "nested_leave_one_other_dataset_out_logistic",
                        "outer_model_train_cards": int(len(ytr)),
                        "outer_train_issued": int(itr.sum()),
                        "outer_train_positive": int(ytr[itr].sum()),
                        "cal_cards": int(cal_n_cards),
                        "tau25": tau25 if np.isfinite(tau25) else str(tau25),
                        "nested_q": nq,
                    },
                    "blocks": results_d,
                }
            print(f"done {sname} {d}", flush=True)
    report["runtime_seconds"] = time.time() - t0
    out = HERE / "lodo_report.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
