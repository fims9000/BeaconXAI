#!/usr/bin/env python3
"""Finalize the pre-specified selective policy on official TRAIN features.

Chosen candidate block: MiddlePhalanxOutlineAgeGroup / extra_trees_current12 /
short7_b25 / length_balanced / selection="working".
Trains the frozen SC-core L2 logistic (C=0.03) + isotonic calibrator on official
TRAIN card features only, reports cross-fitted (LOSO and window-grouped)
estimates, and writes selective_model.json + final_policy_report.json.
Official TEST is never loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_selective as A  # noqa: E402

DEFAULT_BLOCK = HERE / "features/middle_phalanx_outline_age_group__extra_trees_current12__short7_b25__length_balanced.json"
DEFAULT_OUT = HERE
C_FIXED = 0.03
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
THRESHOLD = 0.5


def _fixed_c_crossfit(
    rows: list[dict[str, Any]], names: list[str], label: str,
    C: float, mode: str,
) -> dict[str, Any]:
    X = A._build_matrix(rows, names)
    y = np.asarray([int(r["labels"][label]) for r in rows], dtype=int)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], dtype=bool)
    seeds = [int(r["seed"]) for r in rows]
    true_classes = np.asarray([int(r["true_class"]) for r in rows], dtype=int)
    win_groups = np.asarray([int(r["va_index"]) for r in rows], dtype=int)
    outer_groups = np.asarray(seeds, dtype=int) if mode == "loso" else win_groups
    n_splits = min(5, max(2, len(set(outer_groups.tolist()))))
    splits = list(GroupKFold(n_splits=n_splits).split(X, y, outer_groups))
    score = np.full(len(rows), -1.0, dtype=float)
    iso_score = np.full(len(rows), -1.0, dtype=float)
    folds = []
    for fi, (tr, te) in enumerate(splits):
        tr = np.asarray(tr, dtype=int)
        te = np.asarray(te, dtype=int)
        inner_groups = np.asarray(seeds, dtype=int)[tr] if mode == "loso" else win_groups[tr]
        n_inner = min(4, max(2, len(set(inner_groups.tolist()))))
        inner_splits = list(GroupKFold(n_splits=n_inner).split(X[tr], y[tr], inner_groups))
        oof = np.full(len(tr), -1.0, dtype=float)
        for itr, ite in inner_splits:
            gtr, gte = tr[itr], tr[ite]
            iss = gtr[issued[gtr]]
            m = A._prep_fit(X[iss], y[iss], C)
            pr = A._predict(m, X[gte])
            oof[ite] = np.where(issued[gte], pr, -1.0)
        iss_tr = issued[tr]
        if y[tr][iss_tr].sum() > 0 and y[tr][iss_tr].sum() < iss_tr.sum():
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(oof[iss_tr], y[tr][iss_tr])
        else:
            iso = None
        iss = tr[issued[tr]]
        model = A._prep_fit(X[iss], y[iss], C)
        pr = A._predict(model, X[te])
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
            "n_train_positive": int(y[tr][issued[tr]].sum()),
            "test_seeds": sorted(set(int(seeds[i]) for i in te)),
            "test_windows": sorted(set(int(win_groups[i]) for i in te)),
        })
    raw_metrics = A._metrics_for_scores(score, y, issued, seeds, true_classes, label)
    iso_metrics = A._metrics_for_scores(iso_score, y, issued, seeds, true_classes, label)
    iso05 = A._threshold_metrics(iso_score, y, issued, THRESHOLD, seeds, true_classes)
    raw06 = A._threshold_metrics(score, y, issued, 0.6, seeds, true_classes)
    return {
        "mode": mode,
        "C": float(C),
        "coverage_estimate": "leave-one-seed-out" if mode == "loso" else "GroupKFold-by-train-window",
        "top25_seed_stratified": raw_metrics["top25_seed_stratified"],
        "isotonic_top25_seed_stratified": iso_metrics["top25_seed_stratified"],
        "isotonic_threshold_0.5": iso05,
        "raw_threshold_0.6": raw06,
        "average_precision_among_issued": raw_metrics["average_precision_among_issued"],
        "roc_auc_among_issued": raw_metrics["roc_auc_among_issued"],
        "brier_among_issued": raw_metrics["brier_among_issued"],
        "log_loss_among_issued": raw_metrics["log_loss_among_issued"],
        "folds": folds,
        "outer_scores_raw": [float(v) for v in score],
        "outer_scores_iso": [float(v) for v in iso_score],
    }


def _fit_final_model(rows: list[dict[str, Any]], names: list[str], label: str, C: float) -> dict[str, Any]:
    X = A._build_matrix(rows, names)
    y = np.asarray([int(r["labels"][label]) for r in rows], dtype=int)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], dtype=bool)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_iss = X[issued]
    Xf = np.where(np.isfinite(X_iss), X_iss, med[None, :])
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    keep = sd > 1e-8
    Xs = (Xf[:, keep] - mu[keep]) / sd[keep]
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=float(C), max_iter=2000, solver="lbfgs", random_state=0)
    clf.fit(Xs, y[issued])
    # Cross-fitted OOF raw probabilities for isotonic calibration.
    seeds = [int(r["seed"]) for r in rows]
    oof = np.full(len(rows), -1.0, dtype=float)
    for s in sorted(set(seeds)):
        te = np.asarray([i for i, v in enumerate(seeds) if v == s], dtype=int)
        tr = np.asarray([i for i, v in enumerate(seeds) if v != s], dtype=int)
        iss = tr[issued[tr]]
        m = A._prep_fit(X[iss], y[iss], C)
        pr = A._predict(m, X[te])
        oof[te] = np.where(issued[te], pr, -1.0)
    iss_idx = np.flatnonzero(issued)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(oof[iss_idx], y[iss_idx])
    # Apparent TRAIN diagnostic of the frozen model (optimistic; model fitted
    # on the same rows).
    pred_issued = clf.predict_proba(Xs)[:, 1]
    pred_all = np.full(len(rows), -1.0, dtype=float)
    pred_all[iss_idx] = pred_issued
    cal_all = np.full(len(rows), -1.0, dtype=float)
    iso_pred = np.asarray(iso.predict(np.clip(pred_issued, 0.0, 1.0)), dtype=float)
    cal_all[iss_idx] = np.clip(iso_pred, 1e-6, 1 - 1e-6)
    sel = issued & (cal_all >= THRESHOLD - 1e-12)
    return {
        "feature_names": list(names),
        "label": label,
        "C": float(C),
        "median": [float(v) for v in med],
        "mean": [float(v) for v in mu],
        "sd": [float(v) for v in sd],
        "keep": [bool(v) for v in keep],
        "coef_standardized": [float(v) for v in clf.coef_[0]],
        "intercept_standardized": float(clf.intercept_[0]),
        "isotonic_X": [float(v) for v in np.asarray(iso.X_thresholds_, dtype=float)],
        "isotonic_y": [float(v) for v in np.asarray(iso.y_thresholds_, dtype=float)],
        "isotonic_OOF_fit_scores_note": "fit on 5-fold leave-one-seed-out OOF logistic probabilities of issued TRAIN cards",
        "threshold": float(THRESHOLD),
        "apparent_train_diagnostic_only": {
            "n": len(rows), "issued": int(issued.sum()),
            "selected_calibrated_ge_0.5": int(sel.sum()),
            "coverage": float(sel.sum() / len(rows)),
            "hits": int(y[sel].sum()),
            "precision": float(y[sel].sum() / sel.sum()) if sel.sum() else None,
            "wilson": A._wilson(int(y[sel].sum()), int(sel.sum())),
            "hits_by_true_class": {
                str(c): int(y[sel & (np.asarray([int(r["true_class"]) for r in rows]) == c)].sum())
                for c in sorted(set(int(r["true_class"]) for r in rows))
            },
            "note": "in-sample logistic predictions; optimistic, not the dev estimate",
        },
    }


def _binom_stats(n: int, p0: float = 0.20, alpha: float = 0.05, p_alt=(0.30, 0.50, 0.55)) -> dict[str, Any]:
    k_crit = None
    for k in range(n + 1):
        if float(binom.sf(k - 1, n, p0)) <= alpha:
            k_crit = k
            break
    out = {
        "n": int(n), "H0_p": float(p0), "alpha_one_sided": float(alpha),
        "critical_k_exact": k_crit,
        "critical_rate": (k_crit / n) if k_crit is not None else None,
        "power": {
            f"true_p_{p:.2f}": float(binom.sf(k_crit - 1, n, p)) if k_crit is not None else None
            for p in p_alt
        },
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--block", type=Path, default=DEFAULT_BLOCK)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    out = Path(args.out)
    block_path = Path(args.block)
    raw_bytes = block_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes)
    rows = payload["rows"]
    names = payload["feature_groups"]["SC_core"]
    label = "L3"

    c_sensitivity = {}
    for C in C_GRID:
        c_sensitivity[str(C)] = {
            mode: _fixed_c_crossfit(rows, names, label, C, mode)
            for mode in ("loso", "wg")
        }
    primary_loso = c_sensitivity[str(C_FIXED)]["loso"]
    primary_wg = c_sensitivity[str(C_FIXED)]["wg"]
    model = _fit_final_model(rows, names, label, C_FIXED)
    model["training_source"] = {
        "block_path": str(block_path.relative_to(HERE.parents[1])),
        "block_sha256": sha,
        "n_pairs": len(rows),
        "n_issued_used_for_fit": int(sum(bool(r["labels"]["issued"]) for r in rows)),
        "n_L3_positive_among_issued": int(sum(int(r["labels"]["L3"]) for r in rows if r["labels"]["issued"])),
        "dataset": payload["dataset"],
        "aeon_name": payload["aeon_name"],
        "model": payload["model"],
        "config_name": payload["config_name"],
        "candidate_selection": payload["candidate_selection"],
        "target_selection": payload["target_selection"],
        "T": payload["T"],
        "C": payload["C"],
        "config": payload["config"],
        "seeds": payload["seeds"],
        "official_test_arrays_read": False,
    }
    # TEST power / sampling metadata from public metadata only (no TEST read).
    n_test = 60  # 3 classes x cap 20/class (public TestSize=154, NumberClasses=3; average 51.3/class)
    power = {
        "primary_L3_criterion": {
            "n": n_test,
            "table": {str(n): _binom_stats(n) for n in (45, 48, 54, 55, 60)},
        },
        "selective_policy_power_note": {
            "expected_selected_at_dev_coverage_0.52": int(round(0.52 * n_test)),
            "precision_0.80_hits_needed_for_31_selected": int(math.ceil(0.80 * 31)),
            "prob_ge_25_of_31_at_true_precision_0.85": float(1.0 - binom.cdf(24, 31, 0.85)),
            "prob_ge_25_of_31_at_true_precision_0.87": float(1.0 - binom.cdf(24, 31, 0.87)),
            "prob_ge_12_of_15_at_true_precision_0.85": float(1.0 - binom.cdf(11, 15, 0.85)),
            "prob_ge_12_of_15_at_true_precision_0.90": float(1.0 - binom.cdf(11, 15, 0.90)),
        },
    }
    report = {
        "protocol": "artifacts/next_clean_candidate_2026_12_19/protocol.md",
        "official_test_arrays_read": False,
        "loader_rejects_non_train": True,
        "block": {
            "block_key": payload["block_key"],
            "file": str(block_path),
            "sha256": sha,
            "dataset": payload["dataset"],
            "aeon_name": payload["aeon_name"],
            "model": payload["model"],
            "config_name": payload["config_name"],
            "candidate_selection": payload["candidate_selection"],
            "target_selection": payload["target_selection"],
            "n_pairs": len(rows),
            "n_unique_train_windows": int(len(set(int(r["va_index"]) for r in rows))),
        },
        "C_grid_sensitivity": {
            C: {
                mode: {
                    "top25_L3": sub["top25_seed_stratified"]["hits"],
                    "top25_n": sub["top25_seed_stratified"]["k"],
                    "top25_prec": sub["top25_seed_stratified"]["precision"],
                    "iso05_sel": sub["isotonic_threshold_0.5"]["selected"],
                    "iso05_hits": sub["isotonic_threshold_0.5"]["hits"],
                    "iso05_cov": sub["isotonic_threshold_0.5"]["coverage"],
                    "iso05_prec": sub["isotonic_threshold_0.5"]["precision"],
                    "iso05_seeds_ge80": sub["isotonic_threshold_0.5"]["n_seeds_ge_0_80"],
                }
                for mode, sub in c_sensitivity[C].items()
            }
            for C in c_sensitivity
        },
        "primary_fixed_C_0.03": {
            "loso": primary_loso,
            "window_grouped": primary_wg,
        },
        "final_frozen_model": model,
        "power": power,
    }
    (out / "selective_model_short7.json").write_text(
        json.dumps(model, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    )
    (out / "final_policy_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    )
    compact = {
        "C_grid_sensitivity": report["C_grid_sensitivity"],
        "primary_loso_iso05": primary_loso["isotonic_threshold_0.5"],
        "primary_wg_iso05": primary_wg["isotonic_threshold_0.5"],
        "primary_loso_top25": primary_loso["top25_seed_stratified"],
        "primary_wg_top25": primary_wg["top25_seed_stratified"],
        "apparent_train": model["apparent_train_diagnostic_only"],
        "isotonic_X": model["isotonic_X"],
        "isotonic_y": model["isotonic_y"],
        "coef": model["coef_standardized"],
        "intercept": model["intercept_standardized"],
        "power": power["primary_L3_criterion"]["table"],
        "selective_power": power["selective_policy_power_note"],
    }
    print(json.dumps(compact, indent=1))


if __name__ == "__main__":
    main()
