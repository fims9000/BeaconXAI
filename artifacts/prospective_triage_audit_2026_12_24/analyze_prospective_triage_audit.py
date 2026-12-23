#!/usr/bin/env python3
"""Gate-blind prospective triage audit (TRAIN-only saved artifacts).

Implements artifacts/prospective_triage_audit_2026_12_24/protocol.md.
Reads only saved TRAIN-only feature JSONs with official_test_arrays_read=False.
Never imports aeon; never loads a dataset; never opens TEST; writes only under
this directory (report.json + summary.md). Deterministic seed 20261224.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AZ_PATH = ROOT / "artifacts/selective_v3_2026_12_22/analyze_v3.py"

spec_az = importlib.util.spec_from_file_location("az", AZ_PATH)
az = importlib.util.module_from_spec(spec_az)
spec_az.loader.exec_module(az)
ORIG_SCORE_BLOCK = az.score_block

SEED = 20261224
ALPHAS = [0.10, 0.20, 0.30]
Q_GRID = [0.10, 0.25, 0.50]
R_PREC = 200
R_CRC = 50
MIN_PRECISION = 0.80
MIN_COVERAGE = 0.25
ELIGIBLE_L3_RATE = 0.30

# ---------------------------------------------------------------------------
# Feature partition (protocol section 2; asserted against actual schema)

G0a = {
    "p_target_before", "entropy_before", "p_max_before", "p_second_before",
    "margin_top1_top2_before", "target_rank_before", "target_margin_before",
}
G0b = {
    "n_candidate_masks", "n_working_candidates", "n_audited_candidates",
    "frac_working_masks", "audited_fraction", "log1p_n_working_candidates",
    "log1p_n_audited_candidates", "cand_margin_std", "cand_margin_mean",
    "cand_margin_median", "cand_margin_min", "cand_margin_max",
    "dist_bank_mean", "dist_work_mean", "dist_work_min", "dist_work_max",
    "dist_target_pool_mean", "dist_work_ratio_bank",
    "dist_work_ratio_target_pool", "donor_p_target_work_mean",
    "donor_p_target_work_min", "target_pool_frac_correct",
}
G2 = {
    "p_max_after", "p_second_after", "margin_top1_top2_after", "entropy_after",
    "p_target_after", "target_margin_after", "delta_p_target",
    "delta_target_margin", "delta_entropy", "selected_min_target_margin_working",
    "cand_margin_sel_quantile", "cand_margin_sel_gap_max",
    "selected_margin_is_cand_max", "total_samples", "interval_len_frac",
    "n_intervals", "interval_start_frac", "interval_center_frac",
    "interval_center_offset", "touches_edge",
}
P_STATIC = {
    "class_prior_target", "donor_accuracy", "n_classes", "donor_bank_size",
    "target_class_donor_count", "target_class_pool_size", "working_donors_n",
}
G0 = G0a | G0b

# ---------------------------------------------------------------------------
# Scores (protocol section 3)

SCORES = [
    {
        "name": "H4_decomp_T_W", "family": "gate_conditioned",
        "provenance": "G2+G0b+G3 (W, selected margin, after-edit)",
        "kind": "decomp_T_W", "C": 0.1,
        "features": [
            "selected_min_target_margin_working", "margin_top1_top2_after",
            "p_target_after", "cand_margin_std", "dist_work_ratio_target_pool",
        ],
    },
    {
        "name": "SC6_rankavg", "family": "gate_conditioned",
        "provenance": "G2+G0b (after-edit, selected geometry)",
        "kind": "rankavg",
        "features": [
            "p_target_after", "margin_top1_top2_after", "interval_len_frac",
            "dist_work_ratio_bank", "donor_p_target_work_mean",
            "target_pool_frac_correct",
        ],
        "signs": [1, 1, -1, 1, 1, 1],
    },
    {
        "name": "W_single", "family": "gate_conditioned",
        "provenance": "G3 (W gate composite)",
        "kind": "formula", "feature": "W", "sign": 1,
    },
    {
        "name": "PV4_rankavg", "family": "gate_blind",
        "provenance": "G0b only (strict pre-verification)",
        "kind": "rankavg",
        "features": [
            "dist_work_ratio_target_pool", "cand_margin_std",
            "donor_p_target_work_mean",
        ],
        "signs": [1, 1, 1],
    },
    {
        "name": "V2_rankavg_mean", "family": "gate_blind",
        "provenance": "G0b only (strict pre-verification)",
        "kind": "rankavg",
        "features": [
            "dist_work_ratio_target_pool", "cand_margin_std",
            "donor_p_target_work_mean", "cand_margin_mean",
        ],
        "signs": [1, 1, 1, 1],
    },
    {
        "name": "V2_logistic_L4", "family": "gate_blind",
        "provenance": "G0a+G0b only (strict pre-verification)",
        "kind": "logistic_l4", "C": 0.1,
        "features": [
            "dist_work_ratio_target_pool", "dist_work_ratio_bank",
            "cand_margin_std", "donor_p_target_work_mean",
            "donor_p_target_work_min", "p_target_before", "entropy_before",
            "n_working_candidates", "audited_fraction",
        ],
    },
]
RANDOM_NAME = "Random_geometry_matched"
SCORE_BY_NAME = {s["name"]: s for s in SCORES}
GC_NAMES = [s["name"] for s in SCORES if s["family"] == "gate_conditioned"]
GB_NAMES = [s["name"] for s in SCORES if s["family"] == "gate_blind"]
ALL_NAMES = [s["name"] for s in SCORES] + [RANDOM_NAME]


# ---------------------------------------------------------------------------
# Patch score_block for logistic_l4 (as in run_policy_v2.py)

def _fit_logistic(rows, tr_idx, names, target_key, C=0.1):
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    tr = tr_idx[issued[tr_idx]]
    X = az.feature_matrix(rows, names)
    y = np.asarray(
        [int(r["labels"][target_key]) if r["labels"]["issued"] else 0 for r in rows],
        dtype=int,
    )
    if len(tr) == 0:
        return ("const", 0.5, None)
    Xtr = X[tr]
    ytr = y[tr]
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med[None, :])
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    keep = sd > 1e-8
    if (not keep.any()) or len(set(ytr.tolist())) < 2:
        return ("const", float(np.clip(ytr.mean() if len(ytr) else 0.5, 0.01, 0.99)), None)
    clf = LogisticRegression(C=float(C), max_iter=2000, solver="lbfgs", random_state=0)
    clf.fit((Xtr[:, keep] - mu[keep]) / sd[keep], ytr)
    return ("model", None, (names, med, mu, sd, keep, clf))


def _predict_logistic(model, rows):
    kind, const, pack = model
    if kind == "const":
        return np.full(len(rows), float(const), dtype=float)
    names, med, mu, sd, keep, clf = pack
    X = az.feature_matrix(rows, names)
    Xf = np.where(np.isfinite(X), X, med[None, :])
    Xs = (Xf[:, keep] - mu[keep]) / sd[keep]
    return np.asarray(clf.predict_proba(Xs)[:, 1], dtype=float)


def score_block_custom(rows, tr_idx, spec):
    kind = spec["kind"]
    if kind == "logistic_l4":
        model = _fit_logistic(rows, tr_idx, spec["features"], "L4", spec.get("C", 0.1))
        return _predict_logistic(model, rows)
    return ORIG_SCORE_BLOCK(rows, tr_idx, spec)


az.score_block = score_block_custom


# ---------------------------------------------------------------------------
# Loading

def load_dev_files():
    v2_path = ROOT / "artifacts/preverification_policy_v2_2026_12_23/run_policy_v2.py"
    txt = v2_path.read_text()
    rels = re.findall(r'"(artifacts/[^"]+\.json)"', txt)
    assert len(rels) == 24, len(rels)
    units = []
    for i, rel in enumerate(rels):
        p = ROOT / rel
        payload = json.loads(p.read_text())
        assert payload.get("official_test_arrays_read") is False, rel
        assert payload.get("target_selection") == "working", rel
        assert payload.get("candidate_selection") == "length_balanced", rel
        rows = payload["rows"]
        n = len(rows)
        l3 = sum(int(r["labels"]["L3"]) for r in rows)
        l4 = sum(int(r["labels"]["L4"]) for r in rows)
        issued = sum(int(r["labels"]["issued"]) for r in rows)
        units.append({
            "id": f"dev:{i:02d}:{p.name}",
            "domain": "dev",
            "file_id": i,
            "rel_path": rel,
            "file": p.name,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "dataset": payload.get("dataset"),
            "model": payload.get("model"),
            "config_name": payload.get("config_name"),
            "n_rows": n,
            "n_issued": issued,
            "n_L3": l3,
            "n_L4": l4,
            "L3_rate": l3 / n,
            "L4_rate": l4 / n,
            "k": int(math.ceil(0.25 * n)),
            "eligible": bool(l3 / n >= ELIGIBLE_L3_RATE - 1e-12),
            "rows": rows,
        })
    return units


def build_units():
    blocks, load_report = az.load_clean_blocks()
    assert len(blocks) == 42, len(blocks)
    block_meta = az.summarize_block_rows(blocks)
    units = []
    for bk in sorted(blocks):
        rows = blocks[bk]["payload"]["rows"]
        m = block_meta[bk]
        units.append({
            "id": f"block:{bk}",
            "domain": "blocks",
            "block_key": bk,
            "path": blocks[bk]["path"],
            "dataset": m["dataset"],
            "model": m["model"],
            "config_name": m["config_name"],
            "n_rows": m["n_cards"],
            "n_issued": m["n_issued"],
            "n_L3": m["n_L3"],
            "n_L4": m["n_L4"],
            "L3_rate": m["L3_rate"],
            "L4_rate": m["L4_rate"],
            "k": 15,
            "eligible": bool(m["eligible_L3_rate_ge_0.30"]),
            "rows": rows,
            "source": blocks[bk]["source"],
        })
    dev_units = load_dev_files()
    # schema partition assertion
    keys = set(dev_units[0]["rows"][0]["features"].keys())
    assert keys == G0a | G0b | G2 | P_STATIC, sorted(keys ^ (G0a | G0b | G2 | P_STATIC))
    # scores only use allowed features
    for sc in SCORES:
        if sc["kind"] in ("rankavg", "decomp_T_W"):
            feats = set(sc["features"])
            if sc["family"] == "gate_blind":
                assert feats <= G0, (sc["name"], feats - G0)
        if sc["kind"] == "formula":
            assert sc["family"] == "gate_conditioned"
    return {"blocks": units, "dev": dev_units, "load_report": load_report,
            "block_meta": block_meta}


# ---------------------------------------------------------------------------
# Evaluation helpers

def compact_metric(m, k):
    return {
        "selected": int(m["selected"]),
        "coverage": float(m["selected"] / k) if k else None,
        "L3_hits": int(m["L3_hits"]),
        "L3_precision": (float(m["L3_precision"]) if m["L3_precision"] is not None else None),
        "L4_hits": int(m["L4_hits"]),
        "L4_precision": (float(m["L4_precision"]) if m["L4_precision"] is not None else None),
        "L3_wilson_95": m["L3_wilson_95"],
        "L4_wilson_95": m["L4_wilson_95"],
        "pass_L3": bool(m["pass_L3"]),
        "pass_L4": bool(m["pass_L4"]),
    }


def eval_unit_oof(rows, spec, mode):
    """Outer-OOF scores + per-fold calibration/test arrays."""
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    outer = np.full(n, -np.inf, dtype=float)
    folds = []
    for tr, te in az.outer_splits(rows, mode):
        full = score_block_custom(rows, tr, spec)
        te_scores = np.where(issued[te] & np.isfinite(full[te]), full[te], -np.inf)
        outer[te] = te_scores
        inner_full = az.inner_oof_scores(rows, tr, mode, spec)
        tr_idx = tr[issued[tr] & np.isfinite(inner_full[tr])]
        cal_scores = np.asarray(inner_full[tr_idx], float)
        cal_loss = np.asarray(
            [0 if rows[i]["labels"]["L3"] else 1 for i in tr_idx], int
        )
        cal_class = np.asarray([int(rows[i]["true_class"]) for i in tr_idx], int)
        folds.append({
            "tr": tr, "te": te,
            "cal_scores": cal_scores, "cal_loss": cal_loss, "cal_class": cal_class,
            "test_scores": np.asarray(te_scores, float),
            "test_issued": issued[te],
            "test_loss": np.asarray(
                [0 if rows[i]["labels"]["L3"] else 1 for i in te], int
            ),
            "test_class": np.asarray([int(rows[i]["true_class"]) for i in te], int),
            "n_test_rows": int(len(te)),
        })
    return outer, folds


def crc_threshold(cal_scores, cal_loss, alpha, rule="ratio"):
    n = len(cal_scores)
    if n == 0:
        return None
    order = np.argsort(cal_scores, kind="stable")
    s_sorted = cal_scores[order]
    l_sorted = cal_loss[order]
    uniq = np.unique(s_sorted)  # ascending
    starts = np.searchsorted(s_sorted, uniq, side="left")
    S = n - starts
    cum_loss = np.concatenate([[0.0], np.cumsum(l_sorted, dtype=float)])
    E = cum_loss[n] - cum_loss[starts]
    if rule == "ratio":
        r = (E + 1.0) / (S + 1.0)
    else:
        r = (E + 1.0) / (n + 1.0)
    feas = np.where(r <= alpha + 1e-12)[0]
    if len(feas) == 0:
        return None
    return float(uniq[feas[0]])


def fold_crc_stats(fold, lam, alpha):
    te_s = fold["test_scores"]
    issued = fold["test_issued"]
    loss = fold["test_loss"]
    nrows = fold["n_test_rows"]
    if lam is None:
        sel = np.zeros(len(te_s), dtype=bool)
    else:
        sel = issued & np.isfinite(te_s) & (te_s >= lam - 1e-12)
    selected = int(sel.sum())
    errors = int(loss[sel].sum()) if selected else 0
    risk = (errors / selected) if selected > 0 else None
    cov = (selected / nrows) if nrows > 0 else 0.0
    return {
        "sel": sel, "selected": selected, "errors": errors,
        "risk": risk, "coverage": cov,
        "empty": selected == 0,
        "vacuous": (selected > 0 and cov < MIN_COVERAGE - 1e-12),
        "violation": (selected > 0 and risk is not None and risk > alpha + 1e-12),
        "risk_ok": (selected > 0 and risk is not None and risk <= alpha + 1e-12),
        "ok": (selected > 0 and risk is not None and risk <= alpha + 1e-12
               and cov >= MIN_COVERAGE - 1e-12),
    }


def class_accumulate(acc, ds, rows_idx, sel, rows, q):
    """Accumulate per (dataset, true_class): selected, hits, rows."""
    y3 = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
    y4 = np.asarray([int(r["labels"]["L4"]) for r in rows], int)
    cls = np.asarray([int(r["true_class"]) for r in rows], int)
    for i in rows_idx:
        c = str(int(cls[i]))
        key = (ds, c)
        if key not in acc[q]:
            acc[q][key] = {"rows": 0, "selected": 0, "L3_hits": 0, "L4_hits": 0}
        acc[q][key]["rows"] += 1
        if sel[i]:
            acc[q][key]["selected"] += 1
            acc[q][key]["L3_hits"] += int(y3[i])
            acc[q][key]["L4_hits"] += int(y4[i])


def wilson(k, n):
    return az._wilson(int(k), int(n)) if n > 0 else None


def finalize_class_acc(acc, q_levels):
    out = {}
    for q in q_levels:
        ds_map = defaultdict(dict)
        for (ds, c), v in acc[q].items():
            prec = v["L3_hits"] / v["selected"] if v["selected"] > 0 else None
            ds_map[ds][c] = {
                "class_rows": v["rows"], "selected": v["selected"],
                "L3_hits": v["L3_hits"], "L3_precision": prec,
                "L4_hits": v["L4_hits"],
                "L4_precision": (v["L4_hits"] / v["selected"] if v["selected"] > 0 else None),
                "L3_wilson_95": wilson(v["L3_hits"], v["selected"]),
                "coverage_within_class": (v["selected"] / v["rows"] if v["rows"] > 0 else None),
            }
        gaps = {}
        for ds, cmap in ds_map.items():
            feas = [c for c, v in cmap.items() if v["selected"] >= 10]
            if len(feas) >= 2:
                precs = [cmap[c]["L3_precision"] for c in feas]
                gaps[ds] = {
                    "feasible": True,
                    "classes_ge_10_selected": feas,
                    "min_precision": float(min(precs)),
                    "max_precision": float(max(precs)),
                    "gap": float(max(precs) - min(precs)),
                }
            else:
                gaps[ds] = {"feasible": False, "classes_ge_10_selected": feas}
        feas_gaps = [g["gap"] for g in gaps.values() if g["feasible"]]
        out[str(q)] = {
            "per_dataset_class": ds_map,
            "per_dataset_gap": gaps,
            "n_datasets_feasible_gap": len(feas_gaps),
            "mean_gap_feasible_datasets": (float(np.mean(feas_gaps)) if feas_gaps else None),
            "max_gap_feasible_datasets": (float(max(feas_gaps)) if feas_gaps else None),
        }
    return out


def random_unit_key_seed(unit_id):
    return int.from_bytes(
        hashlib.sha256(f"rand|{unit_id}|{SEED}".encode()).digest()[:8], "little"
    )


def random_topk_metrics(rows, ks):
    """Expected precision/pass and per-class accumulations over R_PREC draws."""
    n = len(rows)
    issued_idx = np.where([bool(r["labels"]["issued"]) for r in rows])[0]
    y3 = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
    y4 = np.asarray([int(r["labels"]["L4"]) for r in rows], int)
    cls = np.asarray([int(r["true_class"]) for r in rows], int)
    rng = np.random.default_rng(random_unit_key_seed(rows_unit_id := str(rows[0].get("block_key", "")) + "|" + str(len(rows))))
    # deterministic per-unit RNG: use first row identity + n (caller overrides by passing key)
    out = {}
    draws = [rng.permutation(issued_idx)[:min(k, len(issued_idx))] for k in ks for _ in range(R_PREC)]
    idx = 0
    for k in ks:
        precs, precs4, pass3, pass4 = [], [], [], []
        cls_acc = defaultdict(lambda: [0, 0, 0, 0])  # selected, L3, L4, rows
        # class rows counted once (deterministic)
        for c in sorted(set(cls.tolist())):
            cls_acc[str(c)][3] = int((cls == c).sum())
        for _ in range(R_PREC):
            pick = draws[idx]
            idx += 1
            sel = np.zeros(n, bool)
            sel[pick] = True
            s = len(pick)
            h3 = int((sel & (y3 > 0)).sum())
            h4 = int((sel & (y4 > 0)).sum())
            p3 = h3 / s if s else None
            p4 = h4 / s if s else None
            precs.append(p3)
            precs4.append(p4)
            pass3.append(bool(p3 is not None and p3 >= MIN_PRECISION - 1e-12 and s / n >= MIN_COVERAGE - 1e-12))
            pass4.append(bool(p4 is not None and p4 >= MIN_PRECISION - 1e-12 and s / n >= MIN_COVERAGE - 1e-12))
            for c in sorted(set(cls.tolist())):
                ci = cls == c
                sc = int((sel & ci).sum())
                cls_acc[str(c)][0] += sc
                cls_acc[str(c)][1] += int((sel & ci & (y3 > 0)).sum())
                cls_acc[str(c)][2] += int((sel & ci & (y4 > 0)).sum())
        out[k] = {
            "expected_L3_precision": float(np.mean([p for p in precs if p is not None])),
            "expected_L4_precision": float(np.mean([p for p in precs4 if p is not None])),
            "pass_L3_probability": float(np.mean(pass3)),
            "pass_L4_probability": float(np.mean(pass4)),
            "class_expected": {
                c: {
                    "expected_selected": v[0] / R_PREC,
                    "expected_L3_hits": v[1] / R_PREC,
                    "expected_L4_hits": v[2] / R_PREC,
                    "class_rows": v[3],
                    "L3_precision": (v[1] / v[0] if v[0] > 0 else None),
                } for c, v in cls_acc.items()
            },
        }
    return out


def class_accumulate_key(acc, ds, rows_idx, sel, rows, class_key):
    """Accumulate per (dataset, class from class_key): selected, hits, rows."""
    y3 = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
    y4 = np.asarray([int(r["labels"]["L4"]) for r in rows], int)
    cls = np.asarray([int(r[class_key]) for r in rows], int)
    for i in rows_idx:
        c = str(int(cls[i]))
        key = (ds, c)
        if key not in acc:
            acc[key] = {"rows": 0, "selected": 0, "L3_hits": 0, "L4_hits": 0}
        acc[key]["rows"] += 1
        if sel[i]:
            acc[key]["selected"] += 1
            acc[key]["L3_hits"] += int(y3[i])
            acc[key]["L4_hits"] += int(y4[i])


def unit_class_gap(sel, rows, class_key="true_class", min_sel=5):
    y3 = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
    cls = np.asarray([int(r[class_key]) for r in rows], int)
    precs = []
    classes_used = []
    per_class = {}
    for c in sorted(set(cls.tolist())):
        ci = cls == c
        s = int((sel & ci).sum())
        h = int((sel & ci & (y3 > 0)).sum())
        per_class[str(int(c))] = {
            "selected": s, "L3_hits": h,
            "L3_precision": (h / s if s > 0 else None),
        }
        if s >= min_sel:
            precs.append(h / s)
            classes_used.append(str(int(c)))
    if len(precs) >= 2:
        return {
            "feasible": True,
            "gap": float(max(precs) - min(precs)),
            "min_precision": float(min(precs)),
            "max_precision": float(max(precs)),
            "classes_ge_5_selected": classes_used,
            "per_class": per_class,
        }
    return {"feasible": False, "classes_ge_5_selected": classes_used, "per_class": per_class}


def random_unit_metrics(unit, q_levels):
    """Corrected random baseline: expected precision/pass/class counts over R_PREC draws."""
    rows = unit["rows"]
    n = len(rows)
    issued_idx = np.where([bool(r["labels"]["issued"]) for r in rows])[0]
    y3 = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
    y4 = np.asarray([int(r["labels"]["L4"]) for r in rows], int)
    class_keys = ("true_class", "predicted_class", "target_class")
    class_arrays = {ck: np.asarray([int(r[ck]) for r in rows], int) for ck in class_keys}
    rng = np.random.default_rng(random_unit_key_seed(unit["id"]))
    out = {}
    for q in q_levels:
        kq = int(math.ceil(q * n))
        precs, precs4 = [], []
        pass3, pass4 = [], []
        cls_accs = {ck: defaultdict(lambda: [0.0, 0.0, 0.0, 0]) for ck in class_keys}
        for ck in class_keys:
            arr = class_arrays[ck]
            for c in sorted(set(arr.tolist())):
                cls_accs[ck][str(c)][3] = int((arr == c).sum())
        for _ in range(R_PREC):
            pick = rng.permutation(issued_idx)[: min(kq, len(issued_idx))]
            sel = np.zeros(n, bool)
            sel[pick] = True
            s = len(pick)
            h3 = int((sel & (y3 > 0)).sum())
            h4 = int((sel & (y4 > 0)).sum())
            p3 = h3 / s if s else None
            p4 = h4 / s if s else None
            precs.append(p3)
            precs4.append(p4)
            pass3.append(bool(p3 is not None and p3 >= MIN_PRECISION - 1e-12 and s / n >= MIN_COVERAGE - 1e-12))
            pass4.append(bool(p4 is not None and p4 >= MIN_PRECISION - 1e-12 and s / n >= MIN_COVERAGE - 1e-12))
            for ck in class_keys:
                arr = class_arrays[ck]
                for c in sorted(set(arr.tolist())):
                    ci = arr == c
                    sc = int((sel & ci).sum())
                    cls_accs[ck][str(c)][0] += sc
                    cls_accs[ck][str(c)][1] += int((sel & ci & (y3 > 0)).sum())
                    cls_accs[ck][str(c)][2] += int((sel & ci & (y4 > 0)).sum())
        def pack(cls_acc):
            return {
                c: {
                    "expected_selected": v[0] / R_PREC,
                    "expected_L3_hits": v[1] / R_PREC,
                    "expected_L4_hits": v[2] / R_PREC,
                    "class_rows": v[3],
                    "L3_precision": (v[1] / v[0] if v[0] > 0 else None),
                } for c, v in cls_acc.items()
            }
        out[str(q)] = {
            "k": kq,
            "expected_L3_precision": float(np.mean([p for p in precs if p is not None])) if any(p is not None for p in precs) else None,
            "expected_L4_precision": float(np.mean([p for p in precs4 if p is not None])) if any(p is not None for p in precs4) else None,
            "pass_L3_probability": float(np.mean(pass3)),
            "pass_L4_probability": float(np.mean(pass4)),
            "class_expected": pack(cls_accs["true_class"]),
            "class_expected_by_key": {ck: pack(cls_accs[ck]) for ck in class_keys},
        }
    return out


def crc_random_unit(unit, mode, rules=("ratio", "marginal"), draws=R_CRC):
    """Expected CRC diagnostics for uniform random scores (mode-specific folds)."""
    rows = unit["rows"]
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    loss_all = np.asarray([0 if r["labels"]["L3"] else 1 for r in rows], int)
    splits = az.outer_splits(rows, mode)
    rng = np.random.default_rng(random_unit_key_seed(unit["id"] + "|crc|" + mode))
    res = {
        (alpha, rule): {
            "n_folds": 0.0, "n_folds_empty": 0.0, "n_folds_vacuous": 0.0,
            "n_folds_nonempty": 0.0, "n_folds_violation": 0.0,
            "n_folds_risk_ok": 0.0, "n_folds_ok": 0.0,
            "fold_coverage_sum": 0.0, "selected_sum": 0.0,
            "errors_sum": 0.0, "rows_sum": 0.0,
            "unit_ok": 0.0, "unit_violation": 0.0, "unit_cov_ge_25": 0.0, "n_units": 1.0,
        }
        for alpha in ALPHAS for rule in rules
    }
    for _ in range(draws):
        r = rng.random(n)
        fold_data = []
        for tr, te in splits:
            cal_idx = tr[issued[tr]]
            cal_scores = r[cal_idx]
            cal_loss = loss_all[cal_idx]
            test_scores = r[te]
            test_issued = issued[te]
            test_loss = loss_all[te]
            fold = {
                "test_scores": test_scores, "test_issued": test_issued,
                "test_loss": test_loss, "n_test_rows": int(len(te)),
            }
            fold_data.append((fold, cal_scores, cal_loss))
        for alpha in ALPHAS:
            for rule in rules:
                acc = res[(alpha, rule)]
                unit_sel = 0
                unit_err = 0
                unit_rows = 0
                for fold, cal_scores, cal_loss in fold_data:
                    lam = crc_threshold(cal_scores, cal_loss, alpha, rule)
                    st = fold_crc_stats(fold, lam, alpha)
                    acc["n_folds"] += 1.0
                    acc["n_folds_empty"] += float(st["empty"])
                    acc["n_folds_vacuous"] += float(st["vacuous"])
                    acc["n_folds_nonempty"] += float(not st["empty"])
                    acc["n_folds_violation"] += float(st["violation"])
                    acc["n_folds_risk_ok"] += float(st["risk_ok"])
                    acc["n_folds_ok"] += float(st["ok"])
                    acc["fold_coverage_sum"] += float(st["coverage"])
                    acc["selected_sum"] += float(st["selected"])
                    acc["errors_sum"] += float(st["errors"])
                    acc["rows_sum"] += float(fold["n_test_rows"])
                    unit_sel += st["selected"]
                    unit_err += st["errors"]
                    unit_rows += fold["n_test_rows"]
                pcov = unit_sel / unit_rows if unit_rows else 0.0
                prisk = (unit_err / unit_sel) if unit_sel > 0 else None
                acc["unit_ok"] += float(
                    unit_sel > 0 and prisk is not None and prisk <= alpha + 1e-12
                    and pcov >= MIN_COVERAGE - 1e-12
                )
                acc["unit_violation"] += float(
                    unit_sel > 0 and prisk is not None and prisk > alpha + 1e-12
                )
                acc["unit_cov_ge_25"] += float(pcov >= MIN_COVERAGE - 1e-12)
    for k in res:
        for kk in res[k]:
            res[k][kk] /= float(draws)
    return {f"{alpha:.2f}|{rule}": v for (alpha, rule), v in res.items()}


def lodo_fit_pack(train_rows, spec):
    kind = spec["kind"]
    if kind == "rankavg":
        tr = [r for r in train_rows if r["labels"]["issued"]]
        X = az.feature_matrix(tr, spec["features"])
        return {"kind": kind, "refs": X, "names": spec["features"], "signs": spec["signs"]}
    if kind == "decomp_T_W":
        idx = np.arange(len(train_rows))
        model = az.fit_transport_logistic(train_rows, idx, spec["features"], spec.get("C", 0.1))
        return {"kind": kind, "model": model}
    if kind == "logistic_l4":
        idx = np.arange(len(train_rows))
        model = _fit_logistic(train_rows, idx, spec["features"], "L4", spec.get("C", 0.1))
        return {"kind": kind, "model": model}
    if kind == "formula":
        return {"kind": kind, "feature": spec["feature"], "sign": spec["sign"]}
    raise ValueError(kind)


def lodo_apply(pack, target_rows, spec):
    kind = pack["kind"]
    if kind == "rankavg":
        X = az.feature_matrix(target_rows, pack["names"])
        out = np.zeros(len(target_rows), dtype=float)
        for j in range(len(pack["names"])):
            pc = az.ecdf_percentile(pack["refs"][:, j], X[:, j])
            out += pc if pack["signs"][j] > 0 else (1.0 - pc)
        return out / float(len(pack["names"]))
    if kind == "decomp_T_W":
        pt = az.predict_transport(pack["model"], target_rows)
        W = np.asarray([az.get_feature(r, "W") for r in target_rows], dtype=float)
        return az.average_rank01(pt) + az.average_rank01(W)
    if kind == "logistic_l4":
        return _predict_logistic(pack["model"], target_rows)
    if kind == "formula":
        return np.asarray(
            [pack["sign"] * az.get_feature(r, pack["feature"]) for r in target_rows],
            dtype=float,
        )
    raise ValueError(kind)


def eval_lodo_domain(units, spec):
    datasets = sorted({u["dataset"] for u in units})
    per_unit = {}
    for d in datasets:
        train_rows = [r for u in units if u["dataset"] != d for r in u["rows"]]
        pack = lodo_fit_pack(train_rows, spec)
        for u in units:
            if u["dataset"] != d:
                continue
            rows = u["rows"]
            scores = lodo_apply(pack, rows, spec)
            issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
            masked = np.where(issued & np.isfinite(scores), scores, -np.inf)
            sel = az.select_top_k(masked, issued, u["k"])
            m = az.selection_metrics(sel, rows)
            per_unit[u["id"]] = compact_metric(m, u["k"])
    return per_unit


def paired_bootstrap_ci(diffs, clusters, B=2000, seed=SEED):
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    if n == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    means = diffs[idx].mean(axis=1)
    unit_ci = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    uniq = sorted(set(clusters))
    cluster_ci = None
    if len(uniq) >= 2:
        cluster_indices = {c: [i for i, x in enumerate(clusters) if x == c] for c in uniq}
        sums = np.asarray([diffs[cluster_indices[c]].sum() for c in uniq], dtype=float)
        cnts = np.asarray([len(cluster_indices[c]) for c in uniq], dtype=float)
        m = len(uniq)
        pick = rng.integers(0, m, size=(B, m))
        cs = sums[pick].sum(axis=1)
        cc = cnts[pick].sum(axis=1)
        cmeans = cs / cc
        cluster_ci = [float(np.percentile(cmeans, 2.5)), float(np.percentile(cmeans, 97.5))]
    return {
        "unit_ci_95": unit_ci,
        "cluster_ci_95": cluster_ci,
        "n_units": int(n),
        "n_clusters": len(uniq),
    }


def finalize_class_acc_float(acc, q_levels):
    out = {}
    for q in q_levels:
        ds_map = defaultdict(dict)
        for (ds, c), v in acc[q].items():
            prec = v["L3_hits"] / v["selected"] if v["selected"] > 0 else None
            ds_map[ds][c] = {
                "class_rows": int(v["rows"]), "expected_selected": float(v["selected"]),
                "expected_L3_hits": float(v["L3_hits"]), "L3_precision": prec,
                "L4_precision": (v["L4_hits"] / v["selected"] if v["selected"] > 0 else None),
                "L3_wilson_95": None,
                "coverage_within_class": (v["selected"] / v["rows"] if v["rows"] > 0 else None),
            }
        gaps = {}
        for ds, cmap in ds_map.items():
            feas = [c for c, v in cmap.items() if v["expected_selected"] >= 10]
            if len(feas) >= 2:
                precs = [cmap[c]["L3_precision"] for c in feas]
                gaps[ds] = {
                    "feasible": True, "classes_ge_10_selected": feas,
                    "min_precision": float(min(precs)),
                    "max_precision": float(max(precs)),
                    "gap": float(max(precs) - min(precs)),
                }
            else:
                gaps[ds] = {"feasible": False, "classes_ge_10_selected": feas}
        feas_gaps = [g["gap"] for g in gaps.values() if g["feasible"]]
        out[str(q)] = {
            "per_dataset_class": ds_map,
            "per_dataset_gap": gaps,
            "n_datasets_feasible_gap": len(feas_gaps),
            "mean_gap_feasible_datasets": (float(np.mean(feas_gaps)) if feas_gaps else None),
            "max_gap_feasible_datasets": (float(max(feas_gaps)) if feas_gaps else None),
        }
    return out


def eval_mondrian(units, spec, mode, alpha=0.20):
    """Class-conditional (Mondrian) CRC threshold check on dev units."""
    def empty_acc():
        return {
            (ds, c): {"rows": 0, "selected": 0, "L3_hits": 0}
            for ds in sorted({u["dataset"] for u in units})
            for c in []
        }
    acc_m = defaultdict(lambda: {"rows": 0, "selected": 0, "L3_hits": 0})
    acc_g = defaultdict(lambda: {"rows": 0, "selected": 0, "L3_hits": 0})
    total_rows = 0
    total_selected_m = 0
    total_selected_g = 0
    total_errors_m = 0
    total_errors_g = 0
    for u in units:
        rows = u["rows"]
        outer, folds = eval_unit_oof(rows, spec, mode)
        ds = u["dataset"]
        for f in folds:
            te = f["te"]
            for i_local, gi in enumerate(te):
                c = str(int(f["test_class"][i_local]))
                key = (ds, c)
                acc_m[key]["rows"] += 1
                acc_g[key]["rows"] += 1
            # marginal CRC
            lam_m = crc_threshold(f["cal_scores"], f["cal_loss"], alpha, "ratio")
            st_m = fold_crc_stats(f, lam_m, alpha)
            total_rows += f["n_test_rows"]
            total_selected_m += st_m["selected"]
            total_errors_m += st_m["errors"]
            for i_local, gi in enumerate(te):
                c = str(int(f["test_class"][i_local]))
                if st_m["sel"][i_local]:
                    acc_m[(ds, c)]["selected"] += 1
                    acc_m[(ds, c)]["L3_hits"] += int(f["test_loss"][i_local] == 0)
            # Mondrian CRC
            lam_by_c = {}
            for c in sorted(set(f["cal_class"].tolist())):
                cm = f["cal_class"] == c
                lam_by_c[int(c)] = crc_threshold(
                    f["cal_scores"][cm], f["cal_loss"][cm], alpha, "ratio"
                )
            sel_m = np.zeros(len(te), bool)
            for i_local in range(len(te)):
                c = int(f["test_class"][i_local])
                lam = lam_by_c.get(c)
                if lam is None:
                    continue
                if f["test_issued"][i_local] and np.isfinite(f["test_scores"][i_local]) and f["test_scores"][i_local] >= lam - 1e-12:
                    sel_m[i_local] = True
            total_selected_g += int(sel_m.sum())
            total_errors_g += int((sel_m & (f["test_loss"] > 0)).sum())
            for i_local, gi in enumerate(te):
                c = str(int(f["test_class"][i_local]))
                if sel_m[i_local]:
                    acc_g[(ds, c)]["selected"] += 1
                    acc_g[(ds, c)]["L3_hits"] += int(f["test_loss"][i_local] == 0)

    def gap_summary(acc, min_sel=5):
        ds_map = {}
        for (ds, c), v in acc.items():
            if ds not in ds_map:
                ds_map[ds] = {}
            ds_map[ds][c] = {
                "class_rows": v["rows"], "selected": v["selected"],
                "L3_hits": v["L3_hits"],
                "L3_precision": (v["L3_hits"] / v["selected"] if v["selected"] > 0 else None),
                "coverage_within_class": (v["selected"] / v["rows"] if v["rows"] > 0 else None),
            }
        gaps = {}
        for ds, cmap in ds_map.items():
            feas = [c for c, v in cmap.items() if v["selected"] >= min_sel]
            if len(feas) >= 2:
                precs = [cmap[c]["L3_precision"] for c in feas]
                gaps[ds] = {
                    "feasible": True, "classes_ge_5_selected": feas,
                    "min_precision": float(min(precs)),
                    "max_precision": float(max(precs)),
                    "gap": float(max(precs) - min(precs)),
                }
            else:
                gaps[ds] = {"feasible": False, "classes_ge_5_selected": feas}
        fg = [g["gap"] for g in gaps.values() if g["feasible"]]
        return {
            "per_dataset_class": ds_map,
            "per_dataset_gap": gaps,
            "n_datasets_feasible_gap": len(fg),
            "mean_gap_feasible_datasets": (float(np.mean(fg)) if fg else None),
            "max_gap_feasible_datasets": (float(max(fg)) if fg else None),
        }

    marginal = gap_summary(acc_m)
    mondrian = gap_summary(acc_g)
    marginal.update({
        "overall_coverage": total_selected_m / total_rows if total_rows else None,
        "overall_selected": total_selected_m,
        "pooled_selective_risk": (total_errors_m / total_selected_m if total_selected_m else None),
    })
    mondrian.update({
        "overall_coverage": total_selected_g / total_rows if total_rows else None,
        "overall_selected": total_selected_g,
        "pooled_selective_risk": (total_errors_g / total_selected_g if total_selected_g else None),
    })
    mg = marginal["max_gap_feasible_datasets"]
    gg = mondrian["max_gap_feasible_datasets"]
    gap_reduction = None
    supported = False
    if mg is not None and gg is not None and mg > 0:
        gap_reduction = (mg - gg) / mg
        supported = bool(
            gg <= 0.5 * mg + 1e-12
            and mondrian["overall_coverage"] is not None
            and mondrian["overall_coverage"] >= MIN_COVERAGE - 1e-12
        )
    elif mg is not None and gg is None:
        gap_reduction = None
    return {
        "alpha": alpha, "mode": mode, "score": spec["name"],
        "marginal": marginal, "mondrian": mondrian,
        "max_gap_reduction_fraction": gap_reduction,
        "decision_supported": supported,
    }


# ---------------------------------------------------------------------------
# JSON helpers

def to_py(obj):
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def new_crc_agg():
    return {
        "n_folds": 0, "n_folds_empty": 0, "n_folds_vacuous": 0,
        "n_folds_nonempty": 0, "n_folds_violation": 0,
        "n_folds_risk_ok": 0, "n_folds_ok": 0,
        "fold_coverage_sum": 0.0, "fold_coverages": [],
        "selected_sum": 0, "errors_sum": 0, "rows_sum": 0,
        "n_units": 0, "n_units_cov_ge_25": 0, "n_units_violation": 0,
        "n_units_ok": 0, "per_unit": {},
    }


def summarize_crc_agg(agg, include_per_unit=False):
    nf = agg["n_folds"]
    ne = agg["n_folds_nonempty"]
    out = {
        "n_folds": nf,
        "n_folds_empty": agg["n_folds_empty"],
        "n_folds_vacuous": agg["n_folds_vacuous"],
        "n_folds_nonempty": ne,
        "n_folds_violation": agg["n_folds_violation"],
        "n_folds_risk_ok": agg["n_folds_risk_ok"],
        "n_folds_ok": agg["n_folds_ok"],
        "fold_fraction_empty": (agg["n_folds_empty"] / nf if nf else None),
        "fold_fraction_vacuous": (agg["n_folds_vacuous"] / nf if nf else None),
        "fold_violation_rate_nonempty": (agg["n_folds_violation"] / ne if ne else None),
        "fold_fraction_risk_le_alpha_nonempty": (
            (1.0 - agg["n_folds_violation"] / ne) if ne else None
        ),
        "fold_fraction_risk_le_alpha_all": (agg["n_folds_risk_ok"] / nf if nf else None),
        "fold_fraction_ok_cov25_risk_le_alpha": (agg["n_folds_ok"] / nf if nf else None),
        "mean_fold_coverage": (agg["fold_coverage_sum"] / nf if nf else None),
        "median_fold_coverage": (
            float(np.median(agg["fold_coverages"])) if agg["fold_coverages"] else None
        ),
        "pooled_selected": agg["selected_sum"],
        "pooled_errors": agg["errors_sum"],
        "pooled_rows": agg["rows_sum"],
        "pooled_coverage": (agg["selected_sum"] / agg["rows_sum"] if agg["rows_sum"] else None),
        "pooled_risk": (agg["errors_sum"] / agg["selected_sum"] if agg["selected_sum"] else None),
        "n_units": agg["n_units"],
        "unit_coverage_ge_25_rate": (
            agg["n_units_cov_ge_25"] / agg["n_units"] if agg["n_units"] else None
        ),
        "unit_violation_rate": (
            agg["n_units_violation"] / agg["n_units"] if agg["n_units"] else None
        ),
        "unit_ok_rate": (agg["n_units_ok"] / agg["n_units"] if agg["n_units"] else None),
        "supported_90pct_folds": bool(
            nf > 0 and (agg["n_folds_risk_ok"] / nf) >= 0.90 - 1e-12
        ),
    }
    if include_per_unit:
        out["per_unit"] = agg["per_unit"]
    return out


def unit_metric_value(metrics_domain, score, mode, uid, metric):
    entry = metrics_domain[score][mode][uid]
    if score == RANDOM_NAME:
        return entry.get(
            "expected_L3_precision" if metric == "L3_precision" else "expected_L4_precision"
        )
    return entry.get(metric)


def summarize_unit_metrics(units, m_by_unit, is_random):
    passes3 = []
    passes4 = []
    probs3 = []
    probs4 = []
    prec3 = []
    prec4 = []
    for u in units:
        e = m_by_unit[u["id"]]
        if is_random:
            p3 = e.get("expected_L3_precision")
            p4 = e.get("expected_L4_precision")
            pr3 = e.get("pass_L3_probability", 0.0)
            pr4 = e.get("pass_L4_probability", 0.0)
            if p3 is not None:
                prec3.append(p3)
            if p4 is not None:
                prec4.append(p4)
            probs3.append(pr3)
            probs4.append(pr4)
            passes3.append(bool(pr3 >= 0.5))
            passes4.append(bool(pr4 >= 0.5))
        else:
            if e.get("L3_precision") is not None:
                prec3.append(e["L3_precision"])
            if e.get("L4_precision") is not None:
                prec4.append(e["L4_precision"])
            passes3.append(bool(e["pass_L3"]))
            passes4.append(bool(e["pass_L4"]))
    elig = [u for u in units if u["eligible"]]
    def elig_subset(flags):
        return [f for u, f in zip(units, flags) if u["eligible"]]
    ep3 = elig_subset(passes3)
    ep4 = elig_subset(passes4)
    ds_all = sorted({
        u["dataset"] for u in units
    })
    # dataset passed if all eligible units pass (only datasets with eligible units)
    datasets_all_pass3 = []
    datasets_any_pass3 = []
    for ds in ds_all:
        us = [u for u in units if u["dataset"] == ds]
        eu = [u for u in us if u["eligible"]]
        if not eu:
            continue
        flags = [p for u, p in zip(units, passes3) if u["dataset"] == ds and u["eligible"]]
        if all(flags):
            datasets_all_pass3.append(ds)
        if any(flags):
            datasets_any_pass3.append(ds)
    return {
        "is_random_baseline": bool(is_random),
        "n_units": len(units),
        "pass_L3_count": int(sum(1 for f in passes3 if f)),
        "pass_L3_rate": (sum(1 for f in passes3 if f) / len(units) if units else None),
        "eligible_n": len(elig),
        "eligible_pass_L3_count": int(sum(1 for f in ep3 if f)),
        "eligible_pass_L3_rate": (sum(1 for f in ep3 if f) / len(elig) if elig else None),
        "pass_L4_count": int(sum(1 for f in passes4 if f)),
        "eligible_pass_L4_count": int(sum(1 for f in ep4 if f)),
        "mean_L3_precision": float(np.mean(prec3)) if prec3 else None,
        "mean_L4_precision": float(np.mean(prec4)) if prec4 else None,
        "expected_pass_L3_probability_sum": (float(sum(probs3)) if is_random else None),
        "expected_pass_L4_probability_sum": (float(sum(probs4)) if is_random else None),
        "datasets_all_eligible_pass_L3": datasets_all_pass3,
        "n_datasets_all_eligible_pass_L3": len(datasets_all_pass3),
        "datasets_any_pass_L3": datasets_any_pass3,
        "n_datasets_with_eligible_units": len({
            u["dataset"] for u in units if u["eligible"]
        }),
    }


def dataset_summary(units, per_unit, is_random):
    dsets = sorted({u["dataset"] for u in units})
    out = {}
    for ds in dsets:
        us = [u for u in units if u["dataset"] == ds]
        eu = [u for u in us if u["eligible"]]
        entry = {"n_units": len(us), "n_eligible_units": len(eu)}
        if is_random:
            p3 = [per_unit[u["id"]].get("expected_L3_precision") for u in us]
            p4 = [per_unit[u["id"]].get("expected_L4_precision") for u in us]
            prob3 = [per_unit[u["id"]].get("pass_L3_probability", 0.0) for u in us]
            prob4 = [per_unit[u["id"]].get("pass_L4_probability", 0.0) for u in us]
            ep3 = [per_unit[u["id"]].get("expected_L3_precision") for u in eu]
            eprob3 = [per_unit[u["id"]].get("pass_L3_probability", 0.0) for u in eu]
            entry.update({
                "mean_L3_precision": float(np.mean([x for x in p3 if x is not None])) if us else None,
                "mean_L4_precision": float(np.mean([x for x in p4 if x is not None])) if us else None,
                "worst_L3_precision": float(min([x for x in p3 if x is not None])) if us else None,
                "eligible_mean_L3_precision": float(np.mean([x for x in ep3 if x is not None])) if eu else None,
                "eligible_expected_pass_L3_probability_sum": float(sum(eprob3)) if eu else None,
                "file_pass_L3_count_proxy_prob_ge_0.5": int(sum(1 for x in prob3 if x >= 0.5)),
                "eligible_pass_L3_count_proxy_prob_ge_0.5": int(sum(1 for x in eprob3 if x >= 0.5)),
                "eligible_pass_L4_count_proxy_prob_ge_0.5": int(sum(1 for x in prob4 if x >= 0.5)),
                "datasets_primary_all_eligible_files_pass_L3": (bool(all(x >= 0.5 for x in eprob3)) if eu else None),
                "datasets_majority_eligible_files_pass_L3": (
                    bool(sum(1 for x in eprob3 if x >= 0.5) / len(eu) >= 0.5) if eu else None
                ),
            })
        else:
            p3 = [per_unit[u["id"]]["L3_precision"] for u in us]
            p4 = [per_unit[u["id"]]["L4_precision"] for u in us]
            flags3 = [bool(per_unit[u["id"]]["pass_L3"]) for u in us]
            flags4 = [bool(per_unit[u["id"]]["pass_L4"]) for u in us]
            eflags3 = [bool(per_unit[u["id"]]["pass_L3"]) for u in eu]
            eflags4 = [bool(per_unit[u["id"]]["pass_L4"]) for u in eu]
            ep3 = [per_unit[u["id"]]["L3_precision"] for u in eu]
            entry.update({
                "mean_L3_precision": float(np.mean(p3)) if us else None,
                "mean_L4_precision": float(np.mean(p4)) if us else None,
                "worst_L3_precision": float(min(p3)) if us else None,
                "eligible_mean_L3_precision": float(np.mean(ep3)) if eu else None,
                "pass_L3_count": int(sum(1 for x in flags3 if x)),
                "pass_L4_count": int(sum(1 for x in flags4 if x)),
                "eligible_pass_L3_count": int(sum(1 for x in eflags3 if x)),
                "eligible_pass_L4_count": int(sum(1 for x in eflags4 if x)),
                "datasets_primary_all_eligible_files_pass_L3": (bool(all(eflags3)) if eu else None),
                "datasets_majority_eligible_files_pass_L3": (
                    bool(sum(1 for x in eflags3 if x) / len(eu) >= 0.5) if eu else None
                ),
                "datasets_all_eligible_files_pass_L4": (bool(all(eflags4)) if eu else None),
            })
        out[ds] = entry
    # counts across datasets
    prim = [d for d, v in out.items() if v.get("datasets_primary_all_eligible_files_pass_L3") is True]
    maj = [d for d, v in out.items() if v.get("datasets_majority_eligible_files_pass_L3") is True]
    with_elig = [d for d, v in out.items() if v.get("n_eligible_units", 0) > 0]
    return {
        "per_dataset": out,
        "datasets_primary_pass": sorted(prim),
        "n_datasets_primary_pass": len(prim),
        "n_datasets_with_eligible_units": len(with_elig),
        "datasets_primary_pass_rate_with_eligible": (len(prim) / len(with_elig) if with_elig else None),
        "datasets_majority_pass": sorted(maj),
        "n_datasets_majority_pass": len(maj),
    }


def summarize_both_modes(units, metrics_domain, score):
    is_random = score == RANDOM_NAME
    flags = []
    l4flags = []
    for u in units:
        ml = metrics_domain[score]["loso"][u["id"]]
        mw = metrics_domain[score]["wg"][u["id"]]
        if is_random:
            f = (ml.get("pass_L3_probability", 0.0) >= 0.5 and mw.get("pass_L3_probability", 0.0) >= 0.5)
            f4 = (ml.get("pass_L4_probability", 0.0) >= 0.5 and mw.get("pass_L4_probability", 0.0) >= 0.5)
        else:
            f = bool(ml["pass_L3"] and mw["pass_L3"])
            f4 = bool(ml["pass_L4"] and mw["pass_L4"])
        flags.append(f)
        l4flags.append(f4)
    elig = [u for u in units if u["eligible"]]
    eflags = [f for u, f in zip(units, flags) if u["eligible"]]
    eflags4 = [f for u, f in zip(units, l4flags) if u["eligible"]]
    ds_all = []
    for ds in sorted({u["dataset"] for u in units}):
        eu = [u for u in units if u["dataset"] == ds and u["eligible"]]
        if not eu:
            continue
        fs = [f for u, f in zip(units, flags) if u["dataset"] == ds and u["eligible"]]
        if all(fs):
            ds_all.append(ds)
    return {
        "pass_L3_both_count": int(sum(1 for f in flags if f)),
        "pass_L3_both_rate": (sum(1 for f in flags if f) / len(units) if units else None),
        "eligible_pass_L3_both_count": int(sum(1 for f in eflags if f)),
        "eligible_pass_L3_both_rate": (sum(1 for f in eflags if f) / len(elig) if elig else None),
        "pass_L4_both_count": int(sum(1 for f in l4flags if f)),
        "eligible_pass_L4_both_count": int(sum(1 for f in eflags4 if f)),
        "datasets_all_eligible_pass_L3_both": ds_all,
        "n_datasets_all_eligible_pass_L3_both": len(ds_all),
        "n_datasets_with_eligible_units": len({u["dataset"] for u in elig}),
    }


def main():
    t0 = time.time()
    print("loading saved TRAIN-only artifacts ...", flush=True)
    data = build_units()
    units_by_domain = {"blocks": data["blocks"], "dev": data["dev"]}
    domain_order = ["blocks", "dev"]
    modes = ("loso", "wg")
    print(
        f"blocks={len(data['blocks'])} dev_files={len(data['dev'])} "
        f"datasets_blocks={sorted({u['dataset'] for u in data['blocks']})} "
        f"datasets_dev={sorted({u['dataset'] for u in data['dev']})}",
        flush=True,
    )

    metrics = {
        d: {s: {m: {} for m in modes} for s in ALL_NAMES}
        for d in domain_order
    }
    class_acc = {
        d: {
            s: {
                m: {
                    q: defaultdict(lambda: {"rows": 0, "selected": 0, "L3_hits": 0, "L4_hits": 0})
                    for q in Q_GRID
                }
                for m in modes
            }
            for s in ALL_NAMES if s != RANDOM_NAME
        }
        for d in domain_order
    }
    class_acc_rand = {
        d: {
            q: defaultdict(lambda: {"rows": 0.0, "selected": 0.0, "L3_hits": 0.0, "L4_hits": 0.0})
            for q in Q_GRID
        }
        for d in domain_order
    }
    ALT_CLASS_KEYS = ("predicted_class", "target_class")
    class_acc_alt = {
        d: {
            s: {
                m: {
                    ck: defaultdict(lambda: {"rows": 0, "selected": 0, "L3_hits": 0, "L4_hits": 0})
                    for ck in ALT_CLASS_KEYS
                }
                for m in modes
            }
            for s in ALL_NAMES if s != RANDOM_NAME
        }
        for d in domain_order
    }
    class_acc_rand_alt = {
        d: {
            ck: defaultdict(lambda: {"rows": 0.0, "selected": 0.0, "L3_hits": 0.0, "L4_hits": 0.0})
            for ck in ALT_CLASS_KEYS
        }
        for d in domain_order
    }
    unit_gaps = {
        d: {
            s: {m: {} for m in modes}
            for s in ALL_NAMES if s != RANDOM_NAME
        }
        for d in domain_order
    }

    crc = {}
    for d in domain_order:
        for s in ALL_NAMES:
            for m in modes:
                for rule in ("ratio", "marginal"):
                    for alpha in ALPHAS:
                        crc[(d, s, m, rule, alpha)] = new_crc_agg()

    # --- non-random scores: OOF metrics, class accumulations, CRC ---
    for d in domain_order:
        units = units_by_domain[d]
        for u in units:
            rows = u["rows"]
            issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
            n = len(rows)
            k = u["k"]
            for sc in SCORES:
                name = sc["name"]
                for mode in modes:
                    outer, folds = eval_unit_oof(rows, sc, mode)
                    sel = az.select_top_k(outer, issued, k)
                    m = az.selection_metrics(sel, rows)
                    metrics[d][name][mode][u["id"]] = compact_metric(m, k)
                    for q in Q_GRID:
                        kq = int(math.ceil(q * n))
                        selq = sel if kq == k else az.select_top_k(outer, issued, kq)
                        class_accumulate(
                            class_acc[d][name][mode], u["dataset"], np.arange(n), selq, rows, q
                        )
                        if abs(q - 0.25) < 1e-12:
                            for ck in ALT_CLASS_KEYS:
                                class_accumulate_key(
                                    class_acc_alt[d][name][mode][ck], u["dataset"],
                                    np.arange(n), selq, rows, ck,
                                )
                    unit_gaps[d][name][mode][u["id"]] = unit_class_gap(sel, rows, "true_class", 5)
                    for alpha in ALPHAS:
                        for rule in ("ratio", "marginal"):
                            agg = crc[(d, name, mode, rule, alpha)]
                            unit_sel = 0
                            unit_err = 0
                            unit_rows = 0
                            n_empty = 0
                            for f in folds:
                                lam = crc_threshold(f["cal_scores"], f["cal_loss"], alpha, rule)
                                st = fold_crc_stats(f, lam, alpha)
                                agg["n_folds"] += 1
                                agg["n_folds_empty"] += int(st["empty"])
                                agg["n_folds_vacuous"] += int(st["vacuous"])
                                agg["n_folds_nonempty"] += int(not st["empty"])
                                agg["n_folds_violation"] += int(st["violation"])
                                agg["n_folds_risk_ok"] += int(st["risk_ok"])
                                agg["n_folds_ok"] += int(st["ok"])
                                agg["fold_coverage_sum"] += float(st["coverage"])
                                agg["fold_coverages"].append(float(st["coverage"]))
                                agg["selected_sum"] += int(st["selected"])
                                agg["errors_sum"] += int(st["errors"])
                                agg["rows_sum"] += int(f["n_test_rows"])
                                unit_sel += int(st["selected"])
                                unit_err += int(st["errors"])
                                unit_rows += int(f["n_test_rows"])
                                n_empty += int(st["empty"])
                            pcov = unit_sel / unit_rows if unit_rows else 0.0
                            prisk = (unit_err / unit_sel) if unit_sel > 0 else None
                            agg["n_units"] += 1
                            if pcov >= MIN_COVERAGE - 1e-12:
                                agg["n_units_cov_ge_25"] += 1
                            if prisk is not None and prisk > alpha + 1e-12:
                                agg["n_units_violation"] += 1
                            uok = bool(
                                unit_sel > 0 and prisk is not None
                                and prisk <= alpha + 1e-12 and pcov >= MIN_COVERAGE - 1e-12
                            )
                            if uok:
                                agg["n_units_ok"] += 1
                            if rule == "ratio":
                                agg["per_unit"][u["id"]] = {
                                    "selected": unit_sel, "errors": unit_err,
                                    "rows": unit_rows, "coverage": pcov,
                                    "risk": prisk, "ok": uok,
                                    "violation": bool(prisk is not None and prisk > alpha + 1e-12),
                                    "n_folds_empty": n_empty,
                                }
        print(f"OOF+CRC done for {d}", flush=True)

    # --- random baseline metric/class/CRC ---
    for d in domain_order:
        units = units_by_domain[d]
        for u in units:
            rq = random_unit_metrics(u, Q_GRID)
            q25 = rq[str(0.25)]
            robj = {
                "selected": int(min(u["k"], u["n_issued"])),
                "coverage": min(u["k"], u["n_issued"]) / u["n_rows"] if u["n_rows"] else None,
                "expected_L3_precision": q25["expected_L3_precision"],
                "expected_L4_precision": q25["expected_L4_precision"],
                "pass_L3_probability": q25["pass_L3_probability"],
                "pass_L4_probability": q25["pass_L4_probability"],
            }
            for mode in modes:
                metrics[d][RANDOM_NAME][mode][u["id"]] = dict(robj)
            for q in Q_GRID:
                for c, v in rq[str(q)]["class_expected"].items():
                    key = (u["dataset"], c)
                    e = class_acc_rand[d][q][key]
                    e["rows"] += float(v["class_rows"])
                    e["selected"] += float(v["expected_selected"])
                    e["L3_hits"] += float(v["expected_L3_hits"])
                    e["L4_hits"] += float(v["expected_L4_hits"])
            for ck in ALT_CLASS_KEYS:
                for c, v in rq[str(0.25)]["class_expected_by_key"][ck].items():
                    key = (u["dataset"], c)
                    e = class_acc_rand_alt[d][ck][key]
                    e["rows"] += float(v["class_rows"])
                    e["selected"] += float(v["expected_selected"])
                    e["L3_hits"] += float(v["expected_L3_hits"])
                    e["L4_hits"] += float(v["expected_L4_hits"])
            for mode in modes:
                rres = crc_random_unit(u, mode)
                for key_str, val in rres.items():
                    alpha_s, rule = key_str.split("|")
                    alpha = float(alpha_s)
                    agg = crc[(d, RANDOM_NAME, mode, rule, alpha)]
                    for fld in (
                        "n_folds", "n_folds_empty", "n_folds_vacuous",
                        "n_folds_nonempty", "n_folds_violation",
                        "n_folds_risk_ok", "n_folds_ok", "fold_coverage_sum",
                        "selected_sum", "errors_sum", "rows_sum", "n_units",
                    ):
                        agg[fld] += val[fld]
                    agg["n_units_cov_ge_25"] += val.get("unit_cov_ge_25", 0.0)
                    agg["n_units_violation"] += val.get("unit_violation", 0.0)
                    agg["n_units_ok"] += val.get("unit_ok", 0.0)
        print(f"random baseline done for {d}", flush=True)

    # --- LODO ---
    lodo = {}
    for d in domain_order:
        units = units_by_domain[d]
        lodo[d] = {}
        for sc in SCORES:
            lodo[d][sc["name"]] = eval_lodo_domain(units, sc)
        lodo[d][RANDOM_NAME] = {
            u["id"]: dict(metrics[d][RANDOM_NAME]["loso"][u["id"]]) for u in units
        }
        print(f"LODO done for {d}", flush=True)

    # --- summaries ---
    score_summary = {}
    for d in domain_order:
        units = units_by_domain[d]
        score_summary[d] = {}
        for s in ALL_NAMES:
            is_r = s == RANDOM_NAME
            score_summary[d][s] = {}
            for mode in modes:
                score_summary[d][s][mode] = summarize_unit_metrics(
                    units, metrics[d][s][mode], is_r
                )
            score_summary[d][s]["both_modes"] = summarize_both_modes(units, metrics[d], s)

    # CRC summaries
    crc_summary = {}
    for d in domain_order:
        crc_summary[d] = {}
        for s in ALL_NAMES:
            crc_summary[d][s] = {}
            for mode in modes:
                crc_summary[d][s][mode] = {}
                for rule in ("ratio", "marginal"):
                    crc_summary[d][s][mode][rule] = {}
                    for alpha in ALPHAS:
                        crc_summary[d][s][mode][rule][f"{alpha:.2f}"] = summarize_crc_agg(
                            crc[(d, s, mode, rule, alpha)],
                            include_per_unit=(rule == "ratio"),
                        )

    # LODO summaries
    lodo_summary = {}
    for d in domain_order:
        units = units_by_domain[d]
        lodo_summary[d] = {}
        for s in ALL_NAMES:
            is_r = s == RANDOM_NAME
            ds_sum = dataset_summary(units, lodo[d][s], is_r)
            overall = summarize_unit_metrics(units, lodo[d][s], is_r)
            lodo_summary[d][s] = {
                "overall": overall,
                "dataset_summary": ds_sum,
                "per_unit": lodo[d][s],
            }

    # --- contrasts ---
    contrast_defs = []
    for gc in GC_NAMES:
        for gb in GB_NAMES:
            contrast_defs.append({"name": f"{gc}__minus__{gb}", "type": "pair", "a": gc, "b": gb})
    for s in ALL_NAMES:
        if s != RANDOM_NAME:
            contrast_defs.append({"name": f"{s}__minus__random", "type": "pair", "a": s, "b": RANDOM_NAME})
    contrast_defs.append({"name": "FAMILY_GC_mean__minus__GB_mean", "type": "family"})

    contrasts = {d: {m: {} for m in modes} for d in domain_order}
    for d in domain_order:
        units = units_by_domain[d]
        for mode in modes:
            for metric in ("L3_precision", "L4_precision"):
                contrasts[d][mode][metric] = {}
                for subset in ("all", "eligible"):
                    ust = [u for u in units if (subset == "all" or u["eligible"])]
                    res = {}
                    for cdef in contrast_defs:
                        diffs = []
                        clusters = []
                        for u in ust:
                            if cdef["type"] == "pair":
                                va = unit_metric_value(metrics[d], cdef["a"], mode, u["id"], metric)
                                vb = unit_metric_value(metrics[d], cdef["b"], mode, u["id"], metric)
                                if va is None or vb is None:
                                    continue
                                diffs.append(va - vb)
                            else:
                                gcs = [
                                    unit_metric_value(metrics[d], gc, mode, u["id"], metric)
                                    for gc in GC_NAMES
                                ]
                                gbs = [
                                    unit_metric_value(metrics[d], gb, mode, u["id"], metric)
                                    for gb in GB_NAMES
                                ]
                                if any(x is None for x in gcs + gbs):
                                    continue
                                diffs.append(float(np.mean(gcs) - np.mean(gbs)))
                            clusters.append(u["dataset"])
                        if not diffs:
                            res[cdef["name"]] = {"n_units": 0}
                            continue
                        stats = paired_bootstrap_ci(diffs, clusters, B=2000, seed=SEED)
                        stats["mean_delta"] = float(np.mean(diffs))
                        stats["median_delta"] = float(np.median(diffs))
                        stats["frac_units_positive"] = float(np.mean(np.asarray(diffs) > 0))
                        stats["frac_units_zero"] = float(np.mean(np.asarray(diffs) == 0))
                        res[cdef["name"]] = stats
                    contrasts[d][mode][metric][subset] = res
        print(f"contrasts done for {d}", flush=True)

    # --- class-conditional summaries ---
    class_cond = {}
    for d in domain_order:
        class_cond[d] = {}
        for s in ALL_NAMES:
            class_cond[d][s] = {}
            for mode in modes:
                if s == RANDOM_NAME:
                    class_cond[d][s][mode] = finalize_class_acc_float(class_acc_rand[d], Q_GRID)
                else:
                    class_cond[d][s][mode] = finalize_class_acc(class_acc[d][s][mode], Q_GRID)
        print(f"class-conditional done for {d}", flush=True)

    # --- secondary class variables (top-25%) and per-unit true-class gaps ---
    class_cond_alt = {}
    for d in domain_order:
        class_cond_alt[d] = {}
        for s in ALL_NAMES:
            class_cond_alt[d][s] = {}
            for mode in modes:
                class_cond_alt[d][s][mode] = {}
                for ck in ALT_CLASS_KEYS:
                    if s == RANDOM_NAME:
                        # build dict keyed by 0.25 for the float finalizer
                        acc_q = {0.25: class_acc_rand_alt[d][ck]}
                        class_cond_alt[d][s][mode][ck] = finalize_class_acc_float(acc_q, [0.25])["0.25"]
                    else:
                        class_cond_alt[d][s][mode][ck] = finalize_class_acc(
                            {0.25: class_acc_alt[d][s][mode][ck]}, [0.25]
                        )["0.25"]
    per_unit_gap_summary = {}
    for d in domain_order:
        per_unit_gap_summary[d] = {}
        for s in ALL_NAMES:
            if s == RANDOM_NAME:
                continue
            per_unit_gap_summary[d][s] = {}
            for mode in modes:
                ug = unit_gaps[d][s][mode]
                feas = {uid: v for uid, v in ug.items() if v.get("feasible")}
                gaps = [v["gap"] for v in feas.values()]
                per_unit_gap_summary[d][s][mode] = {
                    "n_units": len(ug),
                    "n_units_feasible_gap_ge5": len(feas),
                    "mean_gap_feasible_units": (float(np.mean(gaps)) if gaps else None),
                    "max_gap_feasible_units": (float(max(gaps)) if gaps else None),
                    "per_unit": ug,
                }
        print(f"secondary class-conditional + per-unit gaps done for {d}", flush=True)

    # --- Mondrian check ---
    mondrian = {}
    for sname in ["H4_decomp_T_W", "PV4_rankavg", "V2_rankavg_mean"]:
        for mode in modes:
            key = f"{sname}|{mode}"
            mondrian[key] = eval_mondrian(data["dev"], SCORE_BY_NAME[sname], mode, 0.20)
    print("Mondrian check done", flush=True)

    # --- decision rules ---
    prim_name = "H4_decomp_T_W__minus__PV4_rankavg"
    prim = contrasts["blocks"]["loso"]["L3_precision"]["all"][prim_name]
    prim_ci = prim.get("cluster_ci_95")
    h1a_confirmed = bool(
        prim["mean_delta"] >= 0.10 - 1e-12 and prim_ci and prim_ci[0] > 0
    )
    h1a_ci_includes_zero = bool(prim_ci and prim_ci[0] <= 0 <= prim_ci[1])
    consistency = {}
    for d in domain_order:
        for mode in modes:
            c = contrasts[d][mode]["L3_precision"]["all"][prim_name]
            ci = c.get("cluster_ci_95")
            consistency[f"{d}|{mode}"] = {
                "mean_delta": c["mean_delta"],
                "cluster_ci_95": ci,
                "unit_ci_95": c.get("unit_ci_95"),
                "meets_delta_ge_0.10_and_ci_excludes_0": bool(
                    c["mean_delta"] >= 0.10 - 1e-12 and ci and ci[0] > 0
                ),
            }
    replicated = bool(all(v["meets_delta_ge_0.10_and_ci_excludes_0"] for v in consistency.values()))
    h1a = {
        "primary_contrast": "H4_decomp_T_W - PV4_rankavg, L3 precision, 42 blocks, LOSO",
        "primary": prim,
        "confirmed": h1a_confirmed,
        "primary_ci_includes_zero": h1a_ci_includes_zero,
        "consistency_checks": consistency,
        "replicated_across_domains_and_modes": replicated,
        "rule": "confirm iff primary delta >= 0.10 and paired 95% cluster-bootstrap CI excludes 0",
    }

    # H1b
    h1b_scores = {}
    for s in ALL_NAMES:
        ds_dev = lodo_summary["dev"][s]["dataset_summary"]
        both_dev = score_summary["dev"][s]["both_modes"]
        ds_blocks = lodo_summary["blocks"][s]["dataset_summary"]
        h1b_scores[s] = {
            "family": ("random_baseline" if s == RANDOM_NAME else SCORE_BY_NAME[s]["family"]),
            "dev_lodo_datasets_primary_pass": ds_dev["datasets_primary_pass"],
            "dev_lodo_n_datasets_primary_pass": ds_dev["n_datasets_primary_pass"],
            "dev_lodo_n_datasets_with_eligible_units": ds_dev["n_datasets_with_eligible_units"],
            "dev_lodo_datasets_majority_pass": ds_dev["datasets_majority_pass"],
            "dev_lodo_n_datasets_majority_pass": ds_dev["n_datasets_majority_pass"],
            "dev_lodo_files_pass_L3": lodo_summary["dev"][s]["overall"]["pass_L3_count"],
            "dev_lodo_eligible_files_pass_L3": lodo_summary["dev"][s]["overall"]["eligible_pass_L3_count"],
            "dev_lodo_mean_L3_precision": lodo_summary["dev"][s]["overall"]["mean_L3_precision"],
            "dev_lodo_mean_L4_precision": lodo_summary["dev"][s]["overall"]["mean_L4_precision"],
            "dev_within_both_modes_datasets_all_eligible_pass": both_dev["datasets_all_eligible_pass_L3_both"],
            "dev_within_both_modes_n_datasets_all_eligible_pass": both_dev["n_datasets_all_eligible_pass_L3_both"],
            "dev_within_both_modes_pass_count": both_dev["pass_L3_both_count"],
            "dev_within_both_modes_eligible_pass_count": both_dev["eligible_pass_L3_both_count"],
            "blocks_lodo_datasets_primary_pass": ds_blocks["datasets_primary_pass"],
            "blocks_lodo_n_datasets_primary_pass": ds_blocks["n_datasets_primary_pass"],
            "blocks_lodo_n_datasets_with_eligible_units": ds_blocks["n_datasets_with_eligible_units"],
            "blocks_lodo_pass_count_all_blocks": lodo_summary["blocks"][s]["overall"]["pass_L3_count"],
            "blocks_lodo_eligible_pass_count": lodo_summary["blocks"][s]["overall"]["eligible_pass_L3_count"],
            "blocks_lodo_mean_L3_precision": lodo_summary["blocks"][s]["overall"]["mean_L3_precision"],
        }
        if s != RANDOM_NAME and SCORE_BY_NAME[s]["family"] == "gate_blind":
            h1b_scores[s]["viable_by_rule"] = bool(
                ds_dev["n_datasets_primary_pass"] >= 6
                and both_dev["n_datasets_all_eligible_pass_L3_both"] >= 6
            )
    viable_gb = [
        s for s in GB_NAMES
        if h1b_scores[s].get("viable_by_rule", False)
    ]
    h1b = {
        "per_score": h1b_scores,
        "gate_blind_viable_scores": viable_gb,
        "conclusion": ("viable_gate_blind_prospect" if viable_gb else "no_viable_gate_blind_prospect"),
        "rule": "gate-blind viable iff LODO L3>=0.80@cov>=0.25 on >=6/8 dev datasets (all eligible files) AND within-dataset both-mode pass on >=6/8 datasets",
        "note": "There are 8 dev datasets; sleep has 0 eligible files (base L3 20.0%), so the primary dataset-pass denominator with eligible files is 7 (reported alongside /8). LODO scoring itself is mode-independent (no within-dataset fold), so the IDEAS.md 'both modes' condition is operationalised via the within-dataset LOSO+WG both-mode dataset pass.",
    }

    # H1c
    h1c_per = {}
    for d in domain_order:
        for s in ALL_NAMES:
            for mode in modes:
                summ = crc_summary[d][s][mode]["ratio"]["0.20"]
                key = f"{d}|{s}|{mode}"
                h1c_per[key] = {
                    "supported_90pct_folds": summ["supported_90pct_folds"],
                    "fold_fraction_risk_le_alpha_all": summ["fold_fraction_risk_le_alpha_all"],
                    "fold_violation_rate_nonempty": summ["fold_violation_rate_nonempty"],
                    "fold_fraction_risk_le_alpha_nonempty": summ["fold_fraction_risk_le_alpha_nonempty"],
                    "fold_fraction_empty": summ["fold_fraction_empty"],
                    "fold_fraction_vacuous": summ["fold_fraction_vacuous"],
                    "fold_fraction_ok_cov25_risk_le_alpha": summ["fold_fraction_ok_cov25_risk_le_alpha"],
                    "mean_fold_coverage": summ["mean_fold_coverage"],
                    "pooled_coverage": summ["pooled_coverage"],
                    "pooled_risk": summ["pooled_risk"],
                    "unit_ok_rate": summ["unit_ok_rate"],
                }
    supported_h1c = [k for k, v in h1c_per.items() if v["supported_90pct_folds"]]
    h1c = {
        "alpha": 0.20,
        "per_domain_score_mode": h1c_per,
        "supported_keys": supported_h1c,
        "any_supported": bool(supported_h1c),
        "conclusion": ("empirically_supported" if supported_h1c else "exchangeability_and_vacuity_failure"),
        "rule": "supported iff realized risk <= alpha on >=90% of held-out folds at alpha=0.20",
        "note": "Strict denominator counts empty folds (no feasible CRC threshold) as failures; fold_violation_rate_nonempty is among folds that selected at least one card. Primary rule is the pre-specified ratio correction (E+1)/(S+1)<=alpha; marginal CRC reference controls expected selected loss, not conditional risk.",
    }

    # H1d
    for key, v in mondrian.items():
        for arm in ("marginal", "mondrian"):
            cells = 0
            zero = 0
            for ds, cmap in v[arm]["per_dataset_class"].items():
                for c, cv in cmap.items():
                    if cv["class_rows"] > 0:
                        cells += 1
                        if cv["selected"] == 0:
                            zero += 1
            v[arm]["class_cells_with_rows"] = cells
            v[arm]["class_cells_zero_selected"] = zero
            v[arm]["zero_selected_class_fraction"] = (zero / cells if cells else None)
        v["substantive_feasible"] = bool(
            v["decision_supported"]
            and (v["mondrian"]["zero_selected_class_fraction"] or 1.0) <= 0.5
        )
    h1d_supported = [k for k, v in mondrian.items() if v["decision_supported"]]
    h1d_substantive = [k for k, v in mondrian.items() if v["substantive_feasible"]]
    h1d = {
        "alpha": 0.20,
        "results": mondrian,
        "supported_keys": h1d_supported,
        "substantively_supported_keys": h1d_substantive,
        "any_supported": bool(h1d_supported),
        "any_substantively_supported": bool(h1d_substantive),
        "conclusion": (
            "supported" if h1d_substantive else (
                "mechanical_rule_fires_but_vacuous_class_deselection"
                if h1d_supported else "not_feasible_at_this_n"
            )
        ),
        "rule": "mechanical rule: max class gap reduced >=50% vs marginal CRC without overall coverage <25%; substantive feasibility additionally flags class deselection (zero_selected_class_fraction > 0.5)",
        "note": "Max gap among classes with >=5 selected excludes deselected classes; Mondrian thresholding at n~60 often selects only the majority class, so the mechanical gap reduction can reflect class deselection/vacuity rather than retained coverage across classes.",
    }

    # data metadata (no rows)
    blocks_meta = [
        {k: v for k, v in u.items() if k != "rows"} for u in data["blocks"]
    ]
    dev_meta = [
        {k: v for k, v in u.items() if k != "rows"} for u in data["dev"]
    ]
    load_report = data["load_report"]
    report = {
        "protocol": "artifacts/prospective_triage_audit_2026_12_24/protocol.md",
        "investigation": "Gate-blind prospective triage audit (TRAIN-only saved artifacts)",
        "official_test_arrays_read": False,
        "aeon_imported": False,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "runtime_seconds": None,
        "config": {
            "modes": list(modes),
            "alphas": ALPHAS,
            "q_grid": Q_GRID,
            "R_PREC": R_PREC,
            "R_CRC": R_CRC,
            "B_bootstrap": 2000,
            "min_precision_pass": MIN_PRECISION,
            "min_coverage": MIN_COVERAGE,
            "eligible_l3_rate": ELIGIBLE_L3_RATE,
        },
        "feature_partition": {
            "G0a_pre_edit": sorted(G0a),
            "G0b_working_pool": sorted(G0b),
            "G0_gate_blind_allowed": sorted(G0),
            "G2_gate_conditioned": sorted(G2),
            "G3_W": ["baseline_W (row field; also target_probability_after)"],
            "P_static_priors_excluded": sorted(P_STATIC),
            "counts": {
                "G0a": len(G0a), "G0b": len(G0b), "G0": len(G0),
                "G2": len(G2), "P": len(P_STATIC), "total": len(G0 | G2 | P_STATIC),
            },
            "schema_partition_asserted_exact": True,
        },
        "scores": SCORES + [{
            "name": RANDOM_NAME, "family": "random_baseline",
            "provenance": "uniform random ranking over issued rows at matched coverage",
            "kind": "random", "draws": R_PREC,
        }],
        "data": {
            "load_report_summary": {
                "n_unique_clean_blocks": load_report["n_unique_clean_blocks"],
                "n_next_files": load_report["n_next_files"],
                "n_rep_files": load_report["n_rep_files"],
                "n_duplicate_keys": load_report["n_duplicate_keys"],
                "official_test_arrays_read": load_report["official_test_arrays_read"],
            },
            "blocks": blocks_meta,
            "dev_files": dev_meta,
        },
        "score_summary": score_summary,
        "circularity_gap": {
            "definition": "paired top-25%-coverage L3/L4 precision difference, gate-conditioned minus gate-blind/random, per unit; mean over units with unit and dataset-cluster bootstrap CIs",
            "contrasts": contrasts,
            "decision_H1a": h1a,
        },
        "lodo": {
            "definition": "leave-one-dataset-out: fit ECDF/logistic on pooled issued rows of other datasets; top-k per held-out block/file",
            "summaries": lodo_summary,
            "decision_H1b": h1b,
        },
        "crc": {
            "definition": "split CRC selective-risk ratio rule (E+1)/(S+1)<=alpha calibrated on inner-OOF outer-train issued rows; marginal reference (E+1)/(n+1)<=alpha",
            "summaries": crc_summary,
            "decision_H1c": h1c,
        },
        "class_conditional": {
            "definition": "per true_class top-k selection within dataset; gap over classes with >=10 selected cards; risk-coverage at q=0.10/0.25/0.50; random baseline expected counts",
            "results": class_cond,
            "secondary_class_variables_top25": class_cond_alt,
            "per_unit_gaps_true_class_q025_ge5": per_unit_gap_summary,
            "mondrian_alpha_0.20": h1d["results"],
            "decision_H1d": {k: v for k, v in h1d.items() if k != "results"},
        },
        "decision_summary": {"H1a": {k: v for k, v in h1a.items() if k != "primary"}, "H1b": h1b, "H1c": h1c, "H1d": {k: v for k, v in h1d.items() if k != "results"}},
        "caveats": [
            "Exploratory/post-hoc: feature partition, scores and rules were pre-specified for this run but informed by prior TRAIN diagnostics; no confirmatory status.",
            "Residual target-selection circularity: every saved row comes from explain_best_target(selection='working'), which ranks targets using (issued, W, target_probability_after, target_probability_before, -target_class); 'gate-blind' is feature-level only and does not imply independence from target selection.",
            "Small n: 60-card blocks, ~40-50 issued cards; dev files 60-120 rows; per-class n is 2-15; top-k pass events are discrete (k=15/23/30).",
            "Non-exchangeability: rows share seeds, windows, donors and dataset/model origins; split-CRC is a stress test/assumption audit, not a distribution-free guarantee; the ratio rule is a pre-specified conservative operationalisation, not an exact theorem for conditional risk.",
            "Dev overlaps with 42-block origins for some datasets (MTW/Bone) and is not an independent external replication; all saved artifacts are TRAIN-only.",
            "No NEW data, no TEST opened, no aeon import, no existing file modified, no VERIFIED claim, no submission decision.",
        ],
    }
    report["runtime_seconds"] = time.time() - t0
    out_path = HERE / "report.json"
    out_path.write_text(json.dumps(to_py(report), indent=1))
    print(f"wrote {out_path} in {report['runtime_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
