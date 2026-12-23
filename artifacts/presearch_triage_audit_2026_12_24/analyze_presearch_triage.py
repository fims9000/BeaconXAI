#!/usr/bin/env python3
"""Pre-search explainability triage ("Refuse Before You Search") — TRAIN-only audit.

Reads ONLY saved TRAIN-only feature JSONs (42 clean blocks + 24 dev files).
Never imports aeon; never opens TEST; writes only under this directory.
Implements protocol.md (6 pre-specified G0 pre-search scores + PV4/H4/SC6/W/random
comparators; within-dataset LOSO/WG, LODO, cost accounting, class-conditional).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AZ_PATH = ROOT / "artifacts/selective_v3_2026_12_22/analyze_v3.py"
spec_az = importlib.util.spec_from_file_location("az", AZ_PATH)
az = importlib.util.module_from_spec(spec_az)
spec_az.loader.exec_module(az)

SEED = 20261224
MIN_PRECISION = 0.80
MIN_COVERAGE = 0.25
G0_FEATURES = [
    "p_target_before", "entropy_before", "p_max_before",
    "margin_top1_top2_before", "target_rank_before", "target_margin_before",
]

SCORES = [
    {"name": "PS_rankavg_core", "family": "presearch_G0", "kind": "rankavg",
     "features": ["p_target_before", "entropy_before", "p_max_before", "margin_top1_top2_before"],
     "signs": [-1, -1, 1, 1]},
    {"name": "PS_rankavg_target", "family": "presearch_G0", "kind": "rankavg",
     "features": ["p_target_before", "target_rank_before", "target_margin_before"],
     "signs": [-1, 1, -1]},
    {"name": "PS_rankavg_all6", "family": "presearch_G0", "kind": "rankavg",
     "features": G0_FEATURES,
     "signs": [-1, -1, 1, 1, 1, -1]},
    {"name": "PS_rankavg_confidence", "family": "presearch_G0", "kind": "rankavg",
     "features": ["p_max_before", "margin_top1_top2_before", "entropy_before"],
     "signs": [1, 1, -1]},
    {"name": "PS_single_p_target_before", "family": "presearch_G0", "kind": "formula",
     "feature": "p_target_before", "sign": -1},
    {"name": "PS_logistic_G0_L3", "family": "presearch_G0", "kind": "logistic_g0_l3",
     "features": G0_FEATURES, "C": 0.1},
    {"name": "PV4_rankavg_disttp_candstd_donor", "family": "postsearch_preverification", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "cand_margin_std", "donor_p_target_work_mean"],
     "signs": [1, 1, 1]},
    {"name": "H4_decomp_T_W", "family": "gate_conditioned_ceiling", "kind": "decomp_T_W", "C": 0.1,
     "features": ["selected_min_target_margin_working", "margin_top1_top2_after",
                  "p_target_after", "cand_margin_std", "dist_work_ratio_target_pool"]},
    {"name": "SC6_rankavg", "family": "gate_conditioned_ceiling", "kind": "rankavg",
     "features": ["p_target_after", "margin_top1_top2_after", "interval_len_frac",
                  "dist_work_ratio_bank", "donor_p_target_work_mean", "target_pool_frac_correct"],
     "signs": [1, 1, -1, 1, 1, 1]},
    {"name": "W_single", "family": "gate_conditioned_ceiling", "kind": "formula",
     "feature": "W", "sign": 1},
]
G0_NAMES = [s["name"] for s in SCORES if s["family"] == "presearch_G0"]
ALL_NAMES = [s["name"] for s in SCORES]
SCORE_BY_NAME = {s["name"]: s for s in SCORES}
RANDOM_NAME = "Random_geometry_matched"

DEV_FILES = [
    "artifacts/mtw_candidate_2026_12_22/features/middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120.json",
    "artifacts/mtw_candidate_2026_12_22/features/middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/mtw_candidate_2026_12_22/features/middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/bone_prob_age_group__extra_trees_current12__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/bone_prob_age_group__logreg_flat__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/flood_modeling1_disc__extra_trees_current12__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/flood_modeling1_disc__logreg_flat__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/features/flood_modeling1_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/features/flood_modeling1_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling2_disc__extra_trees_current12__mixed_b25__length_balanced_120.json",
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling2_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling2_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling3_disc__extra_trees_current12__mixed_b25__length_balanced_120.json",
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling3_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling3_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_regularity_uni__extra_trees_current12__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_regularity_uni__logreg_flat__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_regularity_uni__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_regularity_uni__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_pavement_type_uni__extra_trees_current12__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_pavement_type_uni__logreg_flat__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_pavement_type_uni__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_pavement_type_uni__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    "artifacts/sleep_subsample_screen_2026_12_22/dev/features/sleep__extra_trees_current12__mixed_b25__length_balanced.json",
]


# ---------------------------------------------------------------------------
# Score fitting
# ---------------------------------------------------------------------------
def _fit_logistic(rows, tr_idx, names, target_key, C=0.1):
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    tr = tr_idx[issued[tr_idx]]
    X = az.feature_matrix(rows, names)
    y = np.asarray([int(r["labels"][target_key]) if r["labels"]["issued"] else 0 for r in rows], int)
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
    if spec["kind"] == "logistic_g0_l3":
        model = _fit_logistic(rows, tr_idx, spec["features"], "L3", spec.get("C", 0.1))
        return _predict_logistic(model, rows)
    return az.score_block(rows, tr_idx, spec)


def lodo_score_custom(target_rows, train_rows, spec):
    if spec["kind"] == "logistic_g0_l3":
        tr_idx = np.arange(len(train_rows))
        model = _fit_logistic(train_rows, tr_idx, spec["features"], "L3", spec.get("C", 0.1))
        return _predict_logistic(model, target_rows)
    if spec["kind"] == "formula":
        return np.asarray([spec["sign"] * az.get_feature(r, spec["feature"]) for r in target_rows], dtype=float)
    return az.rank_lodo_score(target_rows, train_rows, spec)


def outer_oof_scores(rows, spec, mode):
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    out = np.full(n, -np.inf, dtype=float)
    for tr, te in az.outer_splits(rows, mode):
        full = score_block_custom(rows, tr, spec)
        out[te] = np.where(issued[te] & np.isfinite(full[te]), full[te], -np.inf)
    return out


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_dev_suite():
    out = []
    for i, rel in enumerate(DEV_FILES):
        p = ROOT / rel
        payload = json.loads(p.read_text())
        assert payload.get("official_test_arrays_read") is False, rel
        assert payload.get("target_selection") == "working", (rel, payload.get("target_selection"))
        assert payload.get("candidate_selection") == "length_balanced", rel
        rows = payload["rows"]
        n = len(rows)
        k = int(math.ceil(0.25 * n))
        n3 = sum(int(r["labels"]["L3"]) for r in rows)
        n4 = sum(int(r["labels"]["L4"]) for r in rows)
        out.append({
            "uid": f"{i}:{p.name}", "file_id": i, "rel_path": rel, "file": p.name,
            "dataset": payload.get("dataset"), "model": payload.get("model"),
            "config_name": payload.get("config_name"), "n_rows": n,
            "n_issued": sum(int(r["labels"]["issued"]) for r in rows),
            "n_L3": n3, "n_L4": n4,
            "L3_rate": n3 / n, "L4_rate": n4 / n, "k": k,
            "eligible": bool(n3 / n >= 0.30 - 1e-12),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "rows": rows,
        })
    return out


def make_block_units(blocks, block_meta):
    units = []
    for bk in sorted(blocks):
        p = blocks[bk]["payload"]
        meta = block_meta[bk]
        rows = p["rows"]
        units.append({
            "uid": bk, "block_key": bk, "dataset": meta["dataset"],
            "model": meta["model"], "config_name": meta["config_name"],
            "n_rows": len(rows), "n_issued": meta["n_issued"],
            "n_L3": meta["n_L3"], "n_L4": meta["n_L4"],
            "L3_rate": meta["L3_rate"], "L4_rate": meta["L4_rate"],
            "k": 15, "eligible": bool(meta["eligible_L3_rate_ge_0.30"]),
            "rows": rows,
        })
    return units


# ---------------------------------------------------------------------------
# Metrics / cost / class helpers
# ---------------------------------------------------------------------------
def _class_stats(sel, rows, var):
    vals = np.asarray([int(r[var]) for r in rows], int)
    y3 = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
    y4 = np.asarray([int(r["labels"]["L4"]) for r in rows], int)
    out_rows = {}
    for c in sorted(set(vals.tolist())):
        ci = vals == c
        k = int((sel & ci).sum())
        h3 = int((sel & ci & (y3 > 0)).sum())
        h4 = int((sel & ci & (y4 > 0)).sum())
        out_rows[str(c)] = {
            "class_rows": int(ci.sum()), "selected": k,
            "L3_hits": h3, "L3_precision": (h3 / k) if k > 0 else None,
            "L3_wilson_95": az._wilson(h3, k) if k > 0 else None,
            "L4_hits": h4, "L4_precision": (h4 / k) if k > 0 else None,
            "coverage": (k / int(ci.sum())) if ci.sum() > 0 else None,
        }
    return out_rows


def eval_selection(sel, rows):
    m = az.selection_metrics(sel, rows)
    m = dict(m)
    calls = np.asarray([float(r.get("model_calls") or 0.0) for r in rows], float)
    total_calls = float(calls.sum())
    sel_calls = float(calls[sel].sum())
    k = int(m["selected"])
    m["total_calls"] = total_calls
    m["selected_calls"] = sel_calls
    m["mean_calls_per_selected"] = (sel_calls / k) if k > 0 else None
    m["avoided_frac"] = (1.0 - sel_calls / total_calls) if total_calls > 0 else None
    m["calls_per_L3"] = (sel_calls / m["L3_hits"]) if m["L3_hits"] > 0 else None
    m["calls_per_L4"] = (sel_calls / m["L4_hits"]) if m["L4_hits"] > 0 else None
    m["class_tables"] = {v: _class_stats(sel, rows, v)
                         for v in ("true_class", "predicted_class", "target_class")}
    m["per_seed_precision_mean"] = m.get("per_seed_precision_mean")
    return m


def random_expected(rows, k, n_draws=200, seed=SEED):
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    idx = np.where(issued)[0]
    n = len(rows)
    k_eff = min(k, len(idx))
    if k_eff <= 0:
        return {"L3_precision": None, "L4_precision": None, "pass_L3": 0.0,
                "pass_L4": 0.0, "coverage": 0.0, "selected_calls": 0.0,
                "mean_calls_per_selected": None, "avoided_frac": None,
                "calls_per_L3": None, "selected": 0.0}
    calls = np.asarray([float(r.get("model_calls") or 0.0) for r in rows], float)
    total_calls = float(calls.sum())
    y3 = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
    y4 = np.asarray([int(r["labels"]["L4"]) for r in rows], int)
    rng = np.random.default_rng(seed)
    p3s, p4s, selcs, cpl3 = [], [], [], []
    pass3 = pass4 = 0
    for _ in range(n_draws):
        s = rng.choice(idx, size=k_eff, replace=False)
        sel = np.zeros(n, bool)
        sel[s] = True
        h3 = int((sel & (y3 > 0)).sum())
        h4 = int((sel & (y4 > 0)).sum())
        p3 = h3 / k_eff
        p4 = h4 / k_eff
        p3s.append(p3); p4s.append(p4)
        sc = float(calls[sel].sum()); selcs.append(sc)
        if h3 > 0:
            cpl3.append(sc / h3)
        if p3 >= MIN_PRECISION - 1e-12 and (k_eff / n) >= MIN_COVERAGE - 1e-12:
            pass3 += 1
        if p4 >= MIN_PRECISION - 1e-12 and (k_eff / n) >= MIN_COVERAGE - 1e-12:
            pass4 += 1
    mcs = float(np.mean(selcs))
    return {
        "L3_precision": float(np.mean(p3s)),
        "L4_precision": float(np.mean(p4s)),
        "pass_L3": pass3 / n_draws,
        "pass_L4": pass4 / n_draws,
        "coverage": k_eff / n,
        "total_calls": total_calls,
        "selected_calls": mcs,
        "mean_calls_per_selected": mcs / k_eff,
        "avoided_frac": (1.0 - mcs / total_calls) if total_calls > 0 else None,
        "calls_per_L3": float(np.mean(cpl3)) if cpl3 else None,
        "calls_per_L4": None,
        "selected": float(k_eff),
    }


def class_conditional_selection(scores, issued, rows, q=0.25):
    vals = np.asarray([int(r["true_class"]) for r in rows], int)
    n = len(rows)
    sel = np.zeros(n, bool)
    for c in sorted(set(vals.tolist())):
        ci = np.where(vals == c)[0]
        quota = int(math.ceil(q * len(ci)))
        cand = ci[issued[ci] & np.isfinite(scores[ci])]
        if quota <= 0 or len(cand) == 0:
            continue
        order = cand[np.argsort(-scores[cand], kind="stable")]
        sel[order[: min(quota, len(order))]] = True
    return sel


def worst_class_precision_from_tables(tables, min_selected=5):
    vals = []
    for c, d in tables.items():
        if d["selected"] >= min_selected and d["L3_precision"] is not None:
            vals.append(d["L3_precision"])
    return (min(vals), max(vals), max(vals) - min(vals), len(vals)) if vals else (None, None, None, 0)


# ---------------------------------------------------------------------------
# Unit-level evaluation
# ---------------------------------------------------------------------------
def evaluate_within(units):
    per_unit = {s: {"loso": {}, "wg": {}} for s in ALL_NAMES}
    q_metrics = {s: {"loso": {}, "wg": {}} for s in ALL_NAMES}
    cc_unit = {s: {"loso": {}, "wg": {}} for s in ALL_NAMES}
    random_per_unit = {}
    for ui, u in enumerate(units):
        rows = u["rows"]
        n = len(rows)
        k = u["k"]
        issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
        random_per_unit[u["uid"]] = random_expected(rows, k, 200, SEED + ui)
        for sname in ALL_NAMES:
            spec = SCORE_BY_NAME[sname]
            for mode in ("loso", "wg"):
                scores = outer_oof_scores(rows, spec, mode)
                sel = az.select_top_k(scores, issued, k)
                m = eval_selection(sel, rows)
                per_unit[sname][mode][u["uid"]] = m
                qres = {}
                for q in (0.10, 0.25, 0.35):
                    kq = max(1, int(math.ceil(q * n)))
                    selq = az.select_top_k(scores, issued, kq)
                    mq = az.selection_metrics(selq, rows)
                    qres[str(q)] = {
                        "L3_precision": mq["L3_precision"], "L4_precision": mq["L4_precision"],
                        "coverage": mq["coverage"], "selected": mq["selected"],
                    }
                q_metrics[sname][mode][u["uid"]] = qres
                sel_cc = class_conditional_selection(scores, issued, rows, 0.25)
                m_cc = eval_selection(sel_cc, rows)
                marg_w = worst_class_precision_from_tables(m["class_tables"]["true_class"], 5)
                cc_w = worst_class_precision_from_tables(m_cc["class_tables"]["true_class"], 5)
                cc_unit[sname][mode][u["uid"]] = {
                    "coverage": m_cc["coverage"],
                    "L3_precision": m_cc["L3_precision"],
                    "worst_class_marginal": marg_w[0],
                    "worst_class_cc": cc_w[0],
                    "n_classes_marginal_ge5": marg_w[3],
                    "n_classes_cc_ge5": cc_w[3],
                    "class_tables_cc": m_cc["class_tables"]["true_class"],
                }
    return per_unit, q_metrics, cc_unit, random_per_unit


def evaluate_lodo(units):
    per_unit = {s: {} for s in ALL_NAMES}
    dsets = sorted({u["dataset"] for u in units})
    for ds in dsets:
        held = [u for u in units if u["dataset"] == ds]
        train_rows = []
        for u in units:
            if u["dataset"] != ds:
                train_rows.extend(u["rows"])
        for sname in ALL_NAMES:
            spec = SCORE_BY_NAME[sname]
            for u in held:
                rows = u["rows"]
                issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                scores = lodo_score_custom(rows, train_rows, spec)
                scores = np.where(issued & np.isfinite(scores), scores, -np.inf)
                sel = az.select_top_k(scores, issued, u["k"])
                m = eval_selection(sel, rows)
                per_unit[sname][u["uid"]] = m
    return per_unit


# ---------------------------------------------------------------------------
# Aggregation / bootstraps
# ---------------------------------------------------------------------------
def _mean_or_none(vals):
    vals = [v for v in vals if v is not None and (not isinstance(v, float) or math.isfinite(v))]
    return float(np.mean(vals)) if vals else None


def summarize_units(units, per_unit_scores):
    elig = [u for u in units if u["eligible"]]
    out = {}
    datasets = sorted({u["dataset"] for u in units})
    for sname in list(per_unit_scores.keys()):
        pm = per_unit_scores[sname]
        pass_units = [u["uid"] for u in units if pm[u["uid"]]["pass_L3"]]
        elig_pass_units = [u["uid"] for u in elig if pm[u["uid"]]["pass_L3"]]
        l4_pass_units = [u["uid"] for u in units if pm[u["uid"]]["pass_L4"]]
        l4_elig_pass = [u["uid"] for u in elig if pm[u["uid"]]["pass_L4"]]
        sel_total = sum(pm[u["uid"]]["selected"] for u in units)
        hits_total = sum(pm[u["uid"]]["L3_hits"] for u in units)
        hits4_total = sum(pm[u["uid"]]["L4_hits"] for u in units)
        ds_sum = {}
        for ds in datasets:
            us = [u for u in units if u["dataset"] == ds]
            ue = [u for u in us if u["eligible"]]
            ds_sum[ds] = {
                "n_units": len(us), "n_eligible": len(ue),
                "units_pass": [u["uid"] for u in us if pm[u["uid"]]["pass_L3"]],
                "eligible_units_pass": [u["uid"] for u in ue if pm[u["uid"]]["pass_L3"]],
                "all_eligible_pass": bool(len(ue) > 0 and all(pm[u["uid"]]["pass_L3"] for u in ue)),
                "majority_eligible_pass": bool(len(ue) > 0 and sum(pm[u["uid"]]["pass_L3"] for u in ue) / len(ue) >= 0.5),
                "mean_L3_precision": _mean_or_none([pm[u["uid"]]["L3_precision"] for u in us]),
                "mean_L4_precision": _mean_or_none([pm[u["uid"]]["L4_precision"] for u in us]),
                "worst_L3_precision": float(min(pm[u["uid"]]["L3_precision"] for u in us)) if us else None,
            }
        out[sname] = {
            "n_units": len(units), "n_eligible": len(elig),
            "pass_count": len(pass_units), "pass_units": pass_units,
            "eligible_pass_count": len(elig_pass_units), "eligible_pass_units": elig_pass_units,
            "eligible_pass_rate": (len(elig_pass_units) / len(elig)) if elig else None,
            "L4_pass_count": len(l4_pass_units), "L4_eligible_pass_count": len(l4_elig_pass),
            "mean_L3_precision": _mean_or_none([pm[u["uid"]]["L3_precision"] for u in units]),
            "mean_L4_precision": _mean_or_none([pm[u["uid"]]["L4_precision"] for u in units]),
            "mean_L3_precision_eligible": _mean_or_none([pm[u["uid"]]["L3_precision"] for u in elig]),
            "mean_L4_precision_eligible": _mean_or_none([pm[u["uid"]]["L4_precision"] for u in elig]),
            "worst_L3_precision": float(min(pm[u["uid"]]["L3_precision"] for u in units)),
            "worst_L4_precision": float(min(pm[u["uid"]]["L4_precision"] for u in units)),
            "pooled_L3_precision": hits_total / sel_total if sel_total else None,
            "pooled_L3_wilson_95": az._wilson(hits_total, sel_total) if sel_total else None,
            "pooled_L4_precision": hits4_total / sel_total if sel_total else None,
            "pooled_L4_wilson_95": az._wilson(hits4_total, sel_total) if sel_total else None,
            "mean_coverage": float(np.mean([pm[u["uid"]]["coverage"] for u in units])),
            "mean_total_calls": _mean_or_none([pm[u["uid"]]["total_calls"] for u in units]),
            "mean_selected_calls": _mean_or_none([pm[u["uid"]]["selected_calls"] for u in units]),
            "mean_mean_calls_per_selected": _mean_or_none([pm[u["uid"]]["mean_calls_per_selected"] for u in units]),
            "mean_avoided_frac": _mean_or_none([pm[u["uid"]]["avoided_frac"] for u in units]),
            "mean_calls_per_L3": _mean_or_none([pm[u["uid"]]["calls_per_L3"] for u in units]),
            "mean_calls_per_L4": _mean_or_none([pm[u["uid"]]["calls_per_L4"] for u in units]),
            "eligible_dataset_all_pass_count": sum(1 for ds in datasets if ds_sum[ds]["all_eligible_pass"]),
            "eligible_dataset_majority_pass_count": sum(1 for ds in datasets if ds_sum[ds]["majority_eligible_pass"]),
            "n_datasets_with_eligible_units": sum(1 for ds in datasets if ds_sum[ds]["n_eligible"] > 0),
            "datasets_all_eligible_pass": [ds for ds in datasets if ds_sum[ds]["all_eligible_pass"]],
            "per_dataset": ds_sum,
        }
    return out


def dataset_primary_pass(units, per_unit_lodo, per_unit_within):
    """Strict combined per dataset: all eligible files pass LODO AND within LOSO AND WG."""
    datasets = sorted({u["dataset"] for u in units})
    out = {}
    for ds in datasets:
        ue = [u for u in units if u["dataset"] == ds and u["eligible"]]
        if not ue:
            out[ds] = {"n_eligible": 0, "lodo_pass": False, "within_both_pass": False, "strict_combined_pass": False}
            continue
        lodo_pass = all(per_unit_lodo[u["uid"]]["pass_L3"] for u in ue)
        within_both = all(per_unit_within["loso"][u["uid"]]["pass_L3"] and per_unit_within["wg"][u["uid"]]["pass_L3"] for u in ue)
        out[ds] = {
            "n_eligible": len(ue),
            "lodo_pass": bool(lodo_pass),
            "within_both_pass": bool(within_both),
            "strict_combined_pass": bool(lodo_pass and within_both),
            "eligible_files_lodo_pass": sum(1 for u in ue if per_unit_lodo[u["uid"]]["pass_L3"]),
            "eligible_files_within_both_pass": sum(1 for u in ue if per_unit_within["loso"][u["uid"]]["pass_L3"] and per_unit_within["wg"][u["uid"]]["pass_L3"]),
        }
    return out


def boot_ci(diff_vals, datasets, B=2000, seed=SEED):
    vals = np.asarray(diff_vals, float)
    n = len(vals)
    if n == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    means = vals[idx].mean(axis=1)
    ci_unit = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    ds_arr = np.asarray(datasets)
    uniq = sorted(set(ds_arr.tolist()))
    groups = {d: np.where(ds_arr == d)[0] for d in uniq}
    cmeans = np.empty(B, float)
    nd = len(uniq)
    for b in range(B):
        chosen = rng.integers(0, nd, size=nd)
        all_idx = np.concatenate([groups[uniq[j]] for j in chosen])
        cmeans[b] = vals[all_idx].mean()
    ci_ds = [float(np.percentile(cmeans, 2.5)), float(np.percentile(cmeans, 97.5))]
    return {"mean_diff": float(vals.mean()), "ci95_unit_bootstrap": ci_unit,
            "ci95_dataset_cluster_bootstrap": ci_ds, "n_units": n, "n_datasets": int(nd)}


def summarize_random(units, rnd):
    elig = [u for u in units if u["eligible"]]
    datasets = sorted({u["dataset"] for u in units})
    pass_sum = float(sum(rnd[u["uid"]]["pass_L3"] for u in units))
    elig_pass_sum = float(sum(rnd[u["uid"]]["pass_L3"] for u in elig))
    l4_pass_sum = float(sum(rnd[u["uid"]]["pass_L4"] for u in units))
    k_total = sum(u["k"] for u in units)
    hits3 = sum(rnd[u["uid"]]["L3_precision"] * u["k"] for u in units)
    hits4 = sum(rnd[u["uid"]]["L4_precision"] * u["k"] for u in units)
    ds_sum = {}
    for ds in datasets:
        us = [u for u in units if u["dataset"] == ds]
        ue = [u for u in us if u["eligible"]]
        ds_sum[ds] = {
            "n_units": len(us), "n_eligible": len(ue),
            "units_pass": [], "eligible_units_pass": [],
            "all_eligible_pass": bool(len(ue) > 0 and all(rnd[u["uid"]]["pass_L3"] >= 1.0 for u in ue)),
            "majority_eligible_pass": bool(len(ue) > 0 and sum(rnd[u["uid"]]["pass_L3"] for u in ue) / len(ue) >= 0.5),
            "mean_L3_precision": _mean_or_none([rnd[u["uid"]]["L3_precision"] for u in us]),
            "mean_L4_precision": _mean_or_none([rnd[u["uid"]]["L4_precision"] for u in us]),
            "worst_L3_precision": float(min(rnd[u["uid"]]["L3_precision"] for u in us)) if us else None,
        }
    return {
        "n_units": len(units), "n_eligible": len(elig),
        "pass_count": pass_sum, "pass_units": [],
        "eligible_pass_count": elig_pass_sum, "eligible_pass_units": [],
        "eligible_pass_rate": (elig_pass_sum / len(elig)) if elig else None,
        "L4_pass_count": l4_pass_sum, "L4_eligible_pass_count": None,
        "mean_L3_precision": _mean_or_none([rnd[u["uid"]]["L3_precision"] for u in units]),
        "mean_L4_precision": _mean_or_none([rnd[u["uid"]]["L4_precision"] for u in units]),
        "mean_L3_precision_eligible": _mean_or_none([rnd[u["uid"]]["L3_precision"] for u in elig]),
        "mean_L4_precision_eligible": _mean_or_none([rnd[u["uid"]]["L4_precision"] for u in elig]),
        "worst_L3_precision": float(min(rnd[u["uid"]]["L3_precision"] for u in units)),
        "worst_L4_precision": float(min(rnd[u["uid"]]["L4_precision"] for u in units)),
        "pooled_L3_precision": hits3 / k_total if k_total else None,
        "pooled_L3_wilson_95": az._wilson(hits3, k_total) if k_total else None,
        "pooled_L4_precision": hits4 / k_total if k_total else None,
        "pooled_L4_wilson_95": az._wilson(hits4, k_total) if k_total else None,
        "mean_coverage": float(np.mean([rnd[u["uid"]]["coverage"] for u in units])),
        "mean_total_calls": _mean_or_none([rnd[u["uid"]]["total_calls"] for u in units]),
        "mean_selected_calls": _mean_or_none([rnd[u["uid"]]["selected_calls"] for u in units]),
        "mean_mean_calls_per_selected": _mean_or_none([rnd[u["uid"]]["mean_calls_per_selected"] for u in units]),
        "mean_avoided_frac": _mean_or_none([rnd[u["uid"]]["avoided_frac"] for u in units]),
        "mean_calls_per_L3": _mean_or_none([rnd[u["uid"]]["calls_per_L3"] for u in units]),
        "mean_calls_per_L4": None,
        "eligible_dataset_all_pass_count": sum(1 for ds in datasets if ds_sum[ds]["all_eligible_pass"]),
        "eligible_dataset_majority_pass_count": sum(1 for ds in datasets if ds_sum[ds]["majority_eligible_pass"]),
        "n_datasets_with_eligible_units": sum(1 for ds in datasets if ds_sum[ds]["n_eligible"] > 0),
        "datasets_all_eligible_pass": [],
        "per_dataset": ds_sum,
    }


def paired_contrasts(units, per_unit_score, per_unit_ref, ref_name):
    uids = [u["uid"] for u in units]
    dsets = [u["dataset"] for u in units]
    out = {}
    for sname in ALL_NAMES:
        diffs = []
        for u in units:
            a = per_unit_score[sname][u["uid"]]
            b = per_unit_ref[u["uid"]]
            diffs.append(float(a["L3_precision"]) - float(b["L3_precision"]))
        out[f"{sname} - {ref_name}"] = boot_ci(diffs, dsets, 2000, SEED)
    return out


def summarize_q_sweep(units, q_metrics):
    out = {}
    for sname in ALL_NAMES:
        out[sname] = {}
        for mode in ("loso", "wg"):
            out[sname][mode] = {}
            for q in ("0.1", "0.25", "0.35"):
                vals3 = [q_metrics[sname][mode][u["uid"]][q]["L3_precision"] for u in units]
                vals4 = [q_metrics[sname][mode][u["uid"]][q]["L4_precision"] for u in units]
                covs = [q_metrics[sname][mode][u["uid"]][q]["coverage"] for u in units]
                out[sname][mode][q] = {
                    "mean_L3_precision": _mean_or_none(vals3),
                    "mean_L4_precision": _mean_or_none(vals4),
                    "mean_coverage": _mean_or_none(covs),
                }
    return out


def summarize_class_conditional(units, per_unit_scores):
    datasets = sorted({u["dataset"] for u in units})
    out = {}
    for sname in ALL_NAMES:
        out[sname] = {}
        for mode in ("loso", "wg"):
            pm = per_unit_scores[sname][mode]
            ds_out = {}
            for ds in datasets:
                us = [u for u in units if u["dataset"] == ds]
                per_class = {}
                for var in ("true_class", "predicted_class", "target_class"):
                    agg = {}
                    for u in us:
                        tabs = pm[u["uid"]]["class_tables"][var]
                        for c, d in tabs.items():
                            a = agg.setdefault(c, {"class_rows": 0, "selected": 0, "L3_hits": 0, "L4_hits": 0})
                            a["class_rows"] += d["class_rows"]
                            a["selected"] += d["selected"]
                            a["L3_hits"] += d["L3_hits"]
                            a["L4_hits"] += d["L4_hits"]
                    per_var = {}
                    for c, a in sorted(agg.items()):
                        prec = (a["L3_hits"] / a["selected"]) if a["selected"] > 0 else None
                        per_var[c] = {
                            **a, "L3_precision": prec,
                            "L3_wilson_95": az._wilson(a["L3_hits"], a["selected"]) if a["selected"] > 0 else None,
                            "coverage": (a["selected"] / a["class_rows"]) if a["class_rows"] > 0 else None,
                        }
                    gap = None
                    elig_prec = [d["L3_precision"] for d in per_var.values() if d["selected"] >= 10 and d["L3_precision"] is not None]
                    if len(elig_prec) >= 2:
                        gap = float(max(elig_prec) - min(elig_prec))
                    per_class[var] = {"classes": per_var, "gap_ge10_selected": gap,
                                      "n_classes_ge10_selected": len(elig_prec)}
                ds_out[ds] = {
                    "n_units": len(us),
                    "true_class": per_class["true_class"],
                    "predicted_class": per_class["predicted_class"],
                    "target_class": per_class["target_class"],
                }
            out[sname][mode] = ds_out
    return out


def summarize_cc_threshold(units, cc_unit):
    out = {}
    datasets = sorted({u["dataset"] for u in units})
    for sname in ALL_NAMES:
        out[sname] = {}
        for mode in ("loso", "wg"):
            per_u = cc_unit[sname][mode]
            vals_cov = [per_u[u["uid"]]["coverage"] for u in units]
            vals_prec = [per_u[u["uid"]]["L3_precision"] for u in units]
            marg_w = [per_u[u["uid"]]["worst_class_marginal"] for u in units if per_u[u["uid"]]["worst_class_marginal"] is not None]
            cc_w = [per_u[u["uid"]]["worst_class_cc"] for u in units if per_u[u["uid"]]["worst_class_cc"] is not None]
            # pooled per dataset over units, class tables from class-conditional selection
            ds_out = {}
            improved_units = 0
            comparable = 0
            for u in units:
                a = per_u[u["uid"]]["worst_class_marginal"]
                b = per_u[u["uid"]]["worst_class_cc"]
                if a is not None and b is not None:
                    comparable += 1
                    if b > a + 1e-12:
                        improved_units += 1
            for ds in datasets:
                us = [u for u in units if u["dataset"] == ds]
                agg = {}
                for u in us:
                    for c, d in per_u[u["uid"]]["class_tables_cc"].items():
                        a = agg.setdefault(c, {"class_rows": 0, "selected": 0, "L3_hits": 0})
                        a["class_rows"] += d["class_rows"]
                        a["selected"] += d["selected"]
                        a["L3_hits"] += d["L3_hits"]
                precs = []
                classes = {}
                for c, a in sorted(agg.items()):
                    prec = a["L3_hits"] / a["selected"] if a["selected"] > 0 else None
                    classes[c] = {**a, "L3_precision": prec,
                                  "L3_wilson_95": az._wilson(a["L3_hits"], a["selected"]) if a["selected"] > 0 else None}
                    if a["selected"] >= 10 and prec is not None:
                        precs.append(prec)
                ds_out[ds] = {
                    "classes": classes,
                    "worst_class_precision_ge10_selected": min(precs) if precs else None,
                    "class_gap_ge10_selected": (max(precs) - min(precs)) if len(precs) >= 2 else None,
                }
            out[sname][mode] = {
                "mean_coverage": _mean_or_none(vals_cov),
                "mean_L3_precision": _mean_or_none(vals_prec),
                "mean_worst_class_marginal": _mean_or_none(marg_w),
                "mean_worst_class_cc": _mean_or_none(cc_w),
                "n_units_comparable": comparable,
                "n_units_worst_class_improved": improved_units,
                "coverage_ge_0_25": bool(_mean_or_none(vals_cov) is not None and _mean_or_none(vals_cov) >= 0.25 - 1e-9),
                "coverage_loss_lt_25pct_vs_marginal": bool(_mean_or_none(vals_cov) is not None and _mean_or_none(vals_cov) >= 0.75 * 0.25),
                "per_dataset": ds_out,
            }
    return out


def main():
    t0 = time.time()
    blocks, load_report = az.load_clean_blocks()
    assert len(blocks) == 42, len(blocks)
    block_meta = az.summarize_block_rows(blocks)
    units_blocks = make_block_units(blocks, block_meta)
    dev = load_dev_suite()
    units_dev = dev
    print(f"blocks={len(units_blocks)} dev_files={len(units_dev)} datasets_dev={len(set(u['dataset'] for u in units_dev))}", flush=True)

    suites = {"blocks": units_blocks, "dev": units_dev}
    report_suites = {}
    for suite_name, units in suites.items():
        print(f"[{suite_name}] within...", flush=True)
        per_unit, q_metrics, cc_unit, random_per_unit = evaluate_within(units)
        print(f"[{suite_name}] lodo...", flush=True)
        per_unit_lodo = evaluate_lodo(units)

        within_summary = {}
        for mode in ("loso", "wg"):
            pm = {s: per_unit[s][mode] for s in ALL_NAMES}
            within_summary[mode] = summarize_units(units, pm)
        lodo_summary = summarize_units(units, per_unit_lodo)

        # random baseline summary (expectations over draws; not integer pass counts)
        rnd_summary = summarize_random(units, random_per_unit)
        within_summary["loso"][RANDOM_NAME] = rnd_summary
        within_summary["wg"][RANDOM_NAME] = rnd_summary
        lodo_summary[RANDOM_NAME] = rnd_summary

        # Paired contrasts vs PV4 and random, per mode; LODO mode-independent (use loso placeholder)
        paired = {}
        for mode in ("loso", "wg"):
            pm = {s: per_unit[s][mode] for s in ALL_NAMES}
            paired[mode] = {
                "vs_PV4": paired_contrasts(units, pm, pm["PV4_rankavg_disttp_candstd_donor"], "PV4"),
                "vs_random": paired_contrasts(units, pm, random_per_unit, RANDOM_NAME),
            }
        paired["lodo_vs_PV4"] = paired_contrasts(units, per_unit_lodo, per_unit_lodo["PV4_rankavg_disttp_candstd_donor"], "PV4")
        paired["lodo_vs_random"] = paired_contrasts(units, per_unit_lodo, random_per_unit, RANDOM_NAME)

        # LODO dataset pass table (dev / blocks)
        lodo_dataset_pass = {}
        for sname in ALL_NAMES:
            lodo_dataset_pass[sname] = dataset_primary_pass(units, per_unit_lodo[sname],
                                                            {"loso": per_unit[sname]["loso"], "wg": per_unit[sname]["wg"]})
        # strict counts
        lodo_counts = {}
        for sname in ALL_NAMES:
            dpass = lodo_dataset_pass[sname]
            lodo_counts[sname] = {
                "datasets_total": len(dpass),
                "datasets_with_eligible_units": sum(1 for d in dpass.values() if d["n_eligible"] > 0),
                "lodo_datasets_pass": sum(1 for d in dpass.values() if d["lodo_pass"]),
                "within_both_datasets_pass": sum(1 for d in dpass.values() if d["within_both_pass"]),
                "strict_combined_datasets_pass": sum(1 for d in dpass.values() if d["strict_combined_pass"]),
                "strict_combined_datasets_pass_6_of_8": bool(sum(1 for d in dpass.values() if d["strict_combined_pass"]) >= 6),
                "per_dataset": dpass,
            }

        def _compact(m):
            return {k: m.get(k) for k in (
                "selected", "coverage", "L3_hits", "L3_precision", "L3_wilson_95",
                "L4_hits", "L4_precision", "L4_wilson_95", "pass_L3", "pass_L4",
                "mean_calls_per_selected", "calls_per_L3", "calls_per_L4", "avoided_frac",
                "total_calls", "selected_calls")}
        per_unit_report = {sname: {
            "loso": {uid: _compact(m) for uid, m in per_unit[sname]["loso"].items()},
            "wg": {uid: _compact(m) for uid, m in per_unit[sname]["wg"].items()},
        } for sname in ALL_NAMES}
        per_unit_lodo_report = {sname: {uid: _compact(m) for uid, m in per_unit_lodo[sname].items()}
                                for sname in ALL_NAMES}
        report_suites[suite_name] = {
            "n_units": len(units),
            "n_eligible_units": sum(1 for u in units if u["eligible"]),
            "unit_meta": [{k: v for k, v in u.items() if k != "rows"} for u in units],
            "within": within_summary,
            "lodo": lodo_summary,
            "per_unit_within": per_unit_report,
            "per_unit_lodo": per_unit_lodo_report,
            "lodo_dataset_pass": lodo_counts,
            "paired_contrasts": paired,
            "q_sweep": summarize_q_sweep(units, q_metrics),
            "class_conditional": summarize_class_conditional(units, per_unit),
            "class_conditional_threshold": summarize_cc_threshold(units, cc_unit),
            "random_per_unit": random_per_unit,
        }
        print(f"[{suite_name}] done", flush=True)

    # decision summary
    decisions = {}
    for suite_name in ("dev", "blocks"):
        rs = report_suites[suite_name]
        per_score = {}
        pv4_mode = {
            "loso": rs["within"]["loso"]["PV4_rankavg_disttp_candstd_donor"],
            "wg": rs["within"]["wg"]["PV4_rankavg_disttp_candstd_donor"],
        }
        for sname in G0_NAMES:
            sm = {
                "loso": rs["within"]["loso"][sname],
                "wg": rs["within"]["wg"][sname],
            }
            branch_A = bool(rs["lodo_dataset_pass"][sname]["strict_combined_datasets_pass_6_of_8"])
            # looser: lodo>=6 AND within both-mode datasets pass >=6
            loose_A = bool(rs["lodo_dataset_pass"][sname]["lodo_datasets_pass"] >= 6 and
                           rs["lodo_dataset_pass"][sname]["within_both_datasets_pass"] >= 6)
            # cost branch: precision within 5pp vs PV4 in both modes and >=40% cut mean selected calls vs PV4 selected-subset
            prec_ok = all(
                sm[m]["mean_L3_precision"] is not None and
                sm[m]["mean_L3_precision"] >= pv4_mode[m]["mean_L3_precision"] - 0.05
                for m in ("loso", "wg")
            )
            pv4_calls = float(np.mean([pv4_mode[m]["mean_mean_calls_per_selected"] for m in ("loso", "wg")]))
            s_calls = float(np.mean([sm[m]["mean_mean_calls_per_selected"] for m in ("loso", "wg")]))
            cut_vs_pv4_selected = 1.0 - s_calls / pv4_calls if pv4_calls > 0 else None
            cut_vs_full = 1.0 - s_calls / float(pv4_mode["loso"]["mean_total_calls"]) if pv4_mode["loso"]["mean_total_calls"] > 0 else None
            branch_B = bool(prec_ok and cut_vs_pv4_selected is not None and cut_vs_pv4_selected >= 0.40)
            cc = rs["class_conditional_threshold"][sname]
            cc_fail_loso = bool(cc["loso"]["coverage_loss_lt_25pct_vs_marginal"] and
                                (cc["loso"]["mean_worst_class_cc"] is not None and
                                 cc["loso"]["mean_worst_class_marginal"] is not None and
                                 cc["loso"]["mean_worst_class_cc"] <= cc["loso"]["mean_worst_class_marginal"] + 1e-12))
            per_score[sname] = {
                "branch_A_strict_lodo_both_modes_6of8": branch_A,
                "branch_A_loose_lodo_and_within_6of8": loose_A,
                "branch_B_cost_precision_within_5pp_cut_ge40pct": branch_B,
                "precision_ok_both_modes": prec_ok,
                "cost_cut_vs_PV4_selected_subset": cut_vs_pv4_selected,
                "cost_cut_vs_PV4_full_search_actual": cut_vs_full,
                "class_conditional_fails_loso": cc_fail_loso,
                "supported": bool((branch_A or loose_A or branch_B) and not cc_fail_loso),
            }
        decisions[suite_name] = per_score

    report = {
        "protocol": "artifacts/presearch_triage_audit_2026_12_24/protocol.md",
        "investigation": "Dreamer Rank 2 pre-search triage (Refuse Before You Search) on saved TRAIN-only artifacts",
        "official_test_arrays_read": False,
        "aeon_imported": False,
        "seed": SEED,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scores": SCORES,
        "g0_features": G0_FEATURES,
        "load_report_summary": {
            "n_unique_clean_blocks": load_report["n_unique_clean_blocks"],
            "n_next_files": load_report["n_next_files"],
            "n_rep_files": load_report["n_rep_files"],
            "n_duplicate_keys": load_report["n_duplicate_keys"],
            "official_test_arrays_read": load_report["official_test_arrays_read"],
            "n_dev_files": len(dev),
            "dev_datasets": sorted({u["dataset"] for u in dev}),
            "total_model_calls_blocks": float(sum(float(r.get("model_calls") or 0) for u in units_blocks for r in u["rows"])),
            "total_model_calls_dev": float(sum(float(r.get("model_calls") or 0) for u in units_dev for r in u["rows"])),
        },
        "suites": report_suites,
        "decision_summary": decisions,
        "runtime_seconds": time.time() - t0,
    }
    (HERE / "report.json").write_text(json.dumps(report, indent=1))
    print("wrote report.json runtime_s=%.1f" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
