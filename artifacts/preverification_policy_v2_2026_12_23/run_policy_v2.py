#!/usr/bin/env python3
"""Strictly pre-verification selective policy v2 (TRAIN-only saved artifacts).

Reads only saved TRAIN-only feature JSONs (42 clean blocks + 24 multi-dataset
dev files). Never imports aeon; never opens TEST. Writes only under this dir.
Implements protocol.md; evaluates 10 pre-specified scores + PV4/H4/SC6/W.
"""
from __future__ import annotations
import hashlib, importlib.util, json, math, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AZ_PATH = ROOT / "artifacts/selective_v3_2026_12_22/analyze_v3.py"
spec = importlib.util.spec_from_file_location("az", AZ_PATH)
az = importlib.util.module_from_spec(spec)
spec.loader.exec_module(az)
ORIG_SCORE_BLOCK = az.score_block

# ---------------------------------------------------------------------------
# Score kinds: rankavg / logistic_l3 / logistic_l4 / existing decomp_T_W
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
    kind = spec["kind"]
    if kind in ("logistic_l3", "logistic_l4"):
        tgt = "L3" if kind == "logistic_l3" else "L4"
        model = _fit_logistic(rows, tr_idx, spec["features"], tgt, spec.get("C", 0.1))
        return _predict_logistic(model, rows)
    return ORIG_SCORE_BLOCK(rows, tr_idx, spec)

az.score_block = score_block_custom

# ---------------------------------------------------------------------------
# Pre-specified family (10 new) + comparators (4)
# ---------------------------------------------------------------------------
NEW_SCORES = [
    {"name": "V2_rankavg_mean", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "cand_margin_std", "donor_p_target_work_mean", "cand_margin_mean"],
     "signs": [1, 1, 1, 1]},
    {"name": "V2_rankavg_donormin", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "cand_margin_std", "donor_p_target_work_mean", "donor_p_target_work_min"],
     "signs": [1, 1, 1, 1]},
    {"name": "V2_rankavg_bank", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "dist_work_ratio_bank", "cand_margin_std", "donor_p_target_work_mean"],
     "signs": [1, 1, 1, 1]},
    {"name": "V2_rankavg_prob", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "cand_margin_std", "donor_p_target_work_mean", "p_target_before", "entropy_before"],
     "signs": [1, 1, 1, -1, -1]},
    {"name": "V2_rankavg_search", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "cand_margin_std", "donor_p_target_work_mean", "n_working_candidates", "audited_fraction"],
     "signs": [1, 1, 1, -1, 1]},
    {"name": "V2_rankavg_margins", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "cand_margin_std", "cand_margin_mean", "cand_margin_min", "donor_p_target_work_mean"],
     "signs": [1, 1, 1, -1, 1]},
    {"name": "V2_rankavg_distwork", "kind": "rankavg",
     "features": ["dist_work_max", "dist_work_mean", "cand_margin_std", "donor_p_target_work_mean", "p_target_before"],
     "signs": [1, 1, 1, 1, -1]},
    {"name": "V2_rankavg_broad", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "dist_work_ratio_bank", "dist_work_max", "cand_margin_std",
                  "donor_p_target_work_mean", "donor_p_target_work_min", "p_target_before", "entropy_before"],
     "signs": [1, 1, 1, 1, 1, 1, -1, -1]},
    {"name": "V2_logistic_L3", "kind": "logistic_l3", "C": 0.1,
     "features": ["dist_work_ratio_target_pool", "dist_work_ratio_bank", "cand_margin_std",
                  "donor_p_target_work_mean", "donor_p_target_work_min", "p_target_before",
                  "entropy_before", "n_working_candidates", "audited_fraction"]},
    {"name": "V2_logistic_L4", "kind": "logistic_l4", "C": 0.1,
     "features": ["dist_work_ratio_target_pool", "dist_work_ratio_bank", "cand_margin_std",
                  "donor_p_target_work_mean", "donor_p_target_work_min", "p_target_before",
                  "entropy_before", "n_working_candidates", "audited_fraction"]},
]

COMPARATORS = [
    {"name": "PV4_rankavg_disttp_candstd_donor", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "cand_margin_std", "donor_p_target_work_mean"],
     "signs": [1, 1, 1]},
    {"name": "H4_decomp_T_W", "kind": "decomp_T_W", "C": 0.1,
     "features": ["selected_min_target_margin_working", "margin_top1_top2_after",
                  "p_target_after", "cand_margin_std", "dist_work_ratio_target_pool"]},
    {"name": "SC6_rankavg", "kind": "rankavg",
     "features": ["p_target_after", "margin_top1_top2_after", "interval_len_frac",
                  "dist_work_ratio_bank", "donor_p_target_work_mean", "target_pool_frac_correct"],
     "signs": [1, 1, -1, 1, 1, 1]},
    {"name": "W_single", "kind": "formula", "feature": "W", "sign": 1},
]
ALL_SCORES = NEW_SCORES + COMPARATORS

# ---------------------------------------------------------------------------
# Dev suite (pre-specified in protocol.md section 1.2)
# ---------------------------------------------------------------------------
DEV_FILES = [
    # middle_phalanx_tw (3 x 120)
    "artifacts/mtw_candidate_2026_12_22/features/middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120.json",
    "artifacts/mtw_candidate_2026_12_22/features/middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/mtw_candidate_2026_12_22/features/middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    # bone_prob_age_group (2)
    "artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/bone_prob_age_group__extra_trees_current12__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/bone_prob_age_group__logreg_flat__mixed_b25__length_balanced.json",
    # flood_modeling1_disc (4)
    "artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/flood_modeling1_disc__extra_trees_current12__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/flood_modeling1_disc__logreg_flat__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/features/flood_modeling1_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/features/flood_modeling1_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    # flood_modeling2_disc (3)
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling2_disc__extra_trees_current12__mixed_b25__length_balanced_120.json",
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling2_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling2_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    # flood_modeling3_disc (3)
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling3_disc__extra_trees_current12__mixed_b25__length_balanced_120.json",
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling3_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/flood_modeling3_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    # asphalt_regularity_uni (4)
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_regularity_uni__extra_trees_current12__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_regularity_uni__logreg_flat__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_regularity_uni__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_regularity_uni__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    # asphalt_pavement_type_uni (4; last two are 90 rows)
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_pavement_type_uni__extra_trees_current12__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_pavement_type_uni__logreg_flat__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_pavement_type_uni__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_pavement_type_uni__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
    # sleep (1)
    "artifacts/sleep_subsample_screen_2026_12_22/dev/features/sleep__extra_trees_current12__mixed_b25__length_balanced.json",
]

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
        out.append({
            "file_id": i,
            "rel_path": rel,
            "file": p.name,
            "dataset": payload.get("dataset"),
            "model": payload.get("model"),
            "config_name": payload.get("config_name"),
            "n_rows": n,
            "n_issued": sum(int(r["labels"]["issued"]) for r in rows),
            "n_L3": sum(int(r["labels"]["L3"]) for r in rows),
            "n_L4": sum(int(r["labels"]["L4"]) for r in rows),
            "L3_rate": sum(int(r["labels"]["L3"]) for r in rows) / n,
            "L4_rate": sum(int(r["labels"]["L4"]) for r in rows) / n,
            "k": k,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "rows": rows,
        })
    return out

# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def outer_oof_scores(rows, spec_score, mode):
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    out = np.full(n, -np.inf, dtype=float)
    for tr, te in az.outer_splits(rows, mode):
        full = score_block_custom(rows, tr, spec_score)
        out[te] = np.where(issued[te] & np.isfinite(full[te]), full[te], -np.inf)
    return out


def eval_rows_topk(rows, spec_score, mode, k):
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    scores = outer_oof_scores(rows, spec_score, mode)
    sel = az.select_top_k(scores, issued, k)
    return az.selection_metrics(sel, rows)


def compact_metric(m):
    return {
        "selected": m["selected"],
        "L3_hits": m["L3_hits"],
        "L3_precision": m["L3_precision"],
        "L4_hits": m["L4_hits"],
        "L4_precision": m["L4_precision"],
        "L3_wilson_95": m["L3_wilson_95"],
        "L4_wilson_95": m["L4_wilson_95"],
        "pass_L3": m["pass_L3"],
        "pass_L4": m["pass_L4"],
        "n_seeds_prec_ge_0.80": m["n_seeds_prec_ge_0.80"],
    }


def eval_42blocks(blocks, block_meta):
    keys = sorted(blocks)
    elig = [bk for bk in keys if block_meta[bk]["eligible_L3_rate_ge_0.30"]]
    out = {}
    for sc in ALL_SCORES:
        name = sc["name"]
        per = {}
        for mode in ("loso", "wg"):
            per[mode] = {}
            for bk in keys:
                rows = blocks[bk]["payload"]["rows"]
                issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                seeds = np.asarray([int(r["seed"]) for r in rows], int)
                scores = outer_oof_scores(rows, sc, mode)
                sel = az.select_top_k(scores, issued, 15)
                m = az.selection_metrics(sel, rows)
                sel_seed = az.select_top25_seed(scores, issued, seeds)
                ms = az.selection_metrics(sel_seed, rows)
                per[mode][bk] = {"top25_pooled": compact_metric(m),
                                 "top25_seed": compact_metric(ms)}
        agg = {}
        for policy in ("top25_pooled", "top25_seed"):
            a = {}
            for mode in ("loso", "wg"):
                pm = {bk: per[mode][bk][policy] for bk in keys}
                pb = [bk for bk in keys if pm[bk]["pass_L3"]]
                epb = [bk for bk in elig if pm[bk]["pass_L3"]]
                l4b = [bk for bk in keys if pm[bk]["pass_L4"]]
                l4eb = [bk for bk in elig if pm[bk]["pass_L4"]]
                def mean_prec(bks, field):
                    vals = [pm[bk][field] for bk in bks if pm[bk][field] is not None]
                    return float(np.mean(vals)) if vals else None
                a[mode] = {
                    "pass_count": len(pb), "pass_blocks": pb,
                    "eligible_pass_count": len(epb), "eligible_pass_blocks": epb,
                    "eligible_pass_rate": len(epb) / len(elig) if elig else None,
                    "mean_L3_precision_all": mean_prec(keys, "L3_precision"),
                    "mean_L3_precision_eligible": mean_prec(elig, "L3_precision"),
                    "mean_L4_precision_all": mean_prec(keys, "L4_precision"),
                    "mean_L4_precision_eligible": mean_prec(elig, "L4_precision"),
                    "L4_pass_count": len(l4b), "L4_pass_blocks": l4b,
                    "L4_eligible_pass_count": len(l4eb), "L4_eligible_pass_blocks": l4eb,
                }
            both_pb = sorted(set(a["loso"]["pass_blocks"]) & set(a["wg"]["pass_blocks"]))
            both_epb = [bk for bk in both_pb if block_meta[bk]["eligible_L3_rate_ge_0.30"]]
            both_l4b = sorted(set(a["loso"]["L4_pass_blocks"]) & set(a["wg"]["L4_pass_blocks"]))
            both_l4eb = [bk for bk in both_l4b if block_meta[bk]["eligible_L3_rate_ge_0.30"]]
            both = {
                "pass_count": len(both_pb), "pass_blocks": both_pb,
                "eligible_pass_count": len(both_epb), "eligible_pass_blocks": both_epb,
                "eligible_pass_rate": len(both_epb) / len(elig) if elig else None,
                "datasets_passed": sorted({block_meta[bk]["dataset"] for bk in both_pb}),
                "models_passed": sorted({block_meta[bk]["model"] for bk in both_pb}),
                "configs_passed": sorted({block_meta[bk]["config_name"] for bk in both_pb}),
                "mean_L3_precision_loso": a["loso"]["mean_L3_precision_all"],
                "mean_L3_precision_wg": a["wg"]["mean_L3_precision_all"],
                "mean_L4_precision_loso": a["loso"]["mean_L4_precision_all"],
                "mean_L4_precision_wg": a["wg"]["mean_L4_precision_all"],
                "L4_pass_count": len(both_l4b), "L4_pass_blocks": both_l4b,
                "L4_eligible_pass_count": len(both_l4eb), "L4_eligible_pass_blocks": both_l4eb,
            }
            agg[policy] = {"loso": a["loso"], "wg": a["wg"], "both_modes": both}
        out[name] = {
            "spec": sc,
            "aggregate": agg,
            "per_block_top25_pooled": {mode: {bk: per[mode][bk]["top25_pooled"] for bk in keys}
                                       for mode in ("loso", "wg")},
        }
    return out


def eval_dev_suite(dev):
    out = {}
    # per-file metrics per score
    per_file_all = {}
    for sc in ALL_SCORES:
        name = sc["name"]
        per_file = {}
        for s in dev:
            pf = {"file": s["file"], "dataset": s["dataset"], "model": s["model"],
                  "n_rows": s["n_rows"], "n_issued": s["n_issued"], "k": s["k"],
                  "L3_rate": s["L3_rate"], "L4_rate": s["L4_rate"]}
            for mode in ("loso", "wg"):
                m = eval_rows_topk(s["rows"], sc, mode, s["k"])
                pf[mode] = compact_metric(m)
            pf["pass_L3_both"] = bool(pf["loso"]["pass_L3"] and pf["wg"]["pass_L3"])
            pf["pass_L4_both"] = bool(pf["loso"]["pass_L4"] and pf["wg"]["pass_L4"])
            pf["worst_L3_precision_both_modes"] = min(
                pf["loso"]["L3_precision"] if pf["loso"]["L3_precision"] is not None else -1,
                pf["wg"]["L3_precision"] if pf["wg"]["L3_precision"] is not None else -1)
            pf["worst_L4_precision_both_modes"] = min(
                pf["loso"]["L4_precision"] if pf["loso"]["L4_precision"] is not None else -1,
                pf["wg"]["L4_precision"] if pf["wg"]["L4_precision"] is not None else -1)
            per_file[s["file"]] = pf
        per_file_all[name] = per_file
        # per-dataset aggregation
        dsets = {}
        for ds in sorted({s["dataset"] for s in dev}):
            files = [s for s in dev if s["dataset"] == ds]
            pfs = [per_file[f["file"]] for f in files]
            elig_pfs = [per_file[f["file"]] for f in files if f["L3_rate"] >= 0.30 - 1e-12]
            def agg_files(plist):
                if not plist:
                    return None
                n = len(plist)
                return {
                    "n_files": n,
                    "pass_L3_both_count": int(sum(1 for x in plist if x["pass_L3_both"])),
                    "pass_L3_both_rate": sum(1 for x in plist if x["pass_L3_both"]) / n,
                    "pass_L4_both_count": int(sum(1 for x in plist if x["pass_L4_both"])),
                    "pass_L4_both_rate": sum(1 for x in plist if x["pass_L4_both"]) / n,
                    "mean_L3_precision_loso": float(np.mean([x["loso"]["L3_precision"] for x in plist])),
                    "mean_L3_precision_wg": float(np.mean([x["wg"]["L3_precision"] for x in plist])),
                    "mean_L4_precision_loso": float(np.mean([x["loso"]["L4_precision"] for x in plist])),
                    "mean_L4_precision_wg": float(np.mean([x["wg"]["L4_precision"] for x in plist])),
                    "worst_L3_precision_both_modes": float(min(x["worst_L3_precision_both_modes"] for x in plist)),
                    "worst_L4_precision_both_modes": float(min(x["worst_L4_precision_both_modes"] for x in plist)),
                    "all_files_pass_L3_both": bool(all(x["pass_L3_both"] for x in plist)),
                    "all_files_pass_L4_both": bool(all(x["pass_L4_both"] for x in plist)),
                }
            dsets[ds] = {"all_files": agg_files(pfs), "eligible_files": agg_files(elig_pfs)}
        # overall suite
        all_pfs = list(per_file.values())
        elig_pfs = [per_file[s["file"]] for s in dev if s["L3_rate"] >= 0.30 - 1e-12]
        nf = len(all_pfs)
        def overall(plist):
            n = len(plist)
            return {
                "n_files": n,
                "pass_L3_both_count": int(sum(1 for x in plist if x["pass_L3_both"])),
                "pass_L3_both_rate": sum(1 for x in plist if x["pass_L3_both"]) / n if n else None,
                "pass_L4_both_count": int(sum(1 for x in plist if x["pass_L4_both"])),
                "pass_L4_both_rate": sum(1 for x in plist if x["pass_L4_both"]) / n if n else None,
                "mean_L3_precision_loso": float(np.mean([x["loso"]["L3_precision"] for x in plist])) if n else None,
                "mean_L3_precision_wg": float(np.mean([x["wg"]["L3_precision"] for x in plist])) if n else None,
                "mean_L4_precision_loso": float(np.mean([x["loso"]["L4_precision"] for x in plist])) if n else None,
                "mean_L4_precision_wg": float(np.mean([x["wg"]["L4_precision"] for x in plist])) if n else None,
                "worst_L3_precision_both_modes": float(min(x["worst_L3_precision_both_modes"] for x in plist)) if n else None,
                "worst_L4_precision_both_modes": float(min(x["worst_L4_precision_both_modes"] for x in plist)) if n else None,
            }
        out[name] = {
            "spec": sc,
            "per_file": per_file,
            "per_dataset": dsets,
            "overall_all_files": overall(all_pfs),
            "overall_eligible_files": overall(elig_pfs),
            "datasets_all_files_pass_L3_both": sorted(
                ds for ds, d in dsets.items()
                if d["all_files"] and d["all_files"]["all_files_pass_L3_both"]),
            "datasets_all_eligible_files_pass_L3_both": sorted(
                ds for ds, d in dsets.items()
                if d["eligible_files"] and d["eligible_files"]["all_files_pass_L3_both"]),
        }
    return out


def eval_dev_cross_file(dev):
    """Within-dataset leave-one-file-out secondary robustness."""
    out = {}
    dsets = sorted({s["dataset"] for s in dev})
    for sc in ALL_SCORES:
        name = sc["name"]
        per_file = {}
        for ds in dsets:
            files = [s for s in dev if s["dataset"] == ds]
            if len(files) < 2:
                continue
            pooled = []
            groups = []
            offsets = []
            for j, s in enumerate(files):
                offsets.append(len(pooled))
                pooled.extend(s["rows"])
                groups.extend([j] * len(s["rows"]))
            groups = np.asarray(groups, int)
            issued = np.asarray([bool(r["labels"]["issued"]) for r in pooled], bool)
            n = len(pooled)
            scores = np.full(n, -np.inf, dtype=float)
            for fid in sorted(set(groups.tolist())):
                te = np.where(groups == fid)[0]
                tr = np.where(groups != fid)[0]
                full = score_block_custom(pooled, tr, sc)
                scores[te] = np.where(issued[te] & np.isfinite(full[te]), full[te], -np.inf)
            for j, s in enumerate(files):
                idx = np.where(groups == j)[0]
                sel = az.select_top_k(scores[idx], issued[idx], s["k"])
                m = az.selection_metrics(sel, [pooled[i] for i in idx])
                per_file[s["file"]] = {
                    "file": s["file"], "dataset": ds, "model": s["model"], "k": s["k"],
                    "selected": m["selected"], "L3_hits": m["L3_hits"],
                    "L3_precision": m["L3_precision"], "L4_hits": m["L4_hits"],
                    "L4_precision": m["L4_precision"], "pass_L3": m["pass_L3"],
                    "pass_L4": m["pass_L4"],
                }
        # per-dataset summary
        ds_sum = {}
        for ds in dsets:
            pfs = [per_file[s["file"]] for s in dev if s["dataset"] == ds and s["file"] in per_file]
            if not pfs:
                continue
            n = len(pfs)
            ds_sum[ds] = {
                "n_files": n,
                "pass_L3_count": int(sum(1 for x in pfs if x["pass_L3"])),
                "pass_L3_rate": sum(1 for x in pfs if x["pass_L3"]) / n,
                "pass_L4_count": int(sum(1 for x in pfs if x["pass_L4"])),
                "pass_L4_rate": sum(1 for x in pfs if x["pass_L4"]) / n,
                "mean_L3_precision": float(np.mean([x["L3_precision"] for x in pfs])),
                "mean_L4_precision": float(np.mean([x["L4_precision"] for x in pfs])),
                "worst_L3_precision": float(min(x["L3_precision"] for x in pfs)),
                "worst_L4_precision": float(min(x["L4_precision"] for x in pfs)),
            }
        out[name] = {"per_file": per_file, "per_dataset": ds_sum}
    return out


def main():
    t0 = time.time()
    blocks, load_report = az.load_clean_blocks()
    assert len(blocks) == 42, len(blocks)
    block_meta = az.summarize_block_rows(blocks)
    dev = load_dev_suite()
    print(f"blocks=42 dev_files={len(dev)} datasets={len(set(s['dataset'] for s in dev))}", flush=True)
    res42 = eval_42blocks(blocks, block_meta)
    print("42-block eval done", flush=True)
    resdev = eval_dev_suite(dev)
    print("dev eval done", flush=True)
    resdev_x = eval_dev_cross_file(dev)
    print("dev cross-file eval done", flush=True)

    # console compact summary
    for sc in ALL_SCORES:
        name = sc["name"]
        b = res42[name]["aggregate"]["top25_pooled"]["both_modes"]
        o = resdev[name]["overall_all_files"]
        oe = resdev[name]["overall_eligible_files"]
        de = resdev[name]["per_dataset"]
        print(f"{name:38s} 42: both {b['pass_count']:2d}/42 elig {b['eligible_pass_count']:2d}/21 L4elig {b['L4_eligible_pass_count']:2d}/21 | "
              f"dev all: pass {o['pass_L3_both_count']:2d}/{o['n_files']} L3mean {o['mean_L3_precision_loso']:.3f}/{o['mean_L3_precision_wg']:.3f} "
              f"L4mean {o['mean_L4_precision_loso']:.3f}/{o['mean_L4_precision_wg']:.3f} worstL3 {o['worst_L3_precision_both_modes']:.2f} | "
              f"dev elig: pass {oe['pass_L3_both_count']:2d}/{oe['n_files']}", flush=True)

    report = {
        "protocol": "artifacts/preverification_policy_v2_2026_12_23/protocol.md",
        "investigation": "strictly pre-verification selective policy v2 (TRAIN-only saved artifacts)",
        "official_test_arrays_read": False,
        "aeon_imported": False,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "new_scores": NEW_SCORES,
        "comparators": COMPARATORS,
        "load_report_summary": {
            "n_unique_clean_blocks": load_report["n_unique_clean_blocks"],
            "n_next_files": load_report["n_next_files"],
            "n_rep_files": load_report["n_rep_files"],
            "n_duplicate_keys": load_report["n_duplicate_keys"],
            "official_test_arrays_read": load_report["official_test_arrays_read"],
        },
        "block_meta": block_meta,
        "dev_suite": [{k: v for k, v in s.items() if k != "rows"} for s in dev],
        "results_42_blocks": res42,
        "results_dev": resdev,
        "results_dev_cross_file": resdev_x,
        "runtime_seconds": time.time() - t0,
    }
    (HERE / "report.json").write_text(json.dumps(report, indent=1))
    print("wrote report.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
