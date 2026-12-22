#!/usr/bin/env python3
"""Strictly pre-verification selective policy evaluation (TRAIN-only saved artifacts).

Reads only saved TRAIN-only feature JSONs (42 clean blocks + three MTW dev files).
Never imports aeon; never opens TEST. Writes only under this directory.
Implements protocol.md (feature classification + 8 pre-specified scores) and
recomputes comparators H4/SC6/W/H1/shortest-interval with identical cross-fit.
"""
from __future__ import annotations
import importlib.util, json, math, sys, time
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
# Score kinds: formula / rankavg / decomp_T_W (existing) + logistic_l3 (new)
# ---------------------------------------------------------------------------

def _fit_logistic_l3(rows, tr_idx, names, C=0.1):
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    tr = tr_idx[issued[tr_idx]]
    X = az.feature_matrix(rows, names)
    y = np.asarray([int(r["labels"]["L3"]) if r["labels"]["issued"] else 0 for r in rows], int)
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


def _predict_logistic_l3(model, rows):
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
    if kind == "logistic_l3":
        model = _fit_logistic_l3(rows, tr_idx, spec["features"], spec.get("C", 0.1))
        return _predict_logistic_l3(model, rows)
    return ORIG_SCORE_BLOCK(rows, tr_idx, spec)


# Patch module global so az helpers (if called) use custom kind too.
az.score_block = score_block_custom

# ---------------------------------------------------------------------------
# Score family (pre-specified in protocol.md)
# ---------------------------------------------------------------------------
PV_SCORES = [
    {"name": "PV1_rankavg_disttp_donor", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "donor_p_target_work_mean"],
     "signs": [1, 1]},
    {"name": "PV2_rankavg_disttp_candstd", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "cand_margin_std"],
     "signs": [1, 1]},
    {"name": "PV3_rankavg_disttp_ptbefore", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "p_target_before"],
     "signs": [1, -1]},
    {"name": "PV4_rankavg_disttp_candstd_donor", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "cand_margin_std", "donor_p_target_work_mean"],
     "signs": [1, 1, 1]},
    {"name": "PV5_rankavg_disttp_candstd_ptbefore_entropy", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "cand_margin_std", "p_target_before", "entropy_before"],
     "signs": [1, 1, -1, -1]},
    {"name": "PV6_rankavg_ptbefore_entropy", "kind": "rankavg",
     "features": ["p_target_before", "entropy_before"],
     "signs": [-1, -1]},
    {"name": "PV7_logistic_pre5_L3", "kind": "logistic_l3", "C": 0.1,
     "features": ["p_target_before", "entropy_before", "cand_margin_std",
                  "dist_work_ratio_target_pool", "donor_p_target_work_mean"]},
    {"name": "PV8_rankavg_disttp_ptbefore_donor", "kind": "rankavg",
     "features": ["dist_work_ratio_target_pool", "p_target_before", "donor_p_target_work_mean"],
     "signs": [1, -1, 1]},
]

COMPARATORS = [
    {"name": "H4_decomp_T_W", "kind": "decomp_T_W", "C": 0.1,
     "features": ["selected_min_target_margin_working", "margin_top1_top2_after",
                  "p_target_after", "cand_margin_std", "dist_work_ratio_target_pool"]},
    {"name": "SC6_rankavg", "kind": "rankavg",
     "features": ["p_target_after", "margin_top1_top2_after", "interval_len_frac",
                  "dist_work_ratio_bank", "donor_p_target_work_mean", "target_pool_frac_correct"],
     "signs": [1, 1, -1, 1, 1, 1]},
    {"name": "W_single", "kind": "formula", "feature": "W", "sign": 1},
    {"name": "H1_rankavg_W_disttp", "kind": "rankavg",
     "features": ["W", "dist_work_ratio_target_pool"], "signs": [1, 1]},
    {"name": "shortest_interval", "kind": "formula", "feature": "total_samples", "sign": -1},
]
ALL_SCORES = PV_SCORES + COMPARATORS

# ---------------------------------------------------------------------------
# Lean honest cross-fit (top25_pooled / top25_seed; matches az outer_raw)
# ---------------------------------------------------------------------------

def outer_oof_scores(rows, spec_score, mode):
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    out = np.full(n, -np.inf, dtype=float)
    for tr, te in az.outer_splits(rows, mode):
        full = score_block_custom(rows, tr, spec_score)
        out[te] = np.where(issued[te] & np.isfinite(full[te]), full[te], -np.inf)
    return out


def eval_block(rows, spec_score, mode):
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    seeds = np.asarray([int(r["seed"]) for r in rows], int)
    scores = outer_oof_scores(rows, spec_score, mode)
    sel = az.select_top_k(scores, issued, 15)
    m = az.selection_metrics(sel, rows)
    sel_seed = az.select_top25_seed(scores, issued, seeds)
    m_seed = az.selection_metrics(sel_seed, rows)
    return {"top25_pooled": m, "top25_seed": m_seed}


def summarize_block_agg(per_block, block_meta, policy="top25_pooled"):
    keys = sorted(per_block)
    elig = [bk for bk in keys if block_meta[bk]["eligible_L3_rate_ge_0.30"]]
    pass_blocks = [bk for bk in keys if per_block[bk][policy]["pass_L3"]]
    elig_pass = [bk for bk in elig if per_block[bk][policy]["pass_L3"]]
    l4_pass = [bk for bk in keys if per_block[bk][policy]["pass_L4"]]
    l4_elig_pass = [bk for bk in elig if per_block[bk][policy]["pass_L4"]]
    def mean_prec(bks, field="L3_precision"):
        vals = [per_block[bk][policy][field] for bk in bks if per_block[bk][policy][field] is not None]
        return float(np.mean(vals)) if vals else None
    return {
        "n_blocks": len(keys),
        "pass_count": len(pass_blocks),
        "pass_blocks": pass_blocks,
        "eligible_n": len(elig),
        "eligible_pass_count": len(elig_pass),
        "eligible_pass_blocks": elig_pass,
        "eligible_pass_rate": (len(elig_pass) / len(elig)) if elig else None,
        "mean_L3_precision_all": mean_prec(keys, "L3_precision"),
        "mean_L3_precision_eligible": mean_prec(elig, "L3_precision"),
        "mean_L4_precision_all": mean_prec(keys, "L4_precision"),
        "L4_pass_count": len(l4_pass),
        "L4_eligible_pass_count": len(l4_elig_pass),
        "L4_eligible_pass_blocks": l4_elig_pass,
        "datasets_passed": sorted({block_meta[bk]["dataset"] for bk in pass_blocks}),
        "models_passed": sorted({block_meta[bk]["model"] for bk in pass_blocks}),
    }


def both_modes_summary(res_modes, block_meta, policy="top25_pooled"):
    a = res_modes["loso"][policy]
    b = res_modes["wg"][policy]
    both = sorted(set(a["pass_blocks"]) & set(b["pass_blocks"]))
    both_elig = [bk for bk in both if block_meta[bk]["eligible_L3_rate_ge_0.30"]]
    both_l4 = sorted(set(a["L4_pass_blocks"] if "L4_pass_blocks" in a else [])
                     & set(b["L4_pass_blocks"] if "L4_pass_blocks" in b else []))
    # recompute L4 both from per_block separately if fields absent
    return {
        "pass_count": len(both), "pass_blocks": both,
        "eligible_pass_count": len(both_elig), "eligible_pass_blocks": both_elig,
        "eligible_pass_rate": (len(both_elig) / a["eligible_n"]) if a["eligible_n"] else None,
        "datasets_passed": sorted({block_meta[bk]["dataset"] for bk in both}),
        "models_passed": sorted({block_meta[bk]["model"] for bk in both}),
        "configs_passed": sorted({block_meta[bk]["config_name"] for bk in both}),
        "mean_L3_precision_loso": a["mean_L3_precision_all"],
        "mean_L3_precision_wg": b["mean_L3_precision_all"],
    }


# ---------------------------------------------------------------------------
# MTW dev evaluation
# ---------------------------------------------------------------------------

def load_mtw_dev():
    fs = sorted((ROOT / "artifacts/mtw_candidate_2026_12_22/features").glob(
        "middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120*.json"))
    assert len(fs) == 3, fs
    sets = []
    for i, f in enumerate(fs):
        p = json.loads(f.read_text())
        assert p.get("official_test_arrays_read") is False
        rows = p["rows"]
        sets.append({"file": f.name, "file_id": i, "rows": rows})
    return sets


def eval_dev_set(rows, spec_score, mode, k=30):
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    scores = outer_oof_scores(rows, spec_score, mode)
    sel = az.select_top_k(scores, issued, k)
    return az.selection_metrics(sel, rows), sel, scores


def eval_dev_leave_one_set_out(sets, spec_score, k=30):
    # pooled 360; 3 folds grouped by file id; fit on other 240 rows
    pooled = []
    groups = []
    for s in sets:
        pooled.extend(s["rows"])
        groups.extend([s["file_id"]] * len(s["rows"]))
    groups = np.asarray(groups, int)
    n = len(pooled)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in pooled], bool)
    out = np.full(n, -np.inf, dtype=float)
    for fid in sorted(set(groups.tolist())):
        te = np.where(groups == fid)[0]
        tr = np.where(groups != fid)[0]
        full = score_block_custom(pooled, tr, spec_score)
        out[te] = np.where(issued[te] & np.isfinite(full[te]), full[te], -np.inf)
    per_set = []
    for s in sets:
        idx = np.where(groups == s["file_id"])[0]
        sub_rows = [pooled[i] for i in idx]
        sub_issued = issued[idx]
        sub_scores = out[idx]
        sel = az.select_top_k(sub_scores, sub_issued, k)
        per_set.append(az.selection_metrics(sel, sub_rows))
    return per_set


def agg_dev_metrics(per_set):
    hits = int(sum(m["L3_hits"] for m in per_set))
    ksum = int(sum(m["selected"] for m in per_set))
    hits4 = int(sum(m["L4_hits"] for m in per_set))
    precs = [m["L3_precision"] for m in per_set if m["L3_precision"] is not None]
    precs4 = [m["L4_precision"] for m in per_set if m["L4_precision"] is not None]
    return {
        "per_set": [
            {"selected": m["selected"], "L3_hits": m["L3_hits"],
             "L3_precision": m["L3_precision"], "L4_hits": m["L4_hits"],
             "L4_precision": m["L4_precision"], "pass_L3": m["pass_L3"],
             "L3_wilson_95": m["L3_wilson_95"]}
            for m in per_set
        ],
        "total_L3_hits": hits, "total_selected": ksum,
        "pooled_L3_precision": (hits / ksum) if ksum else None,
        "pooled_L4_precision": (hits4 / ksum) if ksum else None,
        "mean_set_L3_precision": float(np.mean(precs)) if precs else None,
        "mean_set_L4_precision": float(np.mean(precs4)) if precs4 else None,
        "sets_pass_L3": int(sum(1 for m in per_set if m["pass_L3"])),
        "n_sets": len(per_set),
        "all_sets_pass_ge_0.80": bool(all((m["L3_precision"] or 0) >= 0.80 - 1e-12 for m in per_set)),
        "pooled_wilson_95": az._wilson(hits, ksum) if ksum else None,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    blocks, load_report = az.load_clean_blocks()
    assert len(blocks) == 42, len(blocks)
    block_meta = az.summarize_block_rows(blocks)
    block_keys = sorted(blocks)
    n_elig = sum(1 for bk in block_keys if block_meta[bk]["eligible_L3_rate_ge_0.30"])
    print(f"blocks=42 eligible={n_elig} mtw_sets=3", flush=True)

    # ---------------- 42-block evaluation ----------------
    results42 = {}
    for sc in ALL_SCORES:
        name = sc["name"]
        per_mode = {}
        for mode in ("loso", "wg"):
            per_block = {}
            for bk in block_keys:
                rows = blocks[bk]["payload"]["rows"]
                per_block[bk] = eval_block(rows, sc, mode)
            per_mode[mode] = per_block
        agg = {}
        for policy in ("top25_pooled", "top25_seed"):
            a = {mode: summarize_block_agg(per_mode[mode], block_meta, policy) for mode in ("loso", "wg")}
            both = {}
            both["pass_blocks"] = sorted(set(a["loso"]["pass_blocks"]) & set(a["wg"]["pass_blocks"]))
            both["eligible_pass_blocks"] = [bk for bk in both["pass_blocks"]
                                            if block_meta[bk]["eligible_L3_rate_ge_0.30"]]
            both["pass_count"] = len(both["pass_blocks"])
            both["eligible_pass_count"] = len(both["eligible_pass_blocks"])
            both["eligible_pass_rate"] = both["eligible_pass_count"] / n_elig
            # L4 both-mode from per-mode L4 eligible pass blocks
            both["L4_pass_blocks"] = sorted(set(a["loso"]["L4_eligible_pass_blocks"])
                                            & set(a["wg"]["L4_eligible_pass_blocks"]))
            both["L4_eligible_pass_count"] = len(both["L4_pass_blocks"])
            agg[policy] = {"loso": a["loso"], "wg": a["wg"], "both_modes": both}
        # store minimal per-block for primary policy
        results42[name] = {
            "spec": sc,
            "aggregate": agg,
            "per_block_top25_pooled": {
                mode: {bk: per_mode[mode][bk]["top25_pooled"] for bk in block_keys}
                for mode in ("loso", "wg")
            },
            "per_block_top25_seed": {
                mode: {bk: per_mode[mode][bk]["top25_seed"] for bk in block_keys}
                for mode in ("loso", "wg")
            },
        }
        b = agg["top25_pooled"]["both_modes"]
        print(f"42 {name:42s} both {b['pass_count']:2d}/42 elig {b['eligible_pass_count']:2d}/{n_elig} "
              f"meanL3 LOSO {agg['top25_pooled']['loso']['mean_L3_precision_all']:.3f} "
              f"WG {agg['top25_pooled']['wg']['mean_L3_precision_all']:.3f}", flush=True)

    # ---------------- MTW dev evaluation ----------------
    sets = load_mtw_dev()
    print(f"MTW dev rows: {[len(s['rows']) for s in sets]}", flush=True)
    results_dev = {}
    for sc in ALL_SCORES:
        name = sc["name"]
        entry = {"spec": sc}
        # per-set within-set cross-fit, both modes
        for mode in ("loso", "wg"):
            per_set_metrics = []
            for s in sets:
                m, _, _ = eval_dev_set(s["rows"], sc, mode, k=30)
                per_set_metrics.append(m)
            entry[mode] = agg_dev_metrics(per_set_metrics)
        # leave-one-set-out robustness
        loso_set = eval_dev_leave_one_set_out(sets, sc, k=30)
        entry["leave_one_set_out"] = agg_dev_metrics(loso_set)
        results_dev[name] = entry
        lo = entry["loso"]; wg = entry["wg"]; lso = entry["leave_one_set_out"]
        print(f"DEV {name:42s} LOSO {lo['total_L3_hits']:2d}/90 sets {lo['sets_pass_L3']}/3 "
              f"| WG {wg['total_L3_hits']:2d}/90 sets {wg['sets_pass_L3']}/3 "
              f"| LOSet {lso['total_L3_hits']:2d}/90", flush=True)

    # ---------------- write report ----------------
    feature_classification = {
        "group_A_strictly_pre_verification": [
            "p_max_before", "p_second_before", "margin_top1_top2_before", "entropy_before",
            "p_target_before", "target_rank_before", "target_margin_before",
            "n_candidate_masks", "n_working_candidates", "n_audited_candidates",
            "frac_working_masks", "audited_fraction", "log1p_n_working_candidates",
            "log1p_n_audited_candidates",
            "cand_margin_mean", "cand_margin_median", "cand_margin_max",
            "cand_margin_min", "cand_margin_std",
            "dist_bank_mean", "dist_work_mean", "dist_work_min", "dist_work_max",
            "dist_target_pool_mean", "dist_work_ratio_bank", "dist_work_ratio_target_pool",
            "donor_p_target_work_mean", "donor_p_target_work_min", "donor_accuracy",
            "n_classes", "donor_bank_size", "target_class_donor_count",
            "target_class_pool_size", "target_pool_frac_correct", "class_prior_target",
            "working_donors_n",
        ],
        "group_B_gate_conditioned_post_verification": [
            "p_max_after", "p_second_after", "margin_top1_top2_after", "entropy_after",
            "p_target_after", "target_margin_after", "delta_p_target",
            "delta_target_margin", "delta_entropy",
            "selected_min_target_margin_working", "cand_margin_sel_quantile",
            "cand_margin_sel_gap_max", "selected_margin_is_cand_max",
            "total_samples", "interval_len_frac", "n_intervals", "interval_start_frac",
            "interval_center_frac", "interval_center_offset", "touches_edge",
        ],
        "group_C_gate_derived_row_fields_excluded": [
            "baseline_W", "working_confidence", "g_spec_rank", "g_seam_work",
            "g_minimal", "g_noise_rank_count",
        ],
        "excluded_if_present_elsewhere": ["lg_*", "g_*", "frac_cand_*", "mean_cand_*", "*held*"],
        "residual_target_selection_circularity": (
            "explain_best_target(selection='working') ranks target classes by "
            "(issued, W, target_probability_after, target_probability_before, -target_class); "
            "all stored rows are conditioned on W at target choice."
        ),
    }
    report = {
        "protocol": "artifacts/preverification_selective_2026_12_22/protocol.md",
        "investigation": "strictly pre-verification selective policy (TRAIN-only saved artifacts)",
        "official_test_arrays_read": False,
        "aeon_imported": False,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "feature_classification": feature_classification,
        "score_specs": ALL_SCORES,
        "load_report_summary": {
            "n_unique_clean_blocks": load_report["n_unique_clean_blocks"],
            "n_next_files": load_report["n_next_files"],
            "n_rep_files": load_report["n_rep_files"],
            "official_test_arrays_read": load_report["official_test_arrays_read"],
        },
        "block_meta": block_meta,
        "results_42_blocks": results42,
        "results_mtw_dev": results_dev,
        "runtime_seconds": time.time() - t0,
    }
    (HERE / "report.json").write_text(json.dumps(report, indent=1))
    print("wrote report.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
