#!/usr/bin/env python3
"""Post-hoc exploratory analyses on clean official-TRAIN blocks.

Clearly separated from the pre-specified primary evaluation in analyze_policy.py:
- all-feature single-score top25 scan (both orientations),
- adaptive in-fold univariate rank-average (k top features chosen on training
  folds only; honest cross-fitting),
- post-hoc rank-average feature sets,
- W fixed-threshold policies (W>=1 etc.).
Official TRAIN only; no TEST arrays loaded. Writes exploratory_report.json.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

import analyze_policy as ap

HERE = Path(__file__).resolve().parent


def wilson_metrics_from_sel(sel, rows):
    return ap.selection_metrics(sel, rows, "L3")


def main():
    t0 = time.time()
    blocks, _ = ap.load_clean_blocks()
    primary = json.loads((HERE / "report.json").read_text())
    binfo = primary["blocks"]
    fg = next(iter(blocks.values()))["payload"]["feature_groups"]
    feats = []
    for g in ("SC_core", "SC_full"):
        for f in fg.get(g, []):
            if f not in feats and f not in ap.W_COMPONENTS and f != "W":
                feats.append(f)
    report: dict[str, Any] = {
        "protocol": "POST-HOC exploratory analysis (selection-biased; not pre-specified)",
        "official_test_arrays_read": False,
        "n_blocks": len(blocks),
    }

    # 1. Single-feature scan (top25 pooled & seed; label-free so LOSO=WG).
    scan = []
    for f in feats:
        for sign in (1, -1):
            pass_pooled = pass_seed = 0
            pass_pooled_el = pass_seed_el = 0
            hits_pooled = []
            hits_seed = []
            pass_blocks_pooled = []
            for bk, b in blocks.items():
                rows = b["payload"]["rows"]
                iss = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
                seeds = np.asarray([int(r["seed"]) for r in rows], int)
                sc = ap.formula_score_array(rows, f, sign)
                mp = ap.selection_metrics(ap.select_top_k(sc, iss, 15), rows, "L3")
                ms = ap.selection_metrics(ap.select_top25_seed(sc, iss, seeds), rows, "L3")
                hits_pooled.append(mp["L3_hits"])
                hits_seed.append(ms["L3_hits"])
                if mp["pass_L3"]:
                    pass_pooled += 1
                    pass_blocks_pooled.append(bk)
                    if binfo[bk]["eligible_L3_rate_ge_0.30"]:
                        pass_pooled_el += 1
                if ms["pass_L3"]:
                    pass_seed += 1
                    if binfo[bk]["eligible_L3_rate_ge_0.30"]:
                        pass_seed_el += 1
            scan.append({
                "feature": f, "orientation_sign": sign,
                "top25_pooled_pass_both_modes_same": pass_pooled,
                "top25_pooled_pass_eligible": pass_pooled_el,
                "top25_seed_pass": pass_seed,
                "top25_seed_pass_eligible": pass_seed_el,
                "mean_top25_pooled_hits": float(np.mean(hits_pooled)),
                "mean_top25_seed_hits": float(np.mean(hits_seed)),
                "pass_blocks_top25_pooled": pass_blocks_pooled,
            })
    scan.sort(key=lambda x: (-x["top25_pooled_pass_both_modes_same"],
                             -x["mean_top25_pooled_hits"]))
    report["single_feature_scan"] = scan

    # 2. Adaptive in-fold univariate rank-average, k chosen in training folds.
    ks = [1, 2, 3, 4, 6, 8, 12, 20, 56]
    adaptive: dict[int, dict[str, Any]] = {
        k: {"top25_pooled": {"blocks": [], "eligible": 0},
            "top25_seed": {"blocks": [], "eligible": 0}}
        for k in ks
    }
    for bk, b in blocks.items():
        rows = b["payload"]["rows"]
        n = len(rows)
        issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
        y = np.asarray([int(r["labels"]["L3"]) for r in rows], int)
        seeds = np.asarray([int(r["seed"]) for r in rows], int)
        X = ap.feature_matrix(rows, feats)
        scores_by_mode_k = {mode: {k: np.full(n, -np.inf) for k in ks}
                            for mode in ("loso", "window_grouped")}
        for mode in ("loso", "window_grouped"):
            for tr, te in ap.outer_splits(rows, mode):
                tr_iss = tr[issued[tr]]
                yt = y[tr_iss]
                # compute univariate AUCs once per outer fold
                feature_auc = []
                for j, f in enumerate(feats):
                    vals = X[tr_iss, j]
                    if (len(yt) < 3 or len(set(yt.tolist())) < 2
                            or not np.isfinite(vals).all()
                            or len(set(vals.tolist())) < 2):
                        feature_auc.append((0.0, j, 1.0))
                    else:
                        a = roc_auc_score(yt, vals)
                        feature_auc.append((abs(a - 0.5), j,
                                            1.0 if a >= 0.5 else -1.0))
                feature_auc.sort(key=lambda z: (-z[0], feats[z[1]]))
                # Precompute ECDF percentile arrays for all features on te/tr
                # using tr issued references.
                pc_te = np.zeros((len(te), len(feats)))
                pc_tr = np.zeros((len(tr), len(feats)))
                for j in range(len(feats)):
                    ref = np.sort(X[tr_iss, j])
                    if len(ref) == 0:
                        continue
                    med = float(np.median(ref))
                    for arr_in, arr_out in ((X[te, j], pc_te[:, j]),
                                            (X[tr, j], pc_tr[:, j])):
                        filled = np.where(np.isfinite(arr_in), arr_in, med)
                        arr_out[:] = np.searchsorted(ref, filled, side="right") / len(ref)
                for k in ks:
                    chosen = feature_auc[:k]
                    out_te = np.zeros(len(te))
                    cnt_te = 0.0
                    for strength, j, sign in chosen:
                        if strength <= 0:
                            continue
                        out_te += (pc_te[:, j] if sign > 0 else (1.0 - pc_te[:, j]))
                        cnt_te += 1.0
                    if cnt_te > 0:
                        out_te = out_te / cnt_te
                    scores_by_mode_k[mode][k][te] = np.where(
                        issued[te] & np.isfinite(out_te), out_te, -np.inf
                    )
        for k in ks:
            ok_pooled = True
            ok_seed = True
            for mode in ("loso", "window_grouped"):
                sc = scores_by_mode_k[mode][k]
                m_p = ap.selection_metrics(ap.select_top_k(sc, issued, 15), rows, "L3")
                m_s = ap.selection_metrics(
                    ap.select_top25_seed(sc, issued, seeds), rows, "L3"
                )
                ok_pooled = ok_pooled and m_p["pass_L3"]
                ok_seed = ok_seed and m_s["pass_L3"]
            if ok_pooled:
                adaptive[k]["top25_pooled"]["blocks"].append(bk)
                if binfo[bk]["eligible_L3_rate_ge_0.30"]:
                    adaptive[k]["top25_pooled"]["eligible"] += 1
            if ok_seed:
                adaptive[k]["top25_seed"]["blocks"].append(bk)
                if binfo[bk]["eligible_L3_rate_ge_0.30"]:
                    adaptive[k]["top25_seed"]["eligible"] += 1
        print(f"adaptive done {bk}", flush=True)
    report["adaptive_univariate_rankavg"] = adaptive

    # 3. Post-hoc rank-average feature sets.
    posthoc_sets = {
        "SC6_flip_ptarget": {
            "p_target_after": -1, "margin_top1_top2_after": 1,
            "interval_len_frac": -1, "dist_work_ratio_bank": 1,
            "donor_p_target_work_mean": 1, "target_pool_frac_correct": 1,
        },
        "SC6_plus_both_flip": {
            "p_target_after": -1, "margin_top1_top2_after": 1,
            "interval_len_frac": -1, "dist_work_ratio_bank": 1,
            "donor_p_target_work_mean": 1, "target_pool_frac_correct": 1,
            "cand_margin_std": 1, "dist_work_ratio_target_pool": 1,
        },
        "top_scan_12": {
            "cand_margin_sel_gap_max": 1, "dist_work_ratio_target_pool": 1,
            "cand_margin_std": 1, "cand_margin_max": 1,
            "donor_p_target_work_mean": 1, "dist_work_ratio_bank": 1,
            "delta_p_target": 1, "p_target_before": -1,
            "cand_margin_sel_quantile": -1, "entropy_after": 1,
            "p_target_after": -1, "dist_work_max": 1,
        },
        "dist_margin_7": {
            "margin_top1_top2_after": 1, "interval_len_frac": -1,
            "dist_work_ratio_target_pool": 1, "dist_work_ratio_bank": 1,
            "dist_work_max": 1, "cand_margin_std": 1,
            "cand_margin_sel_gap_max": 1,
        },
        "SC4_rankavg": {
            "margin_top1_top2_after": 1, "interval_len_frac": -1,
            "dist_work_ratio_bank": 1, "donor_p_target_work_mean": 1,
        },
    }
    posthoc = {}
    for name, signs in posthoc_sets.items():
        spec = {"name": name, "kind": "rankavg", "signs": signs,
                "family": "posthoc"}
        cnt = {p: {"blocks": [], "eligible": 0}
               for p in ("top25_pooled", "top25_seed", "empq25_topup")}
        for bk, b in blocks.items():
            rows = b["payload"]["rows"]
            res = {m: ap.eval_score_mode(rows, spec, m)
                   for m in ("loso", "window_grouped")}
            for p in cnt:
                if all(res[m]["policy_metrics"][p]["pass_L3"]
                       for m in ("loso", "window_grouped")):
                    cnt[p]["blocks"].append(bk)
                    if binfo[bk]["eligible_L3_rate_ge_0.30"]:
                        cnt[p]["eligible"] += 1
        posthoc[name] = cnt
    report["posthoc_rankavg_sets"] = posthoc

    # 4. W fixed-threshold policies (working confidence; circularity caveat).
    w_grid = [0.75, 0.8125, 0.875, 0.9375, 1.0]
    w_thresh = {}
    for tau in w_grid:
        rec = {
            "loso_blocks_pass": [], "wg_blocks_pass": [],
            "loso_pass_eligible": 0, "wg_pass_eligible": 0,
            "mean_selected": 0.0, "mean_precision": [],
        }
        for bk, b in blocks.items():
            rows = b["payload"]["rows"]
            issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
            w = np.asarray([ap.get_feature(r, "W") for r in rows], float)
            sel = issued & np.isfinite(w) & (w >= tau - 1e-12)
            m = ap.selection_metrics(sel, rows, "L3")
            rec["mean_selected"] += m["selected"]
            if m["L3_precision"] is not None:
                rec["mean_precision"].append(m["L3_precision"])
            if m["pass_L3"]:
                rec["loso_blocks_pass"].append(bk)
                rec["wg_blocks_pass"].append(bk)
                if binfo[bk]["eligible_L3_rate_ge_0.30"]:
                    rec["loso_pass_eligible"] += 1
                    rec["wg_pass_eligible"] += 1
        rec["mean_selected"] /= len(blocks)
        rec["mean_precision"] = float(np.mean(rec["mean_precision"])) if rec["mean_precision"] else None
        w_thresh[str(tau)] = rec
    report["W_fixed_threshold"] = w_thresh

    # 5. Primary L4 summary and oracle single-feature ceiling per block.
    l4_best = []
    for s in [x["name"] for x in primary["score_specs"]]:
        for p in ap.POLICY_NAMES:
            pa = 0
            for bk in blocks:
                if (primary["results"][bk]["loso"][s]["policy_metrics"][p]["pass_L4"]
                        and primary["results"][bk]["window_grouped"][s]["policy_metrics"][p]["pass_L4"]):
                    pa += 1
            if pa:
                l4_best.append({"score": s, "policy": p, "both_mode_L4_pass": pa})
    l4_best.sort(key=lambda x: -x["both_mode_L4_pass"])
    report["primary_L4_both_mode_pass_counts"] = l4_best

    oracle = {}
    for bk, b in blocks.items():
        rows = b["payload"]["rows"]
        iss = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
        best = {"hits": -1, "feature": None, "sign": None}
        for f in feats:
            for sign in (1, -1):
                sc = ap.formula_score_array(rows, f, sign)
                m = ap.selection_metrics(ap.select_top_k(sc, iss, 15), rows, "L3")
                if m["L3_hits"] > best["hits"]:
                    best = {"hits": m["L3_hits"], "feature": f, "sign": sign}
        oracle[bk] = best
    report["per_block_oracle_best_single_feature"] = oracle

    report["runtime_seconds"] = time.time() - t0
    out = HERE / "exploratory_report.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
