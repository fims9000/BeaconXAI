#!/usr/bin/env python3
"""Rank 3: confidence-qualified gate certification (TRAIN-only, read-only, deterministic).

Reads ONLY saved TRAIN-only feature JSON artifacts:
  - 42 clean blocks via artifacts/selective_v3_2026_12_22/analyze_v3.py::load_clean_blocks
  - 24 dev feature JSON files listed in protocol.md (same list as
    artifacts/preverification_policy_v2_2026_12_23/protocol.md)
Never imports aeon, never loads datasets/TEST, never modifies existing files.
Writes only report.json and summary.md under the script's own directory.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "artifacts/selective_v3_2026_12_22"))
import analyze_v3 as az  # noqa: E402  (imports sklearn/numpy only; never aeon)

TAU_T = 0.15
TAU_S = 0.80
TAU_N = 0.40


def cp_lower(x: int, n: int, alpha: float = 0.05) -> float:
    """Two-sided nominal 95% Clopper-Pearson lower bound."""
    if n <= 0 or x <= 0:
        return 0.0
    if x >= n:
        return float(beta.ppf(alpha / 2.0, n, 1.0))
    return float(beta.ppf(alpha / 2.0, x, n - x + 1))


Q_T = cp_lower(2, 2)
Q_S_CONS = cp_lower(90, 100)
Q_S_OPT = cp_lower(100, 100)
Q_N = {k: cp_lower(k, 5) for k in range(6)}
B3 = TAU_T * TAU_S
B4 = TAU_T * TAU_S * TAU_N
B5 = B4
NOMINAL = {3: B3, 4: B4, 5: B5}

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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_level_from_gates(issued, g):
    if not issued:
        return 0
    if not g.get("transport_pass"):
        return 1
    if not g.get("specificity_calibrated"):
        return 2
    lvl = 3
    if g.get("minimal") and g.get("seam_pass") and g.get("noise_stable"):
        lvl = 4
        if g.get("delay_pass_unchanged"):
            lvl = 5
    return lvl


def card_features(r, row_idx, group_id, dataset, tau_s=TAU_S, q_s_pass=Q_S_CONS,
                  tau_n=TAU_N, missing_k=4, n_held=2):
    L = r["labels"]
    g = r.get("gates") or {}
    wd = r.get("working_gate_diagnostics") or {}
    issued = bool(L.get("issued"))
    noise_avail = ("g_noise_rank_count" in wd) and (wd.get("g_noise_rank_count") is not None)
    k_noise = None
    if noise_avail:
        try:
            k_noise = int(round(float(wd["g_noise_rank_count"])))
        except Exception:
            noise_avail = False
    q_t = n_held_bound = cp_lower(n_held, n_held)
    q_t = q_t if issued and g.get("transport_pass") and q_t >= TAU_T else 0.0
    # q_t for tier condition must use the actual CP bound value, not zeroed by threshold
    q_t_val = cp_lower(n_held, n_held) if issued and g.get("transport_pass") else 0.0
    q_s_val = q_s_pass if issued and g.get("specificity_calibrated") else 0.0
    if issued:
        if noise_avail:
            q_n_val = Q_N.get(k_noise, cp_lower(k_noise, 5) if k_noise is not None else 0.0)
        elif g.get("noise_stable"):
            q_n_val = cp_lower(missing_k, 5)
        else:
            q_n_val = 0.0
    else:
        q_n_val = 0.0
    t3 = bool(issued and g.get("transport_pass") and g.get("specificity_calibrated")
              and q_t_val >= TAU_T and q_s_val >= tau_s)
    t4 = bool(t3 and g.get("minimal") and g.get("seam_pass") and g.get("noise_stable")
              and q_n_val >= tau_n)
    t5 = bool(t4 and g.get("delay_pass_unchanged"))
    if not issued:
        cp_level = 0
    elif not g.get("transport_pass"):
        cp_level = 1
    elif not g.get("specificity_calibrated") or not t3:
        cp_level = 2
    elif not t4:
        cp_level = 3
    elif not t5:
        cp_level = 4
    else:
        cp_level = 5
    official_level = int(L.get("level", official_level_from_gates(issued, g)))
    # certificate strengths (only gates relevant to each target)
    strength3 = q_t_val * q_s_val
    strength4 = strength3 * q_n_val * (1.0 if (g.get("minimal") and g.get("seam_pass") and g.get("noise_stable")) else 0.0)
    return {
        "group": group_id,
        "dataset": dataset,
        "row_idx": int(row_idx),
        "issued": issued,
        "official_level": official_level,
        "cp_level": int(cp_level),
        "L3": bool(L.get("L3")),
        "L4": bool(L.get("L4")),
        "L5": bool(L.get("L5")),
        "failure_reason": L.get("failure_reason"),
        "gates": {k: bool(v) for k, v in g.items()},
        "noise_count": k_noise,
        "noise_available": bool(noise_avail),
        "q_T": q_t_val,
        "q_S": q_s_val,
        "q_N": q_n_val,
        "cp_strength_L3": float(strength3),
        "cp_strength_L4": float(strength4),
        "working_donors_n": (r.get("features") or {}).get("working_donors_n"),
    }


def ranking_metrics(scores, labels, k_frac=0.25):
    n = len(scores)
    if n == 0:
        return None
    k = int(math.ceil(k_frac * n))
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    sel = order[:k]
    pos = [1 if labels[i] else 0 for i in range(n)]
    prec_k = float(sum(pos[i] for i in sel) / k)
    s_star = scores[sel[-1]]
    above = [i for i in range(n) if scores[i] > s_star]
    tie = [i for i in range(n) if scores[i] == s_star]
    need = k - len(above)
    above_pos = sum(pos[i] for i in above)
    tie_pos = sum(pos[i] for i in tie)
    tie_neg = len(tie) - tie_pos
    min_pos_tie = max(0, need - tie_neg)
    max_pos_tie = min(need, tie_pos)
    prec_min = float((above_pos + min_pos_tie) / k)
    prec_max = float((above_pos + max_pos_tie) / k)
    uniq = sorted(set(scores), reverse=True)
    cum_pos = 0
    cum_n = 0
    total_pos = sum(pos)
    prev_recall = 0.0
    ap = 0.0
    curve = []
    for s in uniq:
        ids = [i for i in range(n) if scores[i] == s]
        cum_pos += sum(pos[i] for i in ids)
        cum_n += len(ids)
        recall = (cum_pos / total_pos) if total_pos > 0 else 0.0
        precision = (cum_pos / cum_n) if cum_n > 0 else 0.0
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        curve.append({"coverage": cum_n / n, "precision": precision, "score_threshold": s})
    return {
        "k": k, "k_frac": k_frac, "coverage": k / n,
        "precision_at_k": prec_k, "precision_at_k_tie_min": prec_min,
        "precision_at_k_tie_max": prec_max, "tie_range": [prec_min, prec_max],
        "ap": float(ap), "base_rate": (total_pos / n) if n else 0.0,
        "curve": curve,
    }


def lodo_calibrated(cards_by_group, group_to_dataset, score_key, label_key):
    """Leave-one-dataset-out: choose threshold on other datasets closest to 25% coverage."""
    datasets = sorted(set(group_to_dataset.values()))
    results = []
    for held in datasets:
        tr = [c for g, d in group_to_dataset.items() if d != held for c in cards_by_group[g]]
        te = [c for g, d in group_to_dataset.items() if d == held for c in cards_by_group[g]]
        if not tr or not te:
            continue
        tr_scores = [float(c[score_key]) for c in tr]
        tr_pos = [c[label_key] for c in tr]
        n_tr = len(tr)
        uniq = sorted(set(tr_scores), reverse=True)
        best = None
        for t in uniq:
            sel = [i for i, s in enumerate(tr_scores) if s >= t]
            cov = len(sel) / n_tr
            prec = (sum(1 for i in sel if tr_pos[i]) / len(sel)) if sel else 0.0
            key = (abs(cov - 0.25), -prec, -t)
            if best is None or key < best[0]:
                best = (key, t, cov, prec)
        _, t_star, tr_cov, tr_prec = best
        te_scores = [float(c[score_key]) for c in te]
        te_pos = [c[label_key] for c in te]
        sel_te = [i for i, s in enumerate(te_scores) if s >= t_star]
        te_cov = len(sel_te) / len(te)
        te_prec = (sum(1 for i in sel_te if te_pos[i]) / len(sel_te)) if sel_te else 0.0
        # threshold-free AP on heldout dataset
        m = ranking_metrics(te_scores, te_pos, 0.25)
        results.append({
            "held_out_dataset": held, "n_test": len(te), "threshold": float(t_star),
            "train_coverage": float(tr_cov), "train_precision": float(tr_prec),
            "test_coverage": float(te_cov), "test_precision": float(te_prec),
            "n_selected_test": len(sel_te), "n_positive_test": int(sum(te_pos)),
            "ap_threshold_free": float(m["ap"]) if m else None,
            "precision_at_25_tf": float(m["precision_at_k"]) if m else None,
        })
    macro_prec = float(np.mean([r["test_precision"] for r in results])) if results else None
    macro_cov = float(np.mean([r["test_coverage"] for r in results])) if results else None
    macro_ap = float(np.mean([r["ap_threshold_free"] for r in results])) if results else None
    tot_sel = sum(r["n_selected_test"] for r in results)
    # micro precision needs positives in selected; recompute from stored fields? store positives_selected
    return {
        "per_held_out": results,
        "macro_test_precision": macro_prec,
        "macro_test_coverage": macro_cov,
        "macro_ap_threshold_free": macro_ap,
        "n_selected_total": tot_sel,
    }


def summarize_rankings(groups, score_specs, targets, k_frac=0.25):
    """groups: dict gid -> list cards; returns per-group and aggregate metrics."""
    out = {"per_group": {}, "summary": {}}
    # flattened
    all_cards = [c for gid in sorted(groups) for c in groups[gid]]
    for target_name, label_key in targets.items():
        for score_name, score_fn in score_specs.items():
            per = []
            for gid in sorted(groups):
                cards = groups[gid]
                scores = [score_fn(c) for c in cards]
                labels = [c[label_key] for c in cards]
                m = ranking_metrics(scores, labels, k_frac)
                out["per_group"].setdefault(f"{target_name}__{score_name}", {})[gid] = m
                per.append(m["precision_at_k"])
            all_scores = [score_fn(c) for c in all_cards]
            all_labels = [c[label_key] for c in all_cards]
            pooled = ranking_metrics(all_scores, all_labels, k_frac)
            n_pass = sum(1 for p in per if p >= 0.80 - 1e-12)
            out["summary"][f"{target_name}__{score_name}"] = {
                "n_groups": len(per),
                "mean_precision_at_k": float(np.mean(per)) if per else None,
                "median_precision_at_k": float(np.median(per)) if per else None,
                "min_precision_at_k": float(np.min(per)) if per else None,
                "max_precision_at_k": float(np.max(per)) if per else None,
                "n_groups_precision_ge_0.80": n_pass,
                "rate_groups_precision_ge_0.80": (n_pass / len(per)) if per else None,
                "pooled": pooled,
            }
    return out


def paired_diff(summary, target, s_new, s_old, key="mean_precision_at_k"):
    a = summary["summary"].get(f"{target}__{s_new}", {}).get(key)
    b = summary["summary"].get(f"{target}__{s_old}", {}).get(key)
    if a is None or b is None:
        return None
    return float(a - b)


def build_cards_from_blocks():
    blocks, meta = az.load_clean_blocks()
    groups = {}
    group_to_dataset = {}
    audit = {
        "n_blocks": len(blocks),
        "levels": collections.Counter(),
        "failure_reasons": collections.Counter(),
        "gate_keys": collections.Counter(),
        "wd_keys": collections.Counter(),
        "noise_available_rows": 0,
        "noise_missing_rows": 0,
        "noise_missing_blocks": [],
        "spec_rank_gate_disagreements": 0,
        "level_mismatch": 0,
        "official_test_arrays_read_all_false": True,
    }
    for key in sorted(blocks):
        b = blocks[key]
        payload = b["payload"]
        if payload.get("official_test_arrays_read") is not False:
            raise RuntimeError("block official_test_arrays_read not false")
        ds = payload.get("dataset") or key.split("__")[0]
        group_to_dataset[key] = ds
        cards = []
        wd_missing_any = False
        for idx, r in enumerate(payload["rows"]):
            audit["levels"][int(r["labels"].get("level"))] += 1
            audit["failure_reasons"][str(r["labels"].get("failure_reason"))] += 1
            for gk in (r.get("gates") or {}):
                audit["gate_keys"][gk] += 1
            wd = r.get("working_gate_diagnostics") or {}
            for wk in wd:
                audit["wd_keys"][wk] += 1
            if r["labels"].get("issued"):
                if wd.get("g_noise_rank_count") is not None:
                    audit["noise_available_rows"] += 1
                else:
                    audit["noise_missing_rows"] += 1
                    wd_missing_any = True
                if "g_spec_rank" in wd and bool(wd["g_spec_rank"]) != bool(r["gates"].get("specificity_calibrated")):
                    audit["spec_rank_gate_disagreements"] += 1
            if official_level_from_gates(bool(r["labels"].get("issued")), r.get("gates") or {}) != int(r["labels"].get("level")):
                audit["level_mismatch"] += 1
            cards.append(card_features(r, idx, key, ds))
        if wd_missing_any:
            audit["noise_missing_blocks"].append(key)
        groups[key] = cards
    return groups, group_to_dataset, audit, meta


def build_cards_from_dev():
    groups = {}
    group_to_dataset = {}
    audit = {
        "n_files": len(DEV_FILES),
        "n_missing_files": 0,
        "levels": collections.Counter(),
        "wd_empty_files": [],
        "noise_available_rows": 0,
        "noise_missing_rows": 0,
        "level_mismatch": 0,
        "official_test_arrays_read_all_false": True,
        "row_counts": {},
        "working_donors_n_values": collections.Counter(),
    }
    for rel in DEV_FILES:
        fp = ROOT / rel
        if not fp.exists():
            audit["n_missing_files"] += 1
            raise RuntimeError(f"missing dev file {fp}")
        payload = json.loads(fp.read_text())
        if payload.get("official_test_arrays_read") is not False:
            raise RuntimeError(f"dev official_test_arrays_read not false: {fp}")
        if payload.get("target_selection") != "working" or payload.get("candidate_selection") != "length_balanced":
            raise RuntimeError(f"unexpected dev selection fields: {fp}")
        ds = payload.get("dataset") or os.path.basename(rel).split("__")[0]
        gid = os.path.basename(rel)
        group_to_dataset[gid] = ds
        cards = []
        wd_empty_all = True
        for idx, r in enumerate(payload["rows"]):
            audit["levels"][int(r["labels"].get("level"))] += 1
            wd = r.get("working_gate_diagnostics") or {}
            if wd:
                wd_empty_all = False
            if r["labels"].get("issued"):
                if wd.get("g_noise_rank_count") is not None:
                    audit["noise_available_rows"] += 1
                else:
                    audit["noise_missing_rows"] += 1
                wdn = (r.get("features") or {}).get("working_donors_n")
                audit["working_donors_n_values"][str(wdn)] += 1
            if official_level_from_gates(bool(r["labels"].get("issued")), r.get("gates") or {}) != int(r["labels"].get("level")):
                audit["level_mismatch"] += 1
            cards.append(card_features(r, idx, gid, ds))
        if wd_empty_all:
            audit["wd_empty_files"].append(gid)
        audit["row_counts"][gid] = len(cards)
        groups[gid] = cards
    return groups, group_to_dataset, audit


def calibration(groups, tier_specs=((3, "L3"), (4, "L4"), (5, "L5"))):
    out = {}
    for tier, label_key in tier_specs:
        nominal = NOMINAL[tier]
        per = {}
        nonvac = []
        vac = []
        for gid in sorted(groups):
            cards = groups[gid]
            cert = [c for c in cards if c["cp_level"] >= tier]
            n_cert = len(cert)
            if n_cert == 0:
                per[gid] = {
                    "n_total": len(cards), "n_certified": 0, "coverage": 0.0,
                    "realized_precision": None, "nominal_lower_bound": nominal,
                    "pass": None, "vacuous": True,
                }
                vac.append(gid)
            else:
                prec = sum(1 for c in cert if c[label_key]) / n_cert
                passed = bool(prec >= nominal - 1e-12)
                per[gid] = {
                    "n_total": len(cards), "n_certified": n_cert,
                    "coverage": n_cert / len(cards),
                    "realized_precision": prec, "nominal_lower_bound": nominal,
                    "pass": passed, "vacuous": False,
                }
                nonvac.append((gid, prec, passed))
        n_nonvac = len(nonvac)
        n_pass = sum(1 for _, _, p in nonvac if p)
        all_cards = [c for gid in sorted(groups) for c in groups[gid]]
        cert_all = [c for c in all_cards if c["cp_level"] >= tier]
        pooled_prec = (sum(1 for c in cert_all if c[label_key]) / len(cert_all)) if cert_all else None
        out[str(tier)] = {
            "tier": tier, "target_label": f"{label_key}+", "nominal_lower_bound": nominal,
            "n_files": len(groups),
            "n_nonvacuous_files": n_nonvac,
            "n_pass_nonvacuous": int(n_pass),
            "pass_rate_nonvacuous": (n_pass / n_nonvac) if n_nonvac else None,
            "n_vacuous_files": len(vac),
            "n_pass_all_files_treating_vacuous_not_pass": int(n_pass),
            "pass_rate_all_files_vacuous_strict": (n_pass / len(groups)) if groups else None,
            "n_pass_all_files_treating_vacuous_as_pass": int(n_pass + len(vac)),
            "pass_rate_all_files_vacuous_lenient": ((n_pass + len(vac)) / len(groups)) if groups else None,
            "pooled_n_certified": len(cert_all),
            "pooled_coverage": (len(cert_all) / len(all_cards)) if all_cards else None,
            "pooled_realized_precision": pooled_prec,
            "per_file": per,
        }
    return out


def cp_level_variant(c, tau_s=TAU_S, q_s_pass=Q_S_CONS, tau_n=TAU_N, missing_k=4, n_held=2):
    g = c["gates"]
    issued = c["issued"]
    q_t = cp_lower(n_held, n_held) if issued and g.get("transport_pass") else 0.0
    q_s = q_s_pass if issued and g.get("specificity_calibrated") else 0.0
    if issued:
        if c["noise_available"] and c["noise_count"] is not None:
            q_n = cp_lower(int(c["noise_count"]), 5)
        elif g.get("noise_stable"):
            q_n = cp_lower(missing_k, 5)
        else:
            q_n = 0.0
    else:
        q_n = 0.0
    t3 = bool(issued and g.get("transport_pass") and g.get("specificity_calibrated")
              and q_t >= TAU_T and q_s >= tau_s)
    t4 = bool(t3 and g.get("minimal") and g.get("seam_pass") and g.get("noise_stable")
              and q_n >= tau_n)
    t5 = bool(t4 and g.get("delay_pass_unchanged"))
    if not issued:
        return 0
    if not g.get("transport_pass"):
        return 1
    if not g.get("specificity_calibrated") or not t3:
        return 2
    if not t4:
        return 3
    if not t5:
        return 4
    return 5


def distribution_cp_levels(groups):
    dist = collections.Counter()
    for gid in groups:
        for c in groups[gid]:
            dist[int(c["cp_level"])] += 1
    return {str(k): int(v) for k, v in sorted(dist.items())}


def redistribution(groups):
    crosstab = collections.Counter()
    official_pos = {"L3": 0, "L4": 0, "L5": 0}
    retained = {"L3": 0, "L4": 0, "L5": 0}
    promoted_neg = {"L3": 0, "L4": 0, "L5": 0}
    cp_gt_official = 0
    coverage_rows = []
    zero_tier = {"3": 0, "4": 0, "5": 0}
    for gid in sorted(groups):
        cards = groups[gid]
        cov = {}
        for tier, lab in ((3, "L3"), (4, "L4"), (5, "L5")):
            ncert = sum(1 for c in cards if c["cp_level"] >= tier)
            cov[str(tier)] = ncert / len(cards)
            if ncert == 0:
                zero_tier[str(tier)] += 1
            for c in cards:
                if c[lab]:
                    official_pos[lab] += 1
                    if c["cp_level"] >= tier:
                        retained[lab] += 1
                else:
                    if c["cp_level"] >= tier:
                        promoted_neg[lab] += 1
        coverage_rows.append({"group": gid, "coverage_by_tier": cov})
        for c in cards:
            crosstab[(c["official_level"], c["cp_level"])] += 1
            if c["cp_level"] > c["official_level"]:
                cp_gt_official += 1
    return {
        "crosstab_official_level__cp_level": {f"{a}->{b}": int(v) for (a, b), v in sorted(crosstab.items())},
        "official_positives": {k: int(v) for k, v in official_pos.items()},
        "retained_positives": {k: int(v) for k, v in retained.items()},
        "demoted_positives": {k: int(official_pos[k] - retained[k]) for k in official_pos},
        "negatives_promoted": {k: int(v) for k, v in promoted_neg.items()},
        "cards_with_cp_level_gt_official": int(cp_gt_official),
        "groups_with_zero_certified": zero_tier,
        "coverage_per_group": coverage_rows,
    }


def score_specs():
    return {
        "official_level": lambda c: float(c["official_level"]),
        "cp_level": lambda c: float(c["cp_level"]),
        "cp_strength_L3": lambda c: float(c["cp_strength_L3"]),
        "cp_strength_L4": lambda c: float(c["cp_strength_L4"]),
    }


def evaluate_groups(groups, targets):
    # per-target appropriate score set
    out = {}
    for target_name, (label_key, scores) in targets.items():
        res = summarize_rankings(groups, scores, {target_name: label_key}, k_frac=0.25)
        out[target_name] = res
    return out


def lodo_scores(groups, group_to_dataset, targets):
    out = {}
    for target_name, (label_key, scores) in targets.items():
        out[target_name] = {}
        for sname, sfn in scores.items():
            # build temporary cards with score embedded
            by_group = {}
            for gid in groups:
                by_group[gid] = [{"score": float(sfn(c)), label_key: bool(c[label_key])} for c in groups[gid]]
            # lodo_calibrated expects score_key and label_key; adapt inline
            datasets = sorted(set(group_to_dataset.values()))
            rows = []
            for held in datasets:
                tr = [c for g, d in group_to_dataset.items() if d != held for c in by_group[g]]
                te = [c for g, d in group_to_dataset.items() if d == held for c in by_group[g]]
                tr_scores = [c["score"] for c in tr]
                te_scores = [c["score"] for c in te]
                n_tr = len(tr)
                best = None
                for t in sorted(set(tr_scores), reverse=True):
                    sel = [i for i, s in enumerate(tr_scores) if s >= t]
                    cov = len(sel) / n_tr
                    prec = (sum(1 for i in sel if tr[i][label_key]) / len(sel)) if sel else 0.0
                    key = (abs(cov - 0.25), -prec, -t)
                    if best is None or key < best[0]:
                        best = (key, t, cov, prec)
                _, t_star, tr_cov, tr_prec = best
                sel_te = [i for i, s in enumerate(te_scores) if s >= t_star]
                te_cov = len(sel_te) / len(te)
                te_prec = (sum(1 for i in sel_te if te[i][label_key]) / len(sel_te)) if sel_te else 0.0
                m = ranking_metrics(te_scores, [bool(te[i][label_key]) for i in range(len(te))], 0.25)
                rows.append({
                    "held_out_dataset": held, "n_test": len(te),
                    "threshold": float(t_star),
                    "train_coverage": float(tr_cov), "train_precision": float(tr_prec),
                    "test_coverage": float(te_cov), "test_precision": float(te_prec),
                    "n_selected_test": len(sel_te),
                    "n_positive_selected_test": int(sum(1 for i in sel_te if te[i][label_key])),
                    "n_positive_test": int(sum(1 for c in te if c[label_key])),
                    "ap_threshold_free": float(m["ap"]),
                    "precision_at_25_tf": float(m["precision_at_k"]),
                })
            tot_sel = sum(r["n_selected_test"] for r in rows)
            tot_pos_sel = sum(r["n_positive_selected_test"] for r in rows)
            out[target_name][sname] = {
                "per_held_out": rows,
                "macro_test_precision": float(np.mean([r["test_precision"] for r in rows])) if rows else None,
                "macro_test_coverage": float(np.mean([r["test_coverage"] for r in rows])) if rows else None,
                "macro_ap_threshold_free": float(np.mean([r["ap_threshold_free"] for r in rows])) if rows else None,
                "macro_precision_at_25_tf": float(np.mean([r["precision_at_25_tf"] for r in rows])) if rows else None,
                "micro_test_precision": (tot_pos_sel / tot_sel) if tot_sel else None,
                "micro_test_coverage": (tot_sel / sum(r["n_test"] for r in rows)) if rows else None,
                "n_selected_total": int(tot_sel),
            }
    return out


def sensitivity_summary(block_groups, dev_groups):
    variants = {
        "primary_conservative": dict(tau_s=TAU_S, q_s_pass=Q_S_CONS, tau_n=TAU_N, missing_k=4, n_held=2),
        "specificity_optimistic_0_of_100": dict(tau_s=TAU_S, q_s_pass=Q_S_OPT, tau_n=TAU_N, missing_k=4, n_held=2),
        "specificity_tau_0.85_conservative": dict(tau_s=0.85, q_s_pass=Q_S_CONS, tau_n=TAU_N, missing_k=4, n_held=2),
        "noise_tau_0.28_admits_4_of_5": dict(tau_s=TAU_S, q_s_pass=Q_S_CONS, tau_n=0.28, missing_k=4, n_held=2),
        "transport_n_held_1": dict(tau_s=TAU_S, q_s_pass=Q_S_CONS, tau_n=TAU_N, missing_k=4, n_held=1),
    }
    out = {}
    for name, kw in variants.items():
        bg = {gid: [dict(c, cp_level=cp_level_variant(c, **kw)) for c in cards] for gid, cards in block_groups.items()}
        dg = {gid: [dict(c, cp_level=cp_level_variant(c, **kw)) for c in cards] for gid, cards in dev_groups.items()}
        out[name] = {
            "params": kw,
            "block_level_distribution": distribution_cp_levels(bg),
            "dev_level_distribution": distribution_cp_levels(dg),
            "block_calibration": {k: {
                "n_nonvacuous_files": v["n_nonvacuous_files"],
                "pass_rate_nonvacuous": v["pass_rate_nonvacuous"],
                "pooled_coverage": v["pooled_coverage"],
                "pooled_realized_precision": v["pooled_realized_precision"],
            } for k, v in calibration(bg).items()},
            "dev_calibration": {k: {
                "n_nonvacuous_files": v["n_nonvacuous_files"],
                "n_vacuous_files": v["n_vacuous_files"],
                "n_pass_nonvacuous": v["n_pass_nonvacuous"],
                "pass_rate_nonvacuous": v["pass_rate_nonvacuous"],
                "pooled_coverage": v["pooled_coverage"],
                "pooled_realized_precision": v["pooled_realized_precision"],
            } for k, v in calibration(dg).items()},
        }
    return out


def jsonable(x):
    if isinstance(x, collections.Counter):
        return {str(k): int(v) for k, v in x.items()}
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def main():
    block_groups, block_g2d, block_audit, loader_meta = build_cards_from_blocks()
    dev_groups, dev_g2d, dev_audit = build_cards_from_dev()

    targets_blocks = {
        "L3+": ("L3", {
            "official_level": lambda c: float(c["official_level"]),
            "cp_level": lambda c: float(c["cp_level"]),
            "cp_strength": lambda c: float(c["cp_strength_L3"]),
        }),
        "L4+": ("L4", {
            "official_level": lambda c: float(c["official_level"]),
            "cp_level": lambda c: float(c["cp_level"]),
            "cp_strength": lambda c: float(c["cp_strength_L4"]),
        }),
    }
    # Dev metrics
    dev_eval = {}
    for tname, (lab, specs) in targets_blocks.items():
        dev_eval[tname] = summarize_rankings(dev_groups, specs, {tname: lab}, k_frac=0.25)
    block_eval = {}
    for tname, (lab, specs) in targets_blocks.items():
        block_eval[tname] = summarize_rankings(block_groups, specs, {tname: lab}, k_frac=0.25)

    # Wilcoxon-like paired summaries per group (precision at k)
    def paired_stats(eval_obj, tname, new, old):
        pg = eval_obj["per_group"]
        new_d = pg[f"{tname}__{new}"]
        old_d = pg[f"{tname}__{old}"]
        gids = sorted(new_d)
        diffs = [new_d[g]["precision_at_k"] - old_d[g]["precision_at_k"] for g in gids]
        return {
            "mean_diff": float(np.mean(diffs)) if diffs else None,
            "median_diff": float(np.median(diffs)) if diffs else None,
            "n_new_better": int(sum(1 for d in diffs if d > 1e-12)),
            "n_equal": int(sum(1 for d in diffs if abs(d) <= 1e-12)),
            "n_new_worse": int(sum(1 for d in diffs if d < -1e-12)),
            "min_diff": float(np.min(diffs)) if diffs else None,
            "max_diff": float(np.max(diffs)) if diffs else None,
        }

    paired = {}
    for tname in targets_blocks:
        paired[tname] = {
            "cp_level_vs_official": paired_stats(block_eval[tname], tname, "cp_level", "official_level"),
            "cp_strength_vs_official": paired_stats(block_eval[tname], tname, "cp_strength", "official_level"),
            "dev_cp_level_vs_official": paired_stats(dev_eval[tname], tname, "cp_level", "official_level"),
            "dev_cp_strength_vs_official": paired_stats(dev_eval[tname], tname, "cp_strength", "official_level"),
        }

    # LODO
    lodo_blocks = lodo_scores(block_groups, block_g2d, targets_blocks)
    lodo_dev = lodo_scores(dev_groups, dev_g2d, targets_blocks)

    # API precision@25 and AP summary plus LODO deltas
    def delta(a, b):
        if a is None or b is None:
            return None
        return float(a - b)

    lodo_compare = {}
    for tname in targets_blocks:
        lb = lodo_blocks[tname]
        lodo_compare[tname] = {
            "official_level": {
                "macro_test_precision": lb["official_level"]["macro_test_precision"],
                "macro_test_coverage": lb["official_level"]["macro_test_coverage"],
                "macro_ap_threshold_free": lb["official_level"]["macro_ap_threshold_free"],
                "macro_precision_at_25_tf": lb["official_level"]["macro_precision_at_25_tf"],
                "micro_test_precision": lb["official_level"]["micro_test_precision"],
                "micro_test_coverage": lb["official_level"]["micro_test_coverage"],
            },
            "cp_level": {
                "macro_test_precision": lb["cp_level"]["macro_test_precision"],
                "macro_test_coverage": lb["cp_level"]["macro_test_coverage"],
                "macro_ap_threshold_free": lb["cp_level"]["macro_ap_threshold_free"],
                "macro_precision_at_25_tf": lb["cp_level"]["macro_precision_at_25_tf"],
                "micro_test_precision": lb["cp_level"]["micro_test_precision"],
                "micro_test_coverage": lb["cp_level"]["micro_test_coverage"],
            },
            "cp_strength": {
                "macro_test_precision": lb["cp_strength"]["macro_test_precision"],
                "macro_test_coverage": lb["cp_strength"]["macro_test_coverage"],
                "macro_ap_threshold_free": lb["cp_strength"]["macro_ap_threshold_free"],
                "macro_precision_at_25_tf": lb["cp_strength"]["macro_precision_at_25_tf"],
                "micro_test_precision": lb["cp_strength"]["micro_test_precision"],
                "micro_test_coverage": lb["cp_strength"]["micro_test_coverage"],
            },
            "delta_cp_level_minus_official_macro_precision": delta(
                lb["cp_level"]["macro_test_precision"], lb["official_level"]["macro_test_precision"]),
            "delta_cp_strength_minus_official_macro_precision": delta(
                lb["cp_strength"]["macro_test_precision"], lb["official_level"]["macro_test_precision"]),
            "delta_cp_level_minus_official_macro_ap": delta(
                lb["cp_level"]["macro_ap_threshold_free"], lb["official_level"]["macro_ap_threshold_free"]),
            "delta_cp_strength_minus_official_macro_ap": delta(
                lb["cp_strength"]["macro_ap_threshold_free"], lb["official_level"]["macro_ap_threshold_free"]),
            "delta_cp_level_minus_official_micro_precision": delta(
                lb["cp_level"]["micro_test_precision"], lb["official_level"]["micro_test_precision"]),
            "delta_cp_level_minus_official_macro_precision_at_25_tf": delta(
                lb["cp_level"]["macro_precision_at_25_tf"], lb["official_level"]["macro_precision_at_25_tf"]),
            "delta_cp_strength_minus_official_macro_precision_at_25_tf": delta(
                lb["cp_strength"]["macro_precision_at_25_tf"], lb["official_level"]["macro_precision_at_25_tf"]),
        }

    # pooled precision@25 & AP delta (not LODO)
    pooled_compare = {}
    for tname in targets_blocks:
        po = block_eval[tname]["summary"][f"{tname}__official_level"]["pooled"]
        pc = block_eval[tname]["summary"][f"{tname}__cp_level"]["pooled"]
        ps = block_eval[tname]["summary"][f"{tname}__cp_strength"]["pooled"]
        pooled_compare[tname] = {
            "official_level": po, "cp_level": pc, "cp_strength": ps,
            "delta_cp_level_precision_at_25": delta(pc["precision_at_k"], po["precision_at_k"]),
            "delta_cp_strength_precision_at_25": delta(ps["precision_at_k"], po["precision_at_k"]),
            "delta_cp_level_ap": delta(pc["ap"], po["ap"]),
            "delta_cp_strength_ap": delta(ps["ap"], po["ap"]),
        }
        dev_o = dev_eval[tname]["summary"][f"{tname}__official_level"]["pooled"]
        dev_c = dev_eval[tname]["summary"][f"{tname}__cp_level"]["pooled"]
        dev_s = dev_eval[tname]["summary"][f"{tname}__cp_strength"]["pooled"]
        pooled_compare[tname]["dev_official_level"] = dev_o
        pooled_compare[tname]["dev_cp_level"] = dev_c
        pooled_compare[tname]["dev_cp_strength"] = dev_s
        pooled_compare[tname]["dev_delta_cp_level_precision_at_25"] = delta(dev_c["precision_at_k"], dev_o["precision_at_k"])
        pooled_compare[tname]["dev_delta_cp_strength_precision_at_25"] = delta(dev_s["precision_at_k"], dev_o["precision_at_k"])

    cal_dev = calibration(dev_groups)
    cal_blocks = calibration(block_groups)
    redist_blocks = redistribution(block_groups)
    redist_dev = redistribution(dev_groups)
    sens = sensitivity_summary(block_groups, dev_groups)

    # Decision rule
    e1_ok = True
    e1_details = {}
    for tier in ("3", "4", "5"):
        c = cal_dev[tier]
        rate = c["pass_rate_nonvacuous"]
        ok = (rate is not None and rate >= 0.90 - 1e-12) if c["n_nonvacuous_files"] > 0 else None
        # if no nonvacuous files, criterion not demonstrably met -> False for strict decision
        e1_details[tier] = {
            "n_nonvacuous_files": c["n_nonvacuous_files"],
            "n_vacuous_files": c["n_vacuous_files"],
            "pass_rate_nonvacuous": rate,
            "pass_rate_all24_vacuous_strict": c["pass_rate_all_files_vacuous_strict"],
            "pass_rate_all24_vacuous_lenient": c["pass_rate_all_files_vacuous_lenient"],
            "ok_ge_0.90": bool(ok) if ok is not None else False,
        }
        if not (ok is True):
            e1_ok = False
    # E2 primary: LODO macro precision delta at 25%-targeted threshold, L3+ target, cp_level vs official
    e2_delta_l3 = lodo_compare["L3+"]["delta_cp_level_minus_official_macro_precision"]
    e2_delta_l3_strength = lodo_compare["L3+"]["delta_cp_strength_minus_official_macro_precision"]
    e2_delta_l4 = lodo_compare["L4+"]["delta_cp_level_minus_official_macro_precision"]
    e2_ok = bool(e2_delta_l3 is not None and e2_delta_l3 >= 0.05 - 1e-12)
    verdict = "SUPPORT_AS_METHOD" if (e1_ok and e2_ok) else "MEASUREMENT_CAUTION_NOT_A_METHOD"

    report = {
        "meta": {
            "study": "Dreamer Rank 3: confidence-qualified gate certification",
            "scope": "TRAIN-only read-only saved artifacts; no aeon/datasets/TEST; no existing files modified",
            "protocol_path": str(HERE / "protocol.md"),
            "protocol_sha256": sha256(HERE / "protocol.md"),
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": sha256(Path(__file__).resolve()),
            "thresholds": {"tau_T": TAU_T, "tau_S": TAU_S, "tau_N": TAU_N,
                           "B3": B3, "B4": B4, "B5": B5},
            "cp_lower_bounds_two_sided_95": {
                "transport_2_of_2": Q_T,
                "specificity_conservative_90_of_100": Q_S_CONS,
                "specificity_optimistic_100_of_100": Q_S_OPT,
                "noise_0_to_5": {str(k): v for k, v in Q_N.items()},
                "seam_minimal_delay": "hard boolean constraints, no CP bound",
            },
            "block_loader_meta_summary": {
                "n_unique_clean_blocks": loader_meta.get("n_unique_clean_blocks"),
                "n_next_files": loader_meta.get("n_next_files"),
                "n_rep_files": loader_meta.get("n_rep_files"),
                "n_duplicate_keys": loader_meta.get("n_duplicate_keys"),
                "official_test_arrays_read": loader_meta.get("official_test_arrays_read"),
            },
            "n_block_rows": sum(len(v) for v in block_groups.values()),
            "n_dev_rows": sum(len(v) for v in dev_groups.values()),
        },
        "data_audit": {
            "blocks": jsonable(block_audit),
            "dev": jsonable(dev_audit),
        },
        "tiers": {
            "block_level_distribution": distribution_cp_levels(block_groups),
            "dev_level_distribution": distribution_cp_levels(dev_groups),
            "calibration_blocks_descriptive": cal_blocks,
            "calibration_dev": cal_dev,
        },
        "risk_coverage": {
            "blocks": block_eval,
            "dev": dev_eval,
            "paired_differences": paired,
            "pooled_compare": pooled_compare,
            "lodo_blocks": lodo_blocks,
            "lodo_compare_blocks": lodo_compare,
            "lodo_dev": lodo_dev,
        },
        "redistribution": {
            "blocks": redist_blocks,
            "dev": redist_dev,
        },
        "sensitivity": sens,
        "decision": {
            "e1_calibration": {
                "criterion": "realized precision >= nominal lower bound on >=90% of dev files (per tier, non-vacuous)",
                "details_by_tier": e1_details,
                "passed": bool(e1_ok),
            },
            "e2_lodo_improvement": {
                "criterion": "LODO macro precision at ~25% coverage: certified minus official >= +0.05 on L3+ primary",
                "delta_L3_cp_level_minus_official": e2_delta_l3,
                "delta_L3_cp_strength_minus_official": e2_delta_l3_strength,
                "delta_L4_cp_level_minus_official": e2_delta_l4,
                "passed": bool(e2_ok),
            },
            "verdict": verdict,
            "verdict_label": "measurement caution, not a method" if verdict != "SUPPORT_AS_METHOD" else "supported as method",
        },
    }

    # JSON-safe conversion of possibly numpy scalars already float; dump
    out_json = HERE / "report.json"
    out_json.write_text(json.dumps(report, indent=2, sort_keys=False, default=str))

    # Summary.md generated from report
    def pct(x):
        return "NA" if x is None else f"{100.0 * x:.1f}%"

    def num(x, d=3):
        return "NA" if x is None else f"{x:.{d}f}"

    lines = []
    lines.append("# Confidence-qualified gate certification — TRAIN-only summary (24 Dec 2026)\n")
    lines.append("Status: exploratory, TRAIN-only saved artifacts, no TEST/aeon/dataset loading, no existing files modified.\n")
    lines.append("## 1. Stored evidence and CP bounds (two-sided 95%)\n")
    lines.append(f"- Transport 2/2 held-out donors: CP lower = {Q_T:.4f} (threshold tau_T={TAU_T}).")
    lines.append(f"- Specificity conservative 90/100 (at most 10/100 wrong flips): CP lower = {Q_S_CONS:.4f}; optimistic 100/100 = {Q_S_OPT:.4f} (threshold tau_S={TAU_S}).")
    lines.append(f"- Noise k/5: 4/5 = {Q_N[4]:.4f}, 5/5 = {Q_N[5]:.4f} (threshold tau_N={TAU_N}; missing count conservatively 4/5).")
    lines.append(f"- Nominal joint certificate bounds: B3={B3:.3f}, B4={B4:.3f}, B5={B5:.3f}.")
    lines.append(f"- Blocks: {block_audit['n_blocks']} blocks, {sum(len(v) for v in block_groups.values())} rows; noise count available on {block_audit['noise_available_rows']} issued rows, missing on {block_audit['noise_missing_rows']}; level mismatch {block_audit['level_mismatch']}; specificity-ranking gate disagreements {block_audit['spec_rank_gate_disagreements']}.")
    lines.append(f"- Dev: {dev_audit['n_files']} files, {sum(len(v) for v in dev_groups.values())} rows; noise count available on {dev_audit['noise_available_rows']} issued rows, missing on {dev_audit['noise_missing_rows']}; {len(dev_audit['wd_empty_files'])}/24 files have no working_gate_diagnostics (15 expected: extra_trees 120/90-row sets).")
    lines.append("")
    lines.append("## 2. Certified tier distribution and redistribution\n")
    lines.append(f"- Block cp_level distribution: {distribution_cp_levels(block_groups)}")
    lines.append(f"- Dev cp_level distribution: {distribution_cp_levels(dev_groups)}")
    lines.append(f"- Blocks official positives L3/L4/L5 = {redist_blocks['official_positives']}; retained = {redist_blocks['retained_positives']}; demoted = {redist_blocks['demoted_positives']}; negatives promoted = {redist_blocks['negatives_promoted']}; cp>official cards = {redist_blocks['cards_with_cp_level_gt_official']}.")
    lines.append(f"- Blocks groups with zero certified at tier 3/4/5: {redist_blocks['groups_with_zero_certified']}.")
    lines.append(f"- Dev official positives L3/L4/L5 = {redist_dev['official_positives']}; retained = {redist_dev['retained_positives']}; demoted = {redist_dev['demoted_positives']}; negatives promoted = {redist_dev['negatives_promoted']}; cp>official cards = {redist_dev['cards_with_cp_level_gt_official']}.")
    lines.append(f"- Dev files with zero certified at tier 3/4/5: {redist_dev['groups_with_zero_certified']}.")
    lines.append("")
    lines.append("## 3. Calibration on 24 dev files (E1)\n")
    lines.append("| Tier | nominal B | non-vacuous files | pass non-vac | pass rate | vacuous files | pooled cert coverage | pooled realized precision |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for tier in ("3", "4", "5"):
        c = cal_dev[tier]
        lines.append(f"| {tier} | {c['nominal_lower_bound']:.3f} | {c['n_nonvacuous_files']} | {c['n_pass_nonvacuous']} | {pct(c['pass_rate_nonvacuous'])} | {c['n_vacuous_files']} | {pct(c['pooled_coverage'])} | {pct(c['pooled_realized_precision'])} |")
    lines.append("")
    lines.append("Note: realized precision is 100% by construction because official L3+/L4+/L5+ labels are deterministic functions of the same stored gate booleans used by the certified tiers (ceiling/tautology caveat). Empty certified sets (especially L4^cp/L5^cp on dev files lacking noise counts) are vacuous, not passes.\n")
    lines.append("## 4. Risk–coverage and LODO comparison (E2)\n")
    lines.append("Primary target L3+; secondary L4+. Coverage denominator = all cards; top-k k=ceil(0.25*n) with stable row-order tie-break.\n")
    lines.append("| Corpus/Target | Ranking | mean precision@25% | pass rate (>=0.80) | pooled precision@25% | pooled AP |")
    lines.append("|---|---|---|---|---|---|")
    for corpus_name, ev in (("42 blocks", block_eval), ("24 dev", dev_eval)):
        for tname in ("L3+", "L4+"):
            for sname in ("official_level", "cp_level", "cp_strength"):
                s = ev[tname]["summary"][f"{tname}__{sname}"]
                lines.append(f"| {corpus_name} / {tname} | {sname} | {num(s['mean_precision_at_k'])} | {pct(s['rate_groups_precision_ge_0.80'])} | {num(s['pooled']['precision_at_k'])} | {num(s['pooled']['ap'])} |")
    lines.append("")
    lines.append("### LODO (leave-one-dataset-out threshold calibrated to 25% coverage on training datasets, 42 blocks)\n")
    lines.append("| Target | Ranking | macro test precision | macro test coverage | macro AP (threshold-free) | macro precision@25% (matched, TF) | micro test precision | micro coverage |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for tname in ("L3+", "L4+"):
        for sname in ("official_level", "cp_level", "cp_strength"):
            r = lodo_blocks[tname][sname]
            lines.append(f"| {tname} | {sname} | {num(r['macro_test_precision'])} | {num(r['macro_test_coverage'])} | {num(r['macro_ap_threshold_free'])} | {num(r['macro_precision_at_25_tf'])} | {num(r['micro_test_precision'])} | {num(r['micro_test_coverage'])} |")
    lines.append("")
    lines.append("Note: threshold-calibrated LODO can land at different realized coverages (e.g., L4+ cp_strength 16.9% vs official 26.7%); the matched-coverage 'macro precision@25% (TF)' column selects top 25% per held-out dataset without threshold calibration and is the apples-to-apples 25%-coverage comparison. AP deltas are 0.000 for both L3+ and L4+ (ceiling: official levels and gate-strength scores share the same gate-defined labels).")
    lines.append("")
    lines.append("LODO deltas (certified minus official, macro precision at ~25% coverage):")
    for tname in ("L3+", "L4+"):
        d = lodo_compare[tname]
        lines.append(f"- {tname}: cp_level - official = {num(d['delta_cp_level_minus_official_macro_precision'])}; cp_strength - official = {num(d['delta_cp_strength_minus_official_macro_precision'])}; matched@25% TF deltas: cp_level {num(d['delta_cp_level_minus_official_macro_precision_at_25_tf'])}, cp_strength {num(d['delta_cp_strength_minus_official_macro_precision_at_25_tf'])}; AP delta cp_level = {num(d['delta_cp_level_minus_official_macro_ap'])}; AP delta cp_strength = {num(d['delta_cp_strength_minus_official_macro_ap'])}.")
    lines.append("")
    lines.append("### Paired per-group precision@25% differences (cp_level minus official)\n")
    for tname in ("L3+", "L4+"):
        p = paired[tname]["cp_level_vs_official"]
        lines.append(f"- Blocks {tname}: mean diff {num(p['mean_diff'])}, median {num(p['median_diff'])}, better/equal/worse = {p['n_new_better']}/{p['n_equal']}/{p['n_new_worse']}.")
        pd = paired[tname]["dev_cp_level_vs_official"]
        lines.append(f"- Dev {tname}: mean diff {num(pd['mean_diff'])}, median {num(pd['median_diff'])}, better/equal/worse = {pd['n_new_better']}/{pd['n_equal']}/{pd['n_new_worse']}.")
    lines.append("")
    lines.append("## 5. Sensitivity\n")
    lines.append("| Variant | block cp dist | dev cp dist | dev L4 nonvac | dev L4 pass rate | dev L4 pooled cov |")
    lines.append("|---|---|---|---|---|---|")
    for vname, v in sens.items():
        l4 = v["dev_calibration"]["4"]
        lines.append(f"| {vname} | {v['block_level_distribution']} | {v['dev_level_distribution']} | {l4['n_nonvacuous_files']} | {pct(l4['pass_rate_nonvacuous'])} | {pct(l4['pooled_coverage'])} |")
    lines.append("")
    lines.append("## 6. Decision (pre-specified falsifiable rule)\n")
    lines.append(f"- E1 calibration criterion passed: **{e1_ok}** (details: {json.dumps(e1_details)}).")
    lines.append(f"- E2 LODO improvement criterion (>= +5 pp at 25% coverage, L3+): **{e2_ok}**; L3+ cp_level delta = {num(e2_delta_l3)}; L4+ cp_level delta = {num(e2_delta_l4)}.")
    lines.append(f"- Verdict: **{verdict}** ({report['decision']['verdict_label']}).")
    lines.append("")
    lines.append("## 7. Limits and honesty notes\n")
    lines.append("- Official L3+/L4+/L5+ labels are deterministic gate conjunctions; certified tiers are subsets of those same gate-defined sets. Realized precision >= nominal lower bound is therefore partly tautological, and no ranking can exceed 100% precision at 25% coverage on L3+ (ceiling effect). This is why cosmetic relabelling is a serious risk.")
    lines.append("- Raw transport donor counts and specificity random-flip counts are NOT stored; only booleans are stored. Specificity uses gate-contract conservative 90/100; transport assumes held-out donor count 2 from explainer.py default (working_donors_n=2 stored). Neither is an observed raw count.")
    lines.append("- 15/24 dev files (extra_trees 120/90-row sets) have empty working_gate_diagnostics, so noise counts are unavailable; conservative handling treats stable as 4/5, which fails tau_N=0.40, leaving L4^cp/L5^cp vacuous there. This is a metadata-availability artifact, not evidence about gate quality.")
    lines.append("- Small n (42 blocks, 24 dev files; 2 donors), discrete booleans, arbitrary-but-pre-specified thresholds; sensitivity table shows behavior under optimistic specificity, tau_S=0.85, tau_N=0.28, n_held=1.")
    lines.append("- No TEST, no submission decision; all findings exploratory.\n")

    (HERE / "summary.md").write_text("\n".join(lines))
    print(json.dumps({
        "verdict": verdict,
        "e1_ok": e1_ok,
        "e2_delta_l3": e2_delta_l3,
        "e2_delta_l4": e2_delta_l4,
        "dev_L4_vacuous": cal_dev["4"]["n_vacuous_files"],
        "block_cp_dist": distribution_cp_levels(block_groups),
        "dev_cp_dist": distribution_cp_levels(dev_groups),
    }, indent=2))


if __name__ == "__main__":
    main()
