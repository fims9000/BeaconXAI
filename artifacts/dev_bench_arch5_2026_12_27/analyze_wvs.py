#!/usr/bin/env python3
"""WVS selective-score analysis on arch5 report (TRAIN/val only, exploratory).

Implements the pre-specified scores/metrics in protocol.md:
- fixed margin policy reference (must reproduce arch4 report policy),
- vote_sel, vote_mean, n_vote_ge4, vote_sel_frac,
- rank combinations and lexicographic combination,
- top-25% precision, all-K issued, tie-random expected precision,
- per-dataset + macro/micro, comparisons vs arch4/baseline reports,
- WVS availability audit for issued/unissued cases,
- secondary diagnostics (Spearman vs flip_count, AUC among issued).

No TEST; reads only local artifact reports; writes only inside this dir.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
DEV_BENCH = HERE.parent / "dev_bench_2026_12_26"
ARCH4 = HERE.parent / "dev_bench_arch4_2026_12_26"

SCORES = [
    "margin_fixed",
    "vote_sel",
    "vote_mean",
    "n_vote_ge4",
    "vote_sel_frac",
    "rank_combo_all3",
    "rank_combo_sel_mean",
    "rank_combo_sel_margin",
    "lex_sel_mean_v4",
]


def avg_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ascending average ranks (ties get average rank)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    order = np.argsort(v, kind="stable")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and v[order[j]] == v[order[i]]:
            j += 1
        avg = 0.5 * (i + 1 + j)  # average of 1-based ranks i+1..j
        ranks[order[i:j]] = avg
        i = j
    return ranks


def desc_rank(values: np.ndarray) -> np.ndarray:
    """Descending rank: highest value -> rank 1 (ties average)."""
    return avg_ranks(-np.asarray(values, dtype=float))


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    rx = avg_ranks(np.asarray(x, dtype=float))
    ry = avg_ranks(np.asarray(y, dtype=float))
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def auc_score(scores: list[float], labels: list[bool]) -> float | None:
    """Rank-based AUC (Mann-Whitney; ties 0.5)."""
    n_pos = sum(1 for v in labels if v)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = avg_ranks(np.asarray(scores, dtype=float))
    pos_rank_sum = float(sum(
        r for r, lab in zip(ranks, labels) if lab
    ))
    return float(
        (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def build_scores(cases: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    n = len(cases)
    issued = np.asarray([bool(c["issued"]) for c in cases], dtype=bool)
    margin = np.asarray([float(c["margin_before"]) for c in cases])
    out: dict[str, np.ndarray] = {}
    out["margin_fixed"] = np.where(issued, margin, -np.inf)

    def issued_values(key: str) -> np.ndarray:
        vals = []
        for c, ok in zip(cases, issued):
            if not ok:
                continue
            v = c.get(key)
            if v is None:
                raise RuntimeError(f"issued case missing {key}: {c['case_index']}")
            vals.append(float(v))
        return np.asarray(vals, dtype=float)

    for score_key, field in (
        ("vote_sel", "vote_sel"),
        ("vote_mean", "vote_pool_mean"),
        ("n_vote_ge4", "n_vote_ge4"),
        ("vote_sel_frac", "vote_sel_frac"),
    ):
        arr = np.full(n, -np.inf, dtype=float)
        arr[issued] = issued_values(field)
        out[score_key] = arr

    # Rank combinations among issued cases only; unissued = -inf.
    # Descending average ranks normalized to [0,1] within dataset (best=1,
    # worst=0) so values are comparable across datasets for pooled AUC;
    # within-dataset ordering is identical to negative mean rank.
    def combo(fields: list[str]) -> np.ndarray:
        arr = np.full(n, -np.inf, dtype=float)
        if not issued.any():
            return arr
        n_iss = int(issued.sum())
        rank_mats = []
        for f in fields:
            vals = issued_values(f)
            r = desc_rank(vals)
            if n_iss > 1:
                norm = 1.0 - (r - 1.0) / (n_iss - 1.0)
            else:
                norm = np.ones(n_iss, dtype=float)
            rank_mats.append(norm)
        arr[issued] = np.mean(np.vstack(rank_mats), axis=0)
        return arr

    out["rank_combo_all3"] = combo(
        ["vote_sel", "vote_pool_mean", "n_vote_ge4"]
    )
    out["rank_combo_sel_mean"] = combo(["vote_sel", "vote_pool_mean"])
    out["rank_combo_sel_margin"] = combo(["vote_sel", "margin_before"])

    lex = np.full(n, -np.inf, dtype=float)
    if issued.any():
        vs = issued_values("vote_sel")
        vm = issued_values("vote_pool_mean")
        nv = issued_values("n_vote_ge4")
        lex[issued] = 10000.0 * vs + 100.0 * vm + nv
    out["lex_sel_mean_v4"] = lex
    return out


def evaluate_selection(
    cases: list[dict[str, Any]], scores: np.ndarray
) -> dict[str, Any]:
    n = len(cases)
    K = int(math.ceil(0.25 * n))
    order = sorted(
        range(n),
        key=lambda i: (
            -float(scores[i]) if np.isfinite(scores[i]) else np.inf,
            int(cases[i]["case_index"]),
        ),
    )
    Q = order[:K]
    sel = [cases[i] for i in Q]
    q_issued = sum(1 for c in sel if c["issued"])
    hits = sum(1 for c in sel if c["L3plus_pool"])
    coverage = q_issued / n if n else 0.0
    precision = hits / K if K else 0.0
    all_k_issued = bool(q_issued == K)

    # Tie-random expected hits/issued at the top-K boundary.
    def score_of(i: int) -> float:
        s = float(scores[i])
        return s if np.isfinite(s) else -np.inf

    sorted_pairs = sorted(
        ((score_of(i), i) for i in range(n)),
        key=lambda t: (-t[0] if np.isfinite(t[0]) else np.inf, t[1]),
    )
    boundary = sorted_pairs[K - 1][0] if K > 0 else None
    above = [i for i, s in ((i, score_of(i)) for i in range(n))
             if boundary is not None and s > boundary]
    tied = [i for i, s in ((i, score_of(i)) for i in range(n))
            if boundary is not None and s == boundary]
    r = max(0, K - len(above))
    hits_above = sum(1 for i in above if cases[i]["L3plus_pool"])
    iss_above = sum(1 for i in above if cases[i]["issued"])
    hits_tied = sum(1 for i in tied if cases[i]["L3plus_pool"])
    iss_tied = sum(1 for i in tied if cases[i]["issued"])
    tie_expected_hits = (
        hits_above + (r * hits_tied / len(tied) if tied else 0.0)
    )
    tie_expected_issued = (
        iss_above + (r * iss_tied / len(tied) if tied else 0.0)
    )
    return {
        "n": n,
        "K": K,
        "selected_case_indices": [int(cases[i]["case_index"]) for i in Q],
        "selected_issued": int(q_issued),
        "selected_hits_L3plus": int(hits),
        "coverage_issued_over_n": float(coverage),
        "precision_hits_over_K": float(precision),
        "all_K_issued": all_k_issued,
        "coverage_ge_0.25": bool(coverage >= 0.25 - 1e-12),
        "criterion2_descriptive_pass_ge_0.80": bool(
            all_k_issued and precision >= 0.80
        ),
        "boundary_score": float(boundary) if boundary is not None else None,
        "boundary_tie_group_size": int(len(tied)),
        "boundary_tie_needed": int(r),
        "tie_random_expected_hits": float(tie_expected_hits),
        "tie_random_expected_precision": (
            float(tie_expected_hits / K) if K else 0.0
        ),
        "tie_random_expected_selected_issued": float(tie_expected_issued),
    }


def _stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main() -> int:
    report_path = HERE / (sys.argv[1] if len(sys.argv) > 1 else "report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    arch4 = json.loads((ARCH4 / "report.json").read_text(encoding="utf-8"))
    base = json.loads((DEV_BENCH / "report.json").read_text(encoding="utf-8"))
    arch4_by = {d["dataset"]: d for d in arch4["datasets"]}
    base_by = {d["dataset"]: d for d in base["datasets"]}

    per_dataset: dict[str, Any] = {}
    macro: dict[str, Any] = {}
    ds_ok = [d for d in report["datasets"] if d.get("status") == "ok"]
    names = [d["dataset"] for d in ds_ok]

    margin_mismatches = []
    for d in ds_ok:
        name = d["dataset"]
        cases = d["cases"]
        scores = build_scores(cases)
        ds_res: dict[str, Any] = {
            "n": len(cases),
            "issued": int(sum(1 for c in cases if c["issued"])),
            "L3plus_pool": int(sum(1 for c in cases if c["L3plus_pool"])),
            "scores": {},
        }
        for s in SCORES:
            ds_res["scores"][s] = evaluate_selection(cases, scores[s])
        # Verify margin_fixed reproduces arch4 policy exactly.
        a = arch4_by.get(name, {}).get("summary", {}).get("policy_top25")
        if a is not None:
            m = ds_res["scores"]["margin_fixed"]
            for k in (
                "K", "selected_issued", "selected_hits_L3plus",
                "precision_hits_over_K", "all_K_issued",
                "selected_case_indices",
            ):
                if m.get(k) != a.get(k):
                    margin_mismatches.append(f"{name} {k}")
        # Compare baseline/arch4 fixed policy numbers stored.
        b_pol = base_by.get(name, {}).get("summary", {}).get("policy_top25")
        a_pol = a
        ds_res["reference_policy"] = {
            "arch4": (
                {k: a_pol.get(k) for k in (
                    "K", "selected_hits_L3plus", "selected_issued",
                    "precision_hits_over_K", "all_K_issued",
                )} if a_pol else None
            ),
            "baseline": (
                {k: b_pol.get(k) for k in (
                    "K", "selected_hits_L3plus", "selected_issued",
                    "precision_hits_over_K", "all_K_issued",
                )} if b_pol else None
            ),
        }
        per_dataset[name] = ds_res

    # Aggregate per score.
    for s in SCORES:
        precisions = [
            per_dataset[n]["scores"][s]["precision_hits_over_K"]
            for n in names
        ]
        tie_prec = [
            per_dataset[n]["scores"][s]["tie_random_expected_precision"]
            for n in names
        ]
        coverages = [
            per_dataset[n]["scores"][s]["coverage_issued_over_n"]
            for n in names
        ]
        k_sum = sum(per_dataset[n]["scores"][s]["K"] for n in names)
        hits_sum = sum(
            per_dataset[n]["scores"][s]["selected_hits_L3plus"]
            for n in names
        )
        tie_hits_sum = sum(
            per_dataset[n]["scores"][s]["tie_random_expected_hits"]
            for n in names
        )
        all_k = [
            per_dataset[n]["scores"][s]["all_K_issued"] for n in names
        ]
        pass80 = [
            per_dataset[n]["scores"][s][
                "criterion2_descriptive_pass_ge_0.80"
            ]
            for n in names
        ]
        macro[s] = {
            "precision_macro": _stats(precisions),
            "tie_random_precision_macro": _stats(tie_prec),
            "coverage_macro": _stats(coverages),
            "precision_micro": float(hits_sum / k_sum) if k_sum else None,
            "tie_random_precision_micro": (
                float(tie_hits_sum / k_sum) if k_sum else None
            ),
            "micro_hits": int(hits_sum),
            "micro_K": int(k_sum),
            "all_K_issued_datasets": int(sum(all_k)),
            "all_K_issued_all": bool(all(all_k)),
            "criterion2_pass_datasets_ge_0.80": int(sum(pass80)),
            "n_datasets": len(names),
        }

    # Baseline/arch4 fixed margin aggregates from their reports.
    def extract_ref(ref: dict[str, Any]) -> dict[str, Any]:
        rd = [d for d in ref["datasets"] if d["dataset"] in names]
        prec = [
            d["summary"]["policy_top25"]["precision_hits_over_K"]
            for d in rd
        ]
        k = sum(d["summary"]["policy_top25"]["K"] for d in rd)
        h = sum(
            d["summary"]["policy_top25"]["selected_hits_L3plus"]
            for d in rd
        )
        return {
            "precision_macro": _stats(prec),
            "precision_micro": float(h / k) if k else None,
            "micro_hits": int(h),
            "micro_K": int(k),
            "all_K_issued_datasets": int(sum(
                1 for d in rd
                if d["summary"]["policy_top25"]["all_K_issued"]
            )),
            "criterion2_pass_datasets_ge_0.80": int(sum(
                1 for d in rd
                if d["summary"]["policy_top25"][
                    "criterion2_descriptive_pass_ge_0.80"
                ]
            )),
            "n_datasets": len(rd),
        }

    references = {
        "arch4_fixed_margin": extract_ref(arch4),
        "baseline_fixed_margin": extract_ref(base),
    }

    # Availability audit.
    avail: dict[str, Any] = {
        "issued_total": 0,
        "issued_wvs_available": 0,
        "issued_wvs_missing": [],
        "unissued_total": 0,
        "unissued_wvs_available": 0,
        "unissued_wvs_field_non_none": [],
        "unissued_after_working_search": 0,
        "unissued_by_failure_reason": {},
        "unissued_after_search_by_reason": {},
        "issued_after_search_not_available": 0,
        "issued_by_failure_reason": {},
    }
    for name in names:
        for c in [x for x in next(
            d for d in ds_ok if d["dataset"] == name
        )["cases"]]:
            if c["issued"]:
                avail["issued_total"] += 1
                if c["wvs_available"]:
                    avail["issued_wvs_available"] += 1
                else:
                    avail["issued_wvs_missing"].append(
                        f"{name}:{c['case_index']}"
                    )
                fr = str(c["failure_reason"])
                avail["issued_by_failure_reason"][fr] = (
                    avail["issued_by_failure_reason"].get(fr, 0) + 1
                )
            else:
                avail["unissued_total"] += 1
                fr = str(c["failure_reason"])
                avail["unissued_by_failure_reason"][fr] = (
                    avail["unissued_by_failure_reason"].get(fr, 0) + 1
                )
                if c["wvs_available"]:
                    avail["unissued_wvs_available"] += 1
                if any(c.get(k) is not None for k in (
                    "vote_sel", "vote_pool_mean", "vote_pool_max",
                    "n_vote_ge4",
                )):
                    avail["unissued_wvs_field_non_none"].append(
                        f"{name}:{c['case_index']}"
                    )
                if c.get("wvs_after_working_search"):
                    avail["unissued_after_working_search"] += 1
                    avail["unissued_after_search_by_reason"][fr] = (
                        avail["unissued_after_search_by_reason"].get(fr, 0)
                        + 1
                    )
    avail["unissued_wvs_available"] = int(avail["unissued_wvs_available"])
    avail["unissued_after_working_search"] = int(
        avail["unissued_after_working_search"]
    )

    # Secondary diagnostics among issued cases pooled.
    issued_rows = []
    for name in names:
        d = next(x for x in ds_ok if x["dataset"] == name)
        for c in d["cases"]:
            if c["issued"]:
                issued_rows.append((name, c))
    diag: dict[str, Any] = {"n_issued": len(issued_rows)}
    flips = [float(c["flip_count"]) for _, c in issued_rows
             if c.get("flip_count") is not None]
    vs = [float(c["vote_sel"]) for _, c in issued_rows
          if c.get("flip_count") is not None]
    vm = [float(c["vote_pool_mean"]) for _, c in issued_rows
          if c.get("flip_count") is not None]
    margins = [float(c["margin_before"]) for _, c in issued_rows
               if c.get("flip_count") is not None]
    diag["spearman_vote_sel_flip_count"] = spearman(vs, flips)
    diag["spearman_vote_pool_mean_flip_count"] = spearman(vm, flips)
    diag["spearman_vote_sel_margin"] = spearman(
        [float(c["vote_sel"]) for _, c in issued_rows],
        [float(c["margin_before"]) for _, c in issued_rows],
    )
    diag["spearman_vote_pool_mean_margin"] = spearman(
        [float(c["vote_pool_mean"]) for _, c in issued_rows],
        [float(c["margin_before"]) for _, c in issued_rows],
    )
    # AUC among issued pooled and per-dataset macro.
    auc_pooled = {}
    auc_macro = {}
    for s in SCORES:
        xs = []
        ys = []
        for name in names:
            d = next(x for x in ds_ok if x["dataset"] == name)
            cases = d["cases"]
            sc = build_scores(cases)
            idx = [i for i, c in enumerate(cases) if c["issued"]]
            xs.extend(float(sc[s][i]) for i in idx)
            ys.extend(bool(cases[i]["L3plus_pool"]) for i in idx)
        auc_pooled[s] = auc_score(xs, ys)
        per_ds = []
        for name in names:
            d = next(x for x in ds_ok if x["dataset"] == name)
            cases = d["cases"]
            sc = build_scores(cases)
            idx = [i for i, c in enumerate(cases) if c["issued"]]
            a = auc_score(
                [float(sc[s][i]) for i in idx],
                [bool(cases[i]["L3plus_pool"]) for i in idx],
            )
            if a is not None:
                per_ds.append(a)
        auc_macro[s] = _stats(per_ds)
    diag["auc_pooled_issued"] = auc_pooled
    diag["auc_macro_issued"] = auc_macro
    diag["delta_auc_pooled_vs_margin"] = {
        s: (
            None if auc_pooled.get(s) is None
            or auc_pooled.get("margin_fixed") is None
            else float(auc_pooled[s] - auc_pooled["margin_fixed"])
        )
        for s in SCORES
    }
    diag["kill_flag_spearman_vote_sel_flip_count_gt_0.90"] = bool(
        diag["spearman_vote_sel_flip_count"] is not None
        and diag["spearman_vote_sel_flip_count"] > 0.90
    )

    # Post-hoc exploratory robustness diagnostics (NOT pre-specified scores):
    # fallback/panel-type stratification and dataset bootstrap CI.
    def eval_key(cases: list[dict[str, Any]], keyfunc) -> tuple[int, int]:
        n = len(cases)
        K = int(math.ceil(0.25 * n))
        order = sorted(
            range(n),
            key=lambda i: (-float(keyfunc(cases[i])), int(cases[i]["case_index"])),
        )
        hits = sum(1 for i in order[:K] if cases[i]["L3plus_pool"])
        return int(hits), int(K)

    posthoc: dict[str, Any] = {
        "note": (
            "post-hoc exploratory robustness decomposition; not in frozen "
            "pre-specified score list, no tuning"
        ),
        "per_dataset": {},
    }
    tot = {
        "margin_fixed": [0, 0],
        "vote_sel": [0, 0],
        "nonfallback_flag_only": [0, 0],
        "nonfallback_then_margin": [0, 0],
        "nonfallback_then_vote_sel": [0, 0],
    }
    for name in names:
        d = next(x for x in ds_ok if x["dataset"] == name)
        cases = d["cases"]
        K = int(math.ceil(0.25 * len(cases)))
        hm, _ = eval_key(
            cases, lambda c: (float(c["margin_before"]) if c["issued"] else -1e18)
        )
        hv, _ = eval_key(
            cases, lambda c: (float(c["vote_sel"]) if c["issued"] else -1e18)
        )
        hn, _ = eval_key(
            cases, lambda c: (
                (0.0 if c.get("fallback_used") else 1.0)
                if c["issued"] else -1.0
            )
        )
        hnm, _ = eval_key(
            cases, lambda c: (
                (0.0 if c.get("fallback_used") else 1.0) * 1000.0
                + float(c["margin_before"])
                if c["issued"] else -1e18
            )
        )
        hnv, _ = eval_key(
            cases, lambda c: (
                (0.0 if c.get("fallback_used") else 1.0) * 1000.0
                + float(c["vote_sel"]) if c["issued"] else -1e18
            )
        )
        nf_issued = [
            c for c in cases
            if c["issued"] and not c.get("fallback_used")
        ]
        auc_nf_vsel = auc_score(
            [float(c["vote_sel"]) for c in nf_issued],
            [bool(c["L3plus_pool"]) for c in nf_issued],
        )
        auc_nf_margin = auc_score(
            [float(c["margin_before"]) for c in nf_issued],
            [bool(c["L3plus_pool"]) for c in nf_issued],
        )
        posthoc["per_dataset"][name] = {
            "K": K,
            "margin_fixed_hits": hm,
            "vote_sel_hits": hv,
            "nonfallback_flag_only_hits": hn,
            "nonfallback_then_margin_hits": hnm,
            "nonfallback_then_vote_sel_hits": hnv,
            "n_issued_nonfallback": len(nf_issued),
            "auc_vote_sel_within_nonfallback_issued": auc_nf_vsel,
            "auc_margin_within_nonfallback_issued": auc_nf_margin,
        }
        for k, v in zip(tot, (hm, hv, hn, hnm, hnv)):
            tot[k][0] += v
            tot[k][1] += K
    posthoc["micro"] = {
        k: {
            "hits": int(v[0]),
            "K": int(v[1]),
            "precision": float(v[0] / v[1]) if v[1] else None,
        } for k, v in tot.items()
    }
    # Pooled AUC among issued non-fallback only.
    nf_rows = []
    for name in names:
        d = next(x for x in ds_ok if x["dataset"] == name)
        for c in d["cases"]:
            if c["issued"] and not c.get("fallback_used"):
                nf_rows.append(c)
    posthoc["pooled_auc_within_nonfallback_issued"] = {
        "n": len(nf_rows),
        "vote_sel": auc_score(
            [float(c["vote_sel"]) for c in nf_rows],
            [bool(c["L3plus_pool"]) for c in nf_rows],
        ),
        "margin": auc_score(
            [float(c["margin_before"]) for c in nf_rows],
            [bool(c["L3plus_pool"]) for c in nf_rows],
        ),
        "vote_pool_mean": auc_score(
            [float(c["vote_pool_mean"]) for c in nf_rows],
            [bool(c["L3plus_pool"]) for c in nf_rows],
        ),
        "n_vote_ge4": auc_score(
            [float(c["n_vote_ge4"]) for c in nf_rows],
            [bool(c["L3plus_pool"]) for c in nf_rows],
        ),
    }
    # Dataset-level bootstrap of macro precision difference vote_sel - margin.
    rng = np.random.default_rng(20261227)
    diffs = np.asarray([
        per_dataset[n]["scores"]["vote_sel"]["precision_hits_over_K"]
        - per_dataset[n]["scores"]["margin_fixed"]["precision_hits_over_K"]
        for n in names
    ])
    boot = [
        float(rng.choice(
            diffs, size=len(diffs), replace=True
        ).mean())
        for _ in range(10000)
    ]
    posthoc["dataset_bootstrap_macro_diff_vote_sel_minus_margin"] = {
        "observed_mean_diff": float(diffs.mean()),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "n_datasets": len(names),
        "resamples": 10000,
        "seed": 20261227,
        "n_datasets_improved": int(sum(1 for x in diffs if x > 0)),
        "n_datasets_tied": int(sum(1 for x in diffs if x == 0)),
        "n_datasets_degraded": int(sum(1 for x in diffs if x < 0)),
    }
    diag["posthoc_robustness"] = posthoc

    analysis = {
        "status": "EXPLORATORY_TRAIN_VAL_ONLY_NOT_CONFIRMATORY",
        "report": report_path.name,
        "dataset_names": names,
        "scores": SCORES,
        "margin_policy_matches_arch4": not margin_mismatches,
        "margin_policy_mismatches": margin_mismatches,
        "per_dataset": per_dataset,
        "macro_micro": macro,
        "references": references,
        "availability_audit": avail,
        "diagnostics": diag,
    }
    out = HERE / ("analysis_subset.json" if report_path.name == "report_subset.json" else "analysis.json")
    out.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": out.name,
        "margin_matches_arch4": analysis["margin_policy_matches_arch4"],
        "macro": {
            s: {
                "prec_macro_mean": macro[s]["precision_macro"]["mean"],
                "prec_micro": macro[s]["precision_micro"],
                "allK_ds": macro[s]["all_K_issued_datasets"],
            } for s in SCORES
        },
        "refs": references,
        "avail": {k: avail[k] for k in (
            "issued_total", "issued_wvs_available", "unissued_total",
            "unissued_wvs_available", "unissued_after_working_search",
            "unissued_by_failure_reason", "unissued_after_search_by_reason",
        )},
        "diagnostics": {
            k: diag[k] for k in (
                "spearman_vote_sel_flip_count",
                "spearman_vote_pool_mean_flip_count",
                "spearman_vote_sel_margin",
                "auc_pooled_issued",
                "delta_auc_pooled_vs_margin",
                "kill_flag_spearman_vote_sel_flip_count_gt_0.90",
            )
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
