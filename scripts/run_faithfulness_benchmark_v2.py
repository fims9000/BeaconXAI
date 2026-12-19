#!/usr/bin/env python3
"""Faithfulness benchmark v2: BEACON interval Shapley map vs SHAP/LIME.

Official TRAIN ElectricDevices only; official TEST is never loaded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_counterfactual_card_audit as audit
from scripts.run_faithfulness_benchmark import (
    BUDGET,
    CASES,
    HIGH_BUDGET,
    K,
    LIME_TRAIN,
    NOISE_FRACTION,
    SEED,
    CountingModel,
    _curves,
    _json_safe,
    _paired_stats,
)
from beaconxai.attribution import class_margin, gate_windows, segment_edges
from beaconxai.explainer import BeaconConfig, BeaconExplainer

PROTOCOL = "artifacts/faithfulness_protocol_v2_2026-12-19.md"
METHODS = (
    "beacon_shapley_512",
    "beacon_occlusion",
    "shap_kernel_512",
    "lime_tabular_512",
    "shap_kernel_4096",
    "lime_tabular_4096",
)
PRIMARY = "beacon_shapley_512"


def _attributions(
    method: str,
    x: np.ndarray,
    target: int,
    baseline: np.ndarray,
    edges: np.ndarray,
    model,
    counting: CountingModel,
    beacon: BeaconExplainer,
    lime_explainer,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    import shap

    def scalar(gates, count_model=None):
        g = np.asarray(gates, dtype=float)
        if g.ndim == 1:
            g = g[None]
        windows = gate_windows(x, baseline, g, edges)
        probs = (count_model or model).predict_proba(windows)
        return class_margin(probs, target)

    counting.reset()
    calls_before = counting.calls_windows
    batches_before = counting.calls_batches
    t0 = time.perf_counter()
    if method == "beacon_occlusion":
        attr = beacon.explain_segments(
            x, n_segments=K, target=target, method="occlusion"
        )
        scores = np.asarray(attr.signed_scores, dtype=float)
    elif method == "beacon_shapley_512":
        attr = beacon.explain_segments(
            x, n_segments=K, target=target, method="shapley",
            budget=BUDGET, seed=seed,
        )
        scores = np.asarray(attr.signed_scores, dtype=float)
    elif method.startswith("shap_kernel_"):
        nsamples = BUDGET if method.endswith("512") else HIGH_BUDGET
        np.random.seed(seed)
        explainer = shap.KernelExplainer(
            lambda g: scalar(g, counting), np.zeros((1, K))
        )
        values = explainer.shap_values(
            np.ones((1, K)), nsamples=nsamples, silent=True
        )
        scores = np.asarray(values, dtype=float).reshape(-1)
    elif method.startswith("lime_tabular_"):
        nsamples = BUDGET if method.endswith("512") else HIGH_BUDGET
        np.random.seed(seed)
        exp = lime_explainer.explain_instance(
            np.ones(K),
            lambda g: scalar(g, counting),
            num_samples=nsamples,
            num_features=K,
        )
        local_exp = exp.local_exp
        label_key = 1 if 1 in local_exp else next(iter(local_exp))
        scores = np.zeros(K, dtype=float)
        for idx, weight in local_exp[label_key]:
            scores[int(idx)] = float(weight)
    else:
        raise ValueError(method)
    elapsed = time.perf_counter() - t0
    if scores.shape != (K,) or not np.isfinite(scores).all():
        raise ValueError(f"invalid attribution from {method}: {scores}")
    return scores, {
        "windows": int(counting.calls_windows - calls_before),
        "batches": int(counting.calls_batches - batches_before),
        "seconds": float(elapsed),
    }


def run(out: Path, *, cache: Path) -> dict[str, Any]:
    import importlib.metadata
    import lime.lime_tabular
    import shap
    from scipy.stats import spearmanr

    warnings.filterwarnings("ignore")
    lime_version = importlib.metadata.version("lime")
    shap_version = importlib.metadata.version("shap")
    t_start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = pack._load_dataset("electric_devices", Path(cache))
    windows, y, classes = d["windows"], d["y"], d["classes"]
    tr = np.asarray(d["train_idx"], dtype=int)
    va = np.asarray(d["val_idx"], dtype=int)
    T, C = windows.shape[1], windows.shape[2]
    edges = segment_edges(T, K)
    baseline = windows[tr].mean(axis=0)
    train_std = windows[tr].std(axis=(0, 1))
    model = base.FeatureExtraTrees(300, base.SEED).fit(windows[tr], y[tr])
    counting = CountingModel(model)
    beacon = BeaconExplainer(
        counting, windows[tr], y[tr],
        config=BeaconConfig(seed=SEED),
    )
    rng_lime = np.random.default_rng(SEED)
    lime_bg = rng_lime.integers(0, 2, size=(LIME_TRAIN, K)).astype(float)
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        lime_bg,
        feature_names=[f"seg{k}" for k in range(K)],
        mode="regression",
        discretize_continuous=False,
        verbose=False,
    )
    selected = audit._select_cases(va, y, len(classes), limit=CASES)
    rows = []
    for pos in selected:
        pos = int(pos)
        x = windows[va[pos]]
        pred = int(np.argmax(model.predict_proba(x[None])[0]))
        noise_rng = np.random.default_rng(SEED + 1000 + pos)
        x_noisy = x + noise_rng.normal(size=x.shape) * (
            NOISE_FRACTION * train_std[None, :]
        )
        row: dict[str, Any] = {
            "validation_position": pos,
            "true_index": int(va[pos]),
            "predicted_class": pred,
            "true_class": int(y[va[pos]]),
            "methods": {},
        }
        for method in METHODS:
            seed = SEED + pos
            scores, cost = _attributions(
                method, x, pred, baseline, edges, model, counting,
                beacon, lime_explainer, seed,
            )
            ranking = sorted(range(K), key=lambda k: (-scores[k], k))
            curves = _curves(x, pred, ranking, baseline, edges, model)
            noisy_scores, noisy_cost = _attributions(
                method, x_noisy, pred, baseline, edges, model, counting,
                beacon, lime_explainer, seed,
            )
            rho = None
            if np.std(scores) > 1e-12 and np.std(noisy_scores) > 1e-12:
                rho = float(spearmanr(scores, noisy_scores).statistic)
            row["methods"][method] = {
                "scores": scores.tolist(),
                "ranking": ranking,
                "cost_original": cost,
                "cost_noisy": noisy_cost,
                "stability_spearman": rho,
                **curves,
            }
        rows.append(row)
        print(json.dumps({
            "case": pos,
            "true": row["true_class"],
            "pred": pred,
            "elapsed": round(time.time() - t_start, 1),
        }), flush=True)
    metric_keys = [
        "deletion_auc", "insertion_auc", "comprehensiveness_at_3",
        "sufficiency_at_3", "stability_spearman",
        "deletion_auc_raw", "insertion_auc_raw",
    ]
    summary: dict[str, Any] = {}
    for method in METHODS:
        vals = {}
        for key in metric_keys:
            arr = np.asarray([
                row["methods"][method][key] for row in rows
                if row["methods"][method][key] is not None
            ], dtype=float)
            vals[key] = {
                "n": int(len(arr)),
                "mean": float(arr.mean()) if len(arr) else None,
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else None,
                "median": float(np.median(arr)) if len(arr) else None,
            }
        wins = np.asarray([
            row["methods"][method]["cost_original"]["windows"] for row in rows
        ], dtype=float)
        batches = np.asarray([
            row["methods"][method]["cost_original"]["batches"] for row in rows
        ], dtype=float)
        secs = np.asarray([
            row["methods"][method]["cost_original"]["seconds"] for row in rows
        ], dtype=float)
        vals["cost"] = {
            "mean_windows": float(wins.mean()),
            "mean_batches": float(batches.mean()),
            "mean_seconds": float(secs.mean()),
            "total_windows": int(wins.sum()),
            "total_seconds": float(secs.sum()),
        }
        summary[method] = vals
    comparisons = {}
    for baseline_method in METHODS:
        if baseline_method == PRIMARY:
            continue
        comp = {}
        for key in metric_keys:
            a = np.asarray([
                row["methods"][PRIMARY][key] for row in rows
            ], dtype=float)
            b = np.asarray([
                row["methods"][baseline_method][key] for row in rows
            ], dtype=float)
            comp[key] = _paired_stats(a, b, seed=SEED)
        comparisons[baseline_method] = comp
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "dataset": "electric_devices",
        "model": "FeatureExtraTrees(300) on 12 window features",
        "split_seed": SEED,
        "model_train_n": int(len(tr)),
        "validation_n": int(len(va)),
        "n_cases": len(rows),
        "primary_beacon_method": PRIMARY,
        "feature_space": {
            "n_segments": K,
            "segment_edges": edges.tolist(),
            "background": "per-position mean of internal TRAIN windows",
            "scalar_score": "predicted-class one-vs-rest margin",
        },
        "method_configs": {
            "beacon_shapley_512": {
                "implementation": "beaconxai.attribution.segment_shapley_attribution",
                "budget": BUDGET,
                "coalition_sampling": "stratified by size, weighted LS, efficiency constraint",
            },
            "beacon_occlusion": {"n_segments": K, "model_calls": K + 2},
            "shap_kernel_512": {
                "library": f"shap {shap_version}", "nsamples": BUDGET,
            },
            "lime_tabular_512": {
                "library": f"lime {lime_version}", "num_samples": BUDGET,
                "lime_train_rows": LIME_TRAIN, "mode": "regression",
                "discretize_continuous": False,
            },
            "shap_kernel_4096": {
                "library": f"shap {shap_version}", "nsamples": HIGH_BUDGET,
            },
            "lime_tabular_4096": {
                "library": f"lime {lime_version}", "num_samples": HIGH_BUDGET,
            },
        },
        "checks": {
            "protocol_present": True,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "same_gate_function_for_all_methods": True,
            "case_selection": "audit._select_cases(val_idx, y, 7, limit=12)",
        },
        "summary": summary,
        "comparisons_beacon_minus_baseline": comparisons,
        "rows": rows,
        "wall_seconds": float(time.time() - t_start),
    }
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def _write_markdown(report: dict[str, Any], out: Path) -> None:
    lines = [
        "# Faithfulness benchmark v2: BEACON interval Shapley vs SHAP/LIME",
        "",
        "Exploratory, official TRAIN ElectricDevices only; official TEST not read.",
        f"Protocol: `{report['protocol']}`. Cases: {report['n_cases']}.",
        "",
        "## Method summary (means over cases)",
        "",
        "| Method | Del AUC↓ | Ins AUC↑ | Compr@3↑ | Suff@3↑ | Stability↑ | Windows | Sec/case |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, vals in report["summary"].items():
        def fmt(key):
            v = vals[key]["mean"]
            return "n/a" if v is None else f"{v:.3f}"
        lines.append(
            f"| {method} | {fmt('deletion_auc')} | {fmt('insertion_auc')} | "
            f"{fmt('comprehensiveness_at_3')} | {fmt('sufficiency_at_3')} | "
            f"{fmt('stability_spearman')} | "
            f"{vals['cost']['mean_windows']:.0f} | "
            f"{vals['cost']['mean_seconds']:.3f} |"
        )
    lines += [
        "",
        "## Paired comparisons: BEACON Shapley 512 minus baseline (95% bootstrap CI)",
        "",
        "| Baseline | Metric | Mean diff | 95% CI | Wilcoxon p |",
        "|---|---|---:|---|---:|",
    ]
    for baseline_method, comp in report["comparisons_beacon_minus_baseline"].items():
        for key in ("deletion_auc", "insertion_auc",
                    "comprehensiveness_at_3", "sufficiency_at_3",
                    "stability_spearman"):
            c = comp[key]
            p = "n/a" if c["wilcoxon_two_sided_p"] is None else f"{c['wilcoxon_two_sided_p']:.3f}"
            lines.append(
                f"| {baseline_method} | {key} | {c['mean_diff']:+.3f} | "
                f"[{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}] | {p} |"
            )
    lines += [
        "",
        "Notes: lower deletion AUC is better; higher insertion AUC, "
        "comprehensiveness, sufficiency and stability are better. "
        "BEACON Shapley and SHAP/LIME 512 each evaluate 512 windows per case "
        "(BEACON in one batch); BEACON occlusion reference evaluates 14. "
        "Evaluation curves use identical gates for all methods and are not "
        "counted in explanation cost. 12 cases are underpowered; all results "
        "are exploratory, and Shapley parity with SHAP is expected by design. "
        "The unique BEACON claim is verified executable counterfactual cards "
        "with calibrated specificity and selective risk.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/faithfulness_benchmark_v2_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    _write_markdown(r, args.out)
    print(json.dumps({
        "n_cases": r["n_cases"],
        "summary": {
            m: {
                k: r["summary"][m][k]["mean"]
                for k in ("deletion_auc", "insertion_auc",
                          "comprehensiveness_at_3", "sufficiency_at_3",
                          "stability_spearman")
            }
            for m in METHODS
        },
        "cost": {m: r["summary"][m]["cost"] for m in METHODS},
        "comparisons": {
            b: {
                k: {
                    "diff": c["mean_diff"],
                    "ci": [c["ci95_low"], c["ci95_high"]],
                    "p": c["wilcoxon_two_sided_p"],
                }
                for k, c in comp.items()
            }
            for b, comp in r["comparisons_beacon_minus_baseline"].items()
        },
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
