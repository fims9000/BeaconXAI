#!/usr/bin/env python3
"""Re-audit boundary local pools with stabilized 30-draw specificity controls."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from aeon.datasets import load_classification
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_card_audit_ablation as ab
from scripts.run_card_boundary_refinement import (
    _random_bin_masks,
    _random_interval_masks,
)
from scripts.run_card_proxy_ranking import _pick_donors_more
from scripts.run_model_ablation_electric import _donor_candidates_for_model

PROTOCOL = "artifacts/card_boundary_stabilized_protocol_2026-12-19.md"
N_DRAW = 30
TIME_BINS = 10


def _json_safe(v: Any) -> Any:
    return base._json_safe(v)


def _load_train(aeon_name: str, cache: Path) -> dict[str, Any]:
    if aeon_name == "ElectricDevices":
        d = pack._load_dataset("electric_devices", cache)
        return {
            "windows": d["windows"], "y": d["y"],
            "classes": d["classes"],
        }
    x_raw, y_raw = load_classification(
        name=aeon_name, split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    return {"windows": windows, "y": y, "classes": classes}


def _outcome(c: dict[str, Any], ep: str) -> str:
    if not c["transport_pass"]:
        return "transport_failed"
    if not c[f"specificity_{ep}"]:
        return "non_specific"
    if not c["minimal"]:
        return "not_minimal"
    if not c["seam_pass"]:
        return "seam_inadmissible"
    if not c["noise_stable"]:
        return "noise_unstable"
    if c[f"strong_except_delay_{ep}"]:
        return "strong_except_delay"
    return "other"


def _rank_key(c: dict[str, Any], mode: str) -> tuple:
    if mode == "bin":
        spec = int(c["specificity_ranking_bin30"])
    elif mode == "interval":
        spec = int(c["specificity_ranking_interval30"])
    elif mode == "dual":
        spec = int(
            c["specificity_ranking_bin30"]
            and c["specificity_ranking_interval30"]
        )
    else:
        raise ValueError(mode)
    return (
        spec,
        int(c["seam_working_pass"]),
        int(c["minimal"]),
        int(c["noise_ranking_both_flip"]),
        float(c["min_target_margin_working"]),
        -int(c["mask_size"]),
        -int(c["total_changed_samples"]),
    )


def _select(cands: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    orig_ff = [c for c in cands if c["is_original_first_fit"]]
    orig_rk = [c for c in cands if c["is_original_ranked"]]
    if not orig_ff or not orig_rk:
        raise RuntimeError("original mask missing")
    return {
        "original_first_fit": orig_ff[0],
        "original_ranked": orig_rk[0],
        "refined_first_fit": min(
            cands,
            key=lambda c: (
                c["mask_size"], c["total_changed_samples"],
                tuple(tuple(iv) for iv in c["intervals"]),
            ),
        ),
        "refined_ranked_bin30": max(
            cands, key=lambda c: _rank_key(c, "bin")
        ),
        "refined_ranked_interval30": max(
            cands, key=lambda c: _rank_key(c, "interval")
        ),
        "refined_ranked_dual30": max(
            cands, key=lambda c: _rank_key(c, "dual")
        ),
    }


def _summary_endpoint(
    records: list[dict[str, Any]],
    selected_maps: dict[tuple[int, int], dict[str, dict[str, Any]]],
    selector: str,
    ep: str,
) -> dict[str, Any]:
    transformed = []
    for r in records:
        key = (int(r["seed"]), int(r["validation_position"]))
        if not r.get("issued"):
            transformed.append({
                "seed": r["seed"],
                "validation_position": r["validation_position"],
                "issued": False,
                "status": r.get("status", "baseline_refusal"),
            })
            continue
        c = selected_maps[key][selector]
        sel = {
            "intervals": c["intervals"],
            "mask_size": c["mask_size"],
            "total_changed_samples": c["total_changed_samples"],
            "transport_pass": c["transport_pass"],
            "specificity_pass": c[f"specificity_{ep}"],
            "minimal": c["minimal"],
            "seam_pass": c["seam_pass"],
            "noise_stable": c["noise_stable"],
            "strong_except_delay": c[f"strong_except_delay_{ep}"],
            "strong_with_delay": c[f"strong_with_delay_{ep}"],
            "delay_pass_unchanged": c["delay_pass_unchanged"],
            "delay_pass_equivariant": c["delay_pass_equivariant"],
            "status": _outcome(c, ep),
            "issued": True,
        }
        transformed.append({
            "seed": r["seed"],
            "validation_position": r["validation_position"],
            "issued": True,
            selector: sel,
        })
    # Minimal local summary similar to boundary script.
    selected_recs = []
    for r in transformed:
        if not r["issued"]:
            selected_recs.append({
                "issued": False, "status": r["status"],
                "strong_except_delay": False, "strong_with_delay": False,
                "transport_pass": False, "specificity_pass": False,
                "minimal": False, "seam_pass": False,
                "noise_stable": False, "delay_pass_unchanged": False,
                "delay_pass_equivariant": False, "mask_size": 0,
                "total_changed_samples": 0,
            })
        else:
            selected_recs.append({**r[selector], "issued": True})
    issued = [r for r in selected_recs if r["issued"]]
    n = len(selected_recs)
    n_issued = len(issued)
    strong = sum(bool(r["strong_except_delay"]) for r in issued)
    strong_delay = sum(bool(r["strong_with_delay"]) for r in issued)
    return {
        "n_pairs": n,
        "n_issued": n_issued,
        "strong_except_delay_count": strong,
        "strong_except_delay_rate_all": strong / n if n else None,
        "strong_except_delay_rate_issued": (
            strong / n_issued if n_issued else None
        ),
        "strong_with_delay_count": strong_delay,
        "strong_with_delay_rate_all": strong_delay / n if n else None,
        "status_counts": dict(sorted(Counter(
            r["status"] for r in selected_recs
        ).items())),
        "transport_rate_issued": float(np.mean(
            [bool(r["transport_pass"]) for r in issued]
        )) if issued else None,
        "specificity_rate_issued": float(np.mean(
            [bool(r["specificity_pass"]) for r in issued]
        )) if issued else None,
        "minimal_rate_issued": float(np.mean(
            [bool(r["minimal"]) for r in issued]
        )) if issued else None,
        "seam_rate_issued": float(np.mean(
            [bool(r["seam_pass"]) for r in issued]
        )) if issued else None,
        "noise_rate_issued": float(np.mean(
            [bool(r["noise_stable"]) for r in issued]
        )) if issued else None,
        "delay_unchanged_rate_issued": float(np.mean(
            [bool(r["delay_pass_unchanged"]) for r in issued]
        )) if issued else None,
        "delay_equivariant_rate_issued": float(np.mean(
            [bool(r["delay_pass_equivariant"]) for r in issued]
        )) if issued else None,
        "mean_mask_size_issued": float(np.mean(
            [int(r["mask_size"]) for r in issued]
        )) if issued else None,
        "mean_total_changed_samples_issued": float(np.mean(
            [int(r["total_changed_samples"]) for r in issued]
        )) if issued else None,
        "strong_pairs": [
            [int(r["seed"]), int(r["validation_position"])]
            for r in records
            if r.get("issued") and r[selector]["strong_except_delay"]
        ] if False else [
            [int(tr["seed"]), int(tr["validation_position"])]
            for tr, sr in zip(transformed, selected_recs)
            if tr.get("issued") and sr["strong_except_delay"]
        ],
    }


def _paired(
    records: list[dict[str, Any]],
    selected_maps: dict[tuple[int, int], dict[str, dict[str, Any]]],
    base_sel: str,
    var_sel: str,
    ep: str,
    *,
    n_boot: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    field = f"strong_except_delay_{ep}"
    keys = [
        (int(r["seed"]), int(r["validation_position"]))
        for r in records
    ]
    issued = {
        (int(r["seed"]), int(r["validation_position"])): bool(r.get("issued"))
        for r in records
    }
    b = np.asarray([
        1.0 if (issued[k] and selected_maps[k][base_sel][field]) else 0.0
        for k in keys
    ])
    v = np.asarray([
        1.0 if (issued[k] and selected_maps[k][var_sel][field]) else 0.0
        for k in keys
    ])
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, len(keys), size=len(keys))
        boot[i] = float((v[idx] - b[idx]).mean() * 100.0)
    gained = []
    lost = []
    for k, bi, vi in zip(keys, b, v):
        if vi == 1 and bi == 0:
            gained.append([int(k[0]), int(k[1])])
        if vi == 0 and bi == 1:
            lost.append([int(k[0]), int(k[1])])
    return {
        "n_pairs": len(keys),
        "endpoint": ep,
        "base_selector": base_sel,
        "variant_selector": var_sel,
        "base_count": int(b.sum()),
        "variant_count": int(v.sum()),
        "gained": len(gained),
        "lost": len(lost),
        "gained_pairs": gained,
        "lost_pairs": lost,
        "delta_pp": float((v - b).mean() * 100.0),
        "ci95_low_pp": float(np.percentile(boot, 2.5)),
        "ci95_high_pp": float(np.percentile(boot, 97.5)),
    }


def run(
    report_path: Path,
    *,
    dataset_key: str,
    aeon_name: str,
    cache: Path,
    out_path: Path,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    source = json.loads(Path(report_path).read_text())
    protocol_path = ROOT / PROTOCOL
    protocol_sha = (
        hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if protocol_path.is_file() else None
    )
    data = _load_train(aeon_name, Path(cache))
    windows, y, classes = data["windows"], data["y"], data["classes"]
    edges = np.linspace(
        0, windows.shape[1], TIME_BINS + 1, dtype=int
    )
    records = source["records"]
    issued_recs = [r for r in records if r.get("issued")]
    selected_maps: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    candidate_reaudit: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for seed in sorted({int(r["seed"]) for r in records}):
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        model = base.FeatureExtraTrees(300, base.SEED).fit(
            windows[tr], y[tr]
        )
        candidates_by_class = _donor_candidates_for_model(
            model, windows, tr, y
        )
        val_probs = model.predict_proba(windows[va])
        val_pred = model.classes_[np.argmax(val_probs, axis=1)]
        for r in records:
            if int(r["seed"]) != seed or not r.get("issued"):
                continue
            vpos = int(r["validation_position"])
            if int(val_pred[vpos]) != int(r["predicted"]):
                raise RuntimeError("prediction reconstruction mismatch")
            x = windows[int(va[vpos])]
            target = int(r["target"])
            working = _pick_donors_more(
                x, windows, candidates_by_class[target], 4
            )[:2]
            if len(working) < 2:
                raise RuntimeError("not enough working donors")
            working_windows = [windows[i] for i in working]
            cands = [dict(c) for c in r["candidates"]]
            masks = [
                tuple(tuple(int(v) for v in iv) for iv in c["intervals"])
                for c in cands
            ]
            bin_final: dict[tuple, list[tuple]] = {}
            bin_rank: dict[tuple, list[tuple]] = {}
            int_final: dict[tuple, list[tuple]] = {}
            int_rank: dict[tuple, list[tuple]] = {}
            all_intervals: set[tuple[int, int]] = set()
            for m in masks:
                all_intervals.update(m)
                rng_f = np.random.default_rng(seed + vpos)
                rng_r = np.random.default_rng(seed + vpos + 7000)
                bf = _random_bin_masks(m, edges, rng_f, n_attempts=N_DRAW)
                br = _random_bin_masks(m, edges, rng_r, n_attempts=N_DRAW)
                rng_if = np.random.default_rng(seed + vpos)
                rng_ir = np.random.default_rng(seed + vpos + 7000)
                inf = _random_interval_masks(
                    m, windows.shape[1], rng_if, n_draw=N_DRAW
                )
                inr = _random_interval_masks(
                    m, windows.shape[1], rng_ir, n_draw=N_DRAW
                )
                bin_final[m] = bf
                bin_rank[m] = br
                int_final[m] = inf
                int_rank[m] = inr
                for rm in bf + br + inf + inr:
                    all_intervals.update(rm)
            intervals_sorted = sorted(all_intervals)
            comps = [
                SimpleNamespace(t0=a, t1=b, c0=0, c1=windows.shape[2])
                for a, b in intervals_sorted
            ]
            iv_idx = {iv: i for i, iv in enumerate(intervals_sorted)}

            def to_idx(m):
                return tuple(sorted(iv_idx[iv] for iv in m))

            for c, m in zip(cands, masks):
                if c["is_original_first_fit"] or c["is_original_ranked"]:
                    pred_check, _ = ab._batch_evals(
                        model, x, working_windows, comps,
                        [to_idx(m)], target,
                    )
                    if not bool(np.all(pred_check == target)):
                        raise RuntimeError(
                            "working donor reconstruction failed for "
                            f"seed={seed} vpos={vpos}"
                        )

            def eval_map(lists):
                unique = sorted({
                    rm for m in masks for rm in lists[m]
                })
                if not unique:
                    return {}
                idx_masks = [to_idx(rm) for rm in unique]
                pred, _ = ab._batch_evals(
                    model, x, working_windows, comps,
                    idx_masks, target,
                )
                both = np.all(pred == target, axis=1)
                return {
                    rm: bool(both[i]) for i, rm in enumerate(unique)
                }
            maps = {
                "bin_final": eval_map(bin_final),
                "bin_rank": eval_map(bin_rank),
                "int_final": eval_map(int_final),
                "int_rank": eval_map(int_rank),
            }
            for c, m in zip(cands, masks):
                wrong = bool(c["wrong_any"])
                spec_bin = (
                    (not wrong)
                    and not any(maps["bin_final"].get(rm, False) for rm in bin_final[m])
                )
                spec_int = (
                    (not wrong)
                    and not any(maps["int_final"].get(rm, False) for rm in int_final[m])
                )
                rank_bin = (
                    (not wrong)
                    and not any(maps["bin_rank"].get(rm, False) for rm in bin_rank[m])
                )
                rank_int = (
                    (not wrong)
                    and not any(maps["int_rank"].get(rm, False) for rm in int_rank[m])
                )
                c["specificity_bin30"] = bool(spec_bin)
                c["specificity_interval30"] = bool(spec_int)
                c["specificity_dual30"] = bool(spec_bin and spec_int)
                c["specificity_ranking_bin30"] = bool(rank_bin)
                c["specificity_ranking_interval30"] = bool(rank_int)

                def strong(spec):
                    return bool(
                        c["transport_pass"] and c["minimal"]
                        and spec and c["seam_pass"] and c["noise_stable"]
                    )
                for ep, spec in (
                    ("bin30", spec_bin),
                    ("interval30", spec_int),
                    ("dual30", spec_bin and spec_int),
                ):
                    se = strong(spec)
                    c[f"strong_except_delay_{ep}"] = se
                    c[f"strong_with_delay_{ep}"] = bool(
                        se and c["delay_pass_unchanged"]
                    )
            key = (seed, vpos)
            selected_maps[key] = _select(cands)
            candidate_reaudit[key] = cands
        print(json.dumps({
            "seed": seed,
            "elapsed": round(time.time() - t0, 1),
        }), flush=True)
    # Replace candidates in records with re-audited fields for artifact trace.
    for r in records:
        if r.get("issued"):
            key = (int(r["seed"]), int(r["validation_position"]))
            r["candidates_reaudit30"] = candidate_reaudit[key]
            r["selected_by_selector"] = {
                sel: {
                    **{k: c[k] for k in (
                        "intervals", "mask_size",
                        "total_changed_samples",
                        "specificity_bin30",
                        "specificity_interval30",
                        "specificity_dual30",
                        "strong_except_delay_bin30",
                        "strong_except_delay_interval30",
                        "strong_except_delay_dual30",
                        "strong_with_delay_bin30",
                        "strong_with_delay_interval30",
                        "strong_with_delay_dual30",
                        "delay_pass_unchanged",
                        "delay_pass_equivariant",
                    )},
                }
                for sel, c in selected_maps[key].items()
            }
    selectors = [
        "original_first_fit", "original_ranked", "refined_first_fit",
        "refined_ranked_bin30", "refined_ranked_interval30",
        "refined_ranked_dual30",
    ]
    endpoints = ("bin30", "interval30", "dual30")
    summaries = {
        ep: {
            sel: _summary_endpoint(
                records, selected_maps, sel, ep
            )
            for sel in selectors
        }
        for ep in endpoints
    }
    oracles = {}
    for ep in endpoints:
        pairs = []
        delay_pairs = []
        for r in issued_recs:
            key = (int(r["seed"]), int(r["validation_position"]))
            cands = candidate_reaudit[key]
            if any(c[f"strong_except_delay_{ep}"] for c in cands):
                pairs.append([key[0], key[1]])
            if any(c[f"strong_with_delay_{ep}"] for c in cands):
                delay_pairs.append([key[0], key[1]])
        oracles[ep] = {
            "strong_except_delay_count": len(pairs),
            "strong_except_delay_rate_all": len(pairs) / len(records),
            "strong_except_delay_rate_issued": (
                len(pairs) / len(issued_recs) if issued_recs else None
            ),
            "strong_pairs": pairs,
            "strong_with_delay_count": len(delay_pairs),
            "strong_with_delay_pairs": delay_pairs,
        }
    paired = {
        ep: {
            "refined_ranked_interval30_vs_original_ranked": _paired(
                records, selected_maps,
                "original_ranked", "refined_ranked_interval30", ep,
            ),
            "refined_ranked_bin30_vs_original_ranked": _paired(
                records, selected_maps,
                "original_ranked", "refined_ranked_bin30", ep,
            ),
            "refined_ranked_dual30_vs_original_ranked": _paired(
                records, selected_maps,
                "original_ranked", "refined_ranked_dual30", ep,
            ),
            "refined_first_fit_vs_original_first_fit": _paired(
                records, selected_maps,
                "original_first_fit", "refined_first_fit", ep,
            ),
        }
        for ep in endpoints
    }
    all_c = [c for cands in candidate_reaudit.values() for c in cands]
    tiers = {
        "total": len(all_c),
        "transport_pass": sum(bool(c["transport_pass"]) for c in all_c),
        "specificity_bin30": sum(
            bool(c["specificity_bin30"]) for c in all_c
        ),
        "specificity_interval30": sum(
            bool(c["specificity_interval30"]) for c in all_c
        ),
        "specificity_dual30": sum(
            bool(c["specificity_dual30"]) for c in all_c
        ),
        "minimal": sum(bool(c["minimal"]) for c in all_c),
        "seam_pass": sum(bool(c["seam_pass"]) for c in all_c),
        "noise_stable": sum(bool(c["noise_stable"]) for c in all_c),
        "strong_except_delay_bin30": sum(
            bool(c["strong_except_delay_bin30"]) for c in all_c
        ),
        "strong_except_delay_interval30": sum(
            bool(c["strong_except_delay_interval30"]) for c in all_c
        ),
        "strong_except_delay_dual30": sum(
            bool(c["strong_except_delay_dual30"]) for c in all_c
        ),
        "strong_with_delay_bin30": sum(
            bool(c["strong_with_delay_bin30"]) for c in all_c
        ),
        "strong_with_delay_interval30": sum(
            bool(c["strong_with_delay_interval30"]) for c in all_c
        ),
        "strong_with_delay_dual30": sum(
            bool(c["strong_with_delay_dual30"]) for c in all_c
        ),
    }
    report = {
        "status": "complete_exploratory_stabilized",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": dataset_key,
        "aeon_name": aeon_name,
        "source_report": str(report_path),
        "n_draw": N_DRAW,
        "n_pairs": len(records),
        "n_issued_baseline": len(issued_recs),
        "primary_endpoint": {
            "endpoint": "strong_interval30",
            "selector": "refined_ranked_interval30",
            "baseline_selector": "original_ranked",
            "comparison": paired["interval30"][
                "refined_ranked_interval30_vs_original_ranked"
            ],
        },
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "same_pairs_as_source_report": len(records) == len(source["records"]),
        },
        "selections_by_endpoint": summaries,
        "oracles_by_endpoint": oracles,
        "paired_by_endpoint": paired,
        "candidate_tiers_local": tiers,
        "records": records,
        "wall_seconds": float(time.time() - t0),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--aeon-name", required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    args = p.parse_args()
    r = run(
        args.report,
        dataset_key=args.dataset,
        aeon_name=args.aeon_name,
        cache=args.aeon_cache,
        out_path=args.out,
    )
    print(json.dumps({
        "dataset": r["dataset"],
        "checks": r["checks"],
        "primary_endpoint": r["primary_endpoint"],
        "selections_by_endpoint": {
            ep: {
                sel: {
                    "strong_ex": v["strong_except_delay_count"],
                    "strong_delay": v["strong_with_delay_count"],
                }
                for sel, v in vals.items()
            }
            for ep, vals in r["selections_by_endpoint"].items()
        },
        "oracles_by_endpoint": {
            ep: {
                "strong_ex": v["strong_except_delay_count"],
                "strong_delay": v["strong_with_delay_count"],
            }
            for ep, v in r["oracles_by_endpoint"].items()
        },
        "tiers": r["candidate_tiers_local"],
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
