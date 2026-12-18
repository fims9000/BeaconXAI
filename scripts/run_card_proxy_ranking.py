#!/usr/bin/env python3
"""Evaluate extra TRAIN-donor transport proxies for ElectricDevices ranking."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.verified_counterfactual import splice
from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts.run_model_ablation_electric import _donor_candidates_for_model

PROTOCOL = "artifacts/card_proxy_ranking_protocol_2026-12-18.md"
DATASET = "electric_devices"
REFERENCE_REPORT = Path(
    "artifacts/card_audit_ablation_2026_12_18/report.json"
)
TAPER = 2
TIME_BINS = 10


def _json_safe(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _pick_donors_more(
    x: np.ndarray,
    windows: np.ndarray,
    candidates: np.ndarray,
    n: int,
) -> list[int]:
    if len(candidates) == 0:
        return []
    dist = np.mean(
        (windows[candidates] - x[None]) ** 2, axis=(1, 2)
    )
    order = np.argsort(dist, kind="stable")[:100]
    chosen = candidates[order]
    return [int(v) for v in chosen[:n]]


def _proxy_eval(
    model: base.FeatureExtraTrees,
    x: np.ndarray,
    donor_window: np.ndarray,
    components,
    masks: list[tuple[int, ...]],
    target: int,
) -> tuple[np.ndarray, np.ndarray]:
    edits = [
        splice(x, donor_window, components, list(m), taper=TAPER)
        for m in masks
    ]
    probs = model.predict_proba(np.stack(edits))
    pred = model.classes_[np.argmax(probs, axis=1)]
    other = probs.copy()
    other[:, int(target)] = -np.inf
    margins = probs[:, int(target)] - other.max(axis=1)
    return np.asarray(pred, dtype=int), np.asarray(margins, dtype=float)


def _candidate_rank_key(c: dict[str, Any]) -> tuple:
    return (
        int(c["specificity_ranking_pass"]),
        int(c["seam_working_pass"]),
        int(c["minimal"]),
        int(c["noise_ranking_both_flip"]),
        float(c["min_target_margin_working"]),
        -int(c["mask_size"]),
    )


def _selectors(c: dict[str, Any]) -> dict[str, tuple]:
    spec = int(c["specificity_ranking_pass"])
    seam = int(c["seam_working_pass"])
    minimal = int(c["minimal"])
    noise = int(c["noise_ranking_both_flip"])
    margin = float(c["min_target_margin_working"])
    size = -int(c["mask_size"])
    p1 = int(c["proxy1_transport_pass"])
    p2 = int(c["proxy2_transport_pass"])
    margin_p1 = float(c["min_target_margin_working_proxy1"])
    return {
        "baseline_ranked": _candidate_rank_key(c),
        "ranked_proxy1_after": (spec, seam, minimal, noise, p1, margin, size),
        "ranked_proxy1_first": (spec, p1, seam, minimal, noise, margin, size),
        "ranked_proxy1_margin": (
            spec, seam, minimal, noise, margin_p1, p1, size
        ),
        "ranked_proxy2_after": (spec, seam, minimal, noise, p2, margin, size),
        "ranked_proxy2_first": (spec, p2, seam, minimal, noise, margin, size),
    }


def _outcome(c: dict[str, Any] | None) -> str:
    if c is None:
        return "refusal_proxy_filter"
    if not c["transport_pass"]:
        return "transport_failed"
    if not c["specificity_pass"]:
        return "non_specific"
    if not c["minimal"]:
        return "not_minimal"
    if not c["seam_pass"]:
        return "seam_inadmissible"
    if not c["noise_stable"]:
        return "noise_unstable"
    if c["strong_except_delay"]:
        return "strong_except_delay"
    return "other"


def _summarize_selection(
    records: list[dict[str, Any]],
    selected_by_key: dict[tuple[int, int], dict[str, Any] | None],
) -> dict[str, Any]:
    n = len(records)
    selected_recs = []
    for r in records:
        key = (int(r["seed"]), int(r["validation_position"]))
        if not r.get("issued"):
            selected_recs.append({
                "issued": False,
                "status": "refusal",
                "strong_except_delay": False,
                "strong_with_delay": False,
                "transport_pass": False,
                "specificity_pass": False,
                "minimal": False,
                "seam_pass": False,
                "noise_stable": False,
                "delay_pass_unchanged": False,
            })
            continue
        c = selected_by_key.get(key)
        if c is None:
            selected_recs.append({
                "issued": False,
                "status": "refusal_proxy_filter",
                "strong_except_delay": False,
                "strong_with_delay": False,
                "transport_pass": False,
                "specificity_pass": False,
                "minimal": False,
                "seam_pass": False,
                "noise_stable": False,
                "delay_pass_unchanged": False,
            })
            continue
        selected_recs.append({
            **c,
            "issued": True,
            "status": _outcome(c),
        })
    issued = [r for r in selected_recs if r["issued"]]
    n_issued = len(issued)
    strong_ex = sum(bool(r["strong_except_delay"]) for r in issued)
    strong_delay = sum(bool(r["strong_with_delay"]) for r in issued)
    status_counts = dict(sorted(Counter(
        r["status"] for r in selected_recs
    ).items()))
    strong_pairs = []
    for r in records:
        key = (int(r["seed"]), int(r["validation_position"]))
        c = selected_by_key.get(key)
        if c is not None and bool(c["strong_except_delay"]):
            strong_pairs.append([int(r["seed"]), int(r["validation_position"])])
    return {
        "n_pairs": n,
        "n_selected": n_issued,
        "n_refusal_baseline": sum(
            1 for r in records if not r.get("issued")
        ),
        "n_refusal_proxy_filter": sum(
            1 for r in records
            if r.get("issued") and selected_by_key.get(
                (int(r["seed"]), int(r["validation_position"]))
            ) is None
        ),
        "strong_except_delay_count": strong_ex,
        "strong_except_delay_rate_all": strong_ex / n if n else None,
        "strong_except_delay_rate_selected": (
            strong_ex / n_issued if n_issued else None
        ),
        "strong_with_delay_count": strong_delay,
        "strong_with_delay_rate_all": strong_delay / n if n else None,
        "status_counts": status_counts,
        "transport_rate_selected": (
            float(np.mean([bool(r["transport_pass"]) for r in issued]))
            if issued else None
        ),
        "specificity_rate_selected": (
            float(np.mean([bool(r["specificity_pass"]) for r in issued]))
            if issued else None
        ),
        "minimal_rate_selected": (
            float(np.mean([bool(r["minimal"]) for r in issued]))
            if issued else None
        ),
        "seam_rate_selected": (
            float(np.mean([bool(r["seam_pass"]) for r in issued]))
            if issued else None
        ),
        "noise_rate_selected": (
            float(np.mean([bool(r["noise_stable"]) for r in issued]))
            if issued else None
        ),
        "mean_mask_size_selected": (
            float(np.mean([r["mask_size"] for r in issued]))
            if issued else None
        ),
        "strong_pairs": strong_pairs,
    }


def _paired_bootstrap(
    records: list[dict[str, Any]],
    selected: dict[str, dict[tuple[int, int], dict[str, Any] | None]],
    base_sel: str,
    var_sel: str,
    *,
    n_boot: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    keys = [
        (int(r["seed"]), int(r["validation_position"]))
        for r in records
    ]
    b = np.asarray([
        1.0 if (
            selected[base_sel].get(k) is not None
            and selected[base_sel][k]["strong_except_delay"]
        ) else 0.0
        for k in keys
    ])
    v = np.asarray([
        1.0 if (
            selected[var_sel].get(k) is not None
            and selected[var_sel][k]["strong_except_delay"]
        ) else 0.0
        for k in keys
    ])
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, len(keys), size=len(keys))
        boot[i] = float((v[idx] - b[idx]).mean() * 100.0)
    return {
        "n_pairs": len(keys),
        "base_count": int(b.sum()),
        "variant_count": int(v.sum()),
        "gained": int(((v == 1) & (b == 0)).sum()),
        "lost": int(((v == 0) & (b == 1)).sum()),
        "delta_pp": float((v - b).mean() * 100.0),
        "ci95_low_pp": float(np.percentile(boot, 2.5)),
        "ci95_high_pp": float(np.percentile(boot, 97.5)),
    }


def run(out: Path, *, cache: Path) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / PROTOCOL
    protocol_sha = (
        hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if protocol_path.is_file() else None
    )
    reference = json.loads((ROOT / REFERENCE_REPORT).read_text())
    ref_records = reference["records"]
    issued_ref = [r for r in ref_records if r.get("issued")]
    d = pack._load_dataset(DATASET, Path(cache))
    windows, y = d["windows"], d["y"]
    classes = d["classes"]
    components = make_components(
        windows.shape[1:], TIME_BINS, group_mode="all_channels"
    )

    ref_by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in ref_records:
        ref_by_seed.setdefault(int(r["seed"]), []).append(r)

    proxy_eval_calls = 0
    proxy_donors_distinct = True
    for seed in sorted(ref_by_seed):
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
        for r in ref_by_seed[seed]:
            vpos = int(r["validation_position"])
            off_idx = int(r["official_train_index"])
            x = windows[off_idx]
            target = int(r["target"])
            if int(val_pred[vpos]) != int(r["predicted"]):
                raise RuntimeError("reconstructed prediction mismatch")
            if not r.get("issued"):
                continue
            donor_ids = _pick_donors_more(
                x, windows, candidates_by_class[target], 6
            )
            if len(donor_ids) < 6:
                raise RuntimeError(
                    f"not enough target donors for seed={seed} vpos={vpos}: "
                    f"{len(donor_ids)}"
                )
            expected = (
                [int(v) for v in r["working_donors"]]
                + [int(v) for v in r["heldout_donors"]]
            )
            if donor_ids[:4] != expected:
                raise RuntimeError(
                    f"donor reconstruction mismatch seed={seed} vpos={vpos}"
                )
            all_ids = donor_ids + expected
            if len(set(all_ids)) != 6 or len(set(donor_ids[4:6])) != 2:
                proxy_donors_distinct = False
            r["proxy1_donor"] = donor_ids[4]
            r["proxy2_donor"] = donor_ids[5]
            cands = r["candidates"]
            masks = [tuple(int(v) for v in c["mask_bins"]) for c in cands]
            p1_pred, p1_marg = _proxy_eval(
                model, x, windows[donor_ids[4]], components, masks, target
            )
            p2_pred, p2_marg = _proxy_eval(
                model, x, windows[donor_ids[5]], components, masks, target
            )
            proxy_eval_calls += 2 * len(cands)
            for i, c in enumerate(cands):
                c["proxy1_transport_pass"] = bool(int(p1_pred[i]) == target)
                c["proxy1_target_margin"] = float(p1_marg[i])
                c["proxy2_transport_pass"] = bool(int(p2_pred[i]) == target)
                c["proxy2_target_margin"] = float(p2_marg[i])
                c["proxy2_both_pass"] = bool(
                    int(p1_pred[i]) == target and int(p2_pred[i]) == target
                )
                c["min_target_margin_working_proxy1"] = float(min(
                    float(c["min_target_margin_working"]),
                    float(p1_marg[i]),
                ))

    # Candidate-level proxy diagnostics.
    all_c = [
        c for r in issued_ref for c in r["candidates"]
    ]
    def contingency(proxy_key: str) -> dict[str, Any]:
        tp = sum(
            1 for c in all_c
            if bool(c[proxy_key]) and bool(c["transport_pass"])
        )
        fp = sum(
            1 for c in all_c
            if bool(c[proxy_key]) and not bool(c["transport_pass"])
        )
        fn = sum(
            1 for c in all_c
            if not bool(c[proxy_key]) and bool(c["transport_pass"])
        )
        tn = sum(
            1 for c in all_c
            if not bool(c[proxy_key]) and not bool(c["transport_pass"])
        )
        proxy_pass = tp + fp
        proxy_fail = fn + tn
        return {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "proxy_pass": proxy_pass,
            "proxy_pass_transport_rate": tp / proxy_pass if proxy_pass else None,
            "proxy_fail_transport_rate": fn / proxy_fail if proxy_fail else None,
            "strong_pass_proxy": sum(
                1 for c in all_c
                if c["strong_except_delay"] and bool(c[proxy_key])
            ),
            "n_strong": sum(1 for c in all_c if c["strong_except_delay"]),
        }
    proxy_diagnostics = {
        "proxy1": contingency("proxy1_transport_pass"),
        "proxy2_both": contingency("proxy2_both_pass"),
        "proxy_eval_windows": proxy_eval_calls,
        "mean_proxy_eval_windows_all_pairs": proxy_eval_calls / len(ref_records),
    }

    # Compute selectors per pair.
    selector_defs = [
        "baseline_first_fit",
        "baseline_ranked",
        "ranked_proxy1_after",
        "ranked_proxy1_first",
        "ranked_proxy1_margin",
        "ranked_proxy2_after",
        "ranked_proxy2_first",
        "filtered_proxy1_first_fit",
        "filtered_proxy1_ranked",
        "filtered_proxy2_first_fit",
        "filtered_proxy2_ranked",
    ]
    selected: dict[str, dict[tuple[int, int], dict[str, Any] | None]] = {
        name: {} for name in selector_defs
    }
    baseline_reproduces = True
    for r in ref_records:
        key = (int(r["seed"]), int(r["validation_position"]))
        if not r.get("issued"):
            for name in selector_defs:
                selected[name][key] = None
            continue
        cands = r["candidates"]
        # Verify baseline candidates are sorted by (size, lexicographic).
        sorted_masks = sorted(
            (tuple(int(v) for v in c["mask_bins"]) for c in cands),
            key=lambda m: (len(m), m),
        )
        if sorted_masks != [
            tuple(int(v) for v in c["mask_bins"]) for c in cands
        ]:
            baseline_reproduces = False
        first = cands[0]
        first_ref = r["first_fit"]["mask_bins"]
        if [int(v) for v in first["mask_bins"]] != first_ref:
            baseline_reproduces = False
        # Baseline ranked key.
        best_base = max(cands, key=_candidate_rank_key)
        if [int(v) for v in best_base["mask_bins"]] != [
            int(v) for v in r["ranked"]["mask_bins"]
        ]:
            baseline_reproduces = False
        selected["baseline_first_fit"][key] = first
        selected["baseline_ranked"][key] = best_base
        for name in (
            "ranked_proxy1_after", "ranked_proxy1_first",
            "ranked_proxy1_margin",
            "ranked_proxy2_after", "ranked_proxy2_first",
        ):
            selected[name][key] = max(
                cands, key=lambda c, n=name: _selectors(c)[n]
            )
        for pkey, prefix in (
            ("proxy1_transport_pass", "filtered_proxy1"),
            ("proxy2_both_pass", "filtered_proxy2"),
        ):
            pool = [c for c in cands if bool(c[pkey])]
            selected[f"{prefix}_first_fit"][key] = (
                pool[0] if pool else None
            )
            selected[f"{prefix}_ranked"][key] = (
                max(pool, key=_candidate_rank_key) if pool else None
            )
    if not baseline_reproduces:
        raise RuntimeError("baseline selector reproduction failed")

    pair_records = [
        {
            "seed": r["seed"],
            "validation_position": r["validation_position"],
            "issued": bool(r.get("issued")),
        }
        for r in ref_records
    ]
    selector_summary = {
        name: _summarize_selection(pair_records, selected[name])
        for name in selector_defs
    }
    oracles = {}
    for pkey, label in (
        (None, "oracle_baseline"),
        ("proxy1_transport_pass", "oracle_proxy1_filtered"),
        ("proxy2_both_pass", "oracle_proxy2_filtered"),
    ):
        pairs = []
        for r in ref_records:
            if not r.get("issued"):
                continue
            for c in r["candidates"]:
                if not c["strong_except_delay"]:
                    continue
                if pkey is None or bool(c[pkey]):
                    pairs.append([
                        int(r["seed"]), int(r["validation_position"])
                    ])
                    break
        oracles[label] = {
            "strong_except_delay_count": len(pairs),
            "strong_except_delay_rate_all": len(pairs) / len(ref_records),
            "strong_pairs": pairs,
        }
    paired = {
        name: _paired_bootstrap(
            ref_records, selected, "baseline_ranked", name
        )
        for name in selector_defs
        if name != "baseline_ranked"
    }
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": DATASET,
        "reference_report": str(REFERENCE_REPORT),
        "n_pairs": len(ref_records),
        "n_issued_reference": len(issued_ref),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "baseline_selectors_reproduce_reference": baseline_reproduces,
            "proxy_donors_distinct_from_working_and_heldout": (
                proxy_donors_distinct
            ),
        },
        "proxy_diagnostics": proxy_diagnostics,
        "selectors": selector_summary,
        "oracles": oracles,
        "paired_vs_baseline_ranked": paired,
        "proxy_donors": {
            f"{r['seed']}:{r['validation_position']}": {
                "proxy1": int(r["proxy1_donor"]),
                "proxy2": int(r["proxy2_donor"]),
                "working": [int(v) for v in r["working_donors"]],
                "heldout": [int(v) for v in r["heldout_donors"]],
            }
            for r in issued_ref
        },
        "wall_seconds": float(time.time() - t0),
    }
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/card_proxy_ranking_2026_12_18"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "checks": r["checks"],
        "proxy_diagnostics": r["proxy_diagnostics"],
        "selectors": {
            k: {
                "selected": v["n_selected"],
                "strong_ex": v["strong_except_delay_count"],
                "strong_delay": v["strong_with_delay_count"],
                "mean_mask_size": v["mean_mask_size_selected"],
            }
            for k, v in r["selectors"].items()
        },
        "oracles": r["oracles"],
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
