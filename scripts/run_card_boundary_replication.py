#!/usr/bin/env python3
"""Internal split-seed replication of ElectricDevices boundary refinement."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.transition_card import train_adjacent_q99
from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_card_audit_ablation as ab
from scripts import run_counterfactual_card_audit as audit
from scripts.run_card_boundary_refinement import (
    _audit_local_pair,
    _mask_intervals_from_bins,
    _paired_compare,
    _summarize_selection,
)
from scripts.run_model_ablation_electric import _donor_candidates_for_model

PROTOCOL = "artifacts/card_boundary_replication_protocol_2026-12-19.md"
DATASET = "electric_devices"
SEEDS = (20261224, 20261225, 20261226, 20261227, 20261228)
CASES_PER_SPLIT = 12
TIME_BINS = 10
TAPER = 2


def _json_safe(v: Any) -> Any:
    return base._json_safe(v)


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
    d = pack._load_dataset(DATASET, Path(cache))
    windows, y = d["windows"], d["y"]
    classes = d["classes"]
    edges = np.linspace(0, windows.shape[1], TIME_BINS + 1, dtype=int)
    components = make_components(
        windows.shape[1:], TIME_BINS, group_mode="all_channels"
    )
    masks = base._all_masks()
    records: list[dict[str, Any]] = []
    original_reproduces = True
    for seed in SEEDS:
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        model = base.FeatureExtraTrees(300, base.SEED).fit(
            windows[tr], y[tr]
        )
        train_pred = model.predict(windows[tr])
        train_candidates: dict[int, np.ndarray] = {}
        for c in range(len(classes)):
            ids = tr[y[tr] == c]
            if len(ids) == 0:
                train_candidates[c] = np.zeros(0, dtype=int)
                continue
            correct_positions = [
                p for p in np.flatnonzero(y[tr] == c)
                if int(train_pred[p]) == c
            ]
            correct_ids = tr[correct_positions]
            train_candidates[c] = (
                correct_ids if len(correct_ids) >= 4 else ids
            )
        val_probs = model.predict_proba(windows[va])
        val_pred = model.classes_[np.argmax(val_probs, axis=1)]
        train_std = windows[tr].std(axis=(0, 1))
        train_min = windows[tr].min(axis=(0, 1))
        train_max = windows[tr].max(axis=(0, 1))
        q99 = train_adjacent_q99(windows[tr])
        selected = audit._select_cases(
            va, y, len(classes), limit=CASES_PER_SPLIT
        )
        for vpos in selected:
            probs = val_probs[vpos]
            pred = int(val_pred[vpos])
            order = [
                int(c) for c in np.argsort(-probs, kind="stable")
                if int(c) != pred
            ]
            if not order:
                continue
            target = order[0]
            base_rec = ab._audit_all_candidates(
                model=model, windows=windows, y=y, tr=tr, va=va,
                components=components, masks=masks,
                train_candidates_by_class=train_candidates,
                train_std=train_std, train_min=train_min,
                train_max=train_max, q99=q99,
                seed=seed, validation_position=int(vpos),
                pred=pred, target=target, probs_base=probs,
                classes=classes,
                rng=np.random.default_rng(seed + 700 + int(vpos)),
            )
            if not base_rec.get("issued"):
                records.append({
                    "seed": seed,
                    "validation_position": int(vpos),
                    "predicted": pred,
                    "target": target,
                    "issued": False,
                    "status": "baseline_refusal",
                    "baseline_reason": base_rec.get("reason"),
                    "n_local_masks": 0,
                    "n_candidates": 0,
                    "model_calls": int(base_rec.get("model_calls", 0)),
                })
                continue
            official_index = int(va[vpos])
            x = windows[official_index]
            working = [int(v) for v in base_rec["working_donors"]]
            heldout = [int(v) for v in base_rec["heldout_donors"]]
            working_windows = [windows[i] for i in working]
            heldout_windows = [windows[i] for i in heldout]
            wrong_groups = []
            for c in range(len(classes)):
                if c in {pred, target}:
                    continue
                w, _ = audit._pick_donors(
                    x, windows, train_candidates[c]
                )
                if len(w) >= 2:
                    wrong_groups.append([windows[i] for i in w[:2]])
            orig_ff = _mask_intervals_from_bins(
                base_rec["first_fit"]["mask_bins"], edges
            )
            orig_rk = _mask_intervals_from_bins(
                base_rec["ranked"]["mask_bins"], edges
            )
            rec = _audit_local_pair(
                model=model, x=x,
                working_windows=working_windows,
                heldout_windows=heldout_windows,
                wrong_groups=wrong_groups,
                train_std=train_std, train_min=train_min,
                train_max=train_max, q99=q99,
                seed=seed, validation_position=int(vpos),
                pred=pred, target=target, classes=classes,
                orig_ff_intervals=orig_ff,
                orig_rk_intervals=orig_rk,
                edges=edges,
            )
            if not rec.get("issued"):
                records.append(rec)
                continue
            # Verify local audit reproduces baseline gates for originals.
            for method in ("first_fit", "ranked"):
                sel = rec[f"original_{method}"]
                ref_sel = base_rec[method]
                for field in (
                    "transport_pass", "specificity_pass", "minimal",
                    "seam_pass", "noise_stable", "strong_except_delay",
                    "strong_with_delay", "delay_pass_unchanged",
                    "delay_pass_equivariant",
                ):
                    if bool(sel[field]) != bool(ref_sel[field]):
                        original_reproduces = False
            rec["baseline_n_candidates"] = int(base_rec["n_candidates"])
            rec["baseline_all175_oracle_except_delay"] = bool(
                base_rec["oracle_except_delay"]
            )
            rec["baseline_all175_oracle_with_delay"] = bool(
                base_rec["oracle_with_delay"]
            )
            records.append(rec)
        print(json.dumps({
            "seed": seed,
            "elapsed": round(time.time() - t0, 1),
            "n_pairs": sum(1 for r in records if r["seed"] == seed),
            "n_issued": sum(
                1 for r in records
                if r["seed"] == seed and r.get("issued")
            ),
        }), flush=True)
    if not original_reproduces:
        raise RuntimeError(
            "local audit did not reproduce baseline gates for originals"
        )
    methods = [
        "original_first_fit", "original_ranked",
        "refined_first_fit", "refined_ranked",
    ]
    selections = {
        m: _summarize_selection(records, m) for m in methods
    }
    issued_recs = [r for r in records if r.get("issued")]
    oracle_ex = [r for r in issued_recs if r.get("oracle_except_delay")]
    oracle_delay = [r for r in issued_recs if r.get("oracle_with_delay")]
    selections["local_oracle_except_delay"] = {
        "n_pairs": len(records),
        "n_issued": len(issued_recs),
        "strong_except_delay_count": len(oracle_ex),
        "strong_except_delay_rate_all": len(oracle_ex) / len(records),
        "strong_except_delay_rate_issued": (
            len(oracle_ex) / len(issued_recs) if issued_recs else None
        ),
        "strong_pairs": [
            [int(r["seed"]), int(r["validation_position"])]
            for r in oracle_ex
        ],
    }
    selections["local_oracle_with_delay"] = {
        "n_pairs": len(records),
        "n_issued": len(issued_recs),
        "strong_with_delay_count": len(oracle_delay),
        "strong_with_delay_rate_all": len(oracle_delay) / len(records),
        "strong_pairs": [
            [int(r["seed"]), int(r["validation_position"])]
            for r in oracle_delay
        ],
    }
    base_oracle_ex = [
        r for r in issued_recs
        if r.get("baseline_all175_oracle_except_delay")
    ]
    base_oracle_delay = [
        r for r in issued_recs
        if r.get("baseline_all175_oracle_with_delay")
    ]
    selections["baseline_all175_oracle_except_delay"] = {
        "n_pairs": len(records),
        "n_issued": len(issued_recs),
        "strong_except_delay_count": len(base_oracle_ex),
        "strong_except_delay_rate_all": (
            len(base_oracle_ex) / len(records)
        ),
        "strong_pairs": [
            [int(r["seed"]), int(r["validation_position"])]
            for r in base_oracle_ex
        ],
    }
    selections["baseline_all175_oracle_with_delay"] = {
        "n_pairs": len(records),
        "n_issued": len(issued_recs),
        "strong_with_delay_count": len(base_oracle_delay),
        "strong_with_delay_rate_all": (
            len(base_oracle_delay) / len(records)
        ),
        "strong_pairs": [
            [int(r["seed"]), int(r["validation_position"])]
            for r in base_oracle_delay
        ],
    }
    all_candidates = [
        c for r in issued_recs for c in r.get("candidates", [])
    ]
    candidate_tiers = {
        "total": len(all_candidates),
        "transport_pass": sum(
            1 for c in all_candidates if c["transport_pass"]
        ),
        "specificity_pass": sum(
            1 for c in all_candidates if c["specificity_pass"]
        ),
        "minimal": sum(1 for c in all_candidates if c["minimal"]),
        "seam_pass": sum(1 for c in all_candidates if c["seam_pass"]),
        "noise_stable": sum(
            1 for c in all_candidates if c["noise_stable"]
        ),
        "strong_except_delay": sum(
            1 for c in all_candidates if c["strong_except_delay"]
        ),
        "strong_with_delay": sum(
            1 for c in all_candidates if c["strong_with_delay"]
        ),
    }
    paired = {
        "refined_first_fit_vs_original_first_fit": _paired_compare(
            records, "original_first_fit", "refined_first_fit"
        ),
        "refined_ranked_vs_original_ranked": _paired_compare(
            records, "original_ranked", "refined_ranked"
        ),
        "refined_first_fit_vs_refined_ranked": _paired_compare(
            records, "refined_first_fit", "refined_ranked"
        ),
    }
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": DATASET,
        "seeds": list(SEEDS),
        "n_pairs": len(records),
        "n_issued_baseline": len(issued_recs),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "original_masks_reproduce_baseline_gates": original_reproduces,
            "fresh_split_seeds": True,
        },
        "selections": selections,
        "candidate_tiers_local": candidate_tiers,
        "paired": paired,
        "records": records,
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
        default=Path("artifacts/card_boundary_replication_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "checks": r["checks"],
        "candidate_tiers_local": r["candidate_tiers_local"],
        "selections": {
            k: {
                "issued": v.get("n_issued"),
                "strong_ex": v.get("strong_except_delay_count"),
                "strong_delay": v.get("strong_with_delay_count"),
                "strong_pairs": v.get("strong_pairs"),
            }
            for k, v in r["selections"].items()
        },
        "paired": r["paired"],
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
