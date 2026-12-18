#!/usr/bin/env python3
"""Paired model ablation for ElectricDevices card audit (TRAIN only)."""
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
from aeon.classification.convolution_based import MiniRocketClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.rule_evidence_v2 import extract_catch22_features
from beaconxai.transition_card import train_adjacent_q99
from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_card_audit_ablation as ab
from scripts import run_counterfactual_card_audit as audit

PROTOCOL = "artifacts/card_audit_model_ablation_protocol_2026-12-18.md"
DATASET = "electric_devices"
MODELS = (
    "catch24_extra_trees",
    "catch24_extra_trees_unweighted",
    "minirocket",
)
REFERENCE_REPORT = Path(
    "artifacts/card_audit_ablation_2026_12_18/report.json"
)


class Catch24ExtraTrees:
    def __init__(
        self,
        n_estimators: int = 300,
        seed: int = base.SEED,
        class_weight: str | None = "balanced",
    ):
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators, max_features="sqrt",
            min_samples_leaf=1, class_weight=class_weight,
            random_state=seed, n_jobs=-1,
        )
        self.n_calls_windows = 0

    def _features(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        return extract_catch22_features(arr, include_mean_std=True)[0]

    def fit(self, windows: np.ndarray, y: np.ndarray):
        self.clf.fit(self._features(windows), y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        self.n_calls_windows += len(arr)
        return np.asarray(
            self.clf.predict_proba(self._features(arr)), dtype=np.float64
        )

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]


class MiniRocketModel:
    def __init__(self, seed: int = base.SEED):
        self.clf = MiniRocketClassifier(
            n_kernels=2000,
            max_dilations_per_kernel=32,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
        self.n_calls_windows = 0

    @staticmethod
    def _aeon_input(windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        return np.ascontiguousarray(arr.transpose(0, 2, 1))

    def fit(self, windows: np.ndarray, y: np.ndarray):
        self.clf.fit(self._aeon_input(windows), y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        self.n_calls_windows += len(arr)
        return np.asarray(
            self.clf.predict_proba(self._aeon_input(arr)), dtype=np.float64
        )

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]


def _make_model(name: str):
    if name == "catch24_extra_trees":
        return Catch24ExtraTrees(300, base.SEED, class_weight="balanced")
    if name == "catch24_extra_trees_unweighted":
        return Catch24ExtraTrees(300, base.SEED, class_weight=None)
    if name == "minirocket":
        return MiniRocketModel(base.SEED)
    raise ValueError(name)


def _donor_candidates_for_model(
    model, windows: np.ndarray, tr: np.ndarray, y: np.ndarray
) -> dict[int, np.ndarray]:
    train_pred = model.predict(windows[tr])
    candidates: dict[int, np.ndarray] = {}
    for c in range(len(np.unique(y))):
        ids = tr[y[tr] == c]
        if len(ids) == 0:
            candidates[c] = np.zeros(0, dtype=int)
            continue
        correct_positions = [
            p for p in np.flatnonzero(y[tr] == c)
            if int(train_pred[p]) == c
        ]
        correct_ids = tr[correct_positions]
        candidates[c] = (
            correct_ids if len(correct_ids) >= 4 else ids
        )
    return candidates


def _model_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    issued = [r for r in records if r.get("issued")]
    n = len(records)
    n_issued = len(issued)
    skipped = sum(
        1 for r in records
        if r.get("status") == "baseline_already_target"
    )
    # Status/funnel per selection method.
    selected = {}
    for method in ("first_fit", "ranked"):
        recs = []
        for r in records:
            if not r.get("issued") or r.get("status") == "baseline_already_target":
                recs.append({
                    **{k: v for k, v in r.items() if k != "candidates"},
                    "status": r.get("status", "refusal"),
                    "transport_pass": False,
                    "specificity_pass": False,
                    "minimal": False,
                    "seam_pass": False,
                    "noise_stable": False,
                    "delay_pass_unchanged": False,
                    "delay_pass_equivariant": False,
                    "delay_recomputed_pass": False,
                    "strong_except_delay": False,
                    "strong_with_delay": False,
                })
                continue
            sel = r[method]
            recs.append({
                **{k: v for k, v in r.items() if k != "candidates"},
                **sel,
                "delay_pass_equivariant": sel.get("delay_pass_equivariant", False),
                "delay_recomputed_pass": r.get("delay_recomputed_pass", False),
            })
        selected[method] = ab._summary_for_selection(recs)
    # Oracle summary.
    oracle_ex = [r for r in issued if r.get("oracle_except_delay")]
    oracle_delay = [r for r in issued if r.get("oracle_with_delay")]
    all_candidates = [
        c for r in issued for c in r.get("candidates", [])
    ]
    gate_oracle = {
        "any_transport": sum(
            1 for r in issued if any(c["transport_pass"] for c in r["candidates"])
        ),
        "any_specificity": sum(
            1 for r in issued if any(c["specificity_pass"] for c in r["candidates"])
        ),
        "any_seam": sum(
            1 for r in issued if any(c["seam_pass"] for c in r["candidates"])
        ),
        "any_noise": sum(
            1 for r in issued if any(c["noise_stable"] for c in r["candidates"])
        ),
        "any_strong_except_delay": sum(
            1 for r in issued
            if any(c["strong_except_delay"] for c in r["candidates"])
        ),
        "any_strong_with_delay": sum(
            1 for r in issued
            if any(c["strong_with_delay"] for c in r["candidates"])
        ),
        "n_issued": n_issued,
    }
    return {
        "n_pairs": n,
        "n_issued": n_issued,
        "baseline_already_target": skipped,
        "coverage": n_issued / n if n else None,
        "status_counts": dict(sorted(Counter(
            "issued" if r.get("issued") else str(r.get("status"))
            for r in records
        ).items())),
        "selections": {
            **selected,
            "oracle_except_delay": {
                "strong_except_delay_count": len(oracle_ex),
                "strong_except_delay_rate_all": len(oracle_ex) / n if n else None,
                "strong_except_delay_rate_issued": (
                    len(oracle_ex) / n_issued if n_issued else None
                ),
            },
            "oracle_with_delay": {
                "strong_with_delay_count": len(oracle_delay),
                "strong_with_delay_rate_all": len(oracle_delay) / n if n else None,
                "strong_with_delay_rate_issued": (
                    len(oracle_delay) / n_issued if n_issued else None
                ),
            },
        },
        "candidate_analysis": {
            "total_flip_candidates": len(all_candidates),
            "mean_flip_candidates_all_pairs": (
                len(all_candidates) / n if n else None
            ),
            "mean_flip_candidates_issued_pairs": (
                len(all_candidates) / n_issued if n_issued else None
            ),
            "candidate_tiers": {
                "transport_pass": sum(
                    1 for c in all_candidates if c["transport_pass"]
                ),
                "specificity_pass": sum(
                    1 for c in all_candidates if c["specificity_pass"]
                ),
                "minimal": sum(
                    1 for c in all_candidates if c["minimal"]
                ),
                "seam_pass": sum(
                    1 for c in all_candidates if c["seam_pass"]
                ),
                "noise_stable": sum(
                    1 for c in all_candidates if c["noise_stable"]
                ),
                "strong_except_delay": sum(
                    1 for c in all_candidates if c["strong_except_delay"]
                ),
                "strong_with_delay": sum(
                    1 for c in all_candidates if c["strong_with_delay"]
                ),
            },
            "gate_oracle_pairs": gate_oracle,
        },
    }


def _paired_bootstrap(
    records_ref: list[dict[str, Any]],
    records_new: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = base.SEED,
) -> dict[str, Any]:
    ref_by = {
        (int(r["seed"]), int(r["validation_position"])): r
        for r in records_ref
    }
    new_by = {
        (int(r["seed"]), int(r["validation_position"])): r
        for r in records_new
    }
    keys = sorted(set(ref_by) & set(new_by))
    metrics = {}
    rng = np.random.default_rng(seed)
    for name, fn in (
        ("issued", lambda r: bool(r.get("issued"))),
        ("strong_first_fit", lambda r: (
            bool(r.get("issued")) and bool(r.get("first_fit", {}).get("strong_except_delay"))
        )),
        ("strong_ranked", lambda r: (
            bool(r.get("issued")) and bool(r.get("ranked", {}).get("strong_except_delay"))
        )),
        ("strong_oracle", lambda r: (
            bool(r.get("issued")) and bool(r.get("oracle_except_delay"))
        )),
        ("strong_oracle_with_delay", lambda r: (
            bool(r.get("issued")) and bool(r.get("oracle_with_delay"))
        )),
    ):
        ref_vals = np.asarray([1.0 if fn(ref_by[k]) else 0.0 for k in keys])
        new_vals = np.asarray([1.0 if fn(new_by[k]) else 0.0 for k in keys])
        delta = float((new_vals - ref_vals).mean() * 100.0)
        boot = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            idx = rng.integers(0, len(keys), size=len(keys))
            boot[b] = float((new_vals[idx] - ref_vals[idx]).mean() * 100.0)
        metrics[name] = {
            "n_pairs": len(keys),
            "ref_rate": float(ref_vals.mean()),
            "new_rate": float(new_vals.mean()),
            "delta_pp": delta,
            "ci95_low_pp": float(np.percentile(boot, 2.5)),
            "ci95_high_pp": float(np.percentile(boot, 97.5)),
            "n_boot": int(n_boot),
        }
    return metrics


def run(
    out: Path,
    *,
    cache: Path,
    models: tuple[str, ...] = MODELS,
) -> dict[str, Any]:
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
    d = pack._load_dataset(DATASET, Path(cache))
    windows, y = d["windows"], d["y"]
    classes = d["classes"]
    components = make_components(
        windows.shape[1:], 10, group_mode="all_channels"
    )
    masks = base._all_masks()
    # Reconstruct reference splits, targets and donor IDs.
    ref_by_key = {
        (int(r["seed"]), int(r["validation_position"])): r
        for r in ref_records
    }
    pair_info: dict[int, dict[str, Any]] = {}
    pair_donors: dict[tuple[int, int], tuple[list[int], list[int]]] = {}
    reference_prediction_mismatches = 0
    for seed in sorted({int(r["seed"]) for r in ref_records}):
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        ref_model = base.FeatureExtraTrees(300, base.SEED).fit(
            windows[tr], y[tr]
        )
        ref_val_probs = ref_model.predict_proba(windows[va])
        ref_val_pred = ref_model.classes_[
            np.argmax(ref_val_probs, axis=1)
        ]
        ref_candidates = _donor_candidates_for_model(
            ref_model, windows, tr, y
        )
        for r in ref_records:
            if int(r["seed"]) != seed:
                continue
            vpos = int(r["validation_position"])
            if int(ref_val_pred[vpos]) != int(r["predicted"]):
                reference_prediction_mismatches += 1
            x = windows[int(r["official_train_index"])]
            target = int(r["target"])
            if r.get("issued"):
                working = [int(v) for v in r["working_donors"]]
                heldout = [int(v) for v in r["heldout_donors"]]
            else:
                working, heldout = audit._pick_donors(
                    x, windows, ref_candidates[target]
                )
            pair_info[id(r)] = {
                "tr": tr, "va": va, "x": x, "target": target,
                "working": working, "heldout": heldout,
                "ref_record_key": (seed, vpos),
            }
            pair_donors[(seed, vpos)] = (working, heldout)
    if reference_prediction_mismatches:
        raise RuntimeError(
            "reconstructed current12 predictions do not match reference: "
            f"{reference_prediction_mismatches} mismatches"
        )

    out_models: dict[str, Any] = {}
    model_records: dict[str, list[dict[str, Any]]] = {}
    for model_name in models:
        model_recs: list[dict[str, Any]] = []
        for seed in sorted({int(r["seed"]) for r in ref_records}):
            seed_records = [
                r for r in ref_records if int(r["seed"]) == seed
            ]
            # split from first pair info of this seed
            first_r = seed_records[0]
            info0 = pair_info[id(first_r)]
            tr, va = info0["tr"], info0["va"]
            model = _make_model(model_name).fit(windows[tr], y[tr])
            candidates = _donor_candidates_for_model(
                model, windows, tr, y
            )
            val_probs = model.predict_proba(windows[va])
            val_pred = model.classes_[np.argmax(val_probs, axis=1)]
            train_std = windows[tr].std(axis=(0, 1))
            train_min = windows[tr].min(axis=(0, 1))
            train_max = windows[tr].max(axis=(0, 1))
            q99 = train_adjacent_q99(windows[tr])
            for r in seed_records:
                info = pair_info[id(r)]
                vpos = int(r["validation_position"])
                official = int(r["official_train_index"])
                target = int(r["target"])
                x = windows[official]
                base_pred = int(val_pred[vpos])
                if base_pred == target:
                    model_recs.append({
                        "seed": seed, "dataset": DATASET,
                        "validation_position": vpos,
                        "official_train_index": official,
                        "predicted": base_pred, "target": target,
                        "true_label": int(y[official]),
                        "reference_predicted": int(r["predicted"]),
                        "baseline_already_target": True,
                        "issued": False,
                        "status": "baseline_already_target",
                        "n_candidates": 0,
                        "model_calls": 0,
                    })
                    continue
                rec = ab._audit_all_candidates(
                    model=model, windows=windows, y=y, tr=tr, va=va,
                    components=components, masks=masks,
                    train_candidates_by_class=candidates,
                    train_std=train_std, train_min=train_min,
                    train_max=train_max, q99=q99,
                    seed=seed, validation_position=vpos,
                    pred=base_pred, target=target,
                    probs_base=val_probs[vpos], classes=classes,
                    rng=np.random.default_rng(seed + vpos),
                    fixed_working=info["working"],
                    fixed_heldout=info["heldout"],
                )
                # Preserve paired request A_ref too for audit trace.
                rec["reference_predicted"] = int(r["predicted"])
                rec["baseline_already_target"] = False
                model_recs.append(rec)
            print(json.dumps({
                "model": model_name, "seed": seed,
                "n_pairs": sum(
                    1 for r in model_recs if int(r["seed"]) == seed
                ),
                "elapsed": round(time.time() - t0, 1),
            }, ensure_ascii=False), flush=True)
        model_records[model_name] = model_recs
        out_models[model_name] = {
            **_model_summary(model_recs),
            "paired_vs_current12": _paired_bootstrap(
                ref_records, model_recs
            ),
        }

    # Verify pairing invariants from generated records.
    expected_keys = set(ref_by_key)
    pair_ids_ok = True
    targets_ok = True
    donors_ok = True
    for model_name, recs in model_records.items():
        keys = {
            (int(r["seed"]), int(r["validation_position"]))
            for r in recs
        }
        if keys != expected_keys or len(recs) != len(ref_records):
            pair_ids_ok = False
        for r in recs:
            key = (int(r["seed"]), int(r["validation_position"]))
            ref_r = ref_by_key.get(key)
            if ref_r is None or int(r["target"]) != int(ref_r["target"]):
                targets_ok = False
                continue
            if r.get("issued"):
                expected_w, expected_h = pair_donors[key]
                if (
                    [int(v) for v in r["working_donors"]] != expected_w
                    or [int(v) for v in r["heldout_donors"]] != expected_h
                ):
                    donors_ok = False
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": DATASET,
        "models": list(models),
        "reference_report": str(REFERENCE_REPORT),
        "reference_summary": {
            k: reference[k] for k in
            ("n_pairs", "n_issued", "coverage", "selections",
             "candidate_analysis")
            if k in reference
        },
        "models_summary": out_models,
        "records": model_records,
        "wall_seconds": float(time.time() - t0),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "reference_reconstructed_predictions_match": (
                reference_prediction_mismatches == 0
            ),
            "same_pair_ids_as_reference": pair_ids_ok,
            "same_requested_targets_as_reference": targets_ok,
            "same_target_donor_ids_as_reference": donors_ok,
            "same_pair_ids_and_donor_ids_as_reference": bool(
                pair_ids_ok and targets_ok and donors_ok
            ),
        },
    }
    (out / "report.json").write_text(json.dumps(
        ab._json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/card_audit_model_ablation_2026_12_18"),
    )
    p.add_argument("--aeon-cache", type=Path,
                   default=Path("/tmp/opencode/aeon_cache"))
    p.add_argument("--models", nargs="*", default=list(MODELS),
                   choices=list(MODELS))
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache, models=tuple(args.models))
    print(json.dumps({
        "models": r["models"],
        "n_pairs": r["reference_summary"].get("n_pairs"),
        "summary": {
            name: {
                "issued": s["n_issued"],
                "skipped_already_target": s["baseline_already_target"],
                "first_fit_strong": s["selections"]["first_fit"]["strong_except_delay_count"],
                "ranked_strong": s["selections"]["ranked"]["strong_except_delay_count"],
                "oracle_except_delay": s["selections"]["oracle_except_delay"]["strong_except_delay_count"],
                "oracle_with_delay": s["selections"]["oracle_with_delay"]["strong_with_delay_count"],
                "paired": s["paired_vs_current12"],
            }
            for name, s in r["models_summary"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
