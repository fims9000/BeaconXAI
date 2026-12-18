#!/usr/bin/env python3
"""Calibrated-specificity BEACON card audit on ElectricDevices (TRAIN only)."""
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
from aeon.datasets import load_classification
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.rule_evidence_v4 import extract_multiscale_local_features
from beaconxai.transition_card import train_adjacent_q99
from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_counterfactual_card_audit as audit
from scripts.run_card_prototype_donor import _audit_pool
from scripts.run_model_ablation_electric import _donor_candidates_for_model

PROTOCOL = "artifacts/card_calibrated_specificity_protocol_2026-12-19.md"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
CASES_PER_SPLIT = 12
TIME_BINS = 10
N_DRAW = 100
THRESHOLD = 0.10


def _json_safe(v: Any) -> Any:
    return base._json_safe(v)


def _rate(c: dict[str, Any], key_flip: str, key_tested: str) -> float:
    n = int(c.get(key_tested, 0))
    if n <= 0:
        return 1.0
    return float(c.get(key_flip, 0)) / n


def _enrich(cands: list[dict[str, Any]]) -> None:
    for c in cands:
        wrong = bool(c["wrong_any"])
        r_final = _rate(c, "int_random_both_flip", "int_random_tested")
        r_rank = _rate(
            c, "int_ranking_both_flip", "int_ranking_tested"
        )
        c["random_flip_rate_interval"] = r_final
        c["random_ranking_flip_rate_interval"] = r_rank
        c["specificity_calibrated"] = bool(
            (not wrong) and r_final <= THRESHOLD
        )
        c["specificity_calibrated_ranking"] = bool(
            (not wrong) and r_rank <= THRESHOLD
        )
        c["specificity_zero100"] = bool(
            (not wrong) and int(c["int_random_both_flip"]) == 0
        )
        c["strong_calibrated"] = bool(
            c["transport_pass"] and c["minimal"]
            and c["seam_pass"] and c["noise_stable"]
            and c["specificity_calibrated"]
        )
        c["strong_calibrated_with_delay"] = bool(
            c["strong_calibrated"] and c["delay_pass_unchanged"]
        )
        c["strong_zero100"] = bool(
            c["transport_pass"] and c["minimal"]
            and c["seam_pass"] and c["noise_stable"]
            and c["specificity_zero100"]
        )


def _select_rank(cands: list[dict[str, Any]], mode: str):
    def key(c):
        if mode == "ranked_cal":
            spec = int(c["specificity_calibrated_ranking"])
            low_rate = -float(c["random_ranking_flip_rate_interval"])
        elif mode == "ranked_zero":
            spec = int(
                (not c["wrong_any"])
                and int(c["int_ranking_both_flip"]) == 0
            )
            low_rate = 0.0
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
            low_rate,
        )
    return max(cands, key=key)


def _summary(records, selector, strong_field="strong_calibrated"):
    spec_field = (
        "specificity_calibrated"
        if strong_field == "strong_calibrated"
        else "specificity_zero100"
        if strong_field == "strong_zero100"
        else "specificity_calibrated"
    )
    out = []
    strong_pairs = []
    delay_pairs = []
    for r in records:
        if not r.get("issued"):
            out.append({
                "issued": False, "status": "refusal",
                strong_field: False,
                "strong_with_delay": False,
                "transport_pass": False, "specificity_pass": False,
                "minimal": False, "seam_pass": False,
                "noise_stable": False, "delay_pass_unchanged": False,
            })
            continue
        cands = r["candidates"]
        if selector == "first_fit":
            c = cands[0]
        else:
            c = _select_rank(cands, selector)
        status = (
            "transport_failed" if not c["transport_pass"] else
            "non_specific" if not c[spec_field] else
            "not_minimal" if not c["minimal"] else
            "seam_inadmissible" if not c["seam_pass"] else
            "noise_unstable" if not c["noise_stable"] else
            "strong_except_delay" if c[strong_field] else "other"
        )
        out.append({
            **c,
            "issued": True,
            "specificity_pass": c[spec_field],
            strong_field: c[strong_field],
            "strong_with_delay": c[
                strong_field + "_with_delay"
            ] if strong_field + "_with_delay" in c else bool(
                c[strong_field] and c["delay_pass_unchanged"]
            ),
            "status": status,
        })
        if c[strong_field]:
            strong_pairs.append([
                int(r["seed"]), int(r["validation_position"])
            ])
        if (
            c[strong_field] and c["delay_pass_unchanged"]
        ):
            delay_pairs.append([
                int(r["seed"]), int(r["validation_position"])
            ])
    issued = [r for r in out if r["issued"]]
    n = len(out)
    n_issued = len(issued)
    strong = sum(bool(r[strong_field]) for r in issued)
    delay_strong = sum(bool(r["strong_with_delay"]) for r in issued)
    return {
        "n_pairs": n,
        "n_issued": n_issued,
        "coverage": n_issued / n if n else None,
        "strong_except_delay_count": strong,
        "strong_except_delay_rate_all": strong / n if n else None,
        "strong_except_delay_rate_issued": (
            strong / n_issued if n_issued else None
        ),
        "strong_with_delay_count": delay_strong,
        "status_counts": dict(sorted(Counter(
            r["status"] for r in out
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
        "strong_pairs": strong_pairs,
        "strong_with_delay_pairs": delay_pairs,
    }


def _paired(records, sel_a, sel_b, strong_field):
    field = strong_field

    def chosen(r, sel):
        if not r.get("issued"):
            return None
        if sel == "first_fit":
            return r["candidates"][0]
        return _select_rank(r["candidates"], sel)

    b = np.asarray([
        1.0 if (chosen(r, sel_a) and chosen(r, sel_a)[field]) else 0.0
        for r in records
    ])
    v = np.asarray([
        1.0 if (chosen(r, sel_b) and chosen(r, sel_b)[field]) else 0.0
        for r in records
    ])
    rng = np.random.default_rng(20261219)
    boot = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, len(records), size=len(records))
        boot[i] = float((v[idx] - b[idx]).mean() * 100.0)
    return {
        "n_pairs": len(records),
        "base_selection": sel_a,
        "variant_selection": sel_b,
        "base_count": int(b.sum()),
        "variant_count": int(v.sum()),
        "gained": int(((v == 1) & (b == 0)).sum()),
        "lost": int(((v == 0) & (b == 1)).sum()),
        "delta_pp": float((v - b).mean() * 100.0),
        "ci95_low_pp": float(np.percentile(boot, 2.5)),
        "ci95_high_pp": float(np.percentile(boot, 97.5)),
    }


class LocalMultiscaleExtraTrees:
    def __init__(self, n_estimators: int = 300, seed: int = base.SEED):
        from sklearn.ensemble import ExtraTreesClassifier
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators, max_features="sqrt",
            min_samples_leaf=1, class_weight="balanced",
            random_state=seed, n_jobs=-1,
        )
        self.n_calls_windows = 0

    def _features(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        return extract_multiscale_local_features(
            arr, segment_counts=(2, 4, 8), min_segment_length=8
        )[0]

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
            self.clf.predict_proba(self._features(arr)),
            dtype=np.float64,
        )

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[
            np.argmax(self.predict_proba(windows), axis=1)
        ]


class RawTimepointExtraTrees:
    def __init__(self, n_estimators: int = 300, seed: int = base.SEED):
        from sklearn.ensemble import ExtraTreesClassifier
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators, max_features="sqrt",
            min_samples_leaf=1, class_weight="balanced",
            random_state=seed, n_jobs=-1,
        )
        self.n_calls_windows = 0

    def _features(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        return arr.reshape(len(arr), -1)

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
            self.clf.predict_proba(self._features(arr)),
            dtype=np.float64,
        )

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[
            np.argmax(self.predict_proba(windows), axis=1)
        ]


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


def run(
    out: Path,
    *,
    cache: Path,
    aeon_name: str = "ElectricDevices",
    dataset_key: str = "electric_devices_main",
    protocol: str = PROTOCOL,
    seeds: tuple[int, ...] = SEEDS,
    model_kind: str = "current12_et",
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / protocol
    protocol_sha = (
        hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if protocol_path.is_file() else None
    )
    d = _load_train(aeon_name, Path(cache))
    windows, y, classes = d["windows"], d["y"], d["classes"]
    edges = np.linspace(
        0, windows.shape[1], TIME_BINS + 1, dtype=int
    )
    components = make_components(
        windows.shape[1:], TIME_BINS, group_mode="all_channels"
    )
    masks = base._all_masks()
    records = []
    for seed in seeds:
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        if model_kind == "local_multiscale_et":
            model = LocalMultiscaleExtraTrees(300, base.SEED).fit(
                windows[tr], y[tr]
            )
        elif model_kind == "raw_et":
            model = RawTimepointExtraTrees(300, base.SEED).fit(
                windows[tr], y[tr]
            )
        else:
            model = base.FeatureExtraTrees(300, base.SEED).fit(
                windows[tr], y[tr]
            )
        candidates_by_class = _donor_candidates_for_model(
            model, windows, tr, y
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
            x = windows[va[vpos]]
            working_ids, heldout_ids = audit._pick_donors(
                x, windows, candidates_by_class[target]
            )
            if len(working_ids) < 2 or len(heldout_ids) < 2:
                rec = {
                    "seed": seed,
                    "validation_position": int(vpos),
                    "predicted": pred,
                    "target": target,
                    "issued": False,
                    "reason": "insufficient_donors",
                    "n_candidates": 0,
                    "model_calls": 0,
                }
            else:
                working_windows = [
                    windows[i] for i in working_ids
                ]
                heldout_windows = [
                    windows[i] for i in heldout_ids
                ]
                wrong_groups = []
                for c in range(len(classes)):
                    if c in {pred, target}:
                        continue
                    w, _ = audit._pick_donors(
                        x, windows, candidates_by_class[c]
                    )
                    if len(w) >= 2:
                        wrong_groups.append([
                            windows[i] for i in w[:2]
                        ])
                block = _audit_pool(
                    model=model, x=x,
                    working_windows=working_windows,
                    heldout_windows=heldout_windows,
                    wrong_groups=wrong_groups,
                    train_std=train_std, train_min=train_min,
                    train_max=train_max, q99=q99,
                    seed=seed, validation_position=int(vpos),
                    pred=pred, target=target, classes=classes,
                    components=components, masks=masks, edges=edges,
                    n_draw=N_DRAW,
                )
                if block.get("issued"):
                    _enrich(block["candidates"])
                rec = {
                    "seed": seed,
                    "validation_position": int(vpos),
                    "predicted": pred,
                    "target": target,
                    **block,
                }
            records.append(rec)
        print(json.dumps({
            "seed": seed, "elapsed": round(time.time() - t0, 1)
        }), flush=True)
    selections = {
        "first_fit": _summary(records, "first_fit", "strong_calibrated"),
        "ranked_cal": _summary(
            records, "ranked_cal", "strong_calibrated"
        ),
        "first_fit_zero100": _summary(
            records, "first_fit", "strong_zero100"
        ),
        "ranked_zero100": _summary(
            records, "ranked_zero", "strong_zero100"
        ),
    }
    oracles = {}
    for field in ("strong_calibrated", "strong_zero100"):
        pairs = []
        delay_pairs = []
        for r in records:
            if not r.get("issued"):
                continue
            if any(c[field] for c in r["candidates"]):
                pairs.append([r["seed"], r["validation_position"]])
            if any(
                c[field] and c["delay_pass_unchanged"]
                for c in r["candidates"]
            ):
                delay_pairs.append([
                    r["seed"], r["validation_position"]
                ])
        oracles[field] = {
            "n_pairs": len(records),
            "n_issued": sum(
                1 for r in records if r.get("issued")
            ),
            "strong_except_delay_count": len(pairs),
            "strong_except_delay_rate_all": len(pairs) / len(records),
            "strong_pairs": pairs,
            "strong_with_delay_count": len(delay_pairs),
            "strong_with_delay_pairs": delay_pairs,
        }
    all_c = [
        c for r in records if r.get("issued")
        for c in r["candidates"]
    ]
    tiers = {
        "total": len(all_c),
        "transport_pass": sum(bool(c["transport_pass"]) for c in all_c),
        "wrong_clear": sum(not bool(c["wrong_any"]) for c in all_c),
        "specificity_calibrated": sum(
            bool(c["specificity_calibrated"]) for c in all_c
        ),
        "specificity_zero100": sum(
            bool(c["specificity_zero100"]) for c in all_c
        ),
        "minimal": sum(bool(c["minimal"]) for c in all_c),
        "seam_pass": sum(bool(c["seam_pass"]) for c in all_c),
        "noise_stable": sum(bool(c["noise_stable"]) for c in all_c),
        "strong_calibrated": sum(
            bool(c["strong_calibrated"]) for c in all_c
        ),
        "strong_zero100": sum(
            bool(c["strong_zero100"]) for c in all_c
        ),
        "strong_calibrated_with_delay": sum(
            bool(c["strong_calibrated_with_delay"]) for c in all_c
        ),
    }
    paired = {
        "ranked_cal_vs_first_fit_cal": _paired(
            records, "first_fit", "ranked_cal", "strong_calibrated"
        ),
        "ranked_zero_vs_first_fit_zero": _paired(
            records, "first_fit", "ranked_zero", "strong_zero100"
        ),
    }
    report = {
        "status": "complete_exploratory_calibrated",
        "protocol": protocol,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": dataset_key,
        "aeon_name": aeon_name,
        "model_kind": model_kind,
        "seeds": list(seeds),
        "n_draw": N_DRAW,
        "specificity_threshold": THRESHOLD,
        "n_pairs": len(records),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "n_draw": N_DRAW,
            "threshold": THRESHOLD,
        },
        "primary_endpoint": {
            "definition": (
                "calibrated interval specificity rate <= 0.10, "
                "N=100; other gates unchanged"
            ),
            "comparison": paired["ranked_cal_vs_first_fit_cal"],
        },
        "selections": selections,
        "oracles": oracles,
        "paired": paired,
        "candidate_tiers": tiers,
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
        default=Path("artifacts/card_calibrated_specificity_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    p.add_argument("--dataset", type=str, default="electric_devices_main")
    p.add_argument("--aeon-name", type=str, default="ElectricDevices")
    p.add_argument("--protocol", type=str, default=PROTOCOL)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument(
        "--model-kind", type=str, default="current12_et",
        choices=["current12_et", "local_multiscale_et", "raw_et"],
    )
    args = p.parse_args()
    r = run(
        args.out, cache=args.aeon_cache,
        aeon_name=args.aeon_name,
        dataset_key=args.dataset,
        protocol=args.protocol,
        seeds=tuple(args.seeds),
        model_kind=args.model_kind,
    )
    print(json.dumps({
        "checks": r["checks"],
        "primary_endpoint": r["primary_endpoint"],
        "selections": {
            k: {
                "issued": v["n_issued"],
                "strong_ex": v["strong_except_delay_count"],
                "strong_delay": v["strong_with_delay_count"],
                "strong_pairs": v["strong_pairs"],
            }
            for k, v in r["selections"].items()
        },
        "oracles": {
            k: {
                "strong": v["strong_except_delay_count"],
                "delay": v["strong_with_delay_count"],
                "pairs": v["strong_pairs"],
            }
            for k, v in r["oracles"].items()
        },
        "tiers": r["candidate_tiers"],
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
