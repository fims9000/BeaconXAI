#!/usr/bin/env python3
"""Audit linear-model counterfactual cards on ElectricDevices (TRAIN only)."""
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.contrastive import make_components
from beaconxai.rule_evidence_v2 import extract_catch22_features
from beaconxai.transition_card import train_adjacent_q99
from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_card_audit_ablation as ab
from scripts import run_counterfactual_card_audit as audit
from scripts.run_card_prototype_donor import (
    _audit_pool,
    _select_rank,
)
from scripts.run_model_ablation_electric import _donor_candidates_for_model

PROTOCOL = "artifacts/card_linear_model_protocol_2026-12-19.md"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
CASES_PER_SPLIT = 12
TIME_BINS = 10
N_DRAW = 30
MODELS = ("current12_lr", "catch24_lr")


class FeatureLinearModel:
    def __init__(self, kind: str, seed: int = base.SEED):
        self.kind = kind
        self.clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=1.0, max_iter=5000, class_weight="balanced",
                random_state=seed,
            )),
        ])
        self.n_calls_windows = 0

    def _features(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        if self.kind == "current12_lr":
            return time_series_window_features(arr, n_fft_bands=4)
        if self.kind == "catch24_lr":
            return extract_catch22_features(
                arr, include_mean_std=True
            )[0]
        raise ValueError(self.kind)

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
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]


def _json_safe(v: Any) -> Any:
    return base._json_safe(v)


def _summarize_method(
    records: list[dict[str, Any]],
    selector: str,
    endpoint: str,
) -> dict[str, Any]:
    spec_field = {
        "bin30": "specificity_bin30",
        "interval30": "specificity_interval30",
        "dual30": "specificity_dual30",
    }[endpoint]
    out = []
    strong_pairs = []
    for r in records:
        if not r.get("issued"):
            out.append({
                "issued": False, "status": "refusal",
                "strong_except_delay": False,
                "strong_with_delay": False,
                "transport_pass": False, "specificity_pass": False,
                "minimal": False, "seam_pass": False,
                "noise_stable": False, "delay_pass_unchanged": False,
            })
            continue
        cands = r["candidates"]
        c = cands[0] if selector == "first_fit" else _select_rank(
            cands, endpoint
        )
        status = (
            "transport_failed" if not c["transport_pass"] else
            "non_specific" if not c[spec_field] else
            "not_minimal" if not c["minimal"] else
            "seam_inadmissible" if not c["seam_pass"] else
            "noise_unstable" if not c["noise_stable"] else
            "strong_except_delay"
            if c[f"strong_except_delay_{endpoint}"] else "other"
        )
        out.append({
            **c,
            "issued": True,
            "specificity_pass": c[spec_field],
            "strong_except_delay": c[
                f"strong_except_delay_{endpoint}"
            ],
            "strong_with_delay": c[
                f"strong_with_delay_{endpoint}"
            ],
            "status": status,
        })
        if c[f"strong_except_delay_{endpoint}"]:
            strong_pairs.append([
                int(r["seed"]), int(r["validation_position"])
            ])
    issued = [r for r in out if r["issued"]]
    n = len(out)
    n_issued = len(issued)
    strong = sum(bool(r["strong_except_delay"]) for r in issued)
    strong_delay = sum(bool(r["strong_with_delay"]) for r in issued)
    return {
        "n_pairs": n,
        "n_issued": n_issued,
        "coverage": n_issued / n if n else None,
        "strong_except_delay_count": strong,
        "strong_except_delay_rate_all": strong / n if n else None,
        "strong_except_delay_rate_issued": (
            strong / n_issued if n_issued else None
        ),
        "strong_with_delay_count": strong_delay,
        "status_counts": dict(sorted(
            __import__("collections").Counter(
                r["status"] for r in out
            ).items()
        )),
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
    }


def _paired_vs_reference(
    records, selector, endpoint, ref_count, ref_rate
):
    field = f"strong_except_delay_{endpoint}"
    v = np.zeros(len(records))
    for i, r in enumerate(records):
        if not r.get("issued"):
            continue
        cands = r["candidates"]
        c = cands[0] if selector == "first_fit" else _select_rank(
            cands, endpoint
        )
        v[i] = 1.0 if c[field] else 0.0
    base = np.full(len(records), ref_rate)
    rng = np.random.default_rng(20261219)
    boot = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, len(records), size=len(records))
        boot[i] = float((v[idx] - base[idx]).mean() * 100.0)
    return {
        "n_pairs": len(records),
        "reference_count": int(round(ref_count)),
        "model_count": int(v.sum()),
        "delta_pp": float((v.mean() - ref_rate) * 100.0),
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
    d = pack._load_dataset("electric_devices", Path(cache))
    windows, y, classes = d["windows"], d["y"], d["classes"]
    edges = np.linspace(
        0, windows.shape[1], TIME_BINS + 1, dtype=int
    )
    components = make_components(
        windows.shape[1:], TIME_BINS, group_mode="all_channels"
    )
    masks = base._all_masks()
    model_reports: dict[str, Any] = {}
    for model_name in MODELS:
        records = []
        metrics = []
        for seed in SEEDS:
            idx = np.arange(len(y))
            tr, va = train_test_split(
                idx, test_size=0.30, stratify=y,
                random_state=seed,
            )
            tr = np.sort(tr.astype(int))
            va = np.sort(va.astype(int))
            model = FeatureLinearModel(model_name, base.SEED).fit(
                windows[tr], y[tr]
            )
            val_probs = model.predict_proba(windows[va])
            val_pred = model.classes_[np.argmax(val_probs, axis=1)]
            metrics.append({
                "seed": seed,
                "accuracy": float(accuracy_score(y[va], val_pred)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y[va], val_pred)
                ),
            })
            candidates_by_class = _donor_candidates_for_model(
                model, windows, tr, y
            )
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
                    )
                    rec = {
                        "seed": seed,
                        "validation_position": int(vpos),
                        "predicted": pred,
                        "target": target,
                        **block,
                    }
                records.append(rec)
        # Summaries
        endpoints = ("bin30", "interval30", "dual30")
        selections = {}
        for ep in endpoints:
            selections[ep] = {}
            for selector in ("first_fit", "ranked"):
                selections[ep][selector] = _summarize_method(
                    records, selector, ep
                )
            field = f"strong_except_delay_{ep}"
            delay_field = f"strong_with_delay_{ep}"
            pairs = []
            delay_pairs = []
            for r in records:
                if not r.get("issued"):
                    continue
                if any(c[field] for c in r["candidates"]):
                    pairs.append([
                        r["seed"], r["validation_position"]
                    ])
                if any(c[delay_field] for c in r["candidates"]):
                    delay_pairs.append([
                        r["seed"], r["validation_position"]
                    ])
            selections[ep]["oracle"] = {
                "n_pairs": len(records),
                "n_issued": sum(
                    1 for r in records if r.get("issued")
                ),
                "strong_except_delay_count": len(pairs),
                "strong_pairs": pairs,
                "strong_with_delay_count": len(delay_pairs),
                "strong_with_delay_pairs": delay_pairs,
            }
        # Reference ET stabilized interval30 counts from committed report.
        ref = json.loads((
            ROOT / "artifacts/card_boundary_stabilized_2026_12_19/"
            "electric_devices_main.json"
        ).read_text())
        ref_sel = ref["selections_by_endpoint"]["interval30"]
        ref_counts = {
            "first_fit": ref_sel["original_first_fit"][
                "strong_except_delay_count"
            ],
            "ranked": ref_sel["original_ranked"][
                "strong_except_delay_count"
            ],
            "oracle": ref["oracles_by_endpoint"]["interval30"][
                "strong_except_delay_count"
            ],
        }
        paired = {
            "interval30": {
                "first_fit_vs_et_ref": _paired_vs_reference(
                    records, "first_fit", "interval30",
                    ref_counts["first_fit"],
                    ref_counts["first_fit"] / len(records),
                ),
                "ranked_vs_et_ref": _paired_vs_reference(
                    records, "ranked", "interval30",
                    ref_counts["ranked"],
                    ref_counts["ranked"] / len(records),
                ),
            }
        }
        all_c = [
            c for r in records if r.get("issued")
            for c in r["candidates"]
        ]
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
            "strong_except_delay_interval30": sum(
                bool(c["strong_except_delay_interval30"]) for c in all_c
            ),
        }
        model_reports[model_name] = {
            "validation_accuracy_mean": float(np.mean(
                [m["accuracy"] for m in metrics]
            )),
            "validation_balanced_accuracy_mean": float(np.mean(
                [m["balanced_accuracy"] for m in metrics]
            )),
            "selections_by_endpoint": selections,
            "paired_vs_et_reference": paired,
            "candidate_tiers": tiers,
            "records": records,
        }
        print(json.dumps({
            "model": model_name,
            "elapsed": round(time.time() - t0, 1),
        }), flush=True)
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": "electric_devices",
        "seeds": list(SEEDS),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "n_draw": N_DRAW,
        },
        "models": model_reports,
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
        default=Path("artifacts/card_linear_model_ablation_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "checks": r["checks"],
        "models": {
            m: {
                "acc": round(v["validation_accuracy_mean"], 3),
                "ba": round(v["validation_balanced_accuracy_mean"], 3),
                "interval30": {
                    k: {
                        "issued": x.get("n_issued"),
                        "strong_ex": x.get("strong_except_delay_count"),
                        "strong_delay": x.get("strong_with_delay_count"),
                    }
                    for k, x in v["selections_by_endpoint"][
                        "interval30"
                    ].items()
                },
                "tiers": v["candidate_tiers"],
            }
            for m, v in r["models"].items()
        },
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
