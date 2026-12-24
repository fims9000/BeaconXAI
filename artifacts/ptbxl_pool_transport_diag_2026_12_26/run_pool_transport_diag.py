"""Exploratory fold-9 pooled-transport gate diagnostic (folds 1-9 ONLY).

Mechanic change: replace the 2/2 held-out donor transport gate with a pooled
transport gate over m=8 held-out target-class donors (from >=2 distinct donor
records, disjoint from the two base working donors). Everything else (data,
model, featurization, candidate selection, specificity/minimal/seam/noise/
delay gates, 200 fold-9 val beats) is unchanged from
artifacts/ptbxl_beat_diag_2026_12_26.

Evaluates every threshold k/m for k=2..8 (pass iff flip_count >= k). No
threshold is tuned on fold 10; fold 10 metadata/signals are never read or
listed. Writes ONLY into
artifacts/ptbxl_pool_transport_diag_2026_12_26/.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "artifacts" / "ptbxl_beat_diag_2026_12_26"
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
CACHE_DEFAULT = Path("/tmp/opencode/ptbxl")

sys.path.insert(0, str(OLD))
sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

import ptbxl_io as pio  # noqa: E402
from ptbxl_models import make_model  # noqa: E402
from beaconxai.explainer import (  # noqa: E402
    BeaconConfig,
    BeaconExplainer,
    _splice_intervals,
)


def _load_old_module():
    spec = importlib.util.spec_from_file_location(
        "beat_diag_old", OLD / "run_beat_diag.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


OLD_MOD = _load_old_module()
T_BEAT = OLD_MOD.T_BEAT
CAPS = OLD_MOD.CAPS
SEEDS = OLD_MOD.SEEDS
CASE_SEED = OLD_MOD.CASE_SEED
CONFIG_KW = OLD_MOD.CONFIG_KW

M_DONORS = 8
THRESHOLDS = tuple(range(2, 9))


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _select_pooled_heldout(
    pool: list[int],
    work_ids: list[int],
    donor_records: list[int],
    m: int = M_DONORS,
) -> tuple[list[int], str]:
    """First m target-class donor pool indices disjoint from working donors.

    Additionally enforces donors from >=2 distinct donor records (ecg_id): if
    the first m are all from one record, the last slot is replaced by the
    nearest following eligible donor from another record.
    """
    work = {int(v) for v in work_ids}
    eligible = [int(i) for i in pool if int(i) not in work]
    if len(eligible) < m:
        raise RuntimeError(
            f"only {len(eligible)} eligible held-out donors (< {m})"
        )
    sel = eligible[:m]
    rule = "nearest_m_disjoint_from_working"
    if len({donor_records[i] for i in sel}) < 2:
        base_rec = donor_records[sel[0]]
        for cand in eligible[m:]:
            if donor_records[cand] != base_rec:
                sel[-1] = int(cand)
                rule = "nearest_m_disjoint_from_working_with_record_diversity_patch"
                break
    if len({donor_records[i] for i in sel}) < 2:
        raise RuntimeError("pooled held-out donors from a single record")
    return sel, rule


def _rate(num: int, den: int) -> float | None:
    return float(num / den) if den > 0 else None


def _summarize_threshold(
    results: list[dict[str, Any]], issued: list[dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    n = len(results)
    transport = [r for r in issued if r["flip_count"] >= k]
    l3 = [
        r for r in issued
        if r["flip_count"] >= k and r["specificity_calibrated"]
    ]
    l4 = [
        r for r in l3
        if r["minimal"] and r["seam_pass"] and r["noise_stable"]
    ]
    l5 = [r for r in l4 if r["delay_pass_unchanged"]]
    spec = [r for r in issued if r["specificity_calibrated"]]
    return {
        "k": k,
        "threshold": f"{k}/{M_DONORS}",
        "threshold_value": k / M_DONORS,
        "transport_pass_count": len(transport),
        "transport_among_issued_rate": _rate(len(transport), len(issued)),
        "L3plus_count": len(l3),
        "L3plus_rate": _rate(len(l3), n),
        "L4plus_count": len(l4),
        "L4plus_rate": _rate(len(l4), n),
        "L5plus_count": len(l5),
        "L5plus_rate": _rate(len(l5), n),
        "specificity_among_issued_count": len(spec),
        "specificity_among_issued_rate": _rate(len(spec), len(issued)),
        "issued_count": len(issued),
        "issued_fraction": _rate(len(issued), n),
        "L3plus_by_true_class": {
            str(c): {
                "count": int(sum(
                    1 for r in l3 if int(r["y"]) == c
                )),
                "n": int(sum(
                    1 for r in results if int(r["y"]) == c
                )),
            }
            for c in (0, 1)
        },
        "L3plus_by_pred_correct": {
            "correct_pred": int(sum(
                1 for r in l3 if int(r["pred"]) == int(r["y"])
            )),
            "wrong_pred": int(sum(
                1 for r in l3 if int(r["pred"]) != int(r["y"])
            )),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE_DEFAULT))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--no-hash-check", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    t_start = time.time()

    frozen_arms = json.loads((EXT / "frozen_arms.json").read_text())
    manifest = json.loads((EXT / "download_manifest.json").read_text())
    manifest_by_key = {
        (r["arm"], int(r["ecg_id"])): r for r in manifest["records"]
    }
    allowed_ids = {
        int(r["ecg_id"]) for arm in ("fit", "donor", "val")
        for r in frozen_arms["arms"][arm]
    }
    for arm in ("fit", "donor", "val"):
        for r in frozen_arms["arms"][arm]:
            pio.guard_signal_request(r, allowed_ids, mode="TRAIN_VALIDATION")
    for r in frozen_arms["arms"]["val"]:
        entry = manifest_by_key[("val", int(r["ecg_id"]))]
        if int(entry["strat_fold"]) != 9:
            raise pio.Fold10GuardError("val arm contains non-fold-9 record")
    pats = {
        arm: {int(r["patient_id"]) for r in frozen_arms["arms"][arm]}
        for arm in ("fit", "donor", "val")
    }
    overlap = {
        "fit_donor": len(pats["fit"] & pats["donor"]),
        "fit_val": len(pats["fit"] & pats["val"]),
        "donor_val": len(pats["donor"] & pats["val"]),
    }
    if any(overlap.values()):
        raise RuntimeError(f"patient overlap across frozen arms: {overlap}")

    verify = not args.no_hash_check
    sampled = {}
    extraction = {}
    t_data0 = time.time()
    for arm in ("fit", "donor", "val"):
        t0 = time.time()
        meta, wins, stats = OLD_MOD.build_beat_pool(
            arm, frozen_arms["arms"][arm], cache, manifest_by_key,
            allowed_ids, verify_hashes=verify,
        )
        meta_s, X = OLD_MOD.sample_beats(
            meta, wins, CAPS[arm], SEEDS[arm]
        )
        y_s = np.asarray([int(m["y"]) for m in meta_s], dtype=int)
        if arm == "val":
            for pos, m in enumerate(meta_s):
                if int(m["case_index"]) != pos:
                    raise RuntimeError("val case_index not aligned")
                if int(m["strat_fold"]) != 9:
                    raise pio.Fold10GuardError(
                        "sampled val beat not fold 9"
                    )
        sampled[arm] = {"meta": meta_s, "X": X, "y": y_s}
        extraction[arm] = {
            **stats,
            "seconds": round(time.time() - t0, 2),
        }
        print(
            f"[beats:{arm}] pool={stats['total_beats_kept']} "
            f"sampled={len(y_s)} seconds={extraction[arm]['seconds']}",
            flush=True,
        )
    data_seconds = round(time.time() - t_data0, 2)
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        pa = {int(m["patient_id"]) for m in sampled[a]["meta"]}
        pb = {int(m["patient_id"]) for m in sampled[b]["meta"]}
        if pa & pb:
            raise RuntimeError(f"sampled beat patient overlap {a}/{b}")

    fit_X, fit_y = sampled["fit"]["X"], sampled["fit"]["y"]
    donor_X, donor_y = sampled["donor"]["X"], sampled["donor"]["y"]
    donor_meta = sampled["donor"]["meta"]
    donor_records = [int(m["ecg_id"]) for m in donor_meta]
    donor_patients = [int(m["patient_id"]) for m in donor_meta]
    val_X, val_y = sampled["val"]["X"], sampled["val"]["y"]
    val_recs = sampled["val"]["meta"]

    t_model0 = time.time()
    model = make_model("extra_trees_current12", fit_X, fit_y)
    model_fit_seconds = round(time.time() - t_model0, 2)
    val_probs = model.predict_proba(val_X)
    val_pred = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    print(
        f"[model] extra_trees_current12 fit={model_fit_seconds}s "
        f"val_acc={val_acc:.4f} n_val={len(val_y)}",
        flush=True,
    )
    if val_acc < 0.70:
        raise RuntimeError("val accuracy below 0.70; diagnostic precondition")

    # Cached baseline cases (read-only).
    cached_path = OLD / "cases_beat_diag.json.gz"
    with gzip.open(cached_path, "rt", encoding="utf-8") as fh:
        cached = json.load(fh)
    if len(cached) != len(val_recs):
        raise RuntimeError(
            f"cached cases {len(cached)} != val beats {len(val_recs)}"
        )
    cached_by_ci = {int(r["case_index"]): r for r in cached}
    if sorted(cached_by_ci) != list(range(len(cached))):
        raise RuntimeError("cached case indices are not 0..199")

    # Model/featurization fixed check: same val beats, identical predictions.
    max_prob_diff = 0.0
    for ci, rec in enumerate(val_recs):
        c = cached_by_ci[ci]
        if (
            int(c["ecg_id"]) != int(rec["ecg_id"])
            or int(c["patient_id"]) != int(rec["patient_id"])
            or int(c["y"]) != int(rec["y"])
            or int(c["peak_idx"]) != int(rec["peak_idx"])
        ):
            raise RuntimeError(f"val rec mismatch at case {ci}")
        pr = val_probs[ci]
        if int(np.argmax(pr)) != int(c["pred"]):
            raise RuntimeError(f"pred mismatch at case {ci}")
        diff = float(np.max(np.abs(pr - np.asarray(c["probs_before"]))))
        max_prob_diff = max(max_prob_diff, diff)
    if max_prob_diff > 1e-12:
        raise RuntimeError(
            f"model probs differ from cached baseline: {max_prob_diff}"
        )
    print(
        f"[check] model/featurization fixed: val acc={val_acc}, "
        f"200/200 preds match cache, max_prob_diff={max_prob_diff:.3e}",
        flush=True,
    )

    # Base explainer only for exact _donor_indices (uses donor_X, donor_y).
    base_cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED))
    base_ex = BeaconExplainer(model, donor_X, donor_y, config=base_cfg)

    t_eval0 = time.time()
    results: list[dict[str, Any]] = []
    old_heldout_recompute_mismatches = 0
    pool_shapes: list[int] = []
    record_rule_counts: dict[str, int] = {}
    donor_splice_calls = 0
    per_case_flip_seconds: list[float] = []

    for ci, rec in enumerate(val_recs):
        c = cached_by_ci[ci]
        x = val_X[ci]
        y = int(rec["y"])
        pred = int(c["pred"])
        target = int(c["target"])
        if target != 1 - pred:
            raise RuntimeError(f"target != 1-pred at case {ci}")
        issued = bool(c["issued"])
        gates = dict(c["gates"] or {})
        intervals = c["intervals"]
        row: dict[str, Any] = {
            "case_index": ci,
            "ecg_id": int(rec["ecg_id"]),
            "patient_id": int(rec["patient_id"]),
            "strat_fold": int(rec["strat_fold"]),
            "peak_idx": int(rec["peak_idx"]),
            "y": y,
            "pred": pred,
            "target": target,
            "issued": issued,
            "intervals": intervals,
            "specificity_calibrated": bool(c["specificity_calibrated"]),
            "minimal": bool(gates.get("minimal", False)),
            "seam_pass": bool(gates.get("seam_pass", False)),
            "noise_stable": bool(gates.get("noise_stable", False)),
            "delay_pass_unchanged": bool(
                gates.get("delay_pass_unchanged", False)
            ),
            "baseline_transport_pass_2of2": bool(
                c["transport_pass"]
            ),
            "baseline_L3plus": bool(c["L3plus"]),
            "baseline_level": int(c["level"]),
            "working_donor_indices": [int(v) for v in c["working_donor_indices"]],
            "baseline_heldout_donor_indices": [
                int(v) for v in c["heldout_donor_indices"]
            ],
            "baseline_specificity": c.get("specificity", {}),
        }
        if not issued:
            # No selected mask -> no transport evaluation possible; stays
            # unissued and cannot enter any L3+/L4+/L5+ threshold.
            row.update({
                "pooled_donor_indices": [],
                "pooled_donor_records": [],
                "pooled_donor_patients": [],
                "pooled_n_records": 0,
                "pooled_n_donors": 0,
                "donor_selection_rule": "not_applicable_unissued",
                "donor_flips": [],
                "flip_count": None,
                "flip_rate": None,
                "pooled_transport_pass": {
                    str(k): False for k in THRESHOLDS
                },
                "seconds_flip_eval": 0.0,
            })
            results.append(row)
            continue

        if int(rec["strat_fold"]) != 9:
            raise pio.Fold10GuardError("non-fold-9 validation beat")
        pool = base_ex._donor_indices(target, x)
        pool_shapes.append(len(pool))
        work_ids = [int(v) for v in c["working_donor_indices"]]
        old_held = [int(v) for v in c["heldout_donor_indices"]]
        if pool[:2] != work_ids:
            raise RuntimeError(
                f"working donors differ from donor pool[:2] at case {ci}"
            )
        if pool[2:4] != old_held:
            raise RuntimeError(
                f"heldout donors differ from pool[2:4] at case {ci}"
            )
        pooled_ids, rule = _select_pooled_heldout(
            pool, work_ids, donor_records, m=M_DONORS
        )
        record_rule_counts[rule] = record_rule_counts.get(rule, 0) + 1

        mask = tuple((int(a), int(b)) for a, b in intervals)
        t0 = time.time()
        edit_x = np.asarray(x, dtype=float)
        donor_ids_eval = list(pooled_ids)
        edits = [
            _splice_intervals(
                edit_x, donor_X[d], mask, base_cfg.taper
            )
            for d in donor_ids_eval
        ]
        probs = model.predict_proba(np.stack(edits))
        preds = np.argmax(probs, axis=1)
        donor_splice_calls += len(donor_ids_eval)
        flips = [int(p == target) for p in preds]
        flip_count = int(sum(flips))
        flip_rate = flip_count / M_DONORS
        sec_flip = time.time() - t0
        per_case_flip_seconds.append(sec_flip)

        # Cross-check old 2/2 held-out donors reproduce cached gate.
        old_edits = [
            _splice_intervals(x, donor_X[d], mask, base_cfg.taper)
            for d in old_held
        ]
        old_preds = np.argmax(model.predict_proba(np.stack(old_edits)), axis=1)
        old_recomputed = bool(np.all(old_preds == target))
        if old_recomputed != bool(c["transport_pass"]):
            old_heldout_recompute_mismatches += 1

        row.update({
            "pooled_donor_indices": [int(v) for v in pooled_ids],
            "pooled_donor_records": [
                int(donor_records[d]) for d in pooled_ids
            ],
            "pooled_donor_patients": [
                int(donor_patients[d]) for d in pooled_ids
            ],
            "pooled_n_records": int(len({
                donor_records[d] for d in pooled_ids
            })),
            "pooled_n_donors": int(len(pooled_ids)),
            "donor_selection_rule": rule,
            "donor_flips": flips,
            "flip_count": flip_count,
            "flip_rate": flip_rate,
            "pooled_transport_pass": {
                str(k): bool(flip_count >= k) for k in THRESHOLDS
            },
            "old_heldout_recomputed_transport_pass": old_recomputed,
            "seconds_flip_eval": round(sec_flip, 4),
        })
        results.append(row)

    eval_seconds = time.time() - t_eval0
    if old_heldout_recompute_mismatches != 0:
        raise RuntimeError(
            "old 2/2 heldout recomputation mismatches: "
            f"{old_heldout_recompute_mismatches}"
        )
    issued = [r for r in results if r["issued"]]
    if len(issued) != 151:
        raise RuntimeError(f"expected 151 issued, got {len(issued)}")

    baseline = {
        "transport_gate": "2/2 held-out donors (both must flip)",
        "issued_count": len(issued),
        "issued_fraction": _rate(len(issued), len(results)),
        "transport_pass_count": int(sum(
            1 for r in issued if r["baseline_transport_pass_2of2"]
        )),
        "transport_among_issued_rate": _rate(
            int(sum(
                1 for r in issued if r["baseline_transport_pass_2of2"]
            )), len(issued)
        ),
        "L3plus_count": int(sum(1 for r in results if r["baseline_L3plus"])),
        "L3plus_rate": _rate(
            int(sum(1 for r in results if r["baseline_L3plus"])),
            len(results),
        ),
        "L4plus_count": int(sum(
            1 for r in results if r["baseline_level"] >= 4
        )),
        "L4plus_rate": _rate(
            int(sum(1 for r in results if r["baseline_level"] >= 4)),
            len(results),
        ),
        "L5plus_count": int(sum(
            1 for r in results if r["baseline_level"] >= 5
        )),
        "L5plus_rate": _rate(
            int(sum(1 for r in results if r["baseline_level"] >= 5)),
            len(results),
        ),
        "specificity_among_issued_count": int(sum(
            1 for r in issued if r["specificity_calibrated"]
        )),
        "specificity_among_issued_rate": _rate(
            int(sum(1 for r in issued if r["specificity_calibrated"])),
            len(issued),
        ),
    }

    thresholds = [
        _summarize_threshold(results, issued, k) for k in THRESHOLDS
    ]

    flip_dist: dict[str, int] = {str(k): 0 for k in range(M_DONORS + 1)}
    for r in issued:
        flip_dist[str(int(r["flip_count"]))] += 1
    flip_rates = [float(r["flip_rate"]) for r in issued]
    rate_dist: dict[str, int] = {}
    for rt in flip_rates:
        key = f"{rt:.3f}"
        rate_dist[key] = rate_dist.get(key, 0) + 1

    pooled_diag = {
        "m_donors": M_DONORS,
        "thresholds_reported": [f"{k}/{M_DONORS}" for k in THRESHOLDS],
        "donor_pool_definition": (
            "same as BeaconExplainer._donor_indices(target, x): "
            "donor-arm target-class indices with model pred==target (fallback "
            "all target if <4), sorted by MSE(x, donor) stable; exclude the "
            "2 base working donors pool[:2]; take nearest m=8; if all 8 from "
            "one ecg_id, replace last with nearest following eligible donor "
            "from another record (>=2 records required)"
        ),
        "eligible_target_pool_size_issued": {
            "min": int(min(pool_shapes)),
            "max": int(max(pool_shapes)),
            "mean": float(np.mean(pool_shapes)),
            "median": float(np.median(pool_shapes)),
        },
        "donor_record_rule_counts": dict(sorted(record_rule_counts.items())),
        "pooled_n_donors_values": sorted({
            int(r["pooled_n_donors"]) for r in issued
        }),
        "pooled_n_records_dist": {
            str(n): int(sum(
                1 for r in issued if int(r["pooled_n_records"]) == n
            ))
            for n in sorted({int(r["pooled_n_records"]) for r in issued})
        },
        "flip_count_dist_issued": flip_dist,
        "flip_rate_dist_issued": dict(sorted(
            rate_dist.items(), key=lambda kv: float(kv[0])
        )),
        "flip_rate_summary_issued": {
            "n": len(flip_rates),
            "mean": float(np.mean(flip_rates)),
            "median": float(np.median(flip_rates)),
            "std": float(np.std(flip_rates)),
            "min": float(np.min(flip_rates)),
            "max": float(np.max(flip_rates)),
        },
        "per_case_flip_count_hist": flip_dist,
        "per_case_donor_counts": {
            "n_cases_total": len(results),
            "n_cases_issued": len(issued),
            "n_cases_unissued": len(results) - len(issued),
            "per_case_m_values_issued": sorted({
                int(r["pooled_n_donors"]) for r in issued
            }),
        },
        "old_heldout_2of2_recompute_mismatches": int(
            old_heldout_recompute_mismatches
        ),
        "donor_splice_calls": int(donor_splice_calls),
        "seconds": {
            "data_rebuild_and_verify": data_seconds,
            "model_fit": model_fit_seconds,
            "donor_pool_and_flip_eval_total": round(eval_seconds, 3),
            "per_case_flip_eval_mean": (
                float(np.mean(per_case_flip_seconds))
                if per_case_flip_seconds else None
            ),
            "per_case_flip_eval_median": (
                float(np.median(per_case_flip_seconds))
                if per_case_flip_seconds else None
            ),
            "per_case_flip_eval_max": (
                float(max(per_case_flip_seconds))
                if per_case_flip_seconds else None
            ),
            "total_wall": None,  # filled below
        },
    }

    # Majority 4/8 screening criterion from the task.
    maj = next(t for t in thresholds if t["k"] == 4)
    gate_pass = bool(
        maj["L3plus_rate"] >= 0.35
        and maj["specificity_among_issued_rate"] >= 0.85
        and maj["issued_fraction"] >= 0.50
    )
    diagnostic = {
        "majority_4of8_criteria": {
            "L3plus_rate_ge_0.35": bool(maj["L3plus_rate"] >= 0.35),
            "specificity_among_issued_ge_0.85": bool(
                maj["specificity_among_issued_rate"] >= 0.85
            ),
            "issued_fraction_ge_0.50": bool(
                maj["issued_fraction"] >= 0.50
            ),
            "all_pass": gate_pass,
        },
        "new_protocol_recommended": gate_pass,
    }

    total_seconds = round(time.time() - t_start, 3)
    pooled_diag["seconds"]["total_wall"] = total_seconds

    report = {
        "status": (
            "EXPLORATORY fold-9 pooled-transport gate diagnostic; NOT "
            "confirmatory; folds 1-9 only; fold 10 untouched"
        ),
        "generated_at_unix": time.time(),
        "mechanic_change": {
            "only_change": (
                "transport gate: 2/2 held-out donors -> pooled m=8 held-out "
                "target-class donors from >=2 records, disjoint from working "
                "donors, pass iff flip_count >= k"
            ),
            "unchanged": (
                "data, model extra_trees_current12, featurization/window T=80 "
                "per-beat z-score, donor bank, base working donors pool[:2], "
                "candidate pool, ranked_cal selector, specificity/minimal/"
                "seam/noise/delay gates, case seed, 200 fold-9 val beats"
            ),
        },
        "config": {
            **{k: (list(v) if isinstance(v, tuple) else v)
               for k, v in CONFIG_KW.items()},
            "seed": f"{CASE_SEED}+ci",
            "explainer": "beaconxai.explainer.BeaconExplainer",
            "target": "1-pred",
        },
        "source_files": {
            "run_beat_diag_sha256": _sha256(OLD / "run_beat_diag.py"),
            "cached_cases_sha256": _sha256(cached_path),
            "explainer_sha256": _sha256(
                ROOT / "beaconxai" / "explainer.py"
            ),
            "ptbxl_models_sha256": _sha256(EXT / "ptbxl_models.py"),
            "frozen_arms_sha256": _sha256(EXT / "frozen_arms.json"),
        },
        "model": {
            "name": "extra_trees_current12",
            "val_accuracy": val_acc,
            "model_fit_seconds": model_fit_seconds,
            "preds_match_cached_200_of_200": True,
            "max_prob_diff_vs_cached": max_prob_diff,
            "fixed_unchanged": True,
        },
        "data": {
            "beat_extraction": extraction,
            "patient_overlap": overlap,
            "n_val_beats": len(val_recs),
            "n_issued": len(issued),
        },
        "baseline_2of2": baseline,
        "pooled_diagnostic": pooled_diag,
        "thresholds": thresholds,
        "diagnostic": diagnostic,
        "fold10_untouched": True,
        "frozen_artifacts_edited": False,
        "commit": False,
        "aeon": False,
        "total_wall_seconds": total_seconds,
    }

    (out_dir / "report_pool_transport_diag.json").write_text(
        json.dumps(_json_safe(report), indent=2)
    )
    with gzip.open(
        out_dir / "cases_pool_transport_diag.json.gz", "wt",
        encoding="utf-8",
    ) as fh:
        json.dump(_json_safe(results), fh)
    print(
        f"[done] total={total_seconds}s gate_pass={gate_pass} "
        f"proxy_L3plus_4of8={maj['L3plus_count']}/200"
        f"={maj['L3plus_rate']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
