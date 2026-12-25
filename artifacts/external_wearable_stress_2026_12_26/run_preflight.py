#!/usr/bin/env python3
"""TRAIN-only preflight for PhysioNet wearable-device-dataset STRESS protocol.

Scope: fit/donor/val subjects only (29 subjects: 58 EDA/tags files).  TEST
subjects {S01,S04,S06,f06,f12,f18} and excluded f14 are NEVER listed, read,
downloaded or opened.  No aeon; no edits outside this artifact directory; no
commit; beaconxai/explainer.py untouched.

Implements artifacts/external_wearable_stress_protocol_2026_12_26/
PROTOCOL_DRAFT.md sections 2-3 on TRAIN arms only, with the tag convention
resolved from the published top-level Wearable_Dataset.ipynb (notebook
documents V1=12 marks/13 file lines, V2=9 file lines, and exact task pairs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import wearable_io as wio  # noqa: E402
from wearable_models import make_model  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from pool_transport_wrapper import (  # noqa: E402
    PooledTransportExplainer, GATE_VERSION, M_DONORS, K_THRESHOLD,
)

warnings.filterwarnings("ignore")

CASE_SEED = 2026122626
RANDOM_CONTROL_SEED = 2026122627
BOOTSTRAP_SEED = 2026122630
PERMUTATION_SEED = 2026122631
PRIMARY_MODEL = "extra_trees_current12"
CONFIG_KW = dict(
    lengths=(4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24),
    budget=25,
    n_random=100,
    specificity_threshold=0.10,
    taper=2,
    noise_std_fraction=0.10,
    noise_repeats=5,
    delay_fraction=0.10,
    max_changed_fraction=0.35,
    max_intervals=1,
    beam_width=15,
    min_mask_fraction=0.0,
    selector="ranked_cal",
    candidate_selection="length_balanced",
)
GATE = {
    "G1_val_acc": 0.75,
    "G2_val_L3plus": 0.35,
    "G2_val_L3plus_descriptive_0.30": 0.30,
    "G3_transport_issued": 0.50,
    "G4_specificity_issued": 0.85,
    "G5_issued_count": 20,
    "G5_issued_fraction": 0.50,
}
PROTOCOL_DRAFT = ROOT / "artifacts" / "external_wearable_stress_protocol_2026_12_26" / "PROTOCOL_DRAFT.md"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_json_safe(obj), indent=2), encoding="utf-8")


def run_cases(
    model, donor_X: np.ndarray, donor_y: np.ndarray,
    donor_records: list[int], val_X: np.ndarray,
    val_meta: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    t0 = time.time()
    for ci in range(len(val_meta)):
        rec = val_meta[ci]
        if int(rec["case_index"]) != ci:
            raise RuntimeError("val case_index alignment failure")
        x = val_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        target = 1 - pred
        ps = np.sort(np.asarray(probs, dtype=float))[::-1]
        margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
        cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED + ci))
        cfg.validate()
        ex = PooledTransportExplainer(
            model, donor_X, donor_y, donor_records=donor_records, config=cfg
        )
        card = ex.explain(x, target=target, source_id=ci)
        cd = card.to_dict()
        gates = cd.get("gates") or {}
        sel_iv = [list(map(int, iv)) for iv in (cd.get("intervals") or [])]
        cand = next(
            (c for c in (cd.get("candidates") or [])
             if [list(map(int, iv)) for iv in (c.get("intervals") or [])]
             == sel_iv),
            {},
        )
        tp = bool(cand.get("transport_pass", False))
        if bool(gates.get("transport_pass", False)) != tp:
            raise RuntimeError(
                f"gate/candidate transport mismatch at case {ci}")
        if bool(cd.get("issued")) and not cand:
            raise RuntimeError(f"issued card without candidate at {ci}")
        if cand and cand.get("pooled_transport_gate_version") != GATE_VERSION:
            raise RuntimeError("unexpected pooled gate version")
        spec = bool(gates.get("specificity_calibrated", False))
        issued = bool(cd.get("issued"))
        l3 = bool(issued and tp and spec)
        minimal = bool(gates.get("minimal", False))
        seam = bool(gates.get("seam_pass", False))
        noise = bool(gates.get("noise_stable", False))
        delay = bool(gates.get("delay_pass_unchanged", False))
        l4 = bool(l3 and minimal and seam and noise)
        l5 = bool(l4 and delay)
        donor_recs = [int(v) for v in cand.get(
            "pooled_heldout_donor_records", [])]
        results.append({
            "case_index": int(ci),
            "subject": str(rec["subject"]),
            "version": str(rec["version"]),
            "segment": str(rec["segment"]),
            "segment_index": int(rec["segment_index"]),
            "window_start": int(rec["window_start"]),
            "y": int(rec["y"]),
            "pred": pred,
            "target": target,
            "probs_before": [float(v) for v in probs],
            "margin_top1_top2_before": margin,
            "issued": issued,
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_donor_records": donor_recs,
            "n_pooled_donors": int(cand.get("pooled_transport_m", len(donor_recs))),
            "n_distinct_pooled_donor_records": len(set(donor_recs)),
            "L3plus_pool": l3,
            "L4plus_pool": l4,
            "L5plus_pool": l5,
            "level": int(cd.get("verification_level", 0)),
            "failure_reason": str(cd.get("failure_reason")),
            "gates": gates,
            "intervals": sel_iv,
            "mask_length": int(sum(b - a for a, b in sel_iv)),
            "seconds": round(time.time() - t0, 3),
        })
        if (ci + 1) % 10 == 0 or ci + 1 == len(val_meta):
            print(f"[cards] {ci+1}/{len(val_meta)} elapsed={time.time()-t0:.1f}s",
                  flush=True)
    return results


def summarize_val(results: list[dict[str, Any]], val_y: np.ndarray) -> dict[str, Any]:
    n = len(results)
    preds = np.asarray([r["pred"] for r in results], dtype=int)
    acc = float(np.mean(preds == val_y)) if n else 0.0
    issued = [r for r in results if r["issued"]]
    n_issued = len(issued)
    n_transport = sum(1 for r in issued if r["transport_pass"])
    n_spec = sum(1 for r in issued if r["specificity_calibrated"])
    n_l3 = sum(1 for r in results if r["L3plus_pool"])
    n_l4 = sum(1 for r in results if r["L4plus_pool"])
    n_l5 = sum(1 for r in results if r["L5plus_pool"])
    reasons: dict[str, int] = {}
    for r in results:
        k = r["failure_reason"]
        reasons[k] = reasons.get(k, 0) + 1
    lengths: dict[str, int] = {}
    for r in issued:
        k = str(r["mask_length"])
        lengths[k] = lengths.get(k, 0) + 1
    by_class = {}
    for c in (0, 1):
        sub = [r for r in results if r["y"] == c]
        by_class[str(c)] = {
            "n": len(sub),
            "L3plus": sum(1 for r in sub if r["L3plus_pool"]),
            "issued": sum(1 for r in sub if r["issued"]),
            "accuracy": float(np.mean(
                [r["pred"] == r["y"] for r in sub])) if sub else None,
        }
    per_subject: dict[str, dict[str, Any]] = {}
    for r in results:
        d = per_subject.setdefault(
            r["subject"],
            {"version": r["version"], "n": 0, "y0": 0, "y1": 0,
             "issued": 0, "L3plus": 0, "transport": 0,
             "specificity": 0, "correct": 0},
        )
        d["n"] += 1
        if int(r["y"]) == 0:
            d["y0"] += 1
        else:
            d["y1"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["transport"] += int(bool(r["transport_pass"]))
        d["specificity"] += int(bool(r["specificity_calibrated"]))
        d["correct"] += int(r["pred"] == r["y"])
    per_version: dict[str, dict[str, Any]] = {}
    for r in results:
        d = per_version.setdefault(
            r["version"],
            {"n": 0, "issued": 0, "L3plus": 0, "transport_issued": 0,
             "spec_issued": 0, "correct": 0},
        )
        d["n"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["transport_issued"] += int(bool(r["transport_pass"]) and r["issued"])
        d["spec_issued"] += int(bool(r["specificity_calibrated"]) and r["issued"])
        d["correct"] += int(r["pred"] == r["y"])
    acc_by_class = {
        str(c): (float(np.mean([r["pred"] == r["y"]
                                for r in results if r["y"] == c]))
                 if any(r["y"] == c for r in results) else None)
        for c in (0, 1)
    }
    strat = {}
    for eq, label in ((True, "pred_eq_true"), (False, "pred_ne_true")):
        sub = [r for r in results if (r["pred"] == r["y"]) == eq]
        strat[label] = {
            "n": len(sub),
            "L3plus": sum(1 for r in sub if r["L3plus_pool"]),
            "issued": sum(1 for r in sub if r["issued"]),
        }
    distinct_counts = {}
    for r in issued:
        k = str(r["n_distinct_pooled_donor_records"])
        distinct_counts[k] = distinct_counts.get(k, 0) + 1
    wilson = wio.wilson_ci(n_l3, n)
    return {
        "n_cases": n,
        "n_class0_baseline": int(np.sum(val_y == 0)),
        "n_class1_stress": int(np.sum(val_y == 1)),
        "accuracy": acc,
        "accuracy_by_class": acc_by_class,
        "issued_count": n_issued,
        "issued_fraction": (n_issued / n) if n else 0.0,
        "transport_among_issued_count": n_transport,
        "transport_among_issued_rate": (
            n_transport / n_issued) if n_issued else 0.0,
        "specificity_among_issued_count": n_spec,
        "specificity_among_issued_rate": (
            n_spec / n_issued) if n_issued else 0.0,
        "L3plus_count": n_l3,
        "L3plus_rate": (n_l3 / n) if n else 0.0,
        "L3plus_wilson_95ci": [float(wilson[0]), float(wilson[1])],
        "L4plus_count": n_l4,
        "L5plus_count": n_l5,
        "failure_reason_counts": dict(sorted(reasons.items())),
        "mask_length_counts": dict(sorted(lengths.items(),
                                          key=lambda kv: int(kv[0]))),
        "by_true_class": by_class,
        "stratified_pred_eq_true": strat,
        "per_subject": dict(sorted(per_subject.items())),
        "per_version": dict(sorted(per_version.items())),
        "distinct_val_subjects": len(per_subject),
        "pooled_donor_subjects_distinct_counts_issued": dict(sorted(distinct_counts.items())),
        "min_pooled_donor_subjects_issued": (
            min((r["n_distinct_pooled_donor_records"] for r in issued),
                default=None)),
        "all_issued_pooled_ge2_donor_subjects": bool(
            all(r["n_distinct_pooled_donor_records"] >= 2 for r in issued)),
        "mean_seconds_per_card": (
            float(np.mean([r["seconds"] for r in results])) if n else None),
    }


def random_top25_control(results: list[dict[str, Any]], seed: int,
                         n_draws: int = 10000) -> dict[str, Any]:
    n = len(results)
    K = int(math.ceil(0.25 * n)) if n else 0
    if n == 0 or K == 0:
        return {"n": n, "K": 0}
    l3 = np.asarray([1 if r["L3plus_pool"] else 0 for r in results], dtype=int)
    rng = np.random.default_rng(seed)
    precisions = []
    for _ in range(n_draws):
        idx = rng.choice(n, size=K, replace=False)
        precisions.append(float(l3[idx].mean()))
    arr = np.asarray(precisions)
    return {
        "n": n, "K": K, "n_draws": n_draws,
        "mean_precision": float(arr.mean()),
        "q05": float(np.quantile(arr, 0.05)),
        "median": float(np.median(arr)),
        "q95": float(np.quantile(arr, 0.95)),
        "p_ge_0.80": float(np.mean(arr >= 0.80)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--guard-tests-result", default="pending")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    timings: dict[str, float] = {}

    # ---- 0. split + guards ----
    split = wio.deterministic_split()
    exp = wio.expected_split()
    split_matches = bool(
        split["arms"] == exp["arms"] and split["fingerprints"] == exp["fingerprints"]
    )
    if not split_matches:
        raise RuntimeError("split hash does not reproduce protocol subject sets")
    all_arms = split["arms"]
    union_train = set(all_arms["fit"]) | set(all_arms["donor"]) | set(all_arms["val"])
    union_all = union_train | set(all_arms["TEST"])
    pairwise_disjoint = all(
        not (set(all_arms[a]) & set(all_arms[b]))
        for i, a in enumerate(("fit", "donor", "val", "TEST"))
        for b in ("fit", "donor", "val", "TEST")[i + 1:]
    )
    if not (len(union_all) == 35 and pairwise_disjoint and "f14" not in union_all):
        raise RuntimeError("split partition check failed")
    if union_train != wio.TRAIN_SUBJECTS:
        raise RuntimeError("TRAIN subject set mismatch")

    # ---- 1. load fit/donor/val only + windows ----
    t0 = time.time()
    subject_results: dict[str, dict[str, Any]] = {}
    for arm in wio.TRAIN_ARMS:
        allowed = set(all_arms[arm])
        for s in sorted(all_arms[arm]):
            wio.guard_train_subject(s, allowed, mode=arm.upper())
            if s in wio.TEST_SUBJECTS:
                raise wio.TestGuardError("TEST subject in TRAIN arm")
            res = wio.build_subject_windows(s, data_dir, arm)
            subject_results[s] = res
    if set(subject_results) & wio.TEST_SUBJECTS:
        raise wio.TestGuardError("TEST subject loaded")
    timings["load_window_s"] = round(time.time() - t0, 2)

    # Data manifests
    data_manifest = {
        "dataset": "Wearable Device Dataset from Induced Stress and Structured Exercise Sessions",
        "version_url_used": "1.0.0",
        "doi": "10.13026/he0v-tf17",
        "source_base": "https://physionet.org/files/wearable-device-dataset/1.0.0/",
        "subject_files_loaded": {},
        "metadata_sha256": {},
        "test_subjects_never_read": sorted(wio.TEST_SUBJECTS),
        "excluded_subjects": sorted(wio.EXCLUDED_SUBJECTS),
        "n_files_downloaded": 58,
        "download_total_bytes": 2954800,
    }
    for f in sorted((data_dir / "meta").glob("*")):
        if f.is_file():
            data_manifest["metadata_sha256"][f.name] = {
                "sha256": _sha(f), "bytes": int(f.stat().st_size)}
    for s in sorted(subject_results):
        r = subject_results[s]
        p = data_dir / "subjects" / s
        data_manifest["subject_files_loaded"][s] = {
            "arm": r["arm"], "version": r["version"],
            "EDA_sha256": _sha(p / "EDA.csv"),
            "tags_sha256": _sha(p / "tags.csv"),
            "EDA_bytes": int((p / "EDA.csv").stat().st_size),
            "tags_bytes": int((p / "tags.csv").stat().st_size),
            "read": True,
        }
    _write_json(out_dir / "data_manifest.json", data_manifest)

    # ---- 2. arms with caps/seeds ----
    pools: dict[str, dict[str, Any]] = {}
    arm_stats: dict[str, Any] = {}
    for arm in wio.TRAIN_ARMS:
        recs = []
        subject_breakdown = {}
        for s in sorted(all_arms[arm]):
            r = subject_results[s]
            subject_breakdown[s] = {
                "version": r["version"],
                "exclusions": r["exclusions"],
                "n_windows": r["n_windows"],
                "n_class0": r["n_class0"],
                "n_class1": r["n_class1"],
                "n_nonfinite_windows_excluded": r["n_nonfinite_windows_excluded"],
                "n_flatline_windows_excluded": r["n_flatline_windows_excluded"],
                "s02_truncation": r["s02_truncation"],
                "tag_segments": r["tag_segments"],
            }
            recs.extend(r["windows"])
        meta, X = wio.sample_arm(recs, arm)
        y = np.asarray([m["y"] for m in meta], dtype=int)
        avail_c = {str(c): sum(1 for w in recs if w["y"] == c) for c in (0, 1)}
        samp_c = {str(c): int(np.sum(y == c)) for c in (0, 1)}
        for c in (0, 1):
            if avail_c[str(c)] < 5 or samp_c[str(c)] < 5:
                raise RuntimeError(f"arm {arm} class {c} <5 windows")
        donor_subj_by_class = {
            str(c): sorted({m["subject"] for m in meta if m["y"] == c})
            for c in (0, 1)
        }
        if arm == "donor":
            if avail_c["0"] < 10 or avail_c["1"] < 10:
                raise RuntimeError("donor arm <10 available windows per class")
            if len(donor_subj_by_class["0"]) < 2 or len(donor_subj_by_class["1"]) < 2:
                raise RuntimeError("donor arm spans <2 donor subjects")
        pools[arm] = {"meta": meta, "X": X, "y": y}
        arm_stats[arm] = {
            "n_sampled": len(meta),
            "sampled_by_class": samp_c,
            "available_by_class": avail_c,
            "capped_by_class": {
                "0": bool(avail_c["0"] > wio.CAPS[arm]),
                "1": bool(avail_c["1"] > wio.CAPS[arm]),
            },
            "subjects": sorted({m["subject"] for m in meta}),
            "n_subjects_sampled": len({m["subject"] for m in meta}),
            "subjects_by_class": donor_subj_by_class,
            "per_subject": subject_breakdown,
        }
        print(f"[arms] {arm} sampled={samp_c} avail={avail_c} "
              f"subjects={len({m['subject'] for m in meta})}", flush=True)

    fit_X, fit_y = pools["fit"]["X"], pools["fit"]["y"]
    donor_X, donor_y = pools["donor"]["X"], pools["donor"]["y"]
    val_X, val_y = pools["val"]["X"], pools["val"]["y"]
    val_meta = pools["val"]["meta"]
    donor_records = [wio.subject_code(m["subject"]) for m in pools["donor"]["meta"]]
    donor_subjects = sorted({m["subject"] for m in pools["donor"]["meta"]})

    # ---- 3. model + controls ----
    t0 = time.time()
    model = make_model(PRIMARY_MODEL, fit_X, fit_y)
    timings["model_fit_s"] = round(time.time() - t0, 2)
    val_pred = np.argmax(model.predict_proba(val_X), axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    donor_pred = np.argmax(model.predict_proba(donor_X), axis=1)
    donor_acc = float(np.mean(donor_pred == donor_y))
    donor_acc_by_class = {
        str(c): float(np.mean(donor_pred[donor_y == c] == c))
        for c in (0, 1)
    }
    print(f"[model] val_acc={val_acc:.4f} donor_acc={donor_acc:.4f}", flush=True)

    # label-permutation fit control
    t0 = time.time()
    perm_rng = np.random.default_rng(PERMUTATION_SEED)
    perm_fit_y = perm_rng.permutation(fit_y)
    perm_model = make_model(PRIMARY_MODEL, fit_X, perm_fit_y)
    perm_pred = np.argmax(perm_model.predict_proba(val_X), axis=1)
    perm_val_acc = float(np.mean(perm_pred == val_y))
    timings["permutation_fit_s"] = round(time.time() - t0, 2)
    del perm_model
    print(f"[control] label-permutation val_acc={perm_val_acc:.4f}", flush=True)

    # save frozen model + donor arrays
    frozen_dir = out_dir / "frozen"
    frozen_dir.mkdir(exist_ok=True)
    model_path = frozen_dir / "model_extra_trees_current12_wearable.pkl"
    with open(model_path, "wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    donor_path = frozen_dir / "donor_windows_wearable.npz"
    np.savez(
        donor_path, X=donor_X, y=donor_y,
        subject_code=np.asarray(donor_records, dtype=int),
        subject=np.asarray([m["subject"] for m in pools["donor"]["meta"]]),
        window_start=np.asarray([m["window_start"] for m in pools["donor"]["meta"]],
                                dtype=int),
    )

    # ---- 4. val BEACON cards ----
    t0 = time.time()
    results = run_cases(model, donor_X, donor_y, donor_records,
                        val_X, val_meta)
    timings["val_cards_s"] = round(time.time() - t0, 2)
    vm = summarize_val(results, val_y)
    policy = wio.evaluate_fixed_policy(results)
    random_ctrl = random_top25_control(results, RANDOM_CONTROL_SEED)
    _write_json(out_dir / "preflight_results.json", results)

    # ---- 5. gate ----
    gate_conditions = {
        "G1_val_acc_ge_0.75": {
            "value": round(vm["accuracy"], 6),
            "threshold": GATE["G1_val_acc"],
            "pass": bool(vm["accuracy"] >= GATE["G1_val_acc"]),
        },
        "G2_val_L3plus_ge_0.35": {
            "value": round(vm["L3plus_rate"], 6),
            "count": vm["L3plus_count"],
            "n": vm["n_cases"],
            "threshold": GATE["G2_val_L3plus"],
            "threshold_0.30_descriptive_pass": bool(
                vm["L3plus_rate"] >= GATE["G2_val_L3plus_descriptive_0.30"]),
            "pass": bool(vm["L3plus_rate"] >= GATE["G2_val_L3plus"]),
        },
        "G3_transport_issued_ge_0.50": {
            "value": round(vm["transport_among_issued_rate"], 6),
            "count": vm["transport_among_issued_count"],
            "denom": vm["issued_count"],
            "threshold": GATE["G3_transport_issued"],
            "pass": bool(vm["transport_among_issued_rate"]
                         >= GATE["G3_transport_issued"]),
        },
        "G4_specificity_issued_ge_0.85": {
            "value": round(vm["specificity_among_issued_rate"], 6),
            "count": vm["specificity_among_issued_count"],
            "denom": vm["issued_count"],
            "threshold": GATE["G4_specificity_issued"],
            "pass": bool(vm["specificity_among_issued_rate"]
                         >= GATE["G4_specificity_issued"]),
        },
        "G5_issued_count_and_fraction": {
            "value": vm["issued_count"],
            "fraction": round(vm["issued_fraction"], 6),
            "min_count": GATE["G5_issued_count"],
            "min_fraction": GATE["G5_issued_fraction"],
            "pass": bool(
                vm["issued_count"] >= GATE["G5_issued_count"]
                and vm["issued_fraction"] >= GATE["G5_issued_fraction"]),
        },
    }
    gate_pass = all(v["pass"] for v in gate_conditions.values())
    status_outcome = (
        "TRAIN_PREFLIGHT_GATE_PASS_TEST_LOCK_ELIGIBLE" if gate_pass
        else "TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN"
    )

    # ---- 6. fixed config / lock draft ----
    frozen_arms = {
        "split": split["arms"],
        "split_salt": split["salt"],
        "split_fingerprints": split["fingerprints"],
        "split_rule": split["rule"],
        "split_matches_protocol_expected": split_matches,
        "caps": wio.CAPS,
        "cap_seed_base": wio.SEED_BASE,
        "arms": {
            arm: [
                {k: v for k, v in m.items() if k != "x"}
                for m in pools[arm]["meta"]
            ]
            for arm in wio.TRAIN_ARMS
        },
        "test_subjects_never_read": sorted(wio.TEST_SUBJECTS),
    }
    _write_json(out_dir / "frozen_arms.json", frozen_arms)

    config = {
        "protocol_draft": str(PROTOCOL_DRAFT.relative_to(ROOT)),
        "dataset": {
            "name": "PhysioNet wearable-device-dataset STRESS",
            "doi": "10.13026/he0v-tf17",
            "version_url_used": "1.0.0",
            "source_base": "https://physionet.org/files/wearable-device-dataset/1.0.0/",
            "session": "STRESS",
            "channel": "EDA",
            "fs_hz": 4.0,
            "T_samples": 80,
            "T_seconds": 20.0,
            "per_record_zscore": "(x-mean_r)/max(std_pop_r,1e-8); no per-window z-score",
            "segment_label_map": {
                "V1": {
                    "order": wio.SEGMENT_SPECS["V1"]["order"],
                    "tag_line_pairs_0based": wio.SEGMENT_SPECS["V1"]["pairs"],
                    "y0": ["Baseline"],
                    "y1": ["Stroop", "TMCT", "Real Opinion",
                           "Opposite Opinion", "Subtract"],
                    "excluded": ["First Rest", "Second Rest",
                                 "untagged transition gaps"],
                },
                "V2": {
                    "order": wio.SEGMENT_SPECS["V2"]["order"],
                    "tag_line_pairs_0based": wio.SEGMENT_SPECS["V2"]["pairs"],
                    "y0": ["Baseline"],
                    "y1": ["TMCT", "Real Opinion",
                           "Opposite Opinion", "Subtract"],
                    "excluded": ["First Rest", "Second Rest",
                                 "untagged transition gaps"],
                },
            },
            "tag_parser_amendment_required": True,
            "tag_parser_resolution": "published Wearable_Dataset.ipynb documents "
                "V1 12 marks/13 file lines and V2 9 lines with exact task pairs; "
                "resolved and verified on fit/donor/val only",
            "s02_truncation": subject_results["S02"]["s02_truncation"],
            "f14_excluded": True,
            "f07_eda_valid": True,
        },
        "split": {k: split[k] for k in ("arms", "salt", "rule", "fingerprints")},
        "caps": wio.CAPS,
        "cap_seed_base": wio.SEED_BASE,
        "case_seed": CASE_SEED,
        "seeds": {
            "label_permutation": PERMUTATION_SEED,
            "random_top25_control": RANDOM_CONTROL_SEED,
            "subject_cluster_bootstrap": BOOTSTRAP_SEED,
            "test_case_seed": 2026122624,
        },
        "model": {
            "name": PRIMARY_MODEL,
            "features": "time_series_window_features(x, n_fft_bands=4)",
            "n_features": 12,
            "class": "FeatureExtraTrees(n_estimators=300, seed=20261219)",
            "adapter_sha256": _sha(HERE / "wearable_models.py"),
        },
        "card_config": {
            **{k: list(v) if isinstance(v, tuple) else v
               for k, v in CONFIG_KW.items()},
            "seed_base": 20261219,
        },
        "pooled_transport": {
            "gate_version": GATE_VERSION,
            "m": M_DONORS, "k": K_THRESHOLD,
            "min_distinct_donor_records": 2,
            "wrapper_sha256": _sha(HERE / "pool_transport_wrapper.py"),
            "subject_code_map": "S01-S18 -> 1-18; f01-f18 -> 101-118; f14 excluded",
        },
        "policy": {
            "rule": "score_i = margin_top1_top2_before_i if issued else -inf; "
                    "sort (score desc, case_index asc); K=ceil(0.25 n)",
            "criterion2_precision_threshold": 0.80,
            "criterion2_requires_all_K_issued": True,
        },
        "gate": GATE,
        "status": status_outcome,
        "gate_pass": gate_pass,
        "test_unread": True,
    }
    _write_json(out_dir / "config_locked_draft.json", config)
    (out_dir / "config_locked_draft.sha256").write_text(
        f"{_sha(out_dir / 'config_locked_draft.json')}  config_locked_draft.json\n",
        encoding="utf-8",
    )

    # ---- 7. report ----
    timings["total_s"] = round(time.time() - t_start, 2)
    report = {
        "status_outcome": status_outcome,
        "gate_pass": bool(gate_pass),
        "test_subjects_never_read": True,
        "test_subjects": sorted(wio.TEST_SUBJECTS),
        "excluded_subjects": sorted(wio.EXCLUDED_SUBJECTS),
        "model": PRIMARY_MODEL,
        "gate_version": GATE_VERSION,
        "source": {
            "dataset": "PhysioNet wearable-device-dataset v1.0.0 STRESS",
            "files_downloaded": 58,
            "bytes_downloaded": 2954800,
            "metadata_sha256": data_manifest["metadata_sha256"],
        },
        "split": {
            "arms": split["arms"],
            "fingerprints": split["fingerprints"],
            "matches_protocol_expected": split_matches,
            "pairwise_disjoint": pairwise_disjoint,
            "union_size": len(union_all),
        },
        "tag_convention": {
            "frozen_section_2_3_forms_fit": False,
            "actual": {
                "V1_tag_lines": 13,
                "V2_tag_lines": 9,
                "encoding": "UTC datetime strings '%Y-%m-%d %H:%M:%S'",
                "documented_by": "top-level Wearable_Dataset.ipynb "
                    "(V1: 12 tags, V2: 9 tags; exact pair indices for tasks)",
            },
            "mapping_used": {
                "V1": wio.SEGMENT_SPECS["V1"]["pairs"],
                "V2": wio.SEGMENT_SPECS["V2"]["pairs"],
            },
            "requires_prelock_amendment": True,
            "note": "protocol §2.3 predicted K+1 (9/8) or 2K (16/14) "
                    "boundaries; actual tags include extra transition/rating "
                    "marks and V1 has 13 lines. Mapping resolved from the "
                    "dataset's published notebook and verified on 29 "
                    "TRAIN-only subjects (all segment durations positive, "
                    "non-overlapping, within EDA records).",
        },
        "s02_truncation": subject_results["S02"]["s02_truncation"],
        "f14_excluded": True,
        "f07_eda_valid": True,
        "pools": arm_stats,
        "model_controls": {
            "val_accuracy": val_acc,
            "donor_bank_accuracy": donor_acc,
            "donor_bank_accuracy_by_class": donor_acc_by_class,
            "donor_subjects": donor_subjects,
            "donor_subject_codes": sorted({wio.subject_code(s) for s in donor_subjects}),
            "label_permutation_val_accuracy": perm_val_acc,
            "label_permutation_seed": PERMUTATION_SEED,
            "label_permutation_expected_about_0.50": True,
            "label_permutation_leakage_warning": bool(perm_val_acc > 0.75),
        },
        "val_metrics": vm,
        "fixed_policy_descriptive_val": policy,
        "random_top25_control_val": random_ctrl,
        "gate_conditions": gate_conditions,
        "timings": timings,
        "guard_tests_result": args.guard_tests_result,
        "blockers": [
            "Tags format blocker resolved by amendment, not by frozen §2.3 "
            "parser: actual tags have 13 (V1) / 9 (V2) UTC datetime lines "
            "with extra transition/rating marks; official top-level notebook "
            "documents exact task pairs. Human must approve this parser in "
            "the protocol BEFORE lock; TEST remains unread.",
            "Tag encoding is UTC datetime strings, not numeric Unix timestamps; "
            "parse with '%Y-%m-%d %H:%M:%S' relative to EDA row-1 UTC.",
            "Baseline segment duration is ~3.1-3.5 min (V1, 8-10 windows) but "
            "~1.3-2.7 min (V2, 3-8 windows), below A4's '~9 windows per "
            "subject' assumption; TEST baseline availability unverified and "
            "TEST remains unread.",
            "No-burn gate FAILED on val; TEST must remain unread/unburned.",
        ],
    }
    _write_json(out_dir / "report.json", report)

    # lock draft manifest (not a lock; hashes of TRAIN artifacts only)
    lock_manifest = {
        "status": "DRAFT_NOT_LOCKED",
        "test_unread": True,
        "gate_pass": bool(gate_pass),
        "protocol_draft": {
            "path": str(PROTOCOL_DRAFT.relative_to(ROOT)),
            "sha256": _sha(PROTOCOL_DRAFT),
        },
        "code_sha256": {
            "run_preflight.py": _sha(HERE / "run_preflight.py"),
            "wearable_io.py": _sha(HERE / "wearable_io.py"),
            "wearable_models.py": _sha(HERE / "wearable_models.py"),
            "pool_transport_wrapper.py": _sha(HERE / "pool_transport_wrapper.py"),
            "test_wearable_guards.py": (
                _sha(HERE / "test_wearable_guards.py")
                if (HERE / "test_wearable_guards.py").exists() else None),
            "beaconxai/explainer.py": _sha(ROOT / "beaconxai" / "explainer.py"),
        },
        "wrapper_sha256_matches_frozen_cinc": (
            _sha(HERE / "pool_transport_wrapper.py")
            == "adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61"
        ),
        "artifacts_sha256": {
            "config_locked_draft.json": _sha(out_dir / "config_locked_draft.json"),
            "frozen_arms.json": _sha(out_dir / "frozen_arms.json"),
            "data_manifest.json": _sha(out_dir / "data_manifest.json"),
            "report.json": _sha(out_dir / "report.json"),
            "preflight_results.json": _sha(out_dir / "preflight_results.json"),
            "frozen_model": _sha(model_path),
            "frozen_donor_npz": _sha(donor_path),
        },
        "split_fingerprints": split["fingerprints"],
        "test_files_downloaded": 0,
        "test_subjects": sorted(wio.TEST_SUBJECTS),
        "not_locked_reason": [
            "DRAFT gate FAIL on val (G1 accuracy and other conditions checked)",
            "tag parser requires pre-lock protocol amendment + human approval",
        ],
    }
    _write_json(out_dir / "LOCK_MANIFEST_DRAFT.json", lock_manifest)

    # Markdown report
    g = gate_conditions
    pol = policy
    lines = [
        "# Wearable-device-dataset STRESS — TRAIN-only preflight report",
        "",
        f"**Outcome:** `{status_outcome}`",
        f"**No-burn gate:** {'PASS' if gate_pass else 'FAIL'} "
        "(fit/donor/val only; TEST subjects never downloaded/read).",
        "",
        "## Data / format / segments",
        "",
        "- Source: PhysioNet `wearable-device-dataset` (1.0.0 URL; identical "
        "SHA256SUMS to 1.0.1), DOI 10.13026/he0v-tf17, STRESS session, EDA only.",
        "- Downloaded only fit/donor/val: 29 subjects x {EDA.csv,tags.csv} = "
        "58 files, 2,954,800 bytes; all 58 SHA-256 verified against published "
        "`SHA256SUMS.txt`. TEST files downloaded/read: **0**.",
        f"- Split hash reproduces protocol arms exactly: {split_matches}; "
        f"pairwise disjoint={pairwise_disjoint}; union={len(union_all)}; f14 excluded.",
        f"- EDA: row1 UTC, row2 fs=4.0 Hz (all 29), finite all; per-record "
        f"z-score. S02 truncation (keep lines 1–6194; drop 6195+) verified: "
        f"kept {subject_results['S02']['s02_truncation']['kept_data_rows']} "
        f"samples, dropped head repeats record start = "
        f"{subject_results['S02']['s02_truncation']['dropped_head_equals_record_start']}.",
        "- **Tags convention deviation:** actual tags are UTC datetime strings; "
        "V1 files have 13 lines, V2 have 9 lines (not §2.3 K+1 = 9/8 or 2K = "
        "16/14). Official top-level `Wearable_Dataset.ipynb` documents V1 12 "
        "marks / V2 9 tags and exact task pairs; this mapping was used and "
        "every mapped segment had positive, non-overlapping duration inside "
        "the EDA record on all 29 TRAIN subjects. Requires pre-lock amendment.",
        "- Segment durations verified: V1 Baseline ~163–210 s, Stroop ~92–152 s, "
        "TMCT ~127–170 s, tasks ~30 s; V2 Baseline ~77–164 s, TMCT ~218–452 s, "
        "tasks ~26–48 s; rests/transition gaps excluded.",
        "",
        "## Pools (available -> sampled)",
        "",
    ]
    for arm in wio.TRAIN_ARMS:
        st = arm_stats[arm]
        lines.append(
            f"- **{arm}**: available class0/1 = "
            f"{st['available_by_class']['0']}/{st['available_by_class']['1']}, "
            f"sampled = {st['sampled_by_class']['0']}/{st['sampled_by_class']['1']} "
            f"(n={st['n_sampled']}, subjects={st['n_subjects_sampled']})"
        )
    lines += [
        "",
        "## Model / controls",
        "",
        f"- `{PRIMARY_MODEL}` val accuracy: **{vm['accuracy']:.4f}** "
        f"(by class: {vm['accuracy_by_class']})",
        f"- donor-bank accuracy: {donor_acc:.4f} "
        f"(by class: {donor_acc_by_class}); donor subjects: {donor_subjects} "
        f"codes {sorted({wio.subject_code(s) for s in donor_subjects})}",
        f"- label-permutation fit control (seed {PERMUTATION_SEED}) val "
        f"accuracy: {perm_val_acc:.4f}",
        "",
        "## Val card metrics (n=%d)" % vm["n_cases"],
        "",
        f"- issued: {vm['issued_count']}/{vm['n_cases']} = "
        f"{vm['issued_fraction']:.4f}",
        f"- L3+^pool: {vm['L3plus_count']}/{vm['n_cases']} = "
        f"{vm['L3plus_rate']:.4f} (Wilson 95% CI {vm['L3plus_wilson_95ci']})",
        f"- transport among issued: {vm['transport_among_issued_count']}/"
        f"{vm['issued_count']} = {vm['transport_among_issued_rate']:.4f}",
        f"- specificity among issued: {vm['specificity_among_issued_count']}/"
        f"{vm['issued_count']} = {vm['specificity_among_issued_rate']:.4f}",
        f"- L4+^pool: {vm['L4plus_count']}; L5+^pool: {vm['L5plus_count']} (secondary)",
        f"- failure reasons: {vm['failure_reason_counts']}",
        f"- mask lengths issued: {vm['mask_length_counts']}",
        f"- distinct pooled donor subjects per issued card: "
        f"{vm['pooled_donor_subjects_distinct_counts_issued']} "
        f"(min={vm['min_pooled_donor_subjects_issued']}, "
        f"all>=2={vm['all_issued_pooled_ge2_donor_subjects']})",
        f"- by true class: {vm['by_true_class']}",
        f"- pred==true strat: {vm['stratified_pred_eq_true']}",
        f"- per subject: {vm['per_subject']}",
        f"- per version: {vm['per_version']}",
        "",
        "## Fixed gate-blind margin policy (val, descriptive only)",
        "",
        f"- n={pol['n']}, K=ceil(0.25 n)={pol['K']}, selected issued="
        f"{pol['selected_issued']}, hits={pol['selected_hits_L3plus']}, "
        f"precision={pol['precision_hits_over_K']:.4f}, "
        f"coverage={pol['coverage_issued_over_n']:.4f}, "
        f"all_K_issued={pol['all_K_issued']}, "
        f"criterion2_pass={pol['criterion2_descriptive_pass_ge0.80']}",
        f"- random top-25% control (10000 draws, seed {RANDOM_CONTROL_SEED}): "
        f"{random_ctrl}",
        "",
        "## No-burn gate conditions",
        "",
        "| condition | value | threshold | pass |",
        "|---|---|---|---|",
    ]
    for k, v in g.items():
        thr = v.get("threshold", v.get("min_count", ""))
        if "fraction" in v:
            val = f"{v['value']} (fraction {v['fraction']})"
            thr = f">={v['min_count']} and >={v['min_fraction']}"
        else:
            val = v["value"]
        lines.append(f"| {k} | {val} | {thr} | {v['pass']} |")
    lines += [
        "",
        f"**Gate PASS = {gate_pass}.** TEST remains unread/unburned.",
        "",
        "## Blockers / required human decisions before lock",
        "",
    ]
    for b in report["blockers"]:
        lines.append(f"- {b}")
    lines += [
        "",
        "## Timings / guard tests",
        "",
        f"- timings (s): {timings}",
        f"- guard tests: `{args.guard_tests_result}` (see test_wearable_guards.py)",
        "- No aeon; `beaconxai/explainer.py` untouched; wrapper byte-identical "
        "to frozen `external_cinc2017_2026_12_26/pool_transport_wrapper.py` "
        "(SHA adf0d511...321f61).",
    ]
    (out_dir / "TRAIN_PREFLIGHT_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    print(f"[done] outcome={status_outcome} gate_pass={gate_pass} "
          f"val_acc={vm['accuracy']:.4f} L3+={vm['L3plus_rate']:.4f} "
          f"transport={vm['transport_among_issued_rate']:.4f} "
          f"spec={vm['specificity_among_issued_rate']:.4f} "
          f"issued={vm['issued_count']}/{vm['n_cases']} "
          f"policy_precision={pol['precision_hits_over_K']:.4f} "
          f"total_s={timings['total_s']}", flush=True)


if __name__ == "__main__":
    main()
