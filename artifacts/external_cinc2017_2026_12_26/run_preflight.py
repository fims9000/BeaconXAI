#!/usr/bin/env python3
"""TRAIN-only preflight for PhysioNet/CinC Challenge 2017 protocol DRAFT.

Scope: fit/donor/val records ONLY (splits 0-57 / 58-69 / 70-79).  TEST records
(split 80-99) signals are never extracted, opened, or read.  No aeon, no edits
to beaconxai/explainer.py, no git commit.  Writes only into
artifacts/external_cinc2017_2026_12_26/ (+ cache under /tmp/opencode/cinc2017).

Steps (protocol sections 2-4):
1. verify REFERENCE-v3.csv + training2017.zip (S3 multipart ETag), guarded
   extraction of fit/donor/val eligible N/A records only,
2. beat pools: 300->100 Hz resample_poly(1,3), record z-score,
   find_peaks(distance=30, prominence=0.8), +/-40 T=80, per-beat z-score,
   caps fit 3000 / donor 200 / val 100 per class, record-disjoint asserts,
3. fit extra_trees_current12 on fit; val accuracy; PooledTransportExplainer
   m=8 k=4 standard T=80 config on val; metrics + failure reasons,
4. fixed gate-blind policy: issued margin_top1_top2_before, unissued -inf,
   top ceil(0.25 n), descriptive only; G1-G5 no-burn gate; report/lock draft.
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
from scipy.signal import find_peaks, resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT_PTBXL = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXT_PTBXL))
sys.path.insert(0, str(ROOT))

import cinc_io as cio  # noqa: E402
from ptbxl_models import make_model  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from pool_transport_wrapper import PooledTransportExplainer, GATE_VERSION  # noqa: E402

warnings.filterwarnings("ignore")

# ---- frozen protocol constants (PROTOCOL_DRAFT.md sections 2-4) ----
T_BEAT = 80
FS_TARGET = 100
HALF = 40
PEAK_DISTANCE = 30
PEAK_PROMINENCE = 0.8
CAPS = {"fit": 3000, "donor": 200, "val": 100}
SEED_BASE = {"fit": 2026122601, "donor": 2026122602, "val": 2026122603}
CASE_SEED = 2026122606
BEAT_LENGTHS = (4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24)
CONFIG_KW = dict(
    lengths=BEAT_LENGTHS,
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
MODEL_NAME = "extra_trees_current12"
GATE = {"G1_acc": 0.75, "G2_L3plus": 0.35, "G3_transport_issued": 0.50,
        "G4_specificity_issued": 0.85, "G5_issued_count": 20,
        "G5_issued_fraction": 0.50}

DEFAULT_CACHE = Path("/tmp/opencode/cinc2017")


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


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_json_safe(obj), indent=2), encoding="utf-8")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _zscore(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    mu = float(np.mean(a))
    sd = float(np.std(a))
    if not np.isfinite(sd) or sd <= 1e-12:
        raise ValueError("flatline")
    return (a - mu) / max(sd, 1e-8)


def extract_beats(x300: np.ndarray) -> tuple[list[tuple[int, np.ndarray]], dict]:
    """Downsample 300->100 Hz and extract T=80 beat windows."""
    stats = {"total_peaks_raw": 0, "total_peaks_interior": 0,
             "nonfinite_beats_E2": 0, "beats_kept": 0}
    x = np.asarray(x300, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("non-finite record")
    if float(np.std(x)) <= 1e-12:
        raise ValueError("flatline")
    xd = resample_poly(x, up=1, down=3)
    z = _zscore(xd)
    peaks, _ = find_peaks(
        z, distance=PEAK_DISTANCE, prominence=PEAK_PROMINENCE
    )
    stats["total_peaks_raw"] = int(len(peaks))
    out: list[tuple[int, np.ndarray]] = []
    for p in peaks:
        p = int(p)
        if p - HALF < 0 or p + HALF > len(z):
            continue
        stats["total_peaks_interior"] += 1
        w = z[p - HALF:p + HALF]
        if (not np.isfinite(w).all()) or float(np.std(w)) <= 1e-12:
            stats["nonfinite_beats_E2"] += 1
            continue
        out.append((p, _zscore(w)))
    stats["beats_kept"] = len(out)
    return out, stats


def build_arm_pool(
    arm: str,
    rec_meta: list[dict[str, Any]],
    rec_dir: Path,
    allowed_ids: set[str],
) -> tuple[list[dict[str, Any]], list[np.ndarray], dict[str, Any]]:
    """Extract all valid beats for one arm with guard + exclusion counts."""
    meta: list[dict[str, Any]] = []
    wins: list[np.ndarray] = []
    stats: dict[str, Any] = {
        "records_in_arm": len(rec_meta),
        "records_loaded": 0,
        "load_errors": 0,
        "flatline_records_E1": 0,
        "records_without_beats": 0,
        "total_peaks_raw": 0,
        "total_peaks_interior": 0,
        "nonfinite_beats_E2": 0,
        "beats_available_total": 0,
        "beats_available_by_class": {"0": 0, "1": 0},
        "records_with_beats": 0,
    }
    for r in sorted(rec_meta, key=lambda v: v["record_id"]):
        rec = r["record_id"]
        cio.guard_not_test(rec, allowed_ids, mode="TRAIN_VALIDATION")
        if cio.arm_of(rec) != arm:
            raise RuntimeError(f"record {rec} not in arm {arm}")
        try:
            x, fs, _ = cio.load_record_mat(rec_dir, rec)
            if fs != 300.0:
                raise ValueError("fs != 300")
        except cio.TestGuardError:
            raise
        except Exception:
            stats["load_errors"] += 1
            continue
        stats["records_loaded"] += 1
        try:
            beats, bst = extract_beats(x)
        except ValueError as exc:
            if "flatline" in str(exc):
                stats["flatline_records_E1"] += 1
            else:
                stats["load_errors"] += 1
            continue
        stats["total_peaks_raw"] += bst["total_peaks_raw"]
        stats["total_peaks_interior"] += bst["total_peaks_interior"]
        stats["nonfinite_beats_E2"] += bst["nonfinite_beats_E2"]
        if not beats:
            stats["records_without_beats"] += 1
            continue
        stats["records_with_beats"] += 1
        for peak_idx, win in beats:
            meta.append({
                "arm": arm,
                "record_id": rec,
                "record_int": int(rec[1:]),
                "peak_idx": int(peak_idx),
                "y": int(r["y"]),
            })
            wins.append(win)
        stats["beats_available_total"] += len(beats)
        stats["beats_available_by_class"][str(int(r["y"]))] += len(beats)
    return meta, wins, stats


def sample_beats(
    meta: list[dict[str, Any]],
    wins: list[np.ndarray],
    cap_per_class: int,
    seed_base: int,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Per-class sorted pool, RNG without replacement, re-sort, case_index."""
    chosen_meta: list[dict[str, Any]] = []
    chosen_wins: list[np.ndarray] = []
    for c in (0, 1):
        idx_pool = sorted(
            [i for i, m in enumerate(meta) if int(m["y"]) == c],
            key=lambda i: (meta[i]["record_id"], meta[i]["peak_idx"]),
        )
        if not idx_pool:
            continue
        k = min(int(cap_per_class), len(idx_pool))
        rng = np.random.default_rng(int(seed_base) + c)
        pick = np.sort(rng.choice(len(idx_pool), size=k, replace=False))
        for j in pick:
            i = idx_pool[int(j)]
            chosen_meta.append(dict(meta[i]))
            chosen_wins.append(wins[i])
    order = sorted(
        range(len(chosen_meta)),
        key=lambda i: (chosen_meta[i]["record_id"],
                       chosen_meta[i]["peak_idx"]),
    )
    chosen_meta = [chosen_meta[i] for i in order]
    chosen_wins = [chosen_wins[i] for i in order]
    for pos, m in enumerate(chosen_meta):
        m["case_index"] = pos
    X = np.asarray(chosen_wins, dtype=np.float64).reshape(-1, T_BEAT, 1)
    return chosen_meta, X


def policy_scores(results: list[dict[str, Any]]) -> tuple[np.ndarray, list[int]]:
    """Fixed gate-blind policy: issued margin, unissued -inf, ties case_index."""
    scores = np.asarray([
        float(r["margin_before"]) if r["issued"] else -np.inf
        for r in results
    ], dtype=float)
    order = sorted(
        range(len(results)),
        key=lambda i: (-(scores[i] if np.isfinite(scores[i]) else -np.inf),
                       int(results[i]["case_index"])),
    )
    return scores, order


def evaluate_fixed_policy(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Top K=ceil(0.25 n) by fixed score; unissued = -inf; no top-up."""
    n = len(results)
    K = int(math.ceil(0.25 * n))
    scores, order = policy_scores(results)
    Q = order[:K]
    selected = [results[i] for i in Q]
    q_issued = sum(1 for r in selected if r["issued"])
    hits = sum(1 for r in selected if r["L3plus_pool"])
    coverage = q_issued / n if n else 0.0
    precision = hits / K if K else 0.0
    issued_ge_K = q_issued == K
    criterion2_descriptive_pass = bool(issued_ge_K and precision >= 0.80)
    return {
        "n": n,
        "K": K,
        "selected_case_indices": [int(results[i]["case_index"]) for i in Q],
        "selected_issued": int(q_issued),
        "selected_hits_L3plus": int(hits),
        "coverage_issued_over_n": float(coverage),
        "precision_hits_over_K": float(precision),
        "all_K_issued": bool(issued_ge_K),
        "coverage_ge_0.25": bool(coverage >= 0.25 - 1e-12),
        "criterion2_descriptive_pass_ge0.80": criterion2_descriptive_pass,
        "note": "val top-25% is descriptive only; fixed rule not tuned",
    }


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
            "case_index": ci,
            "record_id": rec["record_id"],
            "record_int": int(rec["record_int"]),
            "peak_idx": int(rec["peak_idx"]),
            "y": int(rec["y"]),
            "pred": pred,
            "target": target,
            "probs_before": [float(v) for v in probs],
            "margin_before": margin,
            "issued": issued,
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_donor_records": donor_recs,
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
    return results


def summarize_val(
    results: list[dict[str, Any]], val_y: np.ndarray
) -> dict[str, Any]:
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
    per_record: dict[str, dict[str, int]] = {}
    for r in results:
        d = per_record.setdefault(
            r["record_id"],
            {"n": 0, "y": r["y"], "issued": 0, "L3plus": 0,
             "transport": 0, "specificity": 0},
        )
        d["n"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["transport"] += int(bool(r["transport_pass"]))
        d["specificity"] += int(bool(r["specificity_calibrated"]))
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
    return {
        "n_cases": n,
        "n_N": int(np.sum(val_y == 0)),
        "n_A": int(np.sum(val_y == 1)),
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
        "L4plus_count": n_l4,
        "L5plus_count": n_l5,
        "failure_reason_counts": dict(sorted(reasons.items())),
        "mask_length_counts": dict(sorted(lengths.items(),
                                          key=lambda kv: int(kv[0]))),
        "by_true_class": by_class,
        "stratified_pred_eq_true": strat,
        "per_record": dict(sorted(per_record.items())),
        "distinct_val_records": len(per_record),
        "pooled_donor_records_distinct_counts": {
            str(k): sum(
                1 for r in issued
                if r["n_distinct_pooled_donor_records"] == k)
            for k in sorted({r["n_distinct_pooled_donor_records"]
                             for r in issued})
        },
        "min_pooled_donor_records_issued": (
            min((r["n_distinct_pooled_donor_records"] for r in issued),
                default=None)
        ),
        "mean_seconds_per_card": (
            float(np.mean([r["seconds"] for r in results])) if n else None),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--out-dir", default=str(HERE))
    args = ap.parse_args()
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    cp = cio.cache_paths(cache)
    t_start = time.time()
    timings: dict[str, float] = {}

    # ---- 1. verify metadata + zip, guarded extraction ----
    t0 = time.time()
    rows = cio.verify_reference(cp["reference"])
    arms, counts = cio.split_targets(rows)
    zinfo = cio.verify_zip(cp["zip"])
    manifest_path = out_dir / "preflight_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        # verify cached files still match manifest and contain no TEST
        for f in manifest["files"]:
            rec = f["record_id"]
            if cio.record_hash(rec) >= 80:
                raise cio.TestGuardError(f"TEST record in manifest: {rec}")
            fp = cp["records"] / f"{rec}.{f['file'].rsplit('.', 1)[1]}"
            if not fp.exists() or _sha(fp) != f["sha256"]:
                raise RuntimeError(f"cache mismatch for {fp}")
        extract_stats = {k: v for k, v in manifest.items() if k != "files"}
    else:
        manifest = cio.extract_preflight(cp["zip"], cache, arms)
        _write_json(manifest_path, manifest)
        extract_stats = {k: v for k, v in manifest.items() if k != "files"}
    timings["verify_extract_s"] = round(time.time() - t0, 2)

    allowed_by_arm = {
        arm: {r["record_id"] for r in arms[arm]}
        for arm in ("fit", "donor", "val")
    }
    # record-disjoint asserts
    for a in ("fit", "donor", "val"):
        for b in ("fit", "donor", "val"):
            if a < b:
                if allowed_by_arm[a] & allowed_by_arm[b]:
                    raise RuntimeError(f"record overlap {a}/{b}")

    # fingerprints (N/A eligible subsets)
    fps = cio.split_fingerprints(arms)

    # ---- 2. beat pools ----
    t0 = time.time()
    pools: dict[str, dict[str, Any]] = {}
    for arm in ("fit", "donor", "val"):
        meta, wins, stats = build_arm_pool(
            arm, arms[arm], cp["records"], allowed_by_arm[arm]
        )
        ms, X = sample_beats(meta, wins, CAPS[arm], SEED_BASE[arm])
        ys = np.asarray([int(m["y"]) for m in ms], dtype=int)
        avail_c = {str(c): sum(1 for m in meta if int(m["y"]) == c)
                   for c in (0, 1)}
        samp_c = {str(c): int(np.sum(ys == c)) for c in (0, 1)}
        for c in ("0", "1"):
            if avail_c[c] < 5 or samp_c[c] < 5:
                raise RuntimeError(
                    f"arm {arm} class {c} <5 beats "
                    f"(avail={avail_c[c]}, sampled={samp_c[c]})")
        rec_counts = {}
        for c in (0, 1):
            rec_counts[str(c)] = len({
                m["record_id"] for m in ms if int(m["y"]) == c})
        if arm == "donor" and (avail_c["0"] < 10 or avail_c["1"] < 10):
            raise RuntimeError("donor arm <10 target beats per class")
        if arm == "donor" and min(rec_counts.values()) < 2:
            raise RuntimeError("donor arm class spans <2 records")
        pools[arm] = {
            "meta": ms, "X": X, "y": ys,
            "stats": dict(stats, beats_available_by_class=avail_c,
                          beats_sampled_by_class=samp_c,
                          sampled_records=len({m["record_id"] for m in ms}),
                          sampled_records_by_class=rec_counts),
        }
        print(f"[preflight] arm={arm} avail={avail_c} sampled={samp_c} "
              f"records={len({m['record_id'] for m in ms})}", flush=True)
    # sampled record ids stay in arm + pairwise disjoint
    for arm in ("fit", "donor", "val"):
        ids = {m["record_id"] for m in pools[arm]["meta"]}
        if not ids <= allowed_by_arm[arm]:
            raise RuntimeError(f"sampled record outside arm {arm}")
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        if ({m["record_id"] for m in pools[a]["meta"]}
                & {m["record_id"] for m in pools[b]["meta"]}):
            raise RuntimeError(f"sampled record overlap {a}/{b}")
    timings["beat_pools_s"] = round(time.time() - t0, 2)

    fit_X, fit_y = pools["fit"]["X"], pools["fit"]["y"]
    donor_X, donor_y = pools["donor"]["X"], pools["donor"]["y"]
    val_X, val_y = pools["val"]["X"], pools["val"]["y"]
    val_meta = pools["val"]["meta"]
    donor_records = [int(m["record_int"]) for m in pools["donor"]["meta"]]

    # ---- 3. model + val cards ----
    t0 = time.time()
    model = make_model(MODEL_NAME, fit_X, fit_y)
    timings["model_fit_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    val_pred = np.argmax(model.predict_proba(val_X), axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    print(f"[preflight] val_acc={val_acc:.4f}", flush=True)
    results = run_cases(model, donor_X, donor_y, donor_records,
                        val_X, val_meta)
    timings["val_cards_s"] = round(time.time() - t0, 2)
    vm = summarize_val(results, val_y)
    policy = evaluate_fixed_policy(results)

    # ---- 4. gate + artifacts ----
    gate_conditions = {
        "G1_val_acc_ge_0.75": {
            "value": round(vm["accuracy"], 6),
            "threshold": GATE["G1_acc"],
            "pass": bool(vm["accuracy"] >= GATE["G1_acc"]),
        },
        "G2_val_L3plus_ge_0.35": {
            "value": round(vm["L3plus_rate"], 6),
            "count": vm["L3plus_count"],
            "threshold": GATE["G2_L3plus"],
            "threshold_0.30_descriptive_pass": bool(
                vm["L3plus_rate"] >= 0.30),
            "pass": bool(vm["L3plus_rate"] >= GATE["G2_L3plus"]),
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
        "TRAIN_PREFLIGHT_PASSED_TEST_LOCK_ELIGIBLE" if gate_pass
        else "TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN"
    )

    # save frozen model + donor arrays to cache (outside git)
    cp["frozen"].mkdir(parents=True, exist_ok=True)
    model_pkl = cp["frozen"] / "beat_model_extra_trees_current12_cinc2017.pkl"
    with open(model_pkl, "wb") as fh:
        pickle.dump(model, fh)
    donor_npz = cp["frozen"] / "donor_beats_cinc2017.npz"
    np.savez(
        donor_npz,
        X=donor_X, y=donor_y,
        record_int=np.asarray(donor_records, dtype=int),
        record_id=np.asarray([m["record_id"] for m in pools["donor"]["meta"]]),
        peak_idx=np.asarray([m["peak_idx"] for m in pools["donor"]["meta"]],
                            dtype=int),
    )
    with open(out_dir / "preflight_results.json", "w", encoding="utf-8") as fh:
        json.dump(_json_safe(results), fh, indent=1)

    timings["total_s"] = round(time.time() - t_start, 2)
    report = {
        "dataset": "PhysioNet/CinC Challenge 2017 v1.0.0 (training set)",
        "scope": "TRAIN-only preflight: fit/donor/val signals only; "
                 "TEST split 80-99 signals never extracted or read",
        "gate_version": GATE_VERSION,
        "model": MODEL_NAME,
        "config": CONFIG_KW,
        "caps": CAPS,
        "seed_base": SEED_BASE,
        "case_seed": CASE_SEED,
        "source": {
            "reference_sha256": cio.REF_SHA256,
            "reference_rows": cio.REF_ROWS,
            "zip_sha256": zinfo["sha256"],
            "zip_bytes": zinfo["size"],
            "zip_multipart_etag_verified": zinfo["multipart_etag"],
            "preflight_manifest_sha256": _sha(manifest_path),
            "extracted_files": extract_stats["n_files"],
            "extracted_records": extract_stats["n_records"],
            "test_members_extracted_or_read": 0,
        },
        "split": {
            "salt": cio.SALT,
            "counts_all_arms": counts,
            "eligible_na_fingerprints_sha256": fps,
            "record_disjoint_fit_donor_val": True,
            "note": "TEST arm hashed for counts/fingerprints only; "
                    "no TEST signal downloaded/extracted/read; "
                    "split hash is label-blind",
        },
        "pools": {
            arm: {
                "stats": pools[arm]["stats"],
                "n_sampled": int(len(pools[arm]["meta"])),
                "sampled_by_class": {
                    "0": int(np.sum(pools[arm]["y"] == 0)),
                    "1": int(np.sum(pools[arm]["y"] == 1)),
                },
                "n_records_sampled": len(
                    {m["record_id"] for m in pools[arm]["meta"]}),
                "n_records_by_class": {
                    str(c): len({m["record_id"]
                                 for m in pools[arm]["meta"]
                                 if int(m["y"]) == c})
                    for c in (0, 1)
                },
            }
            for arm in ("fit", "donor", "val")
        },
        "val_accuracy": vm["accuracy"],
        "val_metrics": vm,
        "fixed_policy_descriptive_val": policy,
        "gate_conditions": gate_conditions,
        "gate_pass": bool(gate_pass),
        "status_outcome": status_outcome,
        "timings": timings,
        "model_pkl_path": str(model_pkl),
        "model_pkl_sha256": _sha(model_pkl),
        "donor_npz_path": str(donor_npz),
        "donor_npz_sha256": _sha(donor_npz),
        "test_touched": False,
        "blockers": [
            "Protocol remains DRAFT; no human approval / FROZEN status yet.",
            "Disclosure: coordinator instructed downloading training2017.zip "
            "(contains TEST bytes) to cache outside git; zip was downloaded and "
            "ETag/SHA verified, ONLY fit/donor/val members were extracted and "
            "read; no TEST member was extracted or opened and guard rejects "
            "TEST ids. PROTOCOL_DRAFT section 2.1/7 originally proposed "
            "confirming no zip pre-lock; this discrepancy needs human sign-off.",
            "No patient IDs in CinC 2017: split is record-disjoint only; "
            "patient-level claims unsupported.",
            "TEST runner not implemented/executed; split 80-99 unburned; "
            "no burn-log row created.",
            "LOCK_MANIFEST.json is a draft; independent Reviewer and Hookkeeper "
            "guard-test sign-off not yet recorded; no git commit made.",
            "Public labels are visible in REFERENCE-v3.csv; confirmatory "
            "integrity rests on signal blindness before lock and frozen code.",
        ],
    }
    _write_json(out_dir / "report.json", report)

    # ---- lock manifest draft ----
    lock_manifest = {
        "status": "DRAFT_preflight_only_not_locked",
        "protocol_path": str(
            ROOT / "artifacts" / "external_cinc2017_protocol_2026_12_26"
            / "PROTOCOL_DRAFT.md"),
        "protocol_sha256": _sha(
            ROOT / "artifacts" / "external_cinc2017_protocol_2026_12_26"
            / "PROTOCOL_DRAFT.md"),
        "runner_sha256": _sha(HERE / "run_preflight.py"),
        "io_sha256": _sha(HERE / "cinc_io.py"),
        "wrapper_sha256": _sha(HERE / "pool_transport_wrapper.py"),
        "guard_tests_sha256": _sha(HERE / "test_cinc_guards.py")
        if (HERE / "test_cinc_guards.py").exists() else None,
        "explainer_sha256": _sha(ROOT / "beaconxai" / "explainer.py"),
        "ptbxl_models_sha256": _sha(EXT_PTBXL / "ptbxl_models.py"),
        "reference_v3_sha256": cio.REF_SHA256,
        "zip_sha256": zinfo["sha256"],
        "zip_multipart_etag": zinfo["multipart_etag"],
        "preflight_manifest_sha256": _sha(manifest_path),
        "report_sha256": _sha(out_dir / "report.json"),
        "model_pkl_path": str(model_pkl),
        "model_pkl_sha256": _sha(model_pkl),
        "donor_npz_path": str(donor_npz),
        "donor_npz_sha256": _sha(donor_npz),
        "policy_rule": "score_i = margin_top1_top2_before_i if issued else "
                       "-inf; rank desc, ties case_index asc; K=ceil(0.25 n)",
        "gate_m_k": {"m": 8, "k": 4, "min_donor_records": 2},
        "split_salt": cio.SALT,
        "gate_pass": bool(gate_pass),
        "test_mode_authorized": False,
        "remaining_before_TEST_lock": [
            "human approval of protocol DRAFT (incl. zip-download disclosure)",
            "freeze protocol to FROZEN version + config_locked.json",
            "independent Reviewer guard/leakage audit",
            "Hookkeeper guard tests + burn manifest + burn-log row",
            "git clean commit",
            "one-shot TEST runner for splits 80-99 not yet written/executed",
        ],
    }
    _write_json(out_dir / "LOCK_MANIFEST.json", lock_manifest)

    # ---- markdown report ----
    md = _render_markdown(report, lock_manifest)
    (out_dir / "TRAIN_PREFLIGHT_REPORT.md").write_text(md, encoding="utf-8")
    print(json.dumps({
        "gate_pass": gate_pass,
        "status_outcome": status_outcome,
        "counts_sampled": {a: int(len(pools[a]["meta"]))
                           for a in ("fit", "donor", "val")},
        "val_accuracy": vm["accuracy"],
        "L3plus_rate": vm["L3plus_rate"],
        "issued": [vm["issued_count"], vm["n_cases"]],
        "transport_issued": vm["transport_among_issued_rate"],
        "specificity_issued": vm["specificity_among_issued_rate"],
        "policy_top25": {
            "K": policy["K"],
            "selected_issued": policy["selected_issued"],
            "hits": policy["selected_hits_L3plus"],
            "precision": policy["precision_hits_over_K"],
            "coverage": policy["coverage_issued_over_n"],
        },
        "total_seconds": timings["total_s"],
    }, indent=2))


def _render_markdown(report: dict, lock_manifest: dict) -> str:
    g = report["gate_conditions"]
    vm = report["val_metrics"]
    pol = report["fixed_policy_descriptive_val"]
    pools = report["pools"]
    lines = [
        "# CinC 2017 TRAIN-only preflight report",
        "",
        f"**Outcome:** `{report['status_outcome']}`",
        f"**No-burn gate:** {'PASS' if report['gate_pass'] else 'FAIL'} "
        "(fit/donor/val only; TEST split 80-99 never extracted or read).",
        "",
        f"- Model: `{report['model']}`; gate `{report['gate_version']}` "
        "(m=8, k=4, >=2 donor records)",
        f"- Source zip: {report['source']['zip_bytes']} bytes, SHA-256 "
        f"`{report['source']['zip_sha256']}` (S3 multipart ETag verified)",
        f"- REFERENCE-v3.csv SHA-256 `{report['source']['reference_sha256']}`",
        f"- Extracted files: {report['source']['extracted_files']} "
        f"({report['source']['extracted_records']} fit/donor/val N/A records); "
        "TEST members extracted/read: 0",
        "",
        "## Gate conditions (pre-registered, default G2=0.35)",
        "",
        "| condition | value | threshold | pass |",
        "|---|---|---|---|",
    ]
    for k, v in g.items():
        thr = v.get("threshold", v.get("min_count", ""))
        if "fraction" in v:
            val = f"{v['value']} ({v['fraction']})"
            thr = f">={v['min_count']} and >={v['min_fraction']}"
        else:
            val = v["value"]
        lines.append(f"| {k} | {val} | {thr} | {v['pass']} |")
    lines += [
        "",
        "## Beat pools",
        "",
        f"- fit: n={pools['fit']['n_sampled']} "
        f"by_class={pools['fit']['sampled_by_class']} "
        f"records={pools['fit']['n_records_sampled']} "
        f"avail={pools['fit']['stats']['beats_available_by_class']} "
        f"load_errors={pools['fit']['stats']['load_errors']} "
        f"flatline_E1={pools['fit']['stats']['flatline_records_E1']} "
        f"E2={pools['fit']['stats']['nonfinite_beats_E2']}",
        f"- donor: n={pools['donor']['n_sampled']} "
        f"by_class={pools['donor']['sampled_by_class']} "
        f"records={pools['donor']['n_records_sampled']} "
        f"records_by_class={pools['donor']['n_records_by_class']} "
        f"avail={pools['donor']['stats']['beats_available_by_class']} "
        f"load_errors={pools['donor']['stats']['load_errors']} "
        f"flatline_E1={pools['donor']['stats']['flatline_records_E1']} "
        f"E2={pools['donor']['stats']['nonfinite_beats_E2']}",
        f"- val: n={pools['val']['n_sampled']} "
        f"by_class={pools['val']['sampled_by_class']} "
        f"records={pools['val']['n_records_sampled']} "
        f"avail={pools['val']['stats']['beats_available_by_class']} "
        f"load_errors={pools['val']['stats']['load_errors']} "
        f"flatline_E1={pools['val']['stats']['flatline_records_E1']} "
        f"E2={pools['val']['stats']['nonfinite_beats_E2']}",
        "",
        "## Val metrics (T=80, standard config)",
        "",
        f"- val accuracy: {vm['accuracy']:.4f} ({vm['accuracy_by_class']})",
        f"- issued: {vm['issued_count']}/{vm['n_cases']} = "
        f"{vm['issued_fraction']:.4f}",
        f"- L3+^pool: {vm['L3plus_count']}/{vm['n_cases']} = "
        f"{vm['L3plus_rate']:.4f}",
        f"- transport among issued: "
        f"{vm['transport_among_issued_count']}/{vm['issued_count']} = "
        f"{vm['transport_among_issued_rate']:.4f}",
        f"- specificity among issued: "
        f"{vm['specificity_among_issued_count']}/{vm['issued_count']} = "
        f"{vm['specificity_among_issued_rate']:.4f}",
        f"- L4+^pool: {vm['L4plus_count']}; L5+^pool: {vm['L5plus_count']} "
        "(secondary only)",
        f"- failure reasons: {vm['failure_reason_counts']}",
        f"- mask lengths issued: {vm['mask_length_counts']}",
        f"- pooled donor distinct records: "
        f"{vm['pooled_donor_records_distinct_counts']}; "
        f"min={vm['min_pooled_donor_records_issued']}",
        f"- per-class: {vm['by_true_class']}",
        f"- pred==true strat: {vm['stratified_pred_eq_true']}",
        f"- val distinct records: {vm['distinct_val_records']}",
        "",
        "## Fixed gate-blind policy (descriptive on val; no tuning)",
        "",
        f"- K=ceil(0.25 n)={pol['K']}; selected issued={pol['selected_issued']}; "
        f"hits={pol['selected_hits_L3plus']}; "
        f"precision={pol['precision_hits_over_K']:.4f}; "
        f"coverage={pol['coverage_issued_over_n']:.4f}; "
        f"all_K_issued={pol['all_K_issued']}; "
        f"descriptive criterion2 pass={pol['criterion2_descriptive_pass_ge0.80']}",
        "",
        "## Timings (seconds)",
        "",
        f"- {report['timings']}",
        "",
        "## Blockers / not done / disclosure",
        "",
    ]
    for b in report["blockers"]:
        lines.append(f"- {b}")
    lines += [
        "",
        "## Notes",
        "",
        "- `.mat` loaded with `scipy.io.loadmat` key `val`; `.hea` verified "
        "1 signal, 300 Hz, length match. Scaling/gain cancels in z-scoring.",
        "- No aeon; `beaconxai/explainer.py` untouched; wrapper copy SHA "
        f"`{lock_manifest['wrapper_sha256']}`.",
        "- This is TRAIN-only preflight; no TEST card was produced.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
