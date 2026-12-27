#!/usr/bin/env python3
"""Sleep-EDF TRAIN-only preflight runner (arch4 working-panel voting).

Uses only fit/donor/val arrays built by build_dataset.py from SHA-verified
cache; no TEST bytes are read.  Writes report.json/summary.md/RUN_LOG.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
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

import sleepedf_io as sio  # noqa: E402
from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier  # noqa: E402
from arch4_wrapper import Arch4Explainer  # noqa: E402
from pool_transport_wrapper import (  # noqa: E402
    GATE_VERSION,
    select_pooled_heldout,
)

warnings.filterwarnings("ignore")

CASE_SEED = 2026122806
RANDOM_POLICY_SEED = 2026122807
BOOTSTRAP_SEED = 2026122810
LABEL_PERM_SEED = 2026122811
MODEL_SEED = 20261219
LENGTHS = (5, 7, 9, 12, 16, 20, 24, 38, 60, 82, 120, 165, 225)
CONFIG_KW = dict(
    lengths=LENGTHS, budget=25, n_random=100,
    specificity_threshold=0.10, taper=2, noise_std_fraction=0.10,
    noise_repeats=5, delay_fraction=0.10, max_changed_fraction=0.35,
    max_intervals=1, beam_width=15, min_mask_fraction=0.0,
    selector="ranked_cal", candidate_selection="length_balanced",
)
PANEL, VOTE = 6, 3
TRANSPORT_M, TRANSPORT_K = 8, 4
SUPPORT_NEEDED = PANEL + TRANSPORT_M
GATE = {"G1_acc": 0.75, "G2_L3plus": 0.35, "G3_transport_issued": 0.50,
        "G4_specificity_issued": 0.85, "G5_issued_count": 20,
        "G5_issued_fraction": 0.50}

_G: dict[str, Any] = {}


class FeatureExtraTrees:
    def __init__(self, n_estimators=300, seed=MODEL_SEED, n_jobs=-1):
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators, max_features="sqrt",
            min_samples_leaf=1, random_state=seed, n_jobs=n_jobs)
        self.n_calls_windows = 0

    def fit(self, windows, y):
        X = time_series_window_features(windows, n_fft_bands=4)
        self.clf.fit(X, y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows):
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        self.n_calls_windows += len(arr)
        X = time_series_window_features(arr, n_fft_bands=4)
        return np.asarray(self.clf.predict_proba(X), dtype=np.float64)

    def predict(self, windows):
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def make_cfg(ci: int) -> BeaconConfig:
    return BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED + ci))


def _base_row(rec, ci, *, pred, target, probs, margin, issued, tp, spec,
              l3, l4, l5, failure_reason, intervals, pool_info, gates=None):
    return {
        "case_index": ci, "subject": rec["subject"],
        "subject_int": int(rec["subject_int"]),
        "record_code": rec["record_code"], "stage": rec["stage"],
        "onset_s": float(rec["onset_s"]),
        "epoch_start_sample": int(rec["epoch_start_sample"]),
        "y": int(rec["y"]), "pred": int(pred), "target": int(target),
        "probs_before": [float(v) for v in probs],
        "margin_before": float(margin), "issued": bool(issued),
        "transport_pass": bool(tp), "specificity_calibrated": bool(spec),
        "L3plus_pool": bool(l3), "L4plus_pool": bool(l4),
        "L5plus_pool": bool(l5), "failure_reason": str(failure_reason),
        "intervals": intervals, "gates": gates or {},
        **pool_info,
    }


def run_one_case(model, donor_X, donor_y, donor_codes, val_X, rec, ci):
    if int(rec["case_index"]) != ci:
        raise RuntimeError("case_index mismatch")
    x = np.asarray(val_X[ci], dtype=float)
    probs = model.predict_proba(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    ps = np.sort(np.asarray(probs, dtype=float))[::-1]
    margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
    if not np.isfinite(margin) or margin < 0:
        return _base_row(
            rec, ci, pred=pred, target=target, probs=probs, margin=margin,
            issued=False, tp=False, spec=False, l3=False, l4=False, l5=False,
            failure_reason="invalid_margin", intervals=[],
            pool_info={"fallback_used": None, "pool_eligible_donors": None,
                       "pool_distinct_donor_records": None})
    cfg = make_cfg(ci)
    ex = Arch4Explainer(
        model, donor_X, donor_y, donor_records=donor_codes, config=cfg,
        transport_m=TRANSPORT_M, transport_k=TRANSPORT_K,
        working_panel_size=PANEL, working_vote_threshold=VOTE,
        fallback_enabled=True)
    try:
        pool_ids = [int(v) for v in ex._donor_indices(target, x)]
        n_pool = len(pool_ids)
        n_distinct_pool = len({int(donor_codes[i]) for i in pool_ids})
        insufficient = bool(n_pool < SUPPORT_NEEDED or n_distinct_pool < 2)
        pool_info = {
            "fallback_used": insufficient,
            "insufficient_donor_support": insufficient,
            "pool_eligible_donors": int(n_pool),
            "pool_distinct_donor_records": int(n_distinct_pool),
            "support_needed_donors": int(SUPPORT_NEEDED),
            "n_working_donors": None,
            "n_distinct_pooled_donor_subjects": None,
            "wrapper_error": None,
        }
        t0 = time.time()
        try:
            card = ex.explain(x, target=target, source_id=ci)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            kind = ("pooled_donor_shortage"
                    if ("eligible held-out donors" in msg
                        or "pooled held-out donors" in msg)
                    else "wrapper_exception")
            pool_info["wrapper_error"] = msg[:500]
            return _base_row(
                rec, ci, pred=pred, target=target, probs=probs,
                margin=margin, issued=False, tp=False, spec=False,
                l3=False, l4=False, l5=False, failure_reason=kind,
                intervals=[], pool_info=pool_info,
                gates={"error": msg[:500]})
        elapsed = time.time() - t0
        cd = card.to_dict()
        if int(cd.get("target_class")) != target:
            raise RuntimeError("target mismatch")
        gates = cd.get("gates") or {}
        sel_iv = [list(map(int, iv)) for iv in (cd.get("intervals") or [])]
        cand = next((c for c in (cd.get("candidates") or [])
                     if [list(map(int, iv)) for iv in (c.get("intervals") or [])]
                     == sel_iv), {})
        tp = bool(cand.get("transport_pass", False))
        if bool(gates.get("transport_pass", False)) != tp:
            raise RuntimeError("gate/candidate transport mismatch")
        spec = bool(gates.get("specificity_calibrated", False))
        issued = bool(cd.get("issued"))
        l3 = bool(issued and tp and spec)
        minimal = bool(gates.get("minimal", False))
        seam = bool(gates.get("seam_pass", False))
        noise = bool(gates.get("noise_stable", False))
        delay = bool(gates.get("delay_pass_unchanged", False))
        l4 = bool(l3 and minimal and seam and noise)
        l5 = bool(l4 and delay)
        work_idx = [int(v) for v in cd.get("working_donor_indices", [])]
        held_idx = [int(v) for v in cd.get("heldout_donor_indices", [])]
        donor_codes_sel = [int(v) for v in cand.get("pooled_heldout_donor_records", [])]
        donor_idx = [int(v) for v in cand.get("pooled_heldout_donor_indices", [])]
        counts = cd.get("counts", {})
        if bool(counts.get("fallback_to_baseline")) != insufficient:
            raise RuntimeError("fallback flag mismatch")
        if int(counts.get("pool_eligible_donors", -1)) != n_pool:
            raise RuntimeError("pool size mismatch")
        if int(counts.get("pool_distinct_donor_records", -1)) != n_distinct_pool:
            raise RuntimeError("pool records mismatch")
        if issued:
            if not set(donor_idx).isdisjoint(set(work_idx)):
                raise RuntimeError("pooled overlaps working")
            if len({int(donor_codes[i]) for i in donor_idx}) < 2:
                raise RuntimeError("pooled single distinct donor")
        pool_info.update({
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_donor_codes": donor_codes_sel,
            "n_distinct_pooled_donor_subjects": len(set(donor_codes_sel)),
            "pooled_heldout_donor_indices": donor_idx,
            "working_donor_indices": work_idx,
            "heldout_donor_indices": held_idx,
            "n_working_donors": len(work_idx),
            "mask_length": int(sum(b - a for a, b in sel_iv)),
            "n_candidate_masks": counts.get("n_candidate_masks"),
            "n_audited_candidates": counts.get("n_audited_candidates"),
            "level": int(cd.get("verification_level", 0)),
        })
        row = _base_row(
            rec, ci, pred=pred, target=target, probs=probs, margin=margin,
            issued=issued, tp=tp, spec=spec, l3=l3, l4=l4, l5=l5,
            failure_reason=str(cd.get("failure_reason")),
            intervals=sel_iv, pool_info=pool_info, gates=gates)
        row["seconds"] = round(elapsed, 3)
        return row
    except Exception as exc:  # noqa: BLE001
        return _base_row(
            rec, ci, pred=pred, target=target, probs=probs, margin=margin,
            issued=False, tp=False, spec=False, l3=False, l4=False, l5=False,
            failure_reason="wrapper_verification_error", intervals=[],
            pool_info={"fallback_used": None, "wrapper_error": str(exc)[:500]})


def _worker_init(model, donor_X, donor_y, donor_codes, val_X, val_meta):
    _G.update(model=model, donor_X=donor_X, donor_y=donor_y,
              donor_codes=donor_codes, val_X=val_X, val_meta=val_meta)


def _worker_case(ci):
    return run_one_case(_G["model"], _G["donor_X"], _G["donor_y"],
                        _G["donor_codes"], _G["val_X"],
                        _G["val_meta"][ci], ci)


def run_cases(model, donor_X, donor_y, donor_codes, val_X, val_meta, jobs):
    if jobs <= 1:
        _worker_init(model, donor_X, donor_y, donor_codes, val_X, val_meta)
        return [_worker_case(ci) for ci in range(len(val_meta))]
    results = [None] * len(val_meta)
    with cf.ProcessPoolExecutor(
            max_workers=jobs, initializer=_worker_init,
            initargs=(model, donor_X, donor_y, donor_codes, val_X,
                      val_meta)) as ex:
        futs = {ex.submit(_worker_case, ci): ci
                for ci in range(len(val_meta))}
        for k, fut in enumerate(cf.as_completed(futs), 1):
            ci = futs[fut]
            results[ci] = fut.result()
            if k % 10 == 0 or k == len(val_meta):
                print(f"val card {k}/{len(val_meta)}", flush=True)
    return results


def summarize_val(results, y):
    n = len(results)
    preds = np.asarray([r["pred"] for r in results], dtype=int)
    acc = float(np.mean(preds == y)) if n else 0.0
    acc_by_class = {str(c): (float(np.mean([r["pred"] == r["y"]
                                            for r in results if r["y"] == c]))
                             if any(r["y"] == c for r in results) else None)
                    for c in (0, 1)}
    bal = (float(np.mean([v for v in acc_by_class.values() if v is not None]))
           if all(v is not None for v in acc_by_class.values()) else None)
    issued = [r for r in results if r["issued"]]
    n_issued = len(issued)
    reasons: dict[str, int] = {}
    for r in results:
        reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1
    per_subj: dict[str, dict[str, int]] = {}
    for r in results:
        d = per_subj.setdefault(r["subject"], {"n": 0, "issued": 0,
                                               "L3plus": 0,
                                               "pred_eq_true": 0})
        d["n"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["pred_eq_true"] += int(r["pred"] == r["y"])
    l3 = sum(1 for r in results if r["L3plus_pool"])
    top_share = (max(v["L3plus"] for v in per_subj.values()) / l3) if l3 else None
    fallback_used = sum(1 for r in results if r.get("fallback_used") is True)
    return {
        "n_cases": n,
        "n_wake": int(np.sum(y == 0)), "n_sleep": int(np.sum(y == 1)),
        "accuracy": acc, "balanced_accuracy": bal,
        "accuracy_by_class": acc_by_class,
        "issued_count": n_issued, "issued_fraction": n_issued / n if n else 0.0,
        "transport_among_issued_count": sum(1 for r in issued if r["transport_pass"]),
        "transport_among_issued_rate": (sum(1 for r in issued if r["transport_pass"]) / n_issued) if n_issued else 0.0,
        "specificity_among_issued_count": sum(1 for r in issued if r["specificity_calibrated"]),
        "specificity_among_issued_rate": (sum(1 for r in issued if r["specificity_calibrated"]) / n_issued) if n_issued else 0.0,
        "L3plus_count": l3, "L3plus_rate": l3 / n if n else 0.0,
        "L4plus_count": sum(1 for r in results if r["L4plus_pool"]),
        "L5plus_count": sum(1 for r in results if r["L5plus_pool"]),
        "failure_reason_counts": dict(sorted(reasons.items())),
        "fallback_used_count": fallback_used,
        "per_subject": per_subj,
        "distinct_val_subjects": len(per_subj),
        "L3plus_hits_top_subject_share": top_share,
        "pooled_donor_distinct_subject_counts": {
            str(k): sum(1 for r in issued
                        if r.get("n_distinct_pooled_donor_subjects") == k)
            for k in sorted({r.get("n_distinct_pooled_donor_subjects")
                             for r in issued}
                            - {None})},
        "min_pooled_donor_subjects_issued": min(
            (r.get("n_distinct_pooled_donor_subjects") for r in issued
             if r.get("n_distinct_pooled_donor_subjects") is not None),
            default=None),
        "mean_seconds_per_card": float(np.mean([r.get("seconds", 0.0)
                                                for r in results])) if n else None,
    }


def policy_score(r):
    m = float(r["margin_before"])
    return m if (r["issued"] and np.isfinite(m) and m >= 0) else -np.inf


def evaluate_fixed_policy(results):
    n = len(results)
    K = int(math.ceil(0.25 * n))
    order = sorted(range(n), key=lambda i: (-policy_score(results[i]),
                                           int(results[i]["case_index"])))
    Q = order[:K]
    sel = [results[i] for i in Q]
    q_iss = sum(1 for r in sel if r["issued"])
    hits = sum(1 for r in sel if r["L3plus_pool"])
    prec = hits / K if K else 0.0
    return {"n": n, "K": K, "selected_case_indices": [int(results[i]["case_index"]) for i in Q],
            "selected_issued": q_iss, "selected_hits_L3plus": hits,
            "coverage_issued_over_n": q_iss / n if n else 0.0,
            "precision_hits_over_K": prec,
            "all_K_issued": bool(q_iss == K),
            "required_hits_ge_ceil_0.8K": int(math.ceil(0.8 * K)),
            "criterion2_descriptive_pass": bool(q_iss == K and hits >= math.ceil(0.8 * K)),
            "note": "val top-25% is descriptive only; fixed rule not tuned"}


def random_policy_control(results, draws=10000):
    n = len(results)
    K = int(math.ceil(0.25 * n))
    hits = np.asarray([int(r["L3plus_pool"]) for r in results], dtype=int)
    issued = np.asarray([int(r["issued"]) for r in results], dtype=int)
    rng = np.random.default_rng(RANDOM_POLICY_SEED)
    h = np.zeros(draws, dtype=int)
    iss = np.zeros(draws, dtype=int)
    for d in range(draws):
        pick = rng.choice(n, size=K, replace=False)
        h[d] = int(hits[pick].sum())
        iss[d] = int(issued[pick].sum())
    out = {"n": n, "K": K, "draws": draws, "seed": RANDOM_POLICY_SEED,
           "all_val": {"precision_mean": float((h / K).mean()),
                       "precision_p95": float(np.percentile(h / K, 95)),
                       "precision_p99": float(np.percentile(h / K, 99)),
                       "hits_mean": float(h.mean()),
                       "all_K_issued_fraction": float(np.mean(iss == K))}}
    idx = np.where(issued == 1)[0]
    if len(idx) >= K:
        h2 = np.zeros(draws, dtype=int)
        for d in range(draws):
            pick = rng.choice(idx, size=K, replace=False)
            h2[d] = int(hits[pick].sum())
        out["issued_only"] = {"n_issued": int(len(idx)),
                              "precision_mean": float((h2 / K).mean()),
                              "precision_p95": float(np.percentile(h2 / K, 95)),
                              "hits_mean": float(h2.mean())}
    return out


def spectral_control(X, y):
    from numpy.fft import rfft, rfftfreq
    fs = 25.0
    X = np.asarray(X, dtype=float).reshape(len(X), -1)
    y = np.asarray(y, dtype=int)
    freqs = rfftfreq(X.shape[1], d=1.0 / fs)
    P = np.abs(rfft(X, axis=1)) ** 2
    bands = {"delta": (0.5, 4.0), "theta": (4.0, 8.0),
             "alpha": (8.0, 12.5)}
    tot_mask = (freqs >= 0.5) & (freqs <= 12.5)
    tot = P[:, tot_mask].sum(axis=1) + 1e-30
    out = {"fs": fs, "n": int(len(X)),
           "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())}}
    med = {}
    for name, (lo, hi) in bands.items():
        m = (freqs >= lo) & (freqs < hi)
        rel = P[:, m].sum(axis=1) / tot
        med[name] = {"sleep_median": float(np.median(rel[y == 1])),
                     "wake_median": float(np.median(rel[y == 0]))}
        out[name] = med[name]
    stop = bool(
        med["delta"]["sleep_median"] < med["delta"]["wake_median"]
        and med["theta"]["sleep_median"] < med["theta"]["wake_median"])
    out["both_delta_theta_reversed"] = stop
    return out


def determinism_check(model, donor_X, donor_y, donor_codes, val_X, val_meta,
                      results, cases=(0, 1)):
    out = []
    for ci in cases:
        if ci >= len(val_meta):
            continue
        r1 = results[ci]
        r2 = run_one_case(model, donor_X, donor_y, donor_codes, val_X,
                          val_meta[ci], ci)
        same = (r1["issued"] == r2["issued"]
                and r1["intervals"] == r2["intervals"]
                and r1["pred"] == r2["pred"]
                and r1["failure_reason"] == r2["failure_reason"])
        out.append({"case_index": ci, "identical": bool(same),
                    "issued": r1["issued"], "intervals": r1["intervals"]})
    return out


def guard_self_test(rows, guard):
    """Exercise arm/filename/SHA/URL guard paths with metadata only."""
    evidence = {}
    test_rows = [r for r in rows if r["arm"] == "TEST"]
    if not test_rows:
        return {"error": "no TEST rows in TSV"}
    tr = test_rows[0]
    checks = {}
    # 1 arm == TEST
    row = dict(rows[0]); row["arm"] = "TEST"
    try:
        sio.guard_row(row, guard, "selftest_arm"); checks["arm"] = False
    except sio.TestGuardError:
        checks["arm"] = True
    # 2 record/subject code
    for key in ("record_code", "subject"):
        row = dict(rows[0]); row[key] = tr[key]
        try:
            sio.guard_row(row, guard, f"selftest_{key}")
            checks[key] = False
        except sio.TestGuardError:
            checks[key] = True
    # 3 filename
    for key in ("psg_file", "hyp_file"):
        row = dict(rows[0]); row[key] = tr[key]
        try:
            sio.guard_row(row, guard, f"selftest_{key}")
            checks[key] = False
        except sio.TestGuardError:
            checks[key] = True
    # 4 sha
    for key in ("psg_sha256", "hyp_sha256"):
        row = dict(rows[0]); row[key] = tr[key]
        try:
            sio.guard_row(row, guard, f"selftest_{key}")
            checks[key] = False
        except sio.TestGuardError:
            checks[key] = True
    # 5 URL
    try:
        sio.guard_url(f"{sio.BASE_URL}/{tr['psg_file']}", guard, "selftest_url")
        checks["url"] = False
    except sio.TestGuardError:
        checks["url"] = True
    evidence = {"checks": checks, "all_rejected": bool(all(checks.values())),
                "test_rows_in_metadata": len(test_rows)}
    return evidence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    rows, guard = sio.load_selected_records()
    allowed = sio.allowed_rows(rows, guard)
    gst = guard_self_test(rows, guard)
    print("guard self-test:", gst, flush=True)
    data_dir = HERE / "dataset"
    fit_X = np.load(data_dir / "fit.npz")["X"].astype(np.float32)
    fit_y = np.load(data_dir / "fit.npz")["y"].astype(int)
    don_X = np.load(data_dir / "donor.npz")["X"].astype(np.float32)
    don_y = np.load(data_dir / "donor.npz")["y"].astype(int)
    val_X = np.load(data_dir / "val.npz")["X"].astype(np.float32)
    val_y = np.load(data_dir / "val.npz")["y"].astype(int)
    val_meta = json.loads((data_dir / "val_meta.json").read_text())
    donor_meta = json.loads((data_dir / "donor_meta.json").read_text())
    donor_codes = np.asarray([int(m["subject_int"]) for m in donor_meta],
                             dtype=int)
    if args.limit:
        val_X = val_X[:args.limit]; val_y = val_y[:args.limit]
        val_meta = val_meta[:args.limit]
    print(f"data: fit={fit_X.shape} donor={don_X.shape} val={val_X.shape}",
          flush=True)
    model = FeatureExtraTrees(n_estimators=300, seed=MODEL_SEED,
                              n_jobs=1).fit(fit_X, fit_y)
    print(f"fit done ({time.time()-t0:.1f}s)", flush=True)
    arm = [r for r in allowed if r["arm"] == "val"]
    results = run_cases(model, don_X, don_y, donor_codes, val_X, val_meta,
                        args.jobs)
    vm = summarize_val(results, val_y)
    print("val summary:", {k: vm[k] for k in (
        "n_cases", "accuracy", "balanced_accuracy", "issued_count",
        "issued_fraction", "L3plus_rate", "transport_among_issued_rate",
        "specificity_among_issued_rate", "failure_reason_counts",
        "fallback_used_count")}, flush=True)
    fixed = evaluate_fixed_policy(results)
    rand = random_policy_control(results, draws=10000)
    spec = spectral_control(fit_X, fit_y)
    rng = np.random.default_rng(LABEL_PERM_SEED)
    perm_y = rng.permutation(fit_y)
    model_perm = FeatureExtraTrees(n_estimators=300, seed=MODEL_SEED,
                                   n_jobs=1).fit(fit_X, perm_y)
    perm_probs = model_perm.predict_proba(val_X)
    perm_pred = np.argmax(perm_probs, axis=1)
    perm_acc = float(np.mean(perm_pred == val_y)) if len(val_y) else None
    perm_stop = bool(perm_acc is not None and perm_acc > 0.65)
    det = determinism_check(model, don_X, don_y, donor_codes, val_X, val_meta,
                            results) if not args.limit else []
    gate = {
        "G1_acc": bool(vm["balanced_accuracy"] is not None
                       and vm["balanced_accuracy"] >= GATE["G1_acc"]),
        "G2_L3plus": bool(vm["L3plus_rate"] >= GATE["G2_L3plus"]),
        "G3_transport_issued": bool(vm["transport_among_issued_rate"]
                                    >= GATE["G3_transport_issued"]),
        "G4_specificity_issued": bool(vm["specificity_among_issued_rate"]
                                      >= GATE["G4_specificity_issued"]),
        "G5_issued": bool(vm["issued_count"] >= GATE["G5_issued_count"]
                          and vm["issued_fraction"] >= GATE["G5_issued_fraction"]),
    }
    gate["all_pass"] = bool(all(gate.values()))
    report = {
        "dataset": "Sleep-EDF Expanded v1.0.0 SC subset (40 records/40 subjects; fit 23/donor 6/val 5/TEST 6)",
        "preflight": "TRAIN/val only; no TEST bytes read",
        "guard_self_test": gst,
        "test_guard_blocked_counts": guard.get("blocked_counts"),
        "cache_verify": (sio.verify_cache(sio.DEFAULT_CACHE, HERE)
                         if (sio.DEFAULT_CACHE.exists()
                             and any(sio.DEFAULT_CACHE.glob("*.edf")))
                         else json.loads((HERE / "dataset_build_stats.json").read_text()).get("verify_cache")),
        "dataset_paths": {"fit": fit_X.shape, "donor": don_X.shape,
                          "val": val_X.shape},
        "model": "extra_trees_current12",
        "model_seed": MODEL_SEED,
        "config": {k: list(v) if isinstance(v, tuple) else v
                   for k, v in CONFIG_KW.items()},
        "val_summary": vm,
        "fixed_policy_val_descriptive": fixed,
        "random_policy_control": rand,
        "spectral_control_fit": spec,
        "label_permutation": {"seed": LABEL_PERM_SEED,
                              "val_accuracy": perm_acc,
                              "pipeline_leak_stop": perm_stop},
        "determinism": det,
        "gate_conditions": gate,
        "decision": "PREFLIGHT_GATE_PASS" if gate["all_pass"] else "PREFLIGHT_GATE_FAIL_NO_BURN",
        "test_unread": True,
        "seconds": round(time.time() - t0, 1),
        "hashes": {p.name: sha(p) for p in (
            HERE / "sleepedf_io.py", HERE / "arch4_wrapper.py",
            HERE / "pool_transport_wrapper.py", HERE / "run_sleepedf_arch4.py",
            HERE / "build_dataset.py",
            sio.PROTOCOL_DIR / "PROTOCOL_DRAFT.md",
            sio.PROTOCOL_DIR / "SELECTED_RECORDS.tsv") if p.exists()},
    }
    # arrays not serialized in report
    with open(HERE / "report.json", "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    with open(HERE / "arch4_results.json", "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print("gate:", gate, flush=True)
    print("decision:", report["decision"], flush=True)
    print(f"wrote report.json ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
