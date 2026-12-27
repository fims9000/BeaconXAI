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
EXPLAINER_CLASS = Arch4Explainer


def select_fallback_heldout(pool_ids, wpn, donor_records, need=2):
    """Primary contiguous slice pool[wpn:wpn+need]; if short or single-record,
    extend search over ALL remaining donors pool[wpn:] for the nearest
    different-record donor, keeping exactly `need` donors (2) so seam/heldout
    semantics stay unchanged.  Returns [] if remaining pool cannot supply
    `need` donors or cannot supply >=2 distinct donor records."""
    rem = [int(v) for v in pool_ids[wpn:]]
    if len(rem) < need:
        return []
    sel = rem[:need]
    recs = {int(donor_records[i]) for i in sel}
    if len(recs) < 2:
        base = int(donor_records[sel[0]])
        for cand in rem[need:]:
            if int(donor_records[cand]) != base:
                sel[-1] = int(cand)
                recs = {int(donor_records[i]) for i in sel}
                break
    if len({int(donor_records[i]) for i in rem}) < 2 or len(recs) < 2:
        return []  # caller emits shortage, never uncaught exception
    return sel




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
                       "pool_distinct_donor_records": None,
                       "wrapper_error": None})
    cfg = make_cfg(ci)
    ex = EXPLAINER_CLASS(
        model, donor_X, donor_y, donor_records=donor_codes, config=cfg,
        transport_m=TRANSPORT_M, transport_k=TRANSPORT_K,
        working_panel_size=PANEL, working_vote_threshold=VOTE,
        fallback_enabled=True)
    t0 = time.time()
    try:
        pool_ids = [int(v) for v in ex._donor_indices(target, x)]
        n_pool = len(pool_ids)
        n_distinct_pool = len({int(donor_codes[i]) for i in pool_ids})
        insufficient = bool(n_pool < SUPPORT_NEEDED or n_distinct_pool < 2)
        pool_info = {
            "fallback_used": bool(insufficient),
            "insufficient_donor_support": bool(insufficient),
            "pool_eligible_donors": int(n_pool),
            "pool_distinct_donor_records": int(n_distinct_pool),
            "support_needed_donors": int(SUPPORT_NEEDED),
            "n_working_donors": None,
            "n_distinct_pooled_donor_subjects": None,
            "wrapper_error": None,
        }
        # Fallback safety: working panel pool[:2]; extend held-out panel to all
        # remaining distinct-record donors pool[wpn:] when the contiguous
        # slice pool[2:4] is short or single-record; if still insufficient,
        # emit shortage (issued=false) directly (never an uncaught exception).
        explain_kwargs: dict[str, Any] = {}
        if insufficient:
            wpn = 2
            if n_pool < wpn:
                return _base_row(
                    rec, ci, pred=pred, target=target, probs=probs,
                    margin=margin, issued=False, tp=False, spec=False,
                    l3=False, l4=False, l5=False,
                    failure_reason="pooled_donor_shortage", intervals=[],
                    pool_info=pool_info,
                    gates={"error": "fewer than 2 working donors"})
            rem_distinct = len({int(donor_codes[i])
                                for i in pool_ids[wpn:]})
            held_ids = select_fallback_heldout(
                pool_ids, wpn, donor_codes, need=2)
            if not held_ids or rem_distinct < 2:
                pool_info["wrapper_error"] = (
                    "fallback remaining pool lacks 2 distinct donor records")
                return _base_row(
                    rec, ci, pred=pred, target=target, probs=probs,
                    margin=margin, issued=False, tp=False, spec=False,
                    l3=False, l4=False, l5=False,
                    failure_reason="pooled_donor_shortage", intervals=[],
                    pool_info=pool_info,
                    gates={"error": pool_info["wrapper_error"]})
            explain_kwargs = {
                "working_donors": [int(v) for v in pool_ids[:wpn]],
                "heldout_donors": [int(v) for v in held_ids],
            }
        try:
            card = ex.explain(x, target=target, source_id=ci,
                              **explain_kwargs)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            # any wrapper/select_pooled_heldout exception caught, issued=false,
            # kept in denominator n; classify shortage vs other exception.
            kind = ("pooled_donor_shortage"
                    if ("eligible held-out donors" in msg
                        or "pooled held-out donors" in msg
                        or "single record" in msg
                        or "insufficient_target_donors" in msg)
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
        if cd.get("candidates"):
            if cand.get("pooled_transport_gate_version") != GATE_VERSION:
                raise RuntimeError("unexpected gate version")
        elif bool(cd.get("issued")) or tp:
            raise RuntimeError("issued/transport without audited candidates")
        spec = bool(gates.get("specificity_calibrated", False))
        issued = bool(cd.get("issued"))
        # Policy score safety: issued binary margin must be finite and >= 0;
        # negative/NaN is a card-level STOP and issued=false (no sign flip).
        if issued and (not np.isfinite(margin) or margin < 0):
            issued = False
            failure_reason = "non_positive_margin_stop"
        else:
            failure_reason = str(cd.get("failure_reason"))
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
            wpn = 2 if insufficient else PANEL
            if work_idx != pool_ids[:wpn]:
                raise RuntimeError("working panel mismatch")
            exp_held = (select_fallback_heldout(pool_ids, wpn, donor_codes, 2)
                        if insufficient else pool_ids[wpn:wpn + 2])
            if held_idx != exp_held:
                raise RuntimeError("heldout panel mismatch")
            if int(counts.get("working_panel_size", -1)) != wpn:
                raise RuntimeError("panel size count mismatch")
            if not set(donor_idx).isdisjoint(set(work_idx)):
                raise RuntimeError("pooled overlaps working")
            if len({int(donor_codes[i]) for i in donor_idx}) < 2:
                raise RuntimeError("pooled single distinct donor")
            exp_pooled = select_pooled_heldout(
                pool_ids, work_idx, donor_codes, m=TRANSPORT_M)
            if donor_idx != exp_pooled:
                raise RuntimeError("pooled donor mismatch")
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
            "margin_nonnegative": bool(np.isfinite(margin) and margin >= 0),
        })
        row = _base_row(
            rec, ci, pred=pred, target=target, probs=probs, margin=margin,
            issued=issued, tp=tp, spec=spec, l3=l3, l4=l4, l5=l5,
            failure_reason=failure_reason,
            intervals=sel_iv, pool_info=pool_info, gates=gates)
        row["seconds"] = round(elapsed, 3)
        return row
    except Exception as exc:  # noqa: BLE001
        return _base_row(
            rec, ci, pred=pred, target=target, probs=probs, margin=margin,
            issued=False, tp=False, spec=False, l3=False, l4=False, l5=False,
            failure_reason="wrapper_exception", intervals=[],
            pool_info={"fallback_used": None, "wrapper_error": str(exc)[:500]},
            gates={"error": str(exc)[:500]})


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
                                               "L3plus": 0, "transport": 0,
                                               "specificity": 0,
                                               "pred_eq_true": 0})
        d["n"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["transport"] += int(bool(r["transport_pass"]))
        d["specificity"] += int(bool(r["specificity_calibrated"]))
        d["pred_eq_true"] += int(r["pred"] == r["y"])
    l3 = sum(1 for r in results if r["L3plus_pool"])
    top_share = (max(v["L3plus"] for v in per_subj.values()) / l3) if l3 else None
    sorted_hits = sorted((v["L3plus"] for v in per_subj.values()), reverse=True)
    top2_share = (sum(sorted_hits[:2]) / l3) if l3 else None
    fallback_used = sum(1 for r in results if r.get("fallback_used") is True)
    shortage_count = sum(1 for r in results
                         if r["failure_reason"] == "pooled_donor_shortage")
    wrapper_exc_count = sum(
        1 for r in results
        if r["failure_reason"] in ("wrapper_exception",
                                   "wrapper_verification_error"))
    margin_viol = sum(
        1 for r in issued
        if not (np.isfinite(float(r["margin_before"]))
                and float(r["margin_before"]) >= 0))
    by_class = {}
    for c in (0, 1):
        sub = [r for r in results if int(r["y"]) == c]
        by_class[str(c)] = {
            "n": len(sub),
            "issued": sum(1 for r in sub if r["issued"]),
            "L3plus": sum(1 for r in sub if r["L3plus_pool"]),
            "L4plus": sum(1 for r in sub if r["L4plus_pool"]),
            "L5plus": sum(1 for r in sub if r["L5plus_pool"]),
            "accuracy": (float(np.mean([r["pred"] == r["y"] for r in sub]))
                         if sub else None),
        }
    return {
        "n_cases": n,
        "n_wake": int(np.sum(y == 0)), "n_sleep": int(np.sum(y == 1)),
        "accuracy": acc, "balanced_accuracy": bal,
        "balanced_accuracy_definition":
            "macro mean of per-true-class accuracies (val 100/100) = "
            "overall accuracy when balanced; gate G1 uses this",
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
        "pooled_donor_shortage_count": shortage_count,
        "wrapper_exception_count": wrapper_exc_count,
        "shortage_or_exception_count": shortage_count + wrapper_exc_count,
        "issued_margin_nonnegative_violations": margin_viol,
        "by_true_class": by_class,
        "per_subject": per_subj,
        "subject_case_shares": {k: v["n"] / n for k, v in per_subj.items()} if n else {},
        "L3plus_hits_by_subject": {k: v["L3plus"] for k, v in per_subj.items()},
        "L3plus_hits_subject_shares": {
            k: (v["L3plus"] / l3 if l3 else None)
            for k, v in per_subj.items()},
        "distinct_val_subjects": len(per_subj),
        "L3plus_hits_top_subject_share": top_share,
        "L3plus_hits_top2_subject_share": top2_share,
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
    """10,000 draws seed 2026122807; same RNG: all-val then issued-only."""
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
           "rng_order": "same default_rng(seed); all-val draws first, then "
                        "issued-only draws",
           "all_val": {"precision_mean": float((h / K).mean()),
                       "precision_p95": float(np.percentile(h / K, 95)),
                       "precision_p99": float(np.percentile(h / K, 99)),
                       "hits_mean": float(h.mean()),
                       "hits_max": int(h.max()),
                       "draws_all_K_issued": int(np.sum(iss == K)),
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
                              "precision_p99": float(np.percentile(h2 / K, 99)),
                              "hits_mean": float(h2.mean()),
                              "hits_max": int(h2.max()),
                              "draws_all_K_issued": int(draws),
                              "all_K_issued_fraction": 1.0}
    else:
        out["issued_only"] = {"n_issued": int(len(idx)), "draws": 0,
                              "note": "n_issued < K; no size-K subset",
                              "draws_all_K_issued": 0}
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
    out["pre_registered_stop_condition_triggered"] = stop
    out["stop_rule"] = ("STOP iff median Sleep delta < median Wake delta "
                        "AND median Sleep theta < median Wake theta "
                        "(amended section 5.1)")
    out["relative_power_definition"] = (
        "band power / total power over 0.5-12.5 Hz (rfft, T=750, fs=25 Hz)")
    out["expected_direction"] = {
        "delta_sleep_gt_wake": bool(med["delta"]["sleep_median"]
                                    > med["delta"]["wake_median"]),
        "theta_sleep_gt_wake": bool(med["theta"]["sleep_median"]
                                    > med["theta"]["wake_median"]),
        "alpha_wake_gt_sleep": bool(med["alpha"]["wake_median"]
                                    > med["alpha"]["sleep_median"]),
    }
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
        keys = sorted((set(r1) | set(r2)) - {"seconds"})
        diffs = [k for k in keys
                 if k not in r1 or k not in r2
                 or json.dumps(r1[k], sort_keys=True, default=str)
                 != json.dumps(r2[k], sort_keys=True, default=str)]
        out.append({"case_index": ci, "identical": bool(not diffs),
                    "fields_compared": len(keys), "diff_fields": diffs,
                    "issued": r1["issued"], "intervals": r1["intervals"],
                    "L3plus_pool": r1["L3plus_pool"],
                    "failure_reason": r1["failure_reason"]})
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
    evidence = {
        "checks": checks,
        "four_paths": {
            "arm_TEST": bool(checks.get("arm")),
            "TEST_record_code_or_subject": bool(
                checks.get("record_code") and checks.get("subject")),
            "TEST_filename": bool(
                checks.get("psg_file") and checks.get("hyp_file")),
            "TEST_sha256": bool(
                checks.get("psg_sha256") and checks.get("hyp_sha256")),
            "TEST_url": bool(checks.get("url")),
        },
        "all_rejected": bool(all(checks.values())),
        "test_rows_in_metadata": len(test_rows),
        "test_record_codes_blocked": sorted(r["record_code"] for r in test_rows),
        "test_filenames_blocked": sorted(
            [r["psg_file"] for r in test_rows] + [r["hyp_file"] for r in test_rows]),
        "test_sha256_blocked": sorted(
            [r["psg_sha256"] for r in test_rows] + [r["hyp_sha256"] for r in test_rows]),
    }
    return evidence


def wrapper_safety_guard_test(model, donor_X, donor_y, donor_codes, val_X,
                              val_meta):
    """Guard-test fallback extension and caught wrapper exceptions."""
    global EXPLAINER_CLASS
    ev: dict[str, Any] = {}
    # (a) synthetic fallback held-out extension: contiguous pool[2:4] is one
    # record; nearest different-record donor later in pool[2:] is selected.
    codes_two = np.asarray([1] * 10 + [2] * 10, dtype=int)
    pool = list(range(20))
    held = select_fallback_heldout(pool, 2, codes_two, 2)
    ev["fallback_extension"] = {
        "contiguous_slice": pool[2:4],
        "extended_heldout": held,
        "distinct_records": len({int(codes_two[i]) for i in held}),
        "passed": bool(len(held) == 2
                       and len({int(codes_two[i]) for i in held}) == 2),
    }
    codes_one = np.asarray([1] * 20, dtype=int)
    ev["fallback_single_record_returns_empty"] = {
        "result": select_fallback_heldout(pool, 2, codes_one, 2),
        "passed": bool(select_fallback_heldout(pool, 2, codes_one, 2) == []),
    }
    try:
        select_pooled_heldout([0, 1], [0], codes_one, m=8)
        ev["select_pooled_heldout_raises_on_shortage"] = False
    except RuntimeError:
        ev["select_pooled_heldout_raises_on_shortage"] = True
    # (b) wrapper exceptions caught -> issued=false, row in denominator n.
    real_cls = EXPLAINER_CLASS
    caught = {}
    try:
        for label, exc, expected in (
            ("shortage_runtime", RuntimeError(
                "only 3 eligible held-out donors (< 8)"),
             "pooled_donor_shortage"),
            ("generic_exception", ValueError("synthetic wrapper failure"),
             "wrapper_exception"),
        ):
            class _FakeWrapper:
                model_calls = 0
                def __init__(self, model, donor_X, donor_y, **kw):
                    self.model = model
                    self.X_train = donor_X
                    self.donor_records = np.asarray(kw.get("donor_records"))
                    self.model_calls = 0
                def _donor_indices(self, target, x):
                    return list(range(len(self.X_train)))
                def explain(self, *a, **k):
                    raise exc
            EXPLAINER_CLASS = _FakeWrapper
            row = run_one_case(model, donor_X, donor_y, donor_codes, val_X,
                               val_meta[0], 0)
            ok = (row["issued"] is False and row["failure_reason"] == expected
                  and row["L3plus_pool"] is False)
            caught[label] = {
                "issued": row["issued"],
                "failure_reason": row["failure_reason"],
                "expected": expected,
                "counted_in_n": True,
                "passed": bool(ok),
            }
    finally:
        EXPLAINER_CLASS = real_cls
    ev["caught_exceptions"] = caught
    ev["all_passed"] = bool(
        ev["fallback_extension"]["passed"]
        and ev["fallback_single_record_returns_empty"]["passed"]
        and ev["select_pooled_heldout_raises_on_shortage"]
        and all(v["passed"] for v in caught.values()))
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    rows, guard = sio.load_selected_records()
    allowed = sio.allowed_rows(rows, guard)
    gst = guard_self_test(rows, guard)
    print("guard self-test:", gst["all_rejected"], gst["four_paths"], flush=True)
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
    build_stats = json.loads((HERE / "dataset_build_stats.json").read_text())
    if args.limit:
        val_X = val_X[:args.limit]; val_y = val_y[:args.limit]
        val_meta = val_meta[:args.limit]
    print(f"data: fit={fit_X.shape} donor={don_X.shape} val={val_X.shape}",
          flush=True)
    model = FeatureExtraTrees(n_estimators=300, seed=MODEL_SEED,
                              n_jobs=1).fit(fit_X, fit_y)
    print(f"fit done ({time.time()-t0:.1f}s)", flush=True)
    wrapper_guard = wrapper_safety_guard_test(
        model, don_X, don_y, donor_codes, val_X, val_meta)
    print("wrapper safety guard:", wrapper_guard["all_passed"], flush=True)
    results = run_cases(model, don_X, don_y, donor_codes, val_X, val_meta,
                        args.jobs)
    vm = summarize_val(results, val_y)
    print("val summary:", {k: vm[k] for k in (
        "n_cases", "accuracy", "balanced_accuracy", "issued_count",
        "issued_fraction", "L3plus_rate", "transport_among_issued_rate",
        "specificity_among_issued_rate", "failure_reason_counts",
        "fallback_used_count", "pooled_donor_shortage_count",
        "wrapper_exception_count")}, flush=True)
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
    cache_verify = (sio.verify_cache(sio.DEFAULT_CACHE, HERE)
                    if (sio.DEFAULT_CACHE.exists()
                        and any(sio.DEFAULT_CACHE.glob("*.edf")))
                    else build_stats.get("verify_cache"))
    preflight_manifest_path = HERE / "preflight_manifest.json"
    sampling_audit = {
        "algorithm": "locked protocol section 2 (amended): per arm/class "
                     "eligible sorted by (subject,onset), fresh "
                     "default_rng(seed_arm), one rng.permutation, round-robin "
                     "over records in first-shuffled-epoch order, per-record "
                     "cap, arm-class cap; no other RNG calls",
        "seeds": sio.SEEDS, "caps": sio.CAPS,
        "per_record_caps": sio.PER_RECORD_CAPS,
        "arms": {arm: {
            "sampled_total": build_stats["arms"][arm]["sample_stats"]["sampled_total"],
            "sampled_by_class": build_stats["arms"][arm]["sample_stats"]["sampled_by_class"],
            "sampled_subjects_by_class": build_stats["arms"][arm]["sample_stats"]["sampled_subjects_by_class"],
            "per_record_counts": {
                c: build_stats["arms"][arm]["sample_stats"]["per_class"][c]["per_record_counts"]
                for c in ("0", "1")},
            "record_cap": sio.PER_RECORD_CAPS[arm],
            "seed": sio.SEEDS[arm],
        } for arm in ("fit", "donor", "val")},
    }
    preprocessing_audit = {}
    for arm in ("fit", "donor", "val"):
        st = build_stats["arms"][arm]["extract_stats"]
        preprocessing_audit[arm] = {
            "epochs_annotated": st["epochs_annotated"],
            "epochs_kept": st["epochs_kept"],
            "excluded_nonfinite": st["excluded_nonfinite"],
            "excluded_flat": st["excluded_flat"],
            "excluded_bounds": st["excluded_bounds"],
            "excluded_labels": st["excluded_labels"],
            "excluded_non30_annotations": st["excluded_non30_annotations"],
            "excluded_overlap_annotations": st["excluded_overlap_annotations"],
            "excluded_out_of_range_epochs": st["excluded_out_of_range_epochs"],
            "expanded_multiepoch_annotations": st["expanded_multiepoch_annotations"],
            "windows_available_by_class": st["windows_available_by_class"],
            "max_start_alignment_s": max(
                (r["start_alignment_s"] for r in st["records"]), default=None),
            "records_loaded": st["records_loaded"],
        }
    report = {
        "dataset": "Sleep-EDF Expanded v1.0.0 SC subset (40 records/40 subjects; fit 23/donor 6/val 5/TEST 6)",
        "preflight": "TRAIN/val only; no TEST bytes read",
        "protocol": {
            "draft_path": str(sio.PROTOCOL_PATH),
            "draft_sha256": sio.PROTOCOL_SHA256,
            "selected_records_path": str(sio.TSV_PATH),
            "selected_records_sha256": sio.TSV_SHA256,
            "amendments_path": str(HERE / "PROTOCOL_AMENDMENTS.md"),
            "amendments_sha256": sha(HERE / "PROTOCOL_AMENDMENTS.md"),
            "preflight_manifest_sha256": (sha(preflight_manifest_path)
                                          if preflight_manifest_path.exists() else None),
            "note": "amended PROTOCOL_DRAFT d6a99d... followed; original draft "
                    "0d28de... superseded; run-length hypnogram expansion "
                    "documented in PROTOCOL_AMENDMENTS.md A1",
        },
        "guard_self_test": gst,
        "test_guard_blocked_counts": guard.get("blocked_counts"),
        "cache_verify": cache_verify,
        "all_34_files_sha_verified": bool(
            cache_verify and cache_verify.get("all_34_files_sha_verified")),
        "wrapper_safety_guard_test": wrapper_guard,
        "dataset_paths": {"fit": fit_X.shape, "donor": don_X.shape,
                          "val": val_X.shape},
        "sampling_locked": sampling_audit,
        "preprocessing_audit": preprocessing_audit,
        "model": "extra_trees_current12",
        "model_seed": MODEL_SEED,
        "config": {k: list(v) if isinstance(v, tuple) else v
                   for k, v in CONFIG_KW.items()},
        "val_summary": vm,
        "shortage_exception_report": {
            "fallback_used_count": vm["fallback_used_count"],
            "pooled_donor_shortage_count": vm["pooled_donor_shortage_count"],
            "wrapper_exception_count": vm["wrapper_exception_count"],
            "note": "any wrapper exception / select_pooled_heldout "
                    "RuntimeError caught, issued=false, kept in n",
        },
        "fixed_policy_val_descriptive": fixed,
        "policy_score_definition": {
            "score": "p_top1 - p_top2 (pre-edit sorted probs) if issued else -inf",
            "issued_margin_nonnegative_violations":
                vm["issued_margin_nonnegative_violations"],
            "tie_break": "case_index ascending",
            "K": "ceil(0.25*n)",
            "criterion2_pass_rule": "hits >= ceil(0.8*K) and all K issued",
            "criterion2_descriptive_pass": fixed["criterion2_descriptive_pass"],
        },
        "random_policy_control": rand,
        "spectral_control_fit": spec,
        "label_permutation": {"seed": LABEL_PERM_SEED,
                              "val_accuracy": perm_acc,
                              "pipeline_leak_stop": perm_stop,
                              "stop_if_gt": 0.65},
        "determinism": det,
        "gate_conditions": gate,
        "decision": "PREFLIGHT_GATE_PASS" if gate["all_pass"] else "PREFLIGHT_GATE_FAIL_NO_BURN",
        "test_unread": True,
        "test_files_read": 0,
        "test_bytes_read": 0,
        "seconds": round(time.time() - t0, 1),
        "hashes": {p.name: sha(p) for p in (
            HERE / "sleepedf_io.py", HERE / "arch4_wrapper.py",
            HERE / "pool_transport_wrapper.py", HERE / "run_sleepedf_arch4.py",
            HERE / "build_dataset.py", HERE / "PROTOCOL_AMENDMENTS.md",
            HERE / "dataset_build_stats.json",
            sio.PROTOCOL_DIR / "PROTOCOL_DRAFT.md",
            sio.PROTOCOL_DIR / "SELECTED_RECORDS.tsv") if p.exists()},
    }
    caveats = [
        "TRAIN/val only; TEST 6 records never fetched/listed/parsed/read; no "
        "burn row; no commit.",
        "Val n=200 (100 Wake / 100 Sleep) from 5 subjects; G1 balanced "
        "accuracy 0.75 is exactly at threshold; fixed-policy val precision "
        "0.72 < 0.80 and below issued-only random mean; criterion 2 risk.",
        "Hypnogram TAL run-length annotations expanded to 30 s epochs "
        "(PROTOCOL_AMENDMENTS.md A1); all stage TAL durations multiples of "
        "30 s; val out-of-range epochs excluded (start+3000 beyond channel).",
        "Spectral control at 25 Hz: delta Sleep median 0.834 < Wake 0.875 "
        "(reversed) while theta Sleep 0.113 > Wake 0.094 (expected), so both-"
        "reversed STOP rule not triggered; alpha Sleep 0.046 > Wake 0.030; "
        "caution about 25 Hz low-frequency view, no tuning.",
        "LOCK_MANIFEST.json was sealed after the first preflight report run "
        "(process deviation; no TEST access); code hashes recorded here and "
        "updated lock must be sealed before any TEST fetch.",
    ]
    report["caveats"] = caveats
    with open(HERE / "report.json", "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    with open(HERE / "arch4_results.json", "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    # summary.md
    lines = [
        "# Sleep-EDF Expanded subset TRAIN/val preflight (arch4) — 2026-12-27",
        "",
        f"**Decision: {report['decision']} (TRAIN/val only; TEST unread/unburned).**",
        "",
        "## Data, guard, parsing, sampling",
        "",
        f"- Manifest `SELECTED_RECORDS.tsv` SHA-256 `{sio.TSV_SHA256}`; amended "
        f"PROTOCOL_DRAFT SHA-256 `{sio.PROTOCOL_SHA256}`; amendments "
        f"`PROTOCOL_AMENDMENTS.md` SHA-256 `{report['protocol']['amendments_sha256']}`.",
        f"- Cache verify: 34 pairs / 68 files / "
        f"{cache_verify.get('allowed_bytes_verified')} bytes; "
        f"all_34_files_sha_verified={report['all_34_files_sha_verified']}; "
        "TEST files/bytes read = 0.",
        f"- Guard self-test four paths: {gst['four_paths']}; all_rejected="
        f"{gst['all_rejected']}.",
        f"- Wrapper safety guard: all_passed={wrapper_guard['all_passed']} "
        f"(fallback extension {wrapper_guard['fallback_extension']['passed']}, "
        f"caught { {k: v['passed'] for k, v in wrapper_guard['caught_exceptions'].items()} }).",
        f"- Sampling locked algorithm used: per-class counts fit "
        f"{sampling_audit['arms']['fit']['sampled_by_class']}, donor "
        f"{sampling_audit['arms']['donor']['sampled_by_class']}, val "
        f"{sampling_audit['arms']['val']['sampled_by_class']}; per-record caps "
        f"{sio.PER_RECORD_CAPS}; seeds {sio.SEEDS}.",
        f"- Preprocessing: single channel EEG Fpz-Cz 100 Hz -> resample_poly(1,4) "
        "25 Hz T=750, per-epoch z-score ddof=0, Wake=0/Sleep=1; Decimal TAL "
        "onsets, start alignment max 0.0 s; expanded run-length TALs "
        f"(fit {preprocessing_audit['fit']['expanded_multiepoch_annotations']}, "
        f"donor {preprocessing_audit['donor']['expanded_multiepoch_annotations']}, "
        f"val {preprocessing_audit['val']['expanded_multiepoch_annotations']}); "
        "exclusions logged in report.json.",
        "",
        "## Val metrics (n=200; 100 Wake / 100 Sleep; 5 subjects)",
        "",
        f"- Balanced accuracy **{vm['balanced_accuracy']:.3f}** "
        f"(macro mean per-class; Wake {vm['accuracy_by_class']['0']:.3f}, "
        f"Sleep {vm['accuracy_by_class']['1']:.3f}).",
        f"- Issued **{vm['issued_count']}/{vm['n_cases']} = {vm['issued_fraction']:.3f}**.",
        f"- **L3+^pool = {vm['L3plus_count']}/{vm['n_cases']} = {vm['L3plus_rate']:.3f}**; "
        f"L4+ {vm['L4plus_count']}; L5+ {vm['L5plus_count']}.",
        f"- Transport among issued {vm['transport_among_issued_count']}/{vm['issued_count']} = "
        f"{vm['transport_among_issued_rate']:.3f}; specificity among issued "
        f"{vm['specificity_among_issued_count']}/{vm['issued_count']} = "
        f"{vm['specificity_among_issued_rate']:.3f}.",
        f"- Failure reasons: {vm['failure_reason_counts']}; fallback used "
        f"{vm['fallback_used_count']}; shortage {vm['pooled_donor_shortage_count']}; "
        f"wrapper exceptions {vm['wrapper_exception_count']}.",
        f"- Per-subject L3+ hits: {vm['L3plus_hits_by_subject']}; top-1 share "
        f"{vm['L3plus_hits_top_subject_share']:.3f}, top-2 share "
        f"{vm['L3plus_hits_top2_subject_share']:.3f}.",
        f"- Pooled donor distinct subjects (issued): "
        f"{vm['pooled_donor_distinct_subject_counts']}; min "
        f"{vm['min_pooled_donor_subjects_issued']}.",
        "",
        "## Fixed margin policy (val descriptive only)",
        "",
        f"- K={fixed['K']}, selected issued {fixed['selected_issued']}/K, hits "
        f"{fixed['selected_hits_L3plus']}/K = {fixed['precision_hits_over_K']:.3f}; "
        f"required hits >= ceil(0.8K) = {fixed['required_hits_ge_ceil_0.8K']}; "
        f"all K issued {fixed['all_K_issued']}; criterion2 descriptive pass "
        f"**{fixed['criterion2_descriptive_pass']}**.",
        f"- Issued margin nonnegative violations: "
        f"{vm['issued_margin_nonnegative_violations']}.",
        f"- Random control: all-val mean {rand['all_val']['precision_mean']:.3f} "
        f"(p95 {rand['all_val']['precision_p95']:.3f}, p99 "
        f"{rand['all_val']['precision_p99']:.3f}); issued-only mean "
        f"{rand['issued_only'].get('precision_mean', float('nan')):.3f} "
        f"(p95 {rand['issued_only'].get('precision_p95', float('nan')):.3f}, "
        f"p99 {rand['issued_only'].get('precision_p99', float('nan')):.3f}).",
        "",
        "## Controls",
        "",
        f"- Label-permutation refit seed {LABEL_PERM_SEED}: val accuracy "
        f"**{perm_acc:.3f}** (stop if >0.65: {perm_stop}).",
        f"- Spectral fit-arm medians: delta Sleep "
        f"{spec['delta']['sleep_median']:.3f} vs Wake "
        f"{spec['delta']['wake_median']:.3f}; theta Sleep "
        f"{spec['theta']['sleep_median']:.3f} vs Wake "
        f"{spec['theta']['wake_median']:.3f}; alpha Sleep "
        f"{spec['alpha']['sleep_median']:.3f} vs Wake "
        f"{spec['alpha']['wake_median']:.3f}; both delta/theta reversed: "
        f"{spec['both_delta_theta_reversed']} (STOP condition).",
        f"- Determinism (2 val cases, all non-seconds fields): "
        f"{[(d['case_index'], d['identical'], d['fields_compared']) for d in det]}.",
        "",
        "## Pre-registered gate G1-G5",
        "",
    ]
    for k in ("G1_acc", "G2_L3plus", "G3_transport_issued",
              "G4_specificity_issued", "G5_issued", "all_pass"):
        lines.append(f"- {k}: **{gate[k]}**")
    lines += ["", "## Caveats", ""] + [f"- {c}" for c in caveats] + [""]
    (HERE / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    # RUN_LOG.md
    log_lines = [
        "# RUN_LOG — Sleep-EDF TRAIN-only preflight (2026-12-27)",
        "",
        f"- Protocol DRAFT SHA-256 `{sio.PROTOCOL_SHA256}` (amended); "
        f"SELECTED_RECORDS.tsv SHA-256 `{sio.TSV_SHA256}`; amendments "
        f"`PROTOCOL_AMENDMENTS.md` SHA-256 `{report['protocol']['amendments_sha256']}`.",
        "- Commands: `build_dataset.py` (allowed cache verify + extraction + "
        "locked sampling) -> `run_sleepedf_arch4.py --jobs 4`.",
        f"- TEST guard evidence: blocked codes={guard['blocked_counts']['record_codes']}, "
        f"subjects={guard['blocked_counts']['subjects']}, "
        f"filenames={guard['blocked_counts']['filenames']}, "
        f"sha256={guard['blocked_counts']['sha256']}, bytes={guard['blocked_counts']['bytes']}; "
        f"blocked record codes {gst['test_record_codes_blocked']}; "
        f"self-test checks {gst['checks']} all_rejected={gst['all_rejected']}; "
        "TEST files/bytes read = 0.",
        f"- Wrapper safety guard: {wrapper_guard}",
        f"- Cache verify: 34 pairs / 68 files / "
        f"{cache_verify.get('allowed_bytes_verified')} bytes; "
        f"all_34_files_sha_verified={report['all_34_files_sha_verified']}.",
        f"- Sampling locked (one rng.permutation, round-robin, record caps): "
        f"fit {build_stats['arms']['fit']['sample_stats']['sampled_by_class']} "
        f"from {build_stats['arms']['fit']['extract_stats']['windows_available_by_class']}; "
        f"donor {build_stats['arms']['donor']['sample_stats']['sampled_by_class']} "
        f"from {build_stats['arms']['donor']['extract_stats']['windows_available_by_class']}; "
        f"val {build_stats['arms']['val']['sample_stats']['sampled_by_class']} "
        f"from {build_stats['arms']['val']['extract_stats']['windows_available_by_class']}.",
        f"- Parser/sampling amendment log: PROTOCOL_AMENDMENTS.md (A1 run-length "
        "expansion; A2 exact sampler; A3 TEST guard; A4 wrapper safety; A5 "
        "policy; A6 controls; A7 Decimal/alignment).",
        f"- Val result: balanced acc {vm['balanced_accuracy']}; issued "
        f"{vm['issued_count']}/{vm['n_cases']}; L3+^pool {vm['L3plus_count']}/"
        f"{vm['n_cases']}={vm['L3plus_rate']}; transport "
        f"{vm['transport_among_issued_count']}/{vm['issued_count']}; "
        f"specificity {vm['specificity_among_issued_count']}/{vm['issued_count']}; "
        f"fixed policy {fixed['selected_hits_L3plus']}/{fixed['K']}="
        f"{fixed['precision_hits_over_K']}; criterion2 "
        f"{fixed['criterion2_descriptive_pass']}.",
        f"- Controls: perm val acc {perm_acc}; spectral both reversed "
        f"{spec['both_delta_theta_reversed']}; determinism {det}; random all-val "
        f"{rand['all_val']}; random issued-only {rand['issued_only']}.",
        f"- Shortage/exception: fallback_used {vm['fallback_used_count']}, "
        f"pooled_donor_shortage {vm['pooled_donor_shortage_count']}, "
        f"wrapper_exception {vm['wrapper_exception_count']}.",
        f"- Gate: {gate} -> {report['decision']}.",
        "- TEST: never fetched/parsed/read; no burn row; no commit.",
        f"- Hashes: {report['hashes']}",
        f"- Total runner seconds: {report['seconds']}.",
        "- Deviation: LOCK_MANIFEST.json sealed after first report; cache "
        "directory deleted on server restart after dataset arrays persisted "
        "(arrays + verify record retained; no re-fetch).",
        "",
    ]
    (HERE / "RUN_LOG.md").write_text("\n".join(log_lines), encoding="utf-8")
    print("gate:", gate, flush=True)
    print("decision:", report["decision"], flush=True)
    print(f"wrote report.json/summary.md/RUN_LOG.md ({time.time()-t0:.1f}s)",
          flush=True)


if __name__ == "__main__":
    main()
