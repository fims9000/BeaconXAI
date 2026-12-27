#!/usr/bin/env python3
"""TRAIN/validation-only arch5 runner: arch4 unchanged + WVS vote capture.

Executes Dreamer v5 Rank 1 (WVS) extraction on the existing 13-dataset dev
bench: arch4 logic (variant A working-panel voting 6 >=3/6 with deterministic
baseline fallback) is unchanged; the wrapper additionally records pre-gate
working-panel vote statistics already computed during candidate evaluation.
No official TEST arrays are requested or read.  Outputs stay in this artifact
directory.  Exploratory dev only; not confirmatory.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV_BENCH = HERE.parent / "dev_bench_2026_12_26"
ARCH4 = HERE.parent / "dev_bench_arch4_2026_12_26"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEV_BENCH))
sys.path.insert(0, str(HERE))

from beaconxai.explainer import BeaconConfig  # noqa: E402
from run_dev_bench import (  # noqa: E402
    CARD_CONFIG_KW,
    CASE_SEED,
    FIT_FRACTION,
    SPLIT_SEED_FIT,
    SPLIT_SEED_DONOR,
    VAL_SAMPLE_SEED,
    DONOR_FRACTION,
    VAL_FRACTION,
    VAL_CAP,
    MODEL_NAME,
    MIN_DONOR_PER_CLASS,
    REF_GATE,
    SCREENED_ROWS,
    SELECTED,
    guarded_load_classification,
    load_official_train,
    stratified_split,
    sample_val,
    make_model,
    mixed_b25_lengths,
    summarize_dataset,
    aggregate_datasets,
    sha256,
    write_json,
)
from pool_transport_wrapper import GATE_VERSION as BASE_GATE_VERSION  # noqa: E402
from arch5_wrapper import Arch5Explainer  # noqa: E402

# Fields added by arch5 (WVS capture); absent in arch4 report.
WVS_KEYS = (
    "vote_sel", "vote_pool_mean", "vote_pool_max", "n_vote_ge4",
    "vote_sel_frac", "vote_pool_mean_frac", "working_panel_votes_n",
    "working_vote_threshold_eff", "wvs_available",
    "wvs_after_working_search", "vote_search_max",
    "wvs_n_audited_candidates",
)
WVS_DEFAULTS = {k: None for k in WVS_KEYS}
WVS_DEFAULTS["wvs_available"] = False
WVS_DEFAULTS["wvs_after_working_search"] = False
WVS_DEFAULTS["wvs_n_audited_candidates"] = 0

CACHE_DEFAULT = Path("/tmp/opencode/dev_bench_cache")
SUBSET = [
    "PhalangesOutlinesCorrect",
    "DistalPhalanxOutlineCorrect",
    "MiddlePhalanxOutlineCorrect",
    "FordA",
    "SyntheticControl",
    "PowerCons",
]
VARIANT = "A_FB"
VARIANTS = {
    "A_FB": {
        "working_panel_size": 6,
        "working_vote_threshold": 3,
        "nms_jaccard": None,
        "fallback_enabled": True,
        "description": (
            "variant A: working panel pool[:6], working-success iff >=3/6; "
            "seam/delay held-out pool[6:8]; pooled transport m=8,k=4 on "
            "pool[6:14]; deterministic fallback to baseline (2 working 2/2, "
            "held-out pool[2:4], pooled pool[2:10]) iff eligible target "
            "donor pool < 14 or < 2 distinct donor records"
        ),
    },
}


def _check_model_match(new_cases, base_cases, name: str) -> dict:
    base_by = {int(c["case_index"]): c for c in base_cases}
    mismatches = []
    if len(new_cases) != len(base_cases):
        mismatches.append(f"n_cases {len(new_cases)}!={len(base_cases)}")
    for c in new_cases:
        ci = int(c["case_index"])
        b = base_by.get(ci)
        if b is None:
            mismatches.append(f"case {ci} missing in baseline")
            continue
        for key in ("val_index", "y", "pred", "target"):
            if int(c[key]) != int(b[key]):
                mismatches.append(f"case {ci} {key}")
        if abs(float(c["margin_before"]) - float(b["margin_before"])) > 1e-12:
            mismatches.append(f"case {ci} margin_before")
        for p, q in zip(c["probs_before"], b["probs_before"]):
            if abs(float(p) - float(q)) > 1e-12:
                mismatches.append(f"case {ci} probs_before")
                break
    return {
        "dataset": name,
        "n_cases": len(new_cases),
        "matched": not mismatches,
        "mismatches": mismatches[:10],
    }


def _shortage_row(
    ci, meta, *, y, pred, target, probs, margin, reason, ex, calls0, t_case,
    msg, pool_info,
):
    return {
        "case_index": ci,
        "val_index": int(meta["val_index"]),
        "y": int(y),
        "pred": pred,
        "target": target,
        "probs_before": [float(v) for v in probs],
        "margin_before": float(margin),
        "issued": False,
        "transport_pass": False,
        "specificity_calibrated": False,
        "flip_count": None,
        "flip_rate": None,
        "pooled_donor_records": [],
        "n_distinct_pooled_donor_records": 0,
        "pooled_heldout_donor_indices": [],
        "pooled_donor_shortage": True,
        "working_donor_indices": [],
        "heldout_donor_indices": [],
        "n_working_donors": 0,
        "L3plus_pool": False,
        "L4plus_pool": False,
        "L5plus_pool": False,
        "level": 0,
        "failure_reason": reason,
        "shortage_message": msg,
        "gates": {},
        "intervals": [],
        "mask_length": 0,
        "n_candidate_masks": None,
        "n_working_candidates": None,
        "n_working_candidates_pre_nms": None,
        "n_working_candidates_post_nms": None,
        "n_audited_candidates": None,
        "model_calls": int(ex.model_calls - calls0),
        "seconds": round(time.time() - t_case, 3),
        **WVS_DEFAULTS,
        "selected_working_votes": None,
        "audited_working_votes": [],
        **pool_info,
    }


def run_cases_arch5(
    model,
    donor_X,
    donor_y,
    donor_records,
    val_X,
    val_meta,
    lengths,
    variant: str,
):
    spec = VARIANTS[variant]
    cfg = BeaconConfig(**CARD_CONFIG_KW, lengths=lengths, seed=CASE_SEED)
    ex = Arch5Explainer(
        model, donor_X, donor_y, donor_records=donor_records, config=cfg,
        working_panel_size=spec["working_panel_size"],
        working_vote_threshold=spec["working_vote_threshold"],
        nms_jaccard=spec["nms_jaccard"],
        fallback_enabled=spec["fallback_enabled"],
    )
    results: list[dict[str, Any]] = []
    shortage_counts = {"pooled_donor_shortage": 0}
    support_needed = spec["working_panel_size"] + ex.transport_m
    t0 = time.time()
    for ci in range(len(val_meta)):
        meta = val_meta[ci]
        if int(meta["case_index"]) != ci:
            raise RuntimeError("val case_index alignment failure")
        x = val_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        order = [
            int(c) for c in np.argsort(-probs, kind="stable")
            if int(c) != pred
        ]
        if not order:
            raise RuntimeError("no alternative target class")
        target = int(order[0])
        ps = np.sort(np.asarray(probs, dtype=float))[::-1]
        margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
        # Deterministic fallback predicate from eligible target donor pool.
        pool_ids = [int(v) for v in ex._donor_indices(target, x)]
        n_pool = len(pool_ids)
        n_distinct_pool = len({
            int(donor_records[i]) for i in pool_ids
        })
        insufficient = bool(
            n_pool < support_needed or n_distinct_pool < 2
        )
        expected_fallback = bool(insufficient)
        pool_info = {
            "fallback_used": expected_fallback,
            "insufficient_donor_support": bool(insufficient),
            "pool_eligible_donors": int(n_pool),
            "pool_distinct_donor_records": int(n_distinct_pool),
            "support_needed_donors": int(support_needed),
        }
        ex.config.seed = int(CASE_SEED + ci)
        calls0 = ex.model_calls
        t_case = time.time()
        try:
            card = ex.explain(x, target=target, source_id=ci)
        except RuntimeError as exc:
            msg = str(exc)
            if ("eligible held-out donors" in msg
                    or "pooled held-out donors" in msg):
                if not expected_fallback:
                    raise RuntimeError(
                        f"shortage with sufficient support at case {ci}: {msg}"
                    )
                shortage_counts["pooled_donor_shortage"] += 1
                results.append(_shortage_row(
                    ci, meta, y=int(meta["y"]), pred=pred, target=target,
                    probs=probs, margin=margin,
                    reason="pooled_donor_shortage",
                    ex=ex, calls0=calls0, t_case=t_case, msg=msg,
                    pool_info=pool_info,
                ))
                continue
            raise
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
            raise RuntimeError(f"gate/candidate transport mismatch at case {ci}")
        if cd.get("candidates"):
            if cand.get("pooled_transport_gate_version") != BASE_GATE_VERSION:
                raise RuntimeError(f"unexpected gate version at case {ci}")
        elif bool(cd.get("issued")) or tp:
            raise RuntimeError(
                f"issued/transport without audited candidates at case {ci}"
            )
        spec_ok = bool(gates.get("specificity_calibrated", False))
        issued = bool(cd.get("issued"))
        l3 = bool(issued and tp and spec_ok)
        minimal = bool(gates.get("minimal", False))
        seam = bool(gates.get("seam_pass", False))
        noise = bool(gates.get("noise_stable", False))
        delay = bool(gates.get("delay_pass_unchanged", False))
        l4 = bool(l3 and minimal and seam and noise)
        l5 = bool(l4 and delay)
        work_idx = [int(v) for v in cd.get("working_donor_indices", [])]
        held_idx = [int(v) for v in cd.get("heldout_donor_indices", [])]
        donor_recs = [
            int(v) for v in cand.get("pooled_heldout_donor_records", [])
        ]
        donor_idx = [
            int(v) for v in cand.get("pooled_heldout_donor_indices", [])
        ]
        counts = cd.get("counts", {})
        # Fallback / support invariants.
        if bool(counts.get("fallback_to_baseline")) != expected_fallback:
            raise RuntimeError(f"fallback flag mismatch at case {ci}")
        if int(counts.get("pool_eligible_donors", -1)) != n_pool:
            raise RuntimeError(f"pool size mismatch at case {ci}")
        if int(counts.get("pool_distinct_donor_records", -1)) != n_distinct_pool:
            raise RuntimeError(f"pool records mismatch at case {ci}")
        if bool(counts.get("insufficient_donor_support")) != insufficient:
            raise RuntimeError(f"insufficient flag mismatch at case {ci}")
        if donor_idx and work_idx:
            if not set(donor_idx).isdisjoint(set(work_idx)):
                raise RuntimeError(
                    f"pooled heldout overlaps working at case {ci}"
                )
        if issued:
            if expected_fallback:
                if work_idx != pool_ids[:2] or held_idx != pool_ids[2:4]:
                    raise RuntimeError(
                        f"fallback donor panels mismatch at case {ci}"
                    )
                if donor_idx != pool_ids[2:10]:
                    raise RuntimeError(
                        f"fallback pooled donors mismatch at case {ci}"
                    )
            else:
                if work_idx != pool_ids[:6] or held_idx != pool_ids[6:8]:
                    raise RuntimeError(
                        f"panel donor panels mismatch at case {ci}"
                    )
                if donor_idx != pool_ids[6:14]:
                    raise RuntimeError(
                        f"panel pooled donors mismatch at case {ci}"
                    )
        results.append({
            "case_index": ci,
            "val_index": int(meta["val_index"]),
            "y": int(meta["y"]),
            "pred": pred,
            "target": target,
            "probs_before": [float(v) for v in probs],
            "margin_before": margin,
            "issued": issued,
            "transport_pass": tp,
            "specificity_calibrated": spec_ok,
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_donor_records": donor_recs,
            "n_distinct_pooled_donor_records": len(set(donor_recs)),
            "pooled_heldout_donor_indices": donor_idx,
            "pooled_donor_shortage": False,
            "working_donor_indices": work_idx,
            "heldout_donor_indices": held_idx,
            "n_working_donors": len(work_idx),
            "L3plus_pool": l3,
            "L4plus_pool": l4,
            "L5plus_pool": l5,
            "level": int(cd.get("verification_level", 0)),
            "failure_reason": str(cd.get("failure_reason")),
            "gates": gates,
            "intervals": sel_iv,
            "mask_length": int(sum(b - a for a, b in sel_iv)),
            "n_candidate_masks": counts.get("n_candidate_masks"),
            "n_working_candidates": counts.get("n_working_candidates"),
            "n_working_candidates_pre_nms": counts.get(
                "n_working_candidates_pre_nms"
            ),
            "n_working_candidates_post_nms": counts.get(
                "n_working_candidates_post_nms"
            ),
            "n_audited_candidates": counts.get("n_audited_candidates"),
            "model_calls": int(counts.get(
                "model_calls", ex.model_calls - calls0
            )),
            "seconds": round(time.time() - t_case, 3),
            **{k: counts.get(k, WVS_DEFAULTS[k]) for k in WVS_KEYS},
            "selected_working_votes": cand.get("working_votes"),
            "audited_working_votes": [
                int(c.get("working_votes"))
                for c in (cd.get("candidates") or [])
                if c.get("working_votes") is not None
            ],
            **pool_info,
        })
    return results, shortage_counts


def build_dataset_record(
    name: str,
    cache: Path,
    variant: str,
    rows_by_name: dict[str, Any],
) -> dict[str, Any]:
    spec = VARIANTS[variant]
    t0 = time.time()
    d = load_official_train(name, cache)
    X, y, classes = d["X"], d["y"], d["classes"]
    T, n_classes = d["T"], len(classes)
    fit_idx, donor_idx, val_idx = stratified_split(y)
    donor_counts = np.bincount(y[donor_idx], minlength=n_classes)
    if int(donor_counts.min()) < MIN_DONOR_PER_CLASS:
        raise RuntimeError(
            f"donor per-class support below {MIN_DONOR_PER_CLASS}: "
            f"{donor_counts.tolist()}"
        )
    val_sample_idx = sample_val(val_idx, y)
    fit_X, fit_y = X[fit_idx], y[fit_idx]
    donor_X, donor_y = X[donor_idx], y[donor_idx]
    val_X, val_y = X[val_idx], y[val_idx]
    eval_X = X[val_sample_idx]
    eval_y = y[val_sample_idx]
    donor_records = list(range(len(donor_y)))
    t_model = time.time()
    model = make_model(MODEL_NAME, fit_X, fit_y)
    model_fit_s = time.time() - t_model
    val_pred_all = np.argmax(model.predict_proba(val_X), axis=1)
    val_acc_all = float(np.mean(val_pred_all == val_y))
    eval_pred = np.argmax(model.predict_proba(eval_X), axis=1)
    eval_acc = float(np.mean(eval_pred == eval_y))
    donor_acc = float(np.mean(
        np.argmax(model.predict_proba(donor_X), axis=1) == donor_y
    ))
    lengths = mixed_b25_lengths(T)
    val_meta = [
        {
            "case_index": ci,
            "val_index": int(val_sample_idx[ci]),
            "y": int(eval_y[ci]),
        }
        for ci in range(len(val_sample_idx))
    ]
    t_cards = time.time()
    results, shortage_counts = run_cases_arch5(
        model, donor_X, donor_y, donor_records, eval_X, val_meta,
        lengths, variant,
    )
    cards_s = time.time() - t_cards
    summary = summarize_dataset(
        results, eval_y, n_classes, val_acc_all=val_acc_all
    )
    summary["pooled_donor_shortage_cases"] = int(
        shortage_counts["pooled_donor_shortage"]
    )
    summary["fallback_cases"] = int(sum(
        1 for c in results if c.get("fallback_used")
    ))
    summary["fallback_issued_cases"] = int(sum(
        1 for c in results if c.get("fallback_used") and c.get("issued")
    ))
    summary["fallback_shortage_cases"] = int(sum(
        1 for c in results
        if c.get("fallback_used") and c.get("pooled_donor_shortage")
    ))
    rows = rows_by_name[name]
    return {
        "status": "ok",
        "dataset": name,
        "aeon_name": name,
        "family_type": rows[1],
        "T": T,
        "C": 1,
        "K": n_classes,
        "classes": classes,
        "n_train_official": d["n_train_official"],
        "class_counts_official_train": np.bincount(
            y, minlength=n_classes
        ).tolist(),
        "split": {
            "level": "window-level stratified (no record IDs available)",
            "fit_fraction": FIT_FRACTION,
            "donor_fraction": DONOR_FRACTION,
            "val_fraction": VAL_FRACTION,
            "fit_n": int(len(fit_idx)),
            "donor_n": int(len(donor_idx)),
            "val_n": int(len(val_idx)),
            "class_counts_fit": np.bincount(
                y[fit_idx], minlength=n_classes
            ).tolist(),
            "class_counts_donor": np.bincount(
                y[donor_idx], minlength=n_classes
            ).tolist(),
            "class_counts_val": np.bincount(
                y[val_idx], minlength=n_classes
            ).tolist(),
            "val_eval_sample_n": int(len(val_sample_idx)),
            "val_eval_sample_cap": VAL_CAP,
            "seeds": {
                "fit": SPLIT_SEED_FIT,
                "donor": SPLIT_SEED_DONOR,
                "val_sample": VAL_SAMPLE_SEED,
                "case_base": CASE_SEED,
            },
        },
        "donor_records": (
            "window-level unique donor index (no record IDs in aeon/UCR "
            "dataset; >=2 distinct donor-record check vestigial)"
        ),
        "model": MODEL_NAME,
        "variant": variant,
        "variant_spec": spec,
        "card_config": {
            "lengths": list(lengths),
            "base_gate_version": BASE_GATE_VERSION,
            "pooled_transport_m": 8,
            "pooled_transport_k": 4,
            **CARD_CONFIG_KW,
            "target_rule": "gate-blind second-most-probable class",
            "config_name": "mixed_b25",
        },
        "model_fit_seconds": round(model_fit_s, 3),
        "val_accuracy_full_split": val_acc_all,
        "val_accuracy_eval_sample": eval_acc,
        "donor_accuracy": donor_acc,
        "summary": summary,
        "cards_seconds": round(cards_s, 3),
        "total_seconds": round(time.time() - t0, 3),
        "cases": results,
    }


def _worker(args):
    name, cache_str, variant = args
    rows_by_name = {r[0]: r for r in SCREENED_ROWS}
    try:
        rec = build_dataset_record(name, Path(cache_str), variant, rows_by_name)
        return {"ok": True, "rec": rec}
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "rec": {
                "status": "error",
                "dataset": name,
                "model": MODEL_NAME,
                "variant": variant,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        }


OUTCOME_KEYS = (
    "issued", "transport_pass", "specificity_calibrated",
    "L3plus_pool", "L4plus_pool", "L5plus_pool", "level",
    "failure_reason", "intervals", "flip_count", "flip_rate",
    "pooled_donor_shortage", "working_donor_indices",
    "heldout_donor_indices", "pooled_heldout_donor_indices",
    "mask_length", "pooled_donor_records",
)
# Baseline report does not store working/held-out donor index lists (only
# pooled donor records = window-level donor ids); fallback panel indices are
# asserted against pool[:2]/pool[2:4]/pool[2:10] in run_cases_arch5.
BASELINE_COMPARE_KEYS = tuple(
    k for k in OUTCOME_KEYS
    if k not in (
        "working_donor_indices", "heldout_donor_indices",
        "pooled_heldout_donor_indices",
    )
)
_MISSING_DEFAULT = {
    "issued": False,
    "transport_pass": False,
    "specificity_calibrated": False,
    "L3plus_pool": False,
    "L4plus_pool": False,
    "L5plus_pool": False,
    "level": 0,
    "failure_reason": None,
    "intervals": [],
    "flip_count": None,
    "flip_rate": None,
    "pooled_donor_shortage": False,
    "working_donor_indices": [],
    "heldout_donor_indices": [],
    "pooled_heldout_donor_indices": [],
    "mask_length": 0,
    "pooled_donor_records": [],
}


def _compare_cases(new_cases, ref_cases, keys=OUTCOME_KEYS):
    ref_by = {int(c["case_index"]): c for c in ref_cases}
    diffs = []
    if len(new_cases) != len(ref_cases):
        diffs.append(f"n_cases {len(new_cases)}!={len(ref_cases)}")
    for c in new_cases:
        ci = int(c["case_index"])
        r = ref_by.get(ci)
        if r is None:
            diffs.append(f"case {ci} missing")
            continue
        for k in keys:
            nv = c.get(k, _MISSING_DEFAULT.get(k))
            rv = r.get(k, _MISSING_DEFAULT.get(k))
            if nv != rv:
                diffs.append(f"case {ci} {k}")
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A_FB", choices=sorted(VARIANTS))
    ap.add_argument("--datasets", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--determinism", action="store_true")
    ap.add_argument("--out", default="report.json")
    args = ap.parse_args()
    variant = args.variant
    datasets_names = (
        [v for v in args.datasets.split(",") if v]
        if args.datasets else list(SELECTED)
    )
    cache = Path(CACHE_DEFAULT)
    cache.mkdir(parents=True, exist_ok=True)
    base_report = json.loads(
        (DEV_BENCH / "report.json").read_text(encoding="utf-8")
    )
    base_by_name = {d["dataset"]: d for d in base_report["datasets"]}
    arch4_report = json.loads(
        (ARCH4 / "report.json").read_text(encoding="utf-8")
    )
    arch4_by_name = {
        d["dataset"]: d for d in arch4_report.get("datasets", [])
    }
    arch4_cases_by_name = {
        name: {int(c["case_index"]): c for c in d.get("cases", [])}
        for name, d in arch4_by_name.items()
    }

    guard_selftest = {"test_split_rejected": False}
    try:
        guarded_load_classification("__never_loaded__", cache, split="test")
    except RuntimeError as exc:
        guard_selftest = {
            "test_split_rejected": True,
            "message": str(exc),
        }

    spec = VARIANTS[variant]
    print(
        f"[arch5:{variant}] model={MODEL_NAME} datasets={len(datasets_names)} "
        f"panel={spec['working_panel_size']} "
        f"vote={spec['working_vote_threshold']} jobs={args.jobs}",
        flush=True,
    )
    t_all = time.time()
    recs_by_name: dict[str, dict[str, Any]] = {}
    if args.jobs <= 1 or len(datasets_names) == 1:
        for name in datasets_names:
            print(f"[arch5:{variant}] {name} ...", flush=True)
            res = _worker((name, str(cache), variant))
            rec = res["rec"]
            recs_by_name[name] = rec
            print(f"[arch5:{variant}] {name} done status="
                  f"{rec.get('status')} sec={rec.get('total_seconds')}",
                  flush=True)
    else:
        tasks = [(name, str(cache), variant) for name in datasets_names]
        with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = {pool.submit(_worker, t): t[0] for t in tasks}
            for fut in cf.as_completed(futs):
                name = futs[fut]
                res = fut.result()
                rec = res["rec"]
                recs_by_name[name] = rec
                if rec.get("status") == "ok":
                    s = rec["summary"]
                    print(
                        f"[arch5:{variant}] {name}: n={s['n_eval']} "
                        f"issued={s['issued_count']} "
                        f"L3+={s['L3plus_pool_count']} "
                        f"trans={s['transport_issued_rate']:.3f} "
                        f"spec={s['specificity_issued_rate']:.3f} "
                        f"policy={s['policy_top25']['selected_hits_L3plus']}/"
                        f"{s['policy_top25']['K']} "
                        f"short={s['pooled_donor_shortage_cases']} "
                        f"fb={s['fallback_cases']} "
                        f"sec={rec['total_seconds']:.1f}",
                        flush=True,
                    )
                else:
                    print(f"[arch5:{variant}] {name}: ERROR "
                          f"{rec.get('error_type')}: {rec.get('error')}",
                          flush=True)

    datasets = [recs_by_name[n] for n in datasets_names]
    baseline_matches = []
    consistency = {
        "fallback_vs_baseline": {},
        "all_cases_vs_arch4": {},
        "summary": {},
    }
    for rec in datasets:
        name = rec["dataset"]
        if rec.get("status") != "ok":
            continue
        b = base_by_name[name]
        match = _check_model_match(rec["cases"], b["cases"], name)
        split_ok = all(
            int(rec["split"][k]) == int(b["split"][k])
            for k in ("fit_n", "donor_n", "val_n", "val_eval_sample_n")
        )
        acc_ok = (
            abs(float(rec["val_accuracy_full_split"])
                - float(b["val_accuracy_full_split"])) < 1e-12
            and abs(float(rec["val_accuracy_eval_sample"])
                    - float(b["val_accuracy_eval_sample"])) < 1e-12
        )
        lengths_ok = (
            rec["card_config"]["lengths"] == b["card_config"]["lengths"]
        )
        match.update({
            "split_match": bool(split_ok),
            "model_prediction_and_accuracy_match": bool(acc_ok),
            "card_lengths_match": bool(lengths_ok),
            "baseline_model": b["model"],
        })
        baseline_matches.append(match)
        if not (match["matched"] and split_ok and acc_ok and lengths_ok):
            raise RuntimeError(
                f"{name}: model/split verification vs baseline failed: {match}"
            )
        fb_cases = [c for c in rec["cases"] if c.get("fallback_used")]
        suf_cases = [c for c in rec["cases"] if not c.get("fallback_used")]
        # Fallback cases must reproduce baseline outcomes exactly.
        if fb_cases:
            b_by = {int(c["case_index"]): c for c in b["cases"]}
            fb_ref = [b_by[int(c["case_index"])] for c in fb_cases]
            diffs = _compare_cases(
                fb_cases, fb_ref, keys=BASELINE_COMPARE_KEYS
            )
            consistency["fallback_vs_baseline"][name] = {
                "n_cases": len(fb_cases),
                "diffs": diffs[:10],
                "n_diffs": len(diffs),
                "passed": not diffs,
            }
        # [arch5] All cases must match arch4 outcomes exactly (arch4 logic
        # unchanged; WVS capture adds fields only).
        if name in arch4_cases_by_name:
            a_by = arch4_cases_by_name[name]
            a_ref = [
                a_by[int(c["case_index"])] for c in rec["cases"]
                if int(c["case_index"]) in a_by
            ]
            arch4_compare_keys = OUTCOME_KEYS + (
                "margin_before", "pred", "target", "y", "val_index",
                "fallback_used", "insufficient_donor_support",
                "pool_eligible_donors", "pool_distinct_donor_records",
                "n_working_donors", "n_candidate_masks",
                "n_working_candidates", "n_audited_candidates",
                "model_calls",
            )
            diffs = _compare_cases(
                rec["cases"], a_ref, keys=arch4_compare_keys
            )
            consistency["all_cases_vs_arch4"][name] = {
                "n_cases": len(rec["cases"]),
                "diffs": diffs[:10],
                "n_diffs": len(diffs),
                "passed": not diffs,
            }
            if diffs:
                raise RuntimeError(
                    f"{name}: arch5 outcomes differ from arch4: {diffs[:5]}"
                )
        # Fallback only on insufficient support.
        bad_fb = [
            c["case_index"] for c in rec["cases"]
            if c.get("fallback_used") and not (
                c.get("pool_eligible_donors", 0) < 14
                or c.get("pool_distinct_donor_records", 0) < 2
            )
        ]
        bad_nofb = [
            c["case_index"] for c in rec["cases"]
            if not c.get("fallback_used") and (
                c.get("pool_eligible_donors", 0) < 14
                or c.get("pool_distinct_donor_records", 0) < 2
            )
        ]
        consistency.setdefault("fallback_predicate", {})[name] = {
            "n_fallback": len(fb_cases),
            "fallback_on_sufficient": bad_fb,
            "no_fallback_on_insufficient": bad_nofb,
            "passed": not bad_fb and not bad_nofb,
        }

    det_check = {
        "datasets": {}, "performed": False, "passed": False,
    }
    if args.determinism:
        det_names = [
            n for n in ("PowerCons", "SyntheticControl")
            if n in recs_by_name
            and recs_by_name[n].get("status") == "ok"
        ]
        all_ok = bool(det_names)
        for name in det_names:
            t_det = time.time()
            d = load_official_train(name, cache)
            X, y = d["X"], d["y"]
            fit_idx, donor_idx, val_idx = stratified_split(y)
            val_sample_idx = sample_val(val_idx, y)
            donor_records = list(range(len(y[donor_idx])))
            model2 = make_model(MODEL_NAME, X[fit_idx], y[fit_idx])
            val_meta2 = [
                {
                    "case_index": ci,
                    "val_index": int(val_sample_idx[ci]),
                    "y": int(y[val_sample_idx[ci]]),
                }
                for ci in range(len(val_sample_idx))
            ]
            results2, _ = run_cases_arch5(
                model2, X[donor_idx], y[donor_idx], donor_records,
                X[val_sample_idx], val_meta2, mixed_b25_lengths(int(d["T"])),
                variant,
            )
            first = recs_by_name[name]
            keys = OUTCOME_KEYS + WVS_KEYS + (
                "fallback_used", "insufficient_donor_support",
                "pool_eligible_donors", "pool_distinct_donor_records",
                "selected_working_votes", "audited_working_votes",
            )
            diffs = _compare_cases(results2, first["cases"], keys=keys)
            det_check["datasets"][name] = {
                "n_cases": len(results2),
                "passed": not diffs,
                "n_diffs": len(diffs),
                "diffs": diffs[:10],
                "seconds": round(time.time() - t_det, 3),
            }
            print(
                f"[arch5:{variant}] determinism {name} passed="
                f"{not diffs} diffs={len(diffs)}",
                flush=True,
            )
            all_ok = all_ok and not diffs
        det_check["performed"] = bool(det_names)
        det_check["passed"] = bool(all_ok)

    base_ds = [base_by_name[n] for n in datasets_names]
    base_agg = aggregate_datasets(base_ds)
    agg = aggregate_datasets(datasets)
    arch4_ds = [
        arch4_by_name[n] for n in datasets_names if n in arch4_by_name
    ]
    arch4_agg = aggregate_datasets(arch4_ds) if arch4_ds else None
    report = {
        "status": "DEVELOPMENT_BENCH_ARCH5_WVS_ONLY_NOT_CONFIRMATORY",
        "created_date": "2026-12-27",
        "purpose": (
            "arch4 architecture unchanged + WVS pre-gate working-panel vote "
            "statistics extracted from already-computed candidate evaluation; "
            "selective score comparison on val (no TEST, exploratory)"
        ),
        "variant": variant,
        "variant_spec": spec,
        "fallback_predicate": (
            "eligible target donor pool (correct donor rows for target class, "
            "or all target-class rows if <4 correct) length < 14 (= 6 working "
            "+ 8 disjoint held-out) or distinct donor records in pool < 2"
        ),
        "official_test_arrays_read": False,
        "official_test_requested": False,
        "loader_guard": {
            "allowed_split": "train",
            "guard_selftest": guard_selftest,
            "test_files_may_exist_in_external_aeon_cache_as_download_side_effect": True,
        },
        "model": MODEL_NAME,
        "base_gate_version": BASE_GATE_VERSION,
        "dataset_names": datasets_names,
        "config": {
            "split": {
                "fit_fraction": FIT_FRACTION,
                "donor_fraction": DONOR_FRACTION,
                "val_fraction": VAL_FRACTION,
            },
            "val_cap": VAL_CAP,
            "card_config": CARD_CONFIG_KW,
            "target_rule": "gate-blind second-most-probable",
            "reference_gate_thresholds_descriptive": REF_GATE,
            "donor_records_rule": "window-level unique donor index",
            "pooled_transport_m": 8,
            "pooled_transport_k": 4,
        },
        "cache": str(cache),
        "code_hashes": {
            "run_arch5_py": sha256(HERE / "run_arch5.py"),
            "arch5_wrapper_py": sha256(HERE / "arch5_wrapper.py"),
            "arch4_run_py": sha256(ARCH4 / "run_arch4.py"),
            "arch4_wrapper_py": sha256(ARCH4 / "arch4_wrapper.py"),
            "baseline_run_dev_bench_py": sha256(DEV_BENCH / "run_dev_bench.py"),
            "baseline_pool_transport_wrapper_py": sha256(
                DEV_BENCH / "pool_transport_wrapper.py"
            ),
            "explainer_py": sha256(ROOT / "beaconxai" / "explainer.py"),
        },
        "baseline_model_split_verification": baseline_matches,
        "consistency_checks": consistency,
        "determinism_check": det_check,
        "runtime_seconds": round(time.time() - t_all, 2),
        "datasets": datasets,
        "aggregate": agg,
        "baseline_full_aggregate": base_agg,
        "arch4_full_aggregate": arch4_agg,
    }
    out = HERE / args.out
    write_json(out, report)
    print(
        f"[arch5:{variant}] DONE total={report['runtime_seconds']:.1f}s "
        f"out={out.name}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
