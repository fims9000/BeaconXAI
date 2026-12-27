#!/usr/bin/env python3
"""TRAIN/validation-only architecture iteration 3 runner (variants A and B).

Reuses the exact frozen model, splits, val sampling, card config, fixed policy
and guarded TRAIN-only loader from artifacts/dev_bench_2026_12_26/run_dev_bench.
Only the artifact-local Arch3Explainer switches differ (see protocol.md).

No official TEST arrays are requested or read; guarded loader rejects any
split other than "train". Outputs stay inside this artifact directory.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV_BENCH = HERE.parent / "dev_bench_2026_12_26"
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
from arch3_wrapper import Arch3Explainer  # noqa: E402

CACHE_DEFAULT = Path("/tmp/opencode/dev_bench_cache")
SUBSET = [
    "PhalangesOutlinesCorrect",
    "DistalPhalanxOutlineCorrect",
    "MiddlePhalanxOutlineCorrect",
    "FordA",
    "SyntheticControl",
    "PowerCons",
]
VARIANTS = {
    "A": {
        "working_panel_size": 6,
        "working_vote_threshold": 3,
        "nms_jaccard": None,
        "description": (
            "working panel pool[:6], working-success iff >=3/6 flips; "
            "seam/delay held-out pool[6:8]; pooled transport m=8,k=4 on "
            "first 8 eligible donors disjoint from panel (pool[6:14])"
        ),
    },
    "B": {
        "working_panel_size": 2,
        "working_vote_threshold": 2,
        "nms_jaccard": 0.5,
        "description": (
            "greedy NMS by time-index Jaccard<=0.5 ordered by descending "
            "min working margin, before length_balanced/top25/ranked_cal; "
            "all donor panels unchanged from baseline"
        ),
    },
    "BASE": {
        "working_panel_size": 2,
        "working_vote_threshold": 2,
        "nms_jaccard": None,
        "description": "baseline replica check (no mechanism change)",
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
    msg,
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
    }


def run_cases_variant(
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
    ex = Arch3Explainer(
        model, donor_X, donor_y, donor_records=donor_records, config=cfg,
        working_panel_size=spec["working_panel_size"],
        working_vote_threshold=spec["working_vote_threshold"],
        nms_jaccard=spec["nms_jaccard"],
    )
    results: list[dict[str, Any]] = []
    shortage_counts = {"pooled_donor_shortage": 0}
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
        ex.config.seed = int(CASE_SEED + ci)
        calls0 = ex.model_calls
        t_case = time.time()
        try:
            card = ex.explain(x, target=target, source_id=ci)
        except RuntimeError as exc:
            msg = str(exc)
            if ("eligible held-out donors" in msg
                    or "pooled held-out donors" in msg):
                shortage_counts["pooled_donor_shortage"] += 1
                results.append(_shortage_row(
                    ci, meta, y=int(meta["y"]), pred=pred, target=target,
                    probs=probs, margin=margin,
                    reason="pooled_donor_shortage",
                    ex=ex, calls0=calls0, t_case=t_case, msg=msg,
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
        if donor_idx and work_idx:
            if not set(donor_idx).isdisjoint(set(work_idx)):
                raise RuntimeError(
                    f"pooled heldout overlaps working at case {ci}"
                )
        if spec["working_panel_size"] > 2 and issued:
            if len(work_idx) != spec["working_panel_size"]:
                raise RuntimeError(
                    f"working panel size {len(work_idx)} != "
                    f"{spec['working_panel_size']} at case {ci}"
                )
        counts = cd.get("counts", {})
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
        })
    return results, shortage_counts


def _nms_diag(results):
    pre = [r["n_working_candidates_pre_nms"] for r in results
           if r.get("n_working_candidates_pre_nms") is not None]
    post = [r["n_working_candidates_post_nms"] for r in results
            if r.get("n_working_candidates_post_nms") is not None]
    if not pre:
        return None
    return {
        "n_cases_with_candidates": len(pre),
        "pre_nms_sum": int(sum(pre)),
        "post_nms_sum": int(sum(post)),
        "pre_nms_mean": float(np.mean(pre)),
        "post_nms_mean": float(np.mean(post)),
        "post_over_pre": (
            float(sum(post) / sum(pre)) if sum(pre) else None
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--datasets", default="")
    ap.add_argument("--determinism", action="store_true")
    args = ap.parse_args()
    variant = args.variant
    datasets_names = (
        [v for v in args.datasets.split(",") if v]
        if args.datasets else (
            ["PowerCons"] if variant == "BASE" else SUBSET
        )
    )
    cache = Path(CACHE_DEFAULT)
    cache.mkdir(parents=True, exist_ok=True)
    base_report = json.loads(
        (DEV_BENCH / "report.json").read_text(encoding="utf-8")
    )
    base_by_name = {d["dataset"]: d for d in base_report["datasets"]}

    guard_selftest = {"test_split_rejected": False}
    try:
        guarded_load_classification("__never_loaded__", cache, split="test")
    except RuntimeError as exc:
        guard_selftest = {
            "test_split_rejected": True,
            "message": str(exc),
        }

    rows_by_name = {r[0]: r for r in SCREENED_ROWS}
    spec = VARIANTS[variant]
    print(
        f"[arch3:{variant}] model={MODEL_NAME} datasets={len(datasets_names)} "
        f"panel={spec['working_panel_size']} "
        f"vote={spec['working_vote_threshold']} "
        f"nms={spec['nms_jaccard']}",
        flush=True,
    )
    t_all = time.time()
    datasets = []
    baseline_matches = []
    for i, name in enumerate(datasets_names, 1):
        print(f"[arch3:{variant}] ({i}/{len(datasets_names)}) {name} ...",
              flush=True)
        t0 = time.time()
        try:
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
            results, shortage_counts = run_cases_variant(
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
            nms_diag = _nms_diag(results)
            rec = {
                "status": "ok",
                "dataset": name,
                "aeon_name": name,
                "family_type": rows_by_name[name][1],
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
                "nms_diagnostic": nms_diag,
                "cards_seconds": round(cards_s, 3),
                "total_seconds": round(time.time() - t0, 3),
                "cases": results,
            }
            # Model/split/length verification against baseline artifact.
            b = base_by_name[name]
            match = _check_model_match(results, b["cases"], name)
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
                    f"{name}: model/split verification vs baseline failed: "
                    f"{match}"
                )
            datasets.append(rec)
            print(
                f"[arch3:{variant}] {name}: n={summary['n_eval']} "
                f"issued={summary['issued_count']} "
                f"L3+={summary['L3plus_pool_count']} "
                f"trans={summary['transport_issued_rate']:.3f} "
                f"spec={summary['specificity_issued_rate']:.3f} "
                f"policy={summary['policy_top25']['selected_hits_L3plus']}/"
                f"{summary['policy_top25']['K']} "
                f"pool_short={summary['pooled_donor_shortage_cases']} "
                f"sec={rec['total_seconds']:.1f}",
                flush=True,
            )
        except Exception as exc:
            rec = {
                "status": "error",
                "dataset": name,
                "model": MODEL_NAME,
                "variant": variant,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "total_seconds": round(time.time() - t0, 3),
            }
            datasets.append(rec)
            print(
                f"[arch3:{variant}] {name}: ERROR "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    det_check = {"dataset": "PowerCons", "performed": False, "passed": False}
    if args.determinism and any(
        d.get("dataset") == "PowerCons" and d.get("status") == "ok"
        for d in datasets
    ):
        name = "PowerCons"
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
        results2, _ = run_cases_variant(
            model2, X[donor_idx], y[donor_idx], donor_records,
            X[val_sample_idx], val_meta2, mixed_b25_lengths(int(d["T"])),
            variant,
        )
        first = next(
            dd for dd in datasets
            if dd.get("dataset") == name and dd.get("status") == "ok"
        )
        keys = (
            "issued", "transport_pass", "specificity_calibrated",
            "L3plus_pool", "L4plus_pool", "L5plus_pool", "flip_count",
            "flip_rate", "failure_reason", "intervals", "pred", "target",
            "pooled_heldout_donor_indices", "working_donor_indices",
            "heldout_donor_indices", "mask_length",
        )
        diffs = []
        for a, b in zip(first["cases"], results2):
            for k in keys:
                if a.get(k) != b.get(k):
                    diffs.append(f"case {a['case_index']} {k}")
        det_check = {
            "dataset": name,
            "performed": True,
            "n_cases": len(results2),
            "keys_compared": list(keys),
            "passed": not diffs,
            "n_diffs": len(diffs),
            "diffs": diffs[:10],
            "seconds": round(time.time() - t_det, 3),
        }
        print(
            f"[arch3:{variant}] determinism PowerCons passed="
            f"{det_check.get('passed')} diffs={det_check.get('n_diffs')}",
            flush=True,
        )

    base_ds = [base_by_name[n] for n in datasets_names]
    base_agg = aggregate_datasets(base_ds)
    agg = aggregate_datasets(datasets)
    report = {
        "status": "DEVELOPMENT_BENCH_ARCH3_ONLY_NOT_CONFIRMATORY",
        "created_date": "2026-12-27",
        "purpose": (
            "architecture iteration 3: variant A working-panel voting and "
            "variant B NMS-margin candidate ordering"
        ),
        "variant": variant,
        "variant_spec": spec,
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
            "run_arch3_py": sha256(HERE / "run_arch3.py"),
            "arch3_wrapper_py": sha256(HERE / "arch3_wrapper.py"),
            "baseline_run_dev_bench_py": sha256(
                DEV_BENCH / "run_dev_bench.py"
            ),
            "baseline_pool_transport_wrapper_py": sha256(
                DEV_BENCH / "pool_transport_wrapper.py"
            ),
            "explainer_py": sha256(ROOT / "beaconxai" / "explainer.py"),
        },
        "baseline_model_split_verification": baseline_matches,
        "determinism_check": det_check,
        "runtime_seconds": round(time.time() - t_all, 2),
        "datasets": datasets,
        "aggregate": agg,
        "baseline_subset_aggregate": base_agg,
    }
    out = HERE / f"report_{variant}.json"
    write_json(out, report)
    print(
        f"[arch3:{variant}] DONE total={report['runtime_seconds']:.1f}s "
        f"out={out.name}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
