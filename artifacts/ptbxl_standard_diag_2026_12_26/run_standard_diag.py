"""Exploratory fold-9 diagnostic: standard BeaconExplainer vs CC-CARD proposal preflight.

Scope: PTB-XL folds 1-9 ONLY (fold 10 never read/downloaded/listed). Uses the
cached data in /tmp/opencode/ptbxl and the frozen fit/donor/val arms and frozen
fold-9 selected model from artifacts/external_ptbxl_2026_12_26/ (read-only).

This is an EXPLORATORY fold-9 diagnostic (selection/interpretation on fold 9),
NOT a confirmatory run and NOT a new protocol freeze. Writes ONLY into
artifacts/ptbxl_standard_diag_2026_12_26/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import math
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
CACHE_DEFAULT = Path("/tmp/opencode/ptbxl")

sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

import ptbxl_io as pio  # noqa: E402
from run_preflight import load_prepared_arrays  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402

CASE_SEED = 2026122606
FULL_LENGTHS = (5, 7, 9, 12, 16, 20, 24, 50, 80, 110, 160, 220, 300)
BASE_KW = dict(
    lengths=FULL_LENGTHS,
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
)
CONFIGS = {
    "standard_ranked_cal": {
        **BASE_KW,
        "selector": "ranked_cal",
        "candidate_selection": "length_balanced",
    },
    "standard_first_fit": {
        **BASE_KW,
        "selector": "first_fit",
        "candidate_selection": "gate_blind_length",
    },
}

_STATE: dict[str, Any] = {}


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


def _run_case(args: tuple[str, int]) -> dict[str, Any]:
    config_name, ci = args
    st = _STATE
    model = st["model"]
    donor_X = st["donor_X"]
    donor_y = st["donor_y"]
    val_X = st["val_X"]
    rec = st["recs"][ci]
    if int(rec["case_index"]) != ci:
        raise RuntimeError("val case_index not aligned with sorted list")
    if int(rec["strat_fold"]) != 9:
        raise pio.Fold10GuardError("non-fold-9 validation record")
    x = val_X[ci]
    t0 = time.time()
    probs = model.predict_proba(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    cfg = BeaconConfig(
        **st["configs"][config_name], seed=int(CASE_SEED + ci)
    )
    ex = BeaconExplainer(model, donor_X, donor_y, config=cfg)
    card = ex.explain(x, target=target, source_id=ci)
    sec = time.time() - t0
    cd = card.to_dict()
    gates = cd.get("gates") or {}
    l3 = bool(
        cd["issued"]
        and gates.get("transport_pass", False)
        and gates.get("specificity_calibrated", False)
    )
    return {
        "config": config_name,
        "case_index": ci,
        "ecg_id": int(rec["ecg_id"]),
        "patient_id": int(rec["patient_id"]),
        "strat_fold": int(rec["strat_fold"]),
        "y": int(rec["y"]),
        "pred": pred,
        "target": target,
        "probs_before": [float(v) for v in probs],
        "issued": bool(cd["issued"]),
        "L3plus": l3,
        "level": int(cd["verification_level"]),
        "strong_except_delay": bool(cd["strong_except_delay"]),
        "strong_with_delay": bool(cd["strong_with_delay"]),
        "transport_pass": bool(gates.get("transport_pass", False)),
        "specificity_calibrated": bool(gates.get("specificity_calibrated", False)),
        "gates": gates,
        "failure_reason": str(cd["failure_reason"]),
        "intervals": cd["intervals"],
        "specificity": cd.get("specificity", {}),
        "audit": cd.get("audit", {}),
        "counts": cd.get("counts", {}),
        "working_donor_indices": cd.get("working_donor_indices", []),
        "heldout_donor_indices": cd.get("heldout_donor_indices", []),
        "target_probability_before": cd["target_probability_before"],
        "target_probability_after": cd["target_probability_after"],
        "seconds": round(sec, 3),
    }


def _count_by(items: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        k = str(it.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _summarize(results: list[dict], expected: int) -> dict[str, Any]:
    n = len(results)
    issued = [r for r in results if r["issued"]]
    l3 = [r for r in results if r["L3plus"]]
    transport_issued = [r for r in issued if r["transport_pass"]]
    spec_issued = [r for r in issued if r["specificity_calibrated"]]

    def rate(num: int, den: int) -> float | None:
        return float(num / den) if den > 0 else None

    confusion = [[0, 0], [0, 0]]
    for r in results:
        confusion[int(r["y"])][int(r["pred"])] += 1
    acc = rate(
        sum(1 for r in results if r["pred"] == r["y"]), n
    )
    per_class = {
        str(c): rate(
            sum(1 for r in results if r["y"] == c and r["pred"] == c),
            sum(1 for r in results if r["y"] == c),
        )
        for c in (0, 1)
    }
    mask_lengths = [
        int(r["intervals"][0][1] - r["intervals"][0][0])
        for r in issued if r["intervals"]
    ]
    mask_counts: dict[str, int] = {}
    for L in mask_lengths:
        mask_counts[str(L)] = mask_counts.get(str(L), 0) + 1

    metrics = {
        "n_cases": n,
        "n_expected": expected,
        "complete_all_expected": n == expected and n > 0,
        "n_norm": int(sum(1 for r in results if r["y"] == 0)),
        "n_abnormal": int(sum(1 for r in results if r["y"] == 1)),
        "issued_count": len(issued),
        "issued_fraction": rate(len(issued), n),
        "L3plus_count": len(l3),
        "L3plus_rate": rate(len(l3), n),
        "L4plus_count": int(sum(1 for r in results if r["strong_except_delay"])),
        "L4plus_rate": rate(
            int(sum(1 for r in results if r["strong_except_delay"])), n
        ),
        "L5plus_count": int(sum(1 for r in results if r["strong_with_delay"])),
        "L5plus_rate": rate(
            int(sum(1 for r in results if r["strong_with_delay"])), n
        ),
        "transport_among_issued_count": len(transport_issued),
        "transport_among_issued_rate": rate(
            len(transport_issued), len(issued)
        ),
        "specificity_among_issued_count": len(spec_issued),
        "specificity_among_issued_rate": rate(len(spec_issued), len(issued)),
        "failure_reason_counts": _count_by(results, "failure_reason"),
        "failure_reason_counts_unissued": _count_by(
            [r for r in results if not r["issued"]], "failure_reason"
        ),
        "failure_reason_counts_issued": _count_by(
            issued, "failure_reason"
        ),
        "level_counts": _count_by(
            [{"level": int(r["level"])} for r in results], "level"
        ),
        "gate_pass_counts_issued": {
            g: int(sum(1 for r in issued if r["gates"].get(g)))
            for g in (
                "transport_pass", "specificity_calibrated", "minimal",
                "seam_pass", "noise_stable", "delay_pass_unchanged",
            )
        },
        "mask_length_counts_issued": dict(sorted(
            mask_counts.items(), key=lambda kv: int(kv[0])
        )),
        "mask_length_dist_issued": {
            "n": len(mask_lengths),
            "min": int(min(mask_lengths)) if mask_lengths else None,
            "max": int(max(mask_lengths)) if mask_lengths else None,
            "mean": float(np.mean(mask_lengths)) if mask_lengths else None,
            "median": float(np.median(mask_lengths)) if mask_lengths else None,
        },
        "confusion_matrix_rows_true_cols_pred": confusion,
        "accuracy": acc,
        "per_class_accuracy": per_class,
        "L3plus_by_true_class": {
            str(c): {
                "count": int(sum(1 for r in results if r["y"] == c and r["L3plus"])),
                "n": int(sum(1 for r in results if r["y"] == c)),
            }
            for c in (0, 1)
        },
        "L3plus_stratified_pred_eq_true": {
            "correct_pred": {
                "L3plus": int(sum(1 for r in results if r["pred"] == r["y"] and r["L3plus"])),
                "n": int(sum(1 for r in results if r["pred"] == r["y"])),
            },
            "wrong_pred": {
                "L3plus": int(sum(1 for r in results if r["pred"] != r["y"] and r["L3plus"])),
                "n": int(sum(1 for r in results if r["pred"] != r["y"])),
            },
        },
        "seconds_per_case": {
            "mean": float(np.mean([r["seconds"] for r in results])) if results else None,
            "median": float(np.median([r["seconds"] for r in results])) if results else None,
            "max": float(max(r["seconds"] for r in results)) if results else None,
        },
    }
    metrics["no_burn_gate_thresholds"] = {
        "G1_accuracy_ge_0.75": {
            "value": acc, "threshold": 0.75,
            "pass": bool(acc is not None and acc >= 0.75),
        },
        "G2_L3plus_rate_ge_0.35": {
            "value": metrics["L3plus_rate"], "threshold": 0.35,
            "pass": bool(metrics["L3plus_rate"] is not None and metrics["L3plus_rate"] >= 0.35),
        },
        "G3_transport_among_issued_ge_0.65": {
            "value": metrics["transport_among_issued_rate"], "threshold": 0.65,
            "pass": bool(
                metrics["transport_among_issued_rate"] is not None
                and metrics["transport_among_issued_rate"] >= 0.65
            ),
        },
        "G3_issued_count_ge_20": {
            "value": metrics["issued_count"], "threshold": 20,
            "pass": bool(metrics["issued_count"] >= 20),
        },
        "G3_issued_fraction_ge_0.50": {
            "value": metrics["issued_fraction"], "threshold": 0.50,
            "pass": bool(
                metrics["issued_fraction"] is not None
                and metrics["issued_fraction"] >= 0.50
            ),
        },
    }
    metrics["all_thresholds_pass"] = bool(
        all(v["pass"] for v in metrics["no_burn_gate_thresholds"].values())
    )
    return metrics


def _preflight_reference() -> dict[str, Any]:
    p = EXT / "report.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    vm = d.get("val_metrics", {})
    return {
        "source": str(p),
        "selected_model": d.get("selected_model"),
        "gate_pass": d.get("gate_pass"),
        "val_metrics": vm,
    }


def _render_markdown(report: dict) -> str:
    lines = [
        "# Standard BeaconExplainer fold-9 diagnostic (EXPLORATORY)",
        "",
        "**Status:** exploratory fold-9 diagnostic (selection on fold 9); "
        "NOT confirmatory. Fold 10 untouched; folds 1-9 only.",
        "",
        f"- Generated at unix: {report['generated_at_unix']}",
        f"- Selected frozen model: `{report['model']['selected_name']}` "
        f"(sha256 `{report['model']['sha256']}`)",
        f"- Model accuracy on fold-9 val: {report['model']['val_accuracy']}",
        f"- Full lengths: `{list(FULL_LENGTHS)}`",
        f"- Case seed: `{CASE_SEED}+ci`",
        "",
        "## Config summaries",
        "",
    ]
    for name, cfg in report["configs"].items():
        m = cfg["metrics"]
        lines += [
            f"### {name}",
            "",
            f"- config: `{cfg['config']}`",
            f"- cases: {m['n_cases']}/{m['n_expected']} "
            f"(complete={m['complete_all_expected']})",
            f"- issued: {m['issued_count']}/{m['n_cases']} = {m['issued_fraction']}",
            f"- L3+: {m['L3plus_count']}/{m['n_cases']} = {m['L3plus_rate']}",
            f"- L4+: {m['L4plus_count']} ({m['L4plus_rate']}), "
            f"L5+: {m['L5plus_count']} ({m['L5plus_rate']})",
            f"- transport among issued: {m['transport_among_issued_count']}/"
            f"{m['issued_count']} = {m['transport_among_issued_rate']}",
            f"- specificity among issued: {m['specificity_among_issued_count']}/"
            f"{m['issued_count']} = {m['specificity_among_issued_rate']}",
            f"- failure reasons (all): {m['failure_reason_counts']}",
            f"- failure reasons unissued: {m['failure_reason_counts_unissued']}",
            f"- failure reasons issued: {m['failure_reason_counts_issued']}",
            f"- mask length counts (issued): {m['mask_length_counts_issued']}",
            f"- mask length dist (issued): {m['mask_length_dist_issued']}",
            f"- confusion matrix rows=true cols=pred: "
            f"{m['confusion_matrix_rows_true_cols_pred']}",
            f"- accuracy: {m['accuracy']} (per-class {m['per_class_accuracy']})",
            f"- L3+ by true class: {m['L3plus_by_true_class']}",
            f"- L3+ stratified pred==true: {m['L3plus_stratified_pred_eq_true']}",
            f"- gates on issued: {m['gate_pass_counts_issued']}",
            f"- no-burn thresholds: {m['no_burn_gate_thresholds']}",
            f"- all thresholds pass: {m['all_thresholds_pass']}",
            f"- wall seconds: {cfg['wall_seconds']} "
            f"(per-case mean {m['seconds_per_case']['mean']}, "
            f"median {m['seconds_per_case']['median']}, "
            f"max {m['seconds_per_case']['max']})",
            "",
        ]
    pre = report.get("preflight_proposal_reference", {})
    if pre:
        vm = pre.get("val_metrics", {})
        lines += [
            "## Preflight proposal reference (CC-CARD restricted, read-only)",
            "",
            f"- L3+: {vm.get('L3plus_count')}/{vm.get('n_cases')} = {vm.get('L3plus_rate')}",
            f"- issued: {vm.get('issued_count')}/{vm.get('n_cases')} = {vm.get('issued_fraction')}",
            f"- transport among issued: {vm.get('transport_among_issued_count')}/"
            f"{vm.get('issued_count')} = {vm.get('transport_among_issued_rate')}",
            f"- specificity among issued: {vm.get('specificity_among_issued_count')}/"
            f"{vm.get('issued_count')} = {vm.get('specificity_among_issued_rate')}",
            f"- L4+: {vm.get('L4plus_count')}, L5+: {vm.get('L5plus_count')}",
            f"- failure reasons: {vm.get('failure_reason_counts')}",
            f"- mask lengths (issued): {vm.get('mask_length_counts')}",
            "",
        ]
    lines += [
        "## Notes",
        "",
        "- Standard `beaconxai.explainer.BeaconExplainer` (not ProposalBeaconExplainer).",
        "- Same fold-9 val windows, frozen extra_trees_current12 model, donor bank "
        "and fit data as the preflight; only the candidate-mask search/config changed.",
        "- Target = 1 - pred (binary); case seed 2026122606+ci.",
        "- Exploratory diagnostic only: any config choice informed by fold-9 "
        "results would require a NEW protocol freeze before a one-shot fold-10 test.",
        "- Fold-10 metadata/signals never read/downloaded; no frozen artifact or "
        "`.research` file edited; no commit; no aeon.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE_DEFAULT))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cases", type=int, default=0,
                    help="smoke-test only: run first N val cases; 0=all 200")
    ap.add_argument("--time-cap-s", type=float, default=1800.0,
                    help="total wall cap; partial results reported if exceeded")
    ap.add_argument("--configs", default="standard_ranked_cal,standard_first_fit")
    args = ap.parse_args()
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    # ---- load metadata-free frozen arms + guarded folds-1-9 cached arrays ----
    frozen_arms = json.loads((EXT / "frozen_arms.json").read_text())
    manifest = json.loads((EXT / "download_manifest.json").read_text())
    # Guard: frozen arms contain no fold-10 and val arm is fold 9 only.
    for arm in ("fit", "donor", "val"):
        for r in frozen_arms["arms"][arm]:
            pio.guard_signal_request(
                r,
                {int(x["ecg_id"]) for a in ("fit", "donor", "val")
                 for x in frozen_arms["arms"][a]},
            )
    manifest_by_key = {
        (r["arm"], int(r["ecg_id"])): r for r in manifest["records"]
    }
    for r in frozen_arms["arms"]["val"]:
        entry = manifest_by_key[("val", int(r["ecg_id"]))]
        if int(entry["strat_fold"]) != 9:
            raise pio.Fold10GuardError("val arm contains non-fold-9 record")
    prepared = load_prepared_arrays(cache, frozen_arms, manifest)
    donor_X, donor_y = prepared["donor"]["X"], prepared["donor"]["y"]
    val_X, val_y = prepared["val"]["X"], prepared["val"]["y"]
    val_recs = prepared["val"]["records"]
    for pos, r in enumerate(val_recs):
        if int(r["case_index"]) != pos:
            raise RuntimeError("val case_index not aligned with sorted list")
        if int(r["strat_fold"]) != 9:
            raise pio.Fold10GuardError("prepared val record not fold 9")
    load_s = time.time() - t_start
    print(f"[load] val={val_X.shape} donor={donor_X.shape} "
          f"exclusions={prepared['exclusions_E3']} ({load_s:.2f}s)", flush=True)

    # ---- frozen selected model (verify SHA-256 against lock manifest) ----
    lock = json.loads((EXT / "LOCK_MANIFEST.json").read_text())
    expected_sha = lock["hashes"]["model_extra_trees_current12_pkl"]["sha256"]
    model_path = cache / "frozen_artifacts" / "model_extra_trees_current12.pkl"
    actual_sha = pio.sha256_file(model_path)
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"model sha mismatch: {actual_sha} != {expected_sha}"
        )
    with open(model_path, "rb") as fh:
        model = pickle.load(fh)
    if hasattr(model, "clf") and hasattr(model.clf, "n_jobs"):
        model.clf.n_jobs = 1
    val_probs = model.predict_proba(val_X)
    val_pred = np.argmax(val_probs, axis=1)
    model_val_acc = float(np.mean(val_pred == val_y))
    print(f"[model] extra_trees_current12 val_acc={model_val_acc:.4f} "
          f"sha={actual_sha[:12]}", flush=True)

    n_cases = len(val_recs) if args.max_cases <= 0 else min(
        int(args.max_cases), len(val_recs)
    )
    config_names = [c.strip() for c in args.configs.split(",") if c.strip()]
    for cn in config_names:
        if cn not in CONFIGS:
            raise ValueError(f"unknown config {cn}")

    _STATE.clear()
    _STATE.update({
        "model": model,
        "donor_X": donor_X,
        "donor_y": donor_y,
        "val_X": val_X,
        "recs": val_recs,
        "configs": CONFIGS,
    })

    results_by_config: dict[str, dict[int, dict]] = {
        cn: {} for cn in config_names
    }
    wall_by_config: dict[str, float] = {}
    partial_flags: dict[str, bool] = {}
    deadline = t_start + float(args.time_cap_s)

    ctx = mp.get_context("fork")
    with cf.ProcessPoolExecutor(
        max_workers=max(1, int(args.workers)), mp_context=ctx
    ) as pool:
        for cn in config_names:
            remaining = deadline - time.time()
            if remaining <= 5.0:
                print(f"[{cn}] skipped: time cap reached", flush=True)
                wall_by_config[cn] = 0.0
                partial_flags[cn] = True
                continue
            t0 = time.time()
            futs = {
                pool.submit(_run_case, (cn, i)): i
                for i in range(n_cases)
            }
            done = 0
            capped = False
            for fut in cf.as_completed(futs, timeout=None):
                res = fut.result()
                results_by_config[cn][res["case_index"]] = res
                done += 1
                if done % 10 == 0 or done == n_cases:
                    print(f"[{cn}] {done}/{n_cases} "
                          f"elapsed={time.time()-t0:.1f}s", flush=True)
                if time.time() > deadline:
                    capped = True
                    for f in futs:
                        f.cancel()
                    break
            wall_by_config[cn] = round(time.time() - t0, 2)
            partial_flags[cn] = bool(capped or len(results_by_config[cn]) < n_cases)
            print(f"[{cn}] wall={wall_by_config[cn]}s "
                  f"done={len(results_by_config[cn])}/{n_cases} "
                  f"partial={partial_flags[cn]}", flush=True)

    # ---- aggregate + save ----
    configs_report = {}
    all_cases = {}
    for cn in config_names:
        results = [
            results_by_config[cn][i]
            for i in sorted(results_by_config[cn])
        ]
        metrics = _summarize(results, n_cases)
        configs_report[cn] = {
            "config": {
                **{k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in CONFIGS[cn].items()},
                "seed": f"{CASE_SEED}+ci",
                "explainer": "beaconxai.explainer.BeaconExplainer",
                "target": "1-pred",
            },
            "metrics": metrics,
            "wall_seconds": wall_by_config[cn],
            "partial": partial_flags[cn],
        }
        all_cases[cn] = results

    report = {
        "status": (
            "EXPLORATORY fold-9 diagnostic (selection on fold 9); NOT "
            "confirmatory; fold 10 untouched (folds 1-9 only)"
        ),
        "generated_at_unix": time.time(),
        "total_seconds": round(time.time() - t_start, 2),
        "time_cap_s": float(args.time_cap_s),
        "workers": int(args.workers),
        "max_cases": n_cases,
        "model": {
            "selected_name": "extra_trees_current12",
            "path": str(model_path),
            "sha256": actual_sha,
            "expected_sha256": expected_sha,
            "val_accuracy": model_val_acc,
        },
        "data": {
            "cache": str(cache),
            "folds": "1-9 only; fold 10 never read/downloaded",
            "val_shape": list(val_X.shape),
            "donor_shape": list(donor_X.shape),
            "val_fold9_only": True,
            "exclusions_E3": prepared["exclusions_E3"],
            "val_ecg_ids": [int(r["ecg_id"]) for r in val_recs],
            "val_y_counts": {
                "norm": int(np.sum(val_y == 0)),
                "abnormal": int(np.sum(val_y == 1)),
            },
            "frozen_arms_sha256": pio.sha256_file(EXT / "frozen_arms.json"),
            "download_manifest_sha256": pio.sha256_file(
                EXT / "download_manifest.json"
            ),
        },
        "configs": configs_report,
        "preflight_proposal_reference": _preflight_reference(),
        "label": (
            "Exploratory diagnostic; fold-9 used for both selection and "
            "evaluation. Any changed config requires a NEW protocol freeze "
            "before a one-shot fold-10 test."
        ),
    }
    report_safe = _json_safe(report)
    (out_dir / "report_standard_diag.json").write_text(
        json.dumps(report_safe, indent=2), encoding="utf-8"
    )
    cases_path = out_dir / "cases_standard_diag.json.gz"
    with gzip.open(cases_path, "wt", encoding="utf-8") as fh:
        json.dump(_json_safe({
            "note": "EXPLORATORY fold-9 diagnostic; fold 10 untouched",
            "configs": all_cases,
        }), fh)
    (out_dir / "REPORT_STANDARD_DIAG.md").write_text(
        _render_markdown(report_safe), encoding="utf-8"
    )
    # script hash + command record
    (out_dir / "RUN_META.json").write_text(json.dumps(_json_safe({
        "script": str(Path(__file__).resolve()),
        "script_sha256": pio.sha256_file(Path(__file__).resolve()),
        "argv": sys.argv,
        "python": sys.version,
        "command": ".venv/bin/python " + " ".join(sys.argv),
        "report_sha256": pio.sha256_file(
            out_dir / "report_standard_diag.json"
        ),
        "cases_gz_sha256": pio.sha256_file(cases_path),
        "total_seconds": report["total_seconds"],
        "fold10_read": False,
        "committed": False,
    }), indent=2), encoding="utf-8")

    summary = {
        "configs": {
            cn: {
                "n": r["metrics"]["n_cases"],
                "issued": r["metrics"]["issued_count"],
                "issued_frac": r["metrics"]["issued_fraction"],
                "L3plus": r["metrics"]["L3plus_count"],
                "L3plus_rate": r["metrics"]["L3plus_rate"],
                "L4plus": r["metrics"]["L4plus_count"],
                "L5plus": r["metrics"]["L5plus_count"],
                "transport_issued": r["metrics"]["transport_among_issued_rate"],
                "specificity_issued": r["metrics"]["specificity_among_issued_rate"],
                "accuracy": r["metrics"]["accuracy"],
                "all_thresholds_pass": r["metrics"]["all_thresholds_pass"],
                "wall_s": r["wall_seconds"],
            }
            for cn, r in configs_report.items()
        },
        "total_seconds": report["total_seconds"],
        "fold10_read": False,
    }
    print(json.dumps(_json_safe(summary), indent=2))


if __name__ == "__main__":
    main()
