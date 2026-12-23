"""Exploratory fold-9 diagnostic: donor-consensus mask selection wrapper.

Scope: PTB-XL folds 1-9 ONLY (fold 10 never read/downloaded/listed). Reuses
cached data in /tmp/opencode/ptbxl and frozen fit/donor/val arms + frozen
extra_trees_current12 model from artifacts/external_ptbxl_2026_12_26/
(read-only). Writes ONLY to artifacts/ptbxl_donorrobust_diag_2026_12_26/.

This is an EXPLORATORY fold-9 diagnostic, NOT a confirmatory run and NOT a
new protocol freeze. Only difference vs standard config A
(standard_ranked_cal) is candidate-mask selection: gate-blind donor-consensus
over a fixed target-class working-donor subset disjoint from held-out donors.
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
STD = ROOT / "artifacts" / "ptbxl_standard_diag_2026_12_26"
CACHE_DEFAULT = Path("/tmp/opencode/ptbxl")

sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(STD))

import ptbxl_io as pio  # noqa: E402
from run_preflight import load_prepared_arrays  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from donor_consensus_explainer import DonorConsensusExplainer  # noqa: E402
from run_standard_diag import _json_safe, _summarize  # noqa: E402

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
    selector="ranked_cal",
    candidate_selection="length_balanced",
)
CONFIGS = {
    "donor_consensus_k8": {
        **BASE_KW,
        "consensus_k": 8,
        "consensus_policy": "flip_count_then_geometry",
    },
    "donor_consensus_k20": {
        **BASE_KW,
        "consensus_k": 20,
        "consensus_policy": "flip_count_then_geometry",
    },
    "donor_consensus_k50": {
        **BASE_KW,
        "consensus_k": 50,
        "consensus_policy": "flip_count_then_geometry",
    },
}

_STATE: dict[str, Any] = {}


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
    kw = dict(st["configs"][config_name])
    consensus_k = int(kw.pop("consensus_k"))
    policy = str(kw.pop("consensus_policy"))
    cfg = BeaconConfig(**kw, seed=int(CASE_SEED + ci))
    ex = DonorConsensusExplainer(
        model, donor_X, donor_y, config=cfg,
        consensus_k=consensus_k, consensus_policy=policy,
    )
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


def _baseline_reference() -> dict[str, Any]:
    p = STD / "report_standard_diag.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    a = d.get("configs", {}).get("standard_ranked_cal", {})
    return {
        "source": str(p),
        "metrics": a.get("metrics", {}),
        "wall_seconds": a.get("wall_seconds"),
        "config": a.get("config"),
    }


def _render_markdown(report: dict) -> str:
    lines = [
        "# Donor-consensus wrapper fold-9 diagnostic (EXPLORATORY)",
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
        "## Selection rule (gate-blind donor consensus)",
        "",
        "- Same fold-9 val windows, frozen model, donor bank, fit data, "
        "lengths 5..300, budget 25, n_random 100 as standard config A.",
        "- Candidate pool identical to standard `working_success`: masks "
        "flipping both standard working donors pool[0], pool[1].",
        "- Fixed consensus subset W = [pool[0], pool[1]] + pool[4:4+(K-2)] "
        "with K=8, target-class donors only, explicitly disjoint from "
        "held-out transport donors pool[2:4].",
        "- Score = number of W donors flipped (pred==target) by the mask. "
        "No margins, gate outcomes, random controls, noise, seam or delay "
        "used for selection. Tie-break: shorter total length, then "
        "lexicographic interval tuple.",
        "- Selected mask alone is audited by unchanged standard gate code "
        "(held-out transport, specificity, seam/range, noise, delay).",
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
    base = report.get("baseline_standard_ranked_cal", {}).get("metrics", {})
    if base:
        lines += [
            "## Baseline reference (read-only): standard_ranked_cal",
            "",
            f"- issued: {base.get('issued_count')}/{base.get('n_cases')} = "
            f"{base.get('issued_fraction')}",
            f"- L3+: {base.get('L3plus_count')}/{base.get('n_cases')} = "
            f"{base.get('L3plus_rate')}",
            f"- L4+: {base.get('L4plus_count')}, L5+: {base.get('L5plus_count')}",
            f"- transport among issued: "
            f"{base.get('transport_among_issued_count')}/"
            f"{base.get('issued_count')} = "
            f"{base.get('transport_among_issued_rate')}",
            f"- specificity among issued: "
            f"{base.get('specificity_among_issued_count')}/"
            f"{base.get('issued_count')} = "
            f"{base.get('specificity_among_issued_rate')}",
            f"- failure reasons: {base.get('failure_reason_counts')}",
            f"- mask lengths (issued): {base.get('mask_length_counts_issued')}",
            "",
        ]
    lines += [
        "## Notes",
        "",
        "- Standalone artifact-local wrapper `DonorConsensusExplainer`; "
        "`beaconxai/explainer.py` unmodified.",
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
    ap.add_argument("--time-cap-s", type=float, default=1800.0)
    ap.add_argument("--configs", default="donor_consensus_k8")
    args = ap.parse_args()
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    frozen_arms = json.loads((EXT / "frozen_arms.json").read_text())
    manifest = json.loads((EXT / "download_manifest.json").read_text())
    allowed_ids = {
        int(x["ecg_id"]) for a in ("fit", "donor", "val")
        for x in frozen_arms["arms"][a]
    }
    for arm in ("fit", "donor", "val"):
        for r in frozen_arms["arms"][arm]:
            pio.guard_signal_request(r, allowed_ids)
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
    print(f"[load] val={val_X.shape} donor={donor_X.shape} "
          f"exclusions={prepared['exclusions_E3']} "
          f"({time.time()-t_start:.2f}s)", flush=True)

    lock = json.loads((EXT / "LOCK_MANIFEST.json").read_text())
    expected_sha = lock["hashes"]["model_extra_trees_current12_pkl"]["sha256"]
    model_path = cache / "frozen_artifacts" / "model_extra_trees_current12.pkl"
    actual_sha = pio.sha256_file(model_path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"model sha mismatch: {actual_sha} != {expected_sha}")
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
            futs = {pool.submit(_run_case, (cn, i)): i for i in range(n_cases)}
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
            partial_flags[cn] = bool(
                capped or len(results_by_config[cn]) < n_cases
            )
            print(f"[{cn}] wall={wall_by_config[cn]}s "
                  f"done={len(results_by_config[cn])}/{n_cases} "
                  f"partial={partial_flags[cn]}", flush=True)

    configs_report = {}
    all_cases = {}
    for cn in config_names:
        results = [results_by_config[cn][i] for i in sorted(results_by_config[cn])]
        metrics = _summarize(results, n_cases)
        configs_report[cn] = {
            "config": {
                **{k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in CONFIGS[cn].items()},
                "seed": f"{CASE_SEED}+ci",
                "explainer": "DonorConsensusExplainer",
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
        "baseline_standard_ranked_cal": _baseline_reference(),
        "label": (
            "Exploratory diagnostic; fold-9 used for both selection and "
            "evaluation. Any changed config requires a NEW protocol freeze "
            "before a one-shot fold-10 test."
        ),
    }
    report_safe = _json_safe(report)
    (out_dir / "report_donorrobust_diag.json").write_text(
        json.dumps(report_safe, indent=2), encoding="utf-8"
    )
    cases_path = out_dir / "cases_donorrobust_diag.json.gz"
    with gzip.open(cases_path, "wt", encoding="utf-8") as fh:
        json.dump(_json_safe({
            "note": "EXPLORATORY fold-9 diagnostic; fold 10 untouched",
            "configs": all_cases,
        }), fh)
    (out_dir / "REPORT_DONORROBUST_DIAG.md").write_text(
        _render_markdown(report_safe), encoding="utf-8"
    )
    (out_dir / "RUN_META.json").write_text(json.dumps(_json_safe({
        "script": str(Path(__file__).resolve()),
        "script_sha256": pio.sha256_file(Path(__file__).resolve()),
        "wrapper": str(Path(__file__).resolve().parent / "donor_consensus_explainer.py"),
        "wrapper_sha256": pio.sha256_file(
            Path(__file__).resolve().parent / "donor_consensus_explainer.py"
        ),
        "explainer_lib_sha256": pio.sha256_file(ROOT / "beaconxai" / "explainer.py"),
        "argv": sys.argv,
        "python": sys.version,
        "command": ".venv/bin/python " + " ".join(sys.argv),
        "report_sha256": pio.sha256_file(
            out_dir / "report_donorrobust_diag.json"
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
                "failure_reasons": r["metrics"]["failure_reason_counts"],
                "mask_lengths": r["metrics"]["mask_length_counts_issued"],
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
