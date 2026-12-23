"""Exploratory fold-9 diagnostic: stronger existing adapter (mlp_flat) on PTB-XL.

Scope: PTB-XL folds 1-9 ONLY (fold 10 never read/downloaded/listed). Uses the
cached data in /tmp/opencode/ptbxl and the frozen fit/donor/val arms from
artifacts/external_ptbxl_2026_12_26/ (read-only). Writes ONLY into
artifacts/ptbxl_mlp_diag_2026_12_26/.

1. Train mlp_flat exactly as make_model in next_clean_candidate/run_dev.py on
   the same frozen fit arm; evaluate fold-9 val (200) and donor bank (1000).
2. Only if val accuracy > 0.710: run standard BeaconExplainer config A
   (same as artifacts/ptbxl_standard_diag_2026_12_26/) on all 200 fold-9 val
   cases; otherwise skip cards and report honestly.

EXPLORATORY fold-9 diagnostic (selection/interpretation on fold 9), NOT a
confirmatory run and NOT a new protocol freeze. No frozen artifact or
.research edit; no commit; no aeon.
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
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
CACHE_DEFAULT = Path("/tmp/opencode/ptbxl")

sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

import ptbxl_io as pio  # noqa: E402
from run_preflight import load_prepared_arrays  # noqa: E402
from beaconxai.adapters import SklearnWindowAdapter  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402

CASE_SEED = 2026122606
REFERENCE_ACC = 0.710
FULL_LENGTHS = (5, 7, 9, 12, 16, 20, 24, 50, 80, 110, 160, 220, 300)
CONFIG_A = dict(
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

_STATE: dict[str, Any] = {}


def make_mlp_flat(X: np.ndarray, y: np.ndarray):
    """Exact copy of next_clean_candidate_2026_12_19/run_dev.py mlp_flat."""
    return SklearnWindowAdapter(
        MLPClassifier(
            hidden_layer_sizes=(64,), max_iter=80,
            early_stopping=True, random_state=0,
        ),
        scale=True,
    ).fit(X, y)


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


def _run_case(ci: int) -> dict[str, Any]:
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
    cfg = BeaconConfig(**CONFIG_A, seed=int(CASE_SEED + ci))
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
    acc = rate(sum(1 for r in results if r["pred"] == r["y"]), n)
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
        "transport_among_issued_rate": rate(len(transport_issued), len(issued)),
        "specificity_among_issued_count": len(spec_issued),
        "specificity_among_issued_rate": rate(len(spec_issued), len(issued)),
        "failure_reason_counts": _count_by(results, "failure_reason"),
        "failure_reason_counts_unissued": _count_by(
            [r for r in results if not r["issued"]], "failure_reason"
        ),
        "failure_reason_counts_issued": _count_by(issued, "failure_reason"),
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
    return metrics


def _render_markdown(report: dict) -> str:
    lines = [
        "# PTB-XL fold-9 diagnostic: mlp_flat (EXPLORATORY)",
        "",
        "**Status:** exploratory fold-9 diagnostic (selection on fold 9); "
        "NOT confirmatory. Fold 10 untouched; folds 1-9 only.",
        "",
        f"- Generated at unix: {report['generated_at_unix']}",
        f"- Model: `mlp_flat` "
        "(SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,), "
        "max_iter=80, early_stopping=True, random_state=0), scale=True))",
        f"- Fold-9 val accuracy: {report['model']['val_accuracy']} "
        f"(reference extra_trees_current12 = {REFERENCE_ACC})",
        f"- Donor bank accuracy: {report['model']['donor_accuracy']}",
        f"- Full lengths: `{list(FULL_LENGTHS)}`",
        f"- Case seed: `{CASE_SEED}+ci`; target = 1 - pred",
        "",
    ]
    if report.get("cards_skipped"):
        lines += [
            "## Cards skipped",
            "",
            f"Val accuracy {report['model']['val_accuracy']} <= {REFERENCE_ACC}; "
            "standard config A card evaluation NOT run per protocol.",
            "",
        ]
    else:
        cfg = report["configs"]["standard_ranked_cal"]
        m = cfg["metrics"]
        lines += [
            "## Standard config A (ranked_cal / length_balanced)",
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
            f"- gates on issued: {m['gate_pass_counts_issued']}",
            f"- wall seconds: {cfg['wall_seconds']} "
            f"(per-case mean {m['seconds_per_case']['mean']}, "
            f"median {m['seconds_per_case']['median']}, "
            f"max {m['seconds_per_case']['max']})",
            "",
        ]
    lines += [
        "## Baseline reference (standard config A, extra_trees_current12, read-only)",
        "",
        "- val accuracy 0.710; issued 145/200 = 0.725; L3+ 30/200 = 0.15; "
        "transport among issued 39/145 = 0.269; specificity among issued "
        "126/145 = 0.869; accuracy 0.710; confusion [[81,19],[39,61]].",
        "",
        "## Notes",
        "",
        "- Same fold-9 val windows, frozen fit/donor/val arms as the preflight.",
        "- Model trained from scratch on the frozen fit arm, exact mlp_flat "
        "definition from next_clean_candidate_2026_12_19/run_dev.py.",
        "- Exploratory diagnostic only: any config choice informed by fold-9 "
        "results would require a NEW protocol freeze before a one-shot fold-10 test.",
        "- Fold-10 metadata/signals never read/downloaded; no frozen artifact or "
        "`.research` file edited; no commit; no aeon.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE_DEFAULT))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--time-cap-s", type=float, default=1800.0)
    args = ap.parse_args()
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ---- load metadata-free frozen arms + guarded folds-1-9 cached arrays ----
    frozen_arms = json.loads((EXT / "frozen_arms.json").read_text())
    manifest = json.loads((EXT / "download_manifest.json").read_text())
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
    fit_X, fit_y = prepared["fit"]["X"], prepared["fit"]["y"]
    donor_X, donor_y = prepared["donor"]["X"], prepared["donor"]["y"]
    val_X, val_y = prepared["val"]["X"], prepared["val"]["y"]
    val_recs = prepared["val"]["records"]
    for pos, r in enumerate(val_recs):
        if int(r["case_index"]) != pos:
            raise RuntimeError("val case_index not aligned with sorted list")
        if int(r["strat_fold"]) != 9:
            raise pio.Fold10GuardError("prepared val record not fold 9")
    load_s = time.time() - t_start
    print(f"[load] fit={fit_X.shape} donor={donor_X.shape} val={val_X.shape} "
          f"exclusions={prepared['exclusions_E3']} ({load_s:.2f}s)", flush=True)

    # ---- fit mlp_flat exactly as next_clean_candidate make_model ----
    t0 = time.time()
    model = make_mlp_flat(fit_X, fit_y)
    fit_s = time.time() - t0
    val_probs = model.predict_proba(val_X)
    val_pred = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    per_class = {
        str(c): float(np.mean(val_pred[val_y == c] == c)) for c in (0, 1)
    }
    donor_probs = model.predict_proba(donor_X)
    donor_pred = np.argmax(donor_probs, axis=1)
    donor_acc = float(np.mean(donor_pred == donor_y))
    print(f"[model] mlp_flat fit={fit_s:.1f}s val_acc={val_acc:.4f} "
          f"donor_acc={donor_acc:.4f} per_class={per_class}", flush=True)

    model_path = out_dir / "model_mlp_flat.pkl"
    with open(model_path, "wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    model_report = {
        "name": "mlp_flat",
        "definition": (
            "SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,), "
            "max_iter=80, early_stopping=True, random_state=0), scale=True)"
        ),
        "fit_n": int(len(fit_y)),
        "donor_n": int(len(donor_y)),
        "val_n": int(len(val_y)),
        "fit_seconds": round(fit_s, 2),
        "val_accuracy": val_acc,
        "val_per_class_accuracy": per_class,
        "val_confusion_rows_true_cols_pred": [
            [int(np.sum((val_y == a) & (val_pred == b))) for b in (0, 1)]
            for a in (0, 1)
        ],
        "donor_accuracy": donor_acc,
        "estimator_n_iter": int(getattr(model.estimator, "n_iter_", -1)),
        "estimator_best_validation_score": (
            float(model.estimator.best_validation_score_)
            if getattr(model.estimator, "best_validation_score_", None) is not None
            else None
        ),
        "reference_extra_trees_val_accuracy": REFERENCE_ACC,
        "predicts_cards": bool(val_acc > REFERENCE_ACC),
        "model_path": str(model_path),
        "model_sha256": pio.sha256_file(model_path),
    }
    (out_dir / "report_model.json").write_text(
        json.dumps(_json_safe(model_report), indent=2), encoding="utf-8"
    )

    report: dict[str, Any] = {
        "status": (
            "EXPLORATORY fold-9 diagnostic (selection on fold 9); NOT "
            "confirmatory; fold 10 untouched (folds 1-9 only)"
        ),
        "generated_at_unix": time.time(),
        "model": model_report,
        "config": {
            **{k: (list(v) if isinstance(v, tuple) else v)
               for k, v in CONFIG_A.items()},
            "seed": f"{CASE_SEED}+ci",
            "explainer": "beaconxai.explainer.BeaconExplainer",
            "target": "1-pred",
        },
        "data": {
            "cache": str(cache),
            "folds": "1-9 only; fold 10 never read/downloaded",
            "fit_shape": list(fit_X.shape),
            "donor_shape": list(donor_X.shape),
            "val_shape": list(val_X.shape),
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
    }

    if val_acc > REFERENCE_ACC:
        _STATE.clear()
        _STATE.update({
            "model": model,
            "donor_X": donor_X,
            "donor_y": donor_y,
            "val_X": val_X,
            "recs": val_recs,
        })
        n_cases = len(val_recs)
        results_by_index: dict[int, dict] = {}
        deadline = t_start + float(args.time_cap_s)
        ctx = mp.get_context("fork")
        t0 = time.time()
        with cf.ProcessPoolExecutor(
            max_workers=max(1, int(args.workers)), mp_context=ctx
        ) as pool:
            futs = {pool.submit(_run_case, i): i for i in range(n_cases)}
            done = 0
            capped = False
            for fut in cf.as_completed(futs, timeout=None):
                res = fut.result()
                results_by_index[res["case_index"]] = res
                done += 1
                if done % 10 == 0 or done == n_cases:
                    print(f"[cards] {done}/{n_cases} "
                          f"elapsed={time.time()-t0:.1f}s", flush=True)
                if time.time() > deadline:
                    capped = True
                    for f in futs:
                        f.cancel()
                    break
        wall = round(time.time() - t0, 2)
        partial = bool(capped or len(results_by_index) < n_cases)
        results = [results_by_index[i] for i in sorted(results_by_index)]
        metrics = _summarize(results, n_cases)
        report["configs"] = {
            "standard_ranked_cal": {
                "config": {
                    **{k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in CONFIG_A.items()},
                    "seed": f"{CASE_SEED}+ci",
                    "explainer": "beaconxai.explainer.BeaconExplainer",
                    "target": "1-pred",
                },
                "metrics": metrics,
                "wall_seconds": wall,
                "partial": partial,
            }
        }
        report["cards_skipped"] = False
        with gzip.open(out_dir / "cases_mlp_diag.json.gz", "wt",
                       encoding="utf-8") as fh:
            json.dump(_json_safe({
                "note": "EXPLORATORY fold-9 diagnostic; fold 10 untouched",
                "config": "standard_ranked_cal",
                "model": "mlp_flat",
                "cases": results,
            }), fh)
        print(f"[cards] wall={wall}s partial={partial}", flush=True)
    else:
        report["cards_skipped"] = True
        report["cards_skipped_reason"] = (
            f"val_accuracy {val_acc:.4f} <= {REFERENCE_ACC}"
        )
        print(f"[cards] SKIPPED: val_acc {val_acc:.4f} <= {REFERENCE_ACC}",
              flush=True)

    report["total_seconds"] = round(time.time() - t_start, 2)
    report_safe = _json_safe(report)
    (out_dir / "report_mlp_diag.json").write_text(
        json.dumps(report_safe, indent=2), encoding="utf-8"
    )
    (out_dir / "REPORT_MLP_DIAG.md").write_text(
        _render_markdown(report_safe), encoding="utf-8"
    )
    (out_dir / "RUN_META.json").write_text(json.dumps(_json_safe({
        "script": str(Path(__file__).resolve()),
        "script_sha256": pio.sha256_file(Path(__file__).resolve()),
        "argv": sys.argv,
        "python": sys.version,
        "command": ".venv/bin/python " + " ".join(sys.argv),
        "report_sha256": pio.sha256_file(out_dir / "report_mlp_diag.json"),
        "total_seconds": report["total_seconds"],
        "fold10_read": False,
        "committed": False,
    }), indent=2), encoding="utf-8")

    summary = {
        "model": {
            "name": "mlp_flat",
            "val_accuracy": val_acc,
            "donor_accuracy": donor_acc,
            "fit_seconds": round(fit_s, 2),
        },
        "cards_skipped": bool(report["cards_skipped"]),
        "total_seconds": report["total_seconds"],
        "fold10_read": False,
    }
    if not report["cards_skipped"]:
        m = report["configs"]["standard_ranked_cal"]["metrics"]
        summary["cards"] = {
            "issued": m["issued_count"],
            "issued_frac": m["issued_fraction"],
            "L3plus": m["L3plus_count"],
            "L3plus_rate": m["L3plus_rate"],
            "L4plus": m["L4plus_count"],
            "L5plus": m["L5plus_count"],
            "transport_issued": m["transport_among_issued_rate"],
            "specificity_issued": m["specificity_among_issued_rate"],
            "accuracy": m["accuracy"],
            "wall_s": report["configs"]["standard_ranked_cal"]["wall_seconds"],
        }
    print(json.dumps(_json_safe(summary), indent=2))


if __name__ == "__main__":
    main()
