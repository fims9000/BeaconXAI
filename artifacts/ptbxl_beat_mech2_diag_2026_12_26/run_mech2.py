"""Exploratory fold-9 PTB-XL beat-level mechanical selection diagnostic.

Variants (fold 1-9 ONLY; fold 10 never read/downloaded/listed):
  A) T=80, extended lengths up to 28 (baseline + 26, 28), budget 40,
     max_intervals=1.
  B) T=80, baseline lengths 4..24, budget 25, frac 0.35, max_intervals=2.
  C) T=120 re-extracted beats around same detector R-peaks, ET current12,
     1.5x scaled lengths (6,8,9,11,14,18,20,24,27,30,36), budget 25,
     frac 0.35, max_intervals=1.

Reuses (read-only) extraction/sampling/model helpers and the frozen arms
from artifacts/ptbxl_beat_diag_2026_12_26/ and
artifacts/external_ptbxl_2026_12_26/. Writes only into
artifacts/ptbxl_beat_mech2_diag_2026_12_26/ (or a /tmp smoke dir).

EXPLORATORY fold-9 diagnostic (selection on fold 9); NOT confirmatory.
No edits to frozen artifacts, .research/ or beaconxai/explainer.py; no
commit; no aeon.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
BASE_DIR = ROOT / "artifacts" / "ptbxl_beat_diag_2026_12_26"
CACHE_DEFAULT = Path("/tmp/opencode/ptbxl")

BASE_SCRIPT_SHA = "97f868786eb780acee443cdd6577e528b2586ca672f18b1e5947584c2d1dab49"
FROZEN_ARMS_SHA = "00321510b8e3d6624e4a5348e2f678ad0233b6c1e583f6309c4fe608b6eab262"

sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_base_module():
    path = BASE_DIR / "run_beat_diag.py"
    got = _sha256(path)
    if got != BASE_SCRIPT_SHA:
        raise RuntimeError(f"base script sha mismatch: {got}")
    spec = importlib.util.spec_from_file_location("run_beat_diag_base", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


rbd = _load_base_module()

BASE_LENGTHS = (4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24)
BASE_CONFIG_RAW = dict(
    lengths=BASE_LENGTHS,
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

VARIANTS: dict[str, dict[str, Any]] = {
    "A": {
        "label": "t80_lengths_to_28_budget40",
        "T": 80,
        "config": {
            **BASE_CONFIG_RAW,
            "lengths": BASE_LENGTHS + (26, 28),
            "budget": 40,
            "max_intervals": 1,
        },
    },
    "B": {
        "label": "t80_max_intervals2",
        "T": 80,
        "config": {
            **BASE_CONFIG_RAW,
            "max_intervals": 2,
        },
    },
    "C": {
        "label": "t120_et_current12_scaled_lengths",
        "T": 120,
        "config": {
            **BASE_CONFIG_RAW,
            "lengths": (6, 8, 9, 11, 14, 18, 20, 24, 27, 30, 36),
            "budget": 25,
            "max_intervals": 1,
        },
    },
}

CASE_SEED = rbd.CASE_SEED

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


def _prepare_dataset(
    T: int,
    cache: Path,
    frozen_arms: dict[str, Any],
    manifest_by_key: dict[tuple[str, int], dict],
    allowed_ids: set[int],
    verify: bool,
) -> dict[str, Any]:
    """Extract beats with window T using the shared detector/caps/seeds."""
    rbd.T_BEAT = int(T)
    rbd.HALF = int(T) // 2
    t0 = time.time()
    extraction: dict[str, Any] = {}
    sample_stats: dict[str, Any] = {}
    sampled: dict[str, Any] = {}
    for arm in ("fit", "donor", "val"):
        meta, wins, stats = rbd.build_beat_pool(
            arm, frozen_arms["arms"][arm], cache, manifest_by_key,
            allowed_ids, verify_hashes=verify,
        )
        meta_s, X = rbd.sample_beats(meta, wins, rbd.CAPS[arm], rbd.SEEDS[arm])
        y_s = np.asarray([int(m["y"]) for m in meta_s], dtype=int)
        if arm == "val":
            for pos, m in enumerate(meta_s):
                if int(m["case_index"]) != pos:
                    raise RuntimeError("val case_index not aligned")
                if int(m["strat_fold"]) != 9:
                    raise rbd.pio.Fold10GuardError(
                        "sampled val beat not fold 9"
                    )
        sampled[arm] = {"meta": meta_s, "X": X, "y": y_s}
        extraction[arm] = stats
        sample_stats[arm] = {
            "n": int(len(y_s)),
            "n_norm": int(np.sum(y_s == 0)),
            "n_abnormal": int(np.sum(y_s == 1)),
            "unique_patients": int(
                len({int(m["patient_id"]) for m in meta_s})
            ),
            "unique_records": int(
                len({int(m["ecg_id"]) for m in meta_s})
            ),
        }
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        pa = {int(m["patient_id"]) for m in sampled[a]["meta"]}
        pb = {int(m["patient_id"]) for m in sampled[b]["meta"]}
        if pa & pb:
            raise RuntimeError(f"sampled beat patient overlap {a}/{b}")
    fit_X, fit_y = sampled["fit"]["X"], sampled["fit"]["y"]
    t_fit0 = time.time()
    model = rbd.make_model("extra_trees_current12", fit_X, fit_y)
    fit_s = time.time() - t_fit0
    val_X, val_y = sampled["val"]["X"], sampled["val"]["y"]
    val_probs = model.predict_proba(val_X)
    val_pred = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    donor_probs = model.predict_proba(sampled["donor"]["X"])
    donor_pred = np.argmax(donor_probs, axis=1)
    donor_acc = float(np.mean(donor_pred == sampled["donor"]["y"]))
    return {
        "T": int(T),
        "model": model,
        "donor_X": sampled["donor"]["X"],
        "donor_y": sampled["donor"]["y"],
        "val_X": val_X,
        "val_y": val_y,
        "val_recs": sampled["val"]["meta"],
        "val_probs": val_probs,
        "val_pred": val_pred,
        "val_acc": val_acc,
        "donor_acc": donor_acc,
        "fit_seconds": round(fit_s, 2),
        "extraction": extraction,
        "samples": sample_stats,
        "extraction_seconds": round(time.time() - t0, 2),
        "confusion_matrix_rows_true_cols_pred": [
            [int(np.sum((val_y == t) & (val_pred == p))) for p in (0, 1)]
            for t in (0, 1)
        ],
        "per_class_accuracy": {
            str(c): float(np.mean(val_pred[val_y == c] == c))
            if np.sum(val_y == c) > 0 else None
            for c in (0, 1)
        },
    }


def _run_case(ci: int) -> dict[str, Any]:
    st = _STATE
    model = st["model"]
    donor_X = st["donor_X"]
    donor_y = st["donor_y"]
    x = st["val_X"][ci]
    rec = st["recs"][ci]
    if int(rec["case_index"]) != ci:
        raise RuntimeError("val case_index not aligned")
    if int(rec["strat_fold"]) != 9:
        raise rbd.pio.Fold10GuardError("non-fold-9 validation beat")
    t0 = time.time()
    probs = model.predict_proba(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    cfg = rbd.BeaconConfig(**st["config_kw"], seed=int(CASE_SEED + ci))
    ex = rbd.BeaconExplainer(model, donor_X, donor_y, config=cfg)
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
        "peak_idx": int(rec["peak_idx"]),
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


def _augment_metrics(res: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    issued = [r for r in results if r["issued"]]
    n_iv: dict[str, int] = {}
    total_lens: list[int] = []
    iv_lens: list[int] = []
    for r in issued:
        ivs = r["intervals"] or []
        n_iv[str(len(ivs))] = n_iv.get(str(len(ivs)), 0) + 1
        if ivs:
            total_lens.append(int(sum(b - a for a, b in ivs)))
            for a, b in ivs:
                iv_lens.append(int(b - a))
    res["n_intervals_counts_issued"] = dict(sorted(n_iv.items()))
    tot_counts: dict[str, int] = {}
    for L in total_lens:
        tot_counts[str(L)] = tot_counts.get(str(L), 0) + 1
    res["mask_length_counts_issued"] = dict(sorted(
        tot_counts.items(), key=lambda kv: int(kv[0])
    ))
    res["total_mask_length_dist_issued"] = {
        "n": len(total_lens),
        "min": int(min(total_lens)) if total_lens else None,
        "max": int(max(total_lens)) if total_lens else None,
        "mean": float(np.mean(total_lens)) if total_lens else None,
        "median": float(np.median(total_lens)) if total_lens else None,
    }
    iv_counts: dict[str, int] = {}
    for L in iv_lens:
        iv_counts[str(L)] = iv_counts.get(str(L), 0) + 1
    res["interval_length_counts_issued"] = dict(sorted(
        iv_counts.items(), key=lambda kv: int(kv[0])
    ))
    return res


def _run_variant(
    key: str,
    spec: dict[str, Any],
    data: dict[str, Any],
    n_cases: int,
    workers: int,
    time_cap_s: float,
) -> dict[str, Any]:
    """Run cards for one variant and return {metrics, results, wall, ...}."""
    config_kw = dict(spec["config"])
    # Validate config with the frozen BeaconConfig.
    rbd.BeaconConfig(**config_kw, seed=int(CASE_SEED)).validate()
    _STATE.clear()
    _STATE.update({
        "model": data["model"],
        "donor_X": data["donor_X"],
        "donor_y": data["donor_y"],
        "val_X": data["val_X"],
        "recs": data["val_recs"],
        "config_kw": config_kw,
    })
    results_by_index: dict[int, dict] = {}
    t0 = time.time()
    deadline = t0 + float(time_cap_s)
    partial = False
    ctx = mp.get_context("fork")
    with cf.ProcessPoolExecutor(
        max_workers=max(1, int(workers)), mp_context=ctx
    ) as pool:
        futs = {pool.submit(_run_case, i): i for i in range(n_cases)}
        done = 0
        for fut in cf.as_completed(futs):
            r = fut.result()
            results_by_index[r["case_index"]] = r
            done += 1
            if done % 20 == 0 or done == n_cases:
                print(f"[cards:{key}] {done}/{n_cases} "
                      f"elapsed={time.time()-t0:.1f}s", flush=True)
            if time.time() > deadline:
                partial = True
                for f in futs:
                    f.cancel()
                break
    wall = round(time.time() - t0, 2)
    partial = bool(partial or len(results_by_index) < n_cases)
    results = [results_by_index[i] for i in sorted(results_by_index)]
    metrics = _augment_metrics(
        rbd._summarize(results, n_cases), results
    )
    return {
        "key": key,
        "label": spec["label"],
        "T": int(spec["T"]),
        "config": {
            **{k: (list(v) if isinstance(v, tuple) else v)
               for k, v in config_kw.items()},
            "seed": f"{CASE_SEED}+ci",
            "target": "1-pred",
        },
        "metrics": metrics,
        "wall_seconds": wall,
        "partial": partial,
        "n_cases_run": len(results),
        "results": results,
    }


def _fmt(x: Any) -> str:
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# PTB-XL beat-level mechanical selection diagnostic (EXPLORATORY)",
        "",
        "**Status:** exploratory fold-9 diagnostic (selection on fold 9); "
        "NOT confirmatory. Fold 10 untouched; folds 1-9 only.",
        "",
        f"- Generated at unix: {report['generated_at_unix']}",
        "- Baseline reference: T=80 ET current12, lengths "
        "`(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, frac 0.35, "
        "max_intervals 1: val acc 0.750, issued 151/200=0.755, "
        "L3+ 57/200=0.285, L4+ 44, L5+ 5, transport 67/151=0.444, "
        "specificity 140/151=0.927.",
        "- Stage gate: issued >= 0.50, L3+ >= 0.35 (or >= 0.30), "
        "transport >= 0.50-0.65, specificity >= 0.85.",
        "",
        "## Datasets",
        "",
    ]
    for T, ds in report["datasets"].items():
        lines += [
            f"### T={T}",
            "",
            f"- model val acc: {_fmt(ds['val_accuracy'])} "
            f"(per-class {ds['per_class_accuracy']}); donor acc "
            f"{_fmt(ds['donor_acc'])}; fit {ds['fit_seconds']}s; "
            f"extraction {ds['extraction_seconds']}s.",
            f"- confusion rows=true cols=pred: "
            f"{ds['confusion_matrix_rows_true_cols_pred']}",
            f"- samples: {ds['samples']}",
            f"- patient overlap: {ds['patient_overlap']}",
            "- beat extraction: "
            + "; ".join(
                f"{arm} pool={ds['extraction'][arm]['total_beats_kept']}"
                f"/records={ds['extraction'][arm]['records_loaded']}"
                for arm in ("fit", "donor", "val")
            ),
            "",
        ]
    if report.get("reproducibility_validation"):
        lines += [
            "## Reproducibility validation (T=80 vs baseline cases)",
            "",
            f"- {report['reproducibility_validation']}",
            "",
        ]
    lines += ["## Variants", ""]
    for key in ("A", "B", "C"):
        v = report["variants"].get(key)
        if not v:
            continue
        m = v["metrics"]
        lines += [
            f"### {key}) {v['label']} (T={v['T']})",
            "",
            f"- config: `{v['config']}`",
            f"- cases: {m['n_cases']}/{m['n_expected']} "
            f"(complete={m['complete_all_expected']}); wall {v['wall_seconds']}s "
            f"(per-case mean {_fmt(m['seconds_per_case']['mean'])}, "
            f"median {_fmt(m['seconds_per_case']['median'])}, "
            f"max {_fmt(m['seconds_per_case']['max'])})",
            f"- val acc: {_fmt(m['accuracy'])}; confusion "
            f"{m['confusion_matrix_rows_true_cols_pred']}",
            f"- issued: {m['issued_count']}/{m['n_cases']} = "
            f"{_fmt(m['issued_fraction'])}",
            f"- L3+: {m['L3plus_count']}/{m['n_cases']} = "
            f"{_fmt(m['L3plus_rate'])}; L4+ {m['L4plus_count']} "
            f"({_fmt(m['L4plus_rate'])}); L5+ {m['L5plus_count']} "
            f"({_fmt(m['L5plus_rate'])})",
            f"- transport among issued: {m['transport_among_issued_count']}/"
            f"{m['issued_count']} = {_fmt(m['transport_among_issued_rate'])}",
            f"- specificity among issued: {m['specificity_among_issued_count']}/"
            f"{m['issued_count']} = {_fmt(m['specificity_among_issued_rate'])}",
            f"- failure reasons all: {m['failure_reason_counts']}",
            f"- failure reasons issued: {m['failure_reason_counts_issued']}",
            f"- levels: {m['level_counts']}",
            f"- gates issued: {m['gate_pass_counts_issued']}",
            f"- mask total-length counts issued: "
            f"{m['mask_length_counts_issued']}",
            f"- mask total-length dist issued: "
            f"{m['total_mask_length_dist_issued']}",
            f"- n_intervals counts issued: {m['n_intervals_counts_issued']}",
            f"- interval length counts issued: "
            f"{m['interval_length_counts_issued']}",
            "",
        ]
    lines += [
        "## Notes",
        "",
        "- Exploratory fold-9 diagnostic only; any config choice informed by "
        "fold-9 results requires a NEW protocol freeze before a one-shot "
        "fold-10 test.",
        "- Fold-10 metadata/signals never read/downloaded; no frozen artifact, "
        ".research or explainer.py edited; no commit; no aeon.",
        "- Writes only into artifacts/ptbxl_beat_mech2_diag_2026_12_26/.",
        "",
    ]
    return "\n".join(lines)


def _summarize_dataset(ds: dict[str, Any], overlap: dict[str, int]) -> dict[str, Any]:
    return {
        "T": ds["T"],
        "val_accuracy": ds["val_acc"],
        "donor_acc": ds["donor_acc"],
        "per_class_accuracy": ds["per_class_accuracy"],
        "confusion_matrix_rows_true_cols_pred":
            ds["confusion_matrix_rows_true_cols_pred"],
        "fit_seconds": ds["fit_seconds"],
        "extraction_seconds": ds["extraction_seconds"],
        "samples": ds["samples"],
        "extraction": ds["extraction"],
        "patient_overlap": overlap,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE_DEFAULT))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cases", type=int, default=0,
                    help="smoke-test only; 0 = all 200 val beats")
    ap.add_argument("--time-cap-s", type=float, default=1200.0)
    ap.add_argument("--no-hash-check", action="store_true")
    ap.add_argument("--variants", default="ABC")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    t_start = time.time()

    frozen_path = EXT / "frozen_arms.json"
    got = _sha256(frozen_path)
    if got != FROZEN_ARMS_SHA:
        raise RuntimeError(f"frozen arms sha mismatch: {got}")
    frozen_arms = json.loads(frozen_path.read_text())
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
            rbd.pio.guard_signal_request(
                r, allowed_ids, mode="TRAIN_VALIDATION"
            )
    for r in frozen_arms["arms"]["val"]:
        entry = manifest_by_key[("val", int(r["ecg_id"]))]
        if int(entry["strat_fold"]) != 9:
            raise rbd.pio.Fold10GuardError(
                "val arm contains non-fold-9 record"
            )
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
    wanted = [v for v in args.variants if v in VARIANTS]
    Ts = sorted({VARIANTS[v]["T"] for v in wanted})
    datasets: dict[int, dict[str, Any]] = {}
    for T in Ts:
        t0 = time.time()
        ds = _prepare_dataset(
            T, cache, frozen_arms, manifest_by_key, allowed_ids, verify
        )
        print(f"[dataset:T{T}] extraction={ds['extraction_seconds']}s "
              f"sample={ds['samples']} val_acc={ds['val_acc']:.4f} "
              f"donor_acc={ds['donor_acc']:.4f} "
              f"total={time.time()-t0:.1f}s", flush=True)
        datasets[T] = ds

    report: dict[str, Any] = {
        "status": (
            "EXPLORATORY fold-9 mechanical selection diagnostic "
            "(selection on fold 9); NOT confirmatory; fold 10 untouched "
            "(folds 1-9 only)"
        ),
        "generated_at_unix": time.time(),
        "workers": int(args.workers),
        "cache": str(cache),
        "base_script_sha256": BASE_SCRIPT_SHA,
        "frozen_arms_sha256": FROZEN_ARMS_SHA,
        "fold10_untouched": True,
        "patient_overlap": overlap,
        "datasets": {
            str(T): _summarize_dataset(ds, overlap)
            for T, ds in datasets.items()
        },
        "variants": {},
    }

    # Reproducibility check for T=80 against baseline cases.
    if 80 in datasets and (BASE_DIR / "cases_beat_diag.json.gz").exists():
        with gzip.open(BASE_DIR / "cases_beat_diag.json.gz", "rt",
                       encoding="utf-8") as fh:
            base_cases = json.load(fh)
        ds80 = datasets[80]
        if len(base_cases) == len(ds80["val_recs"]):
            pred_match = all(
                int(b["pred"]) == int(p)
                for b, p in zip(base_cases, ds80["val_pred"])
            )
            y_match = all(
                int(b["y"]) == int(y)
                for b, y in zip(base_cases, ds80["val_y"])
            )
            rec_match = all(
                int(b["ecg_id"]) == int(m["ecg_id"])
                and int(b["peak_idx"]) == int(m["peak_idx"])
                for b, m in zip(base_cases, ds80["val_recs"])
            )
            prob_maxdiff = max(
                float(np.max(np.abs(
                    np.asarray(b["probs_before"], dtype=float)
                    - np.asarray(p, dtype=float)
                )))
                for b, p in zip(base_cases, ds80["val_probs"])
            )
            report["reproducibility_validation"] = {
                "n_cases": len(base_cases),
                "pred_match": bool(pred_match),
                "y_match": bool(y_match),
                "record_peak_match": bool(rec_match),
                "probs_max_abs_diff": prob_maxdiff,
                "probs_allclose_1e-8": bool(prob_maxdiff <= 1e-8),
                "val_accuracy": ds80["val_acc"],
            }
            print(f"[repro] pred={pred_match} y={y_match} "
                  f"rec={rec_match} prob_maxdiff={prob_maxdiff:.2e}",
                  flush=True)

    for key in wanted:
        spec = VARIANTS[key]
        T = int(spec["T"])
        ds = datasets[T]
        n_cases = len(ds["val_recs"]) if args.max_cases <= 0 else min(
            int(args.max_cases), len(ds["val_recs"])
        )
        print(f"[variant:{key}] {spec['label']} T={T} "
              f"config={spec['config']}", flush=True)
        vr = _run_variant(
            key, spec, ds, n_cases, int(args.workers),
            float(args.time_cap_s),
        )
        results = vr.pop("results")
        m = vr["metrics"]
        print(f"[variant:{key}] done issued={m['issued_count']}/{m['n_cases']} "
              f"L3+={m['L3plus_count']} L4+={m['L4plus_count']} "
              f"L5+={m['L5plus_count']} "
              f"transport={m['transport_among_issued_rate']} "
              f"spec={m['specificity_among_issued_rate']} "
              f"wall={vr['wall_seconds']}s partial={vr['partial']}",
              flush=True)
        report["variants"][key] = vr
        with gzip.open(
            out_dir / f"cases_{key}.json.gz", "wt", encoding="utf-8"
        ) as fh:
            json.dump(_json_safe(results), fh)

    report["total_seconds"] = round(time.time() - t_start, 2)
    (out_dir / "report_mech2.json").write_text(
        json.dumps(_json_safe(report), indent=2)
    )
    (out_dir / "REPORT_MECH2.md").write_text(_render_markdown(report))
    print(f"[done] total={report['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
