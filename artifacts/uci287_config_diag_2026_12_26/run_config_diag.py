"""TRAIN/val-only configuration diagnostic for UCI 287 frozen preflight.

Reuses the cached preflight payload (frozen extra_trees_current12 model, donor
bank, val windows; TEST subjects 11,14,15 never present/read). Runs a small
pre-specified set of BeaconConfig variants on the same 200 val windows with
target = 1 - pred and per-case seed = CASE_SEED + case_index:

  baseline_repro : frozen config (sanity check vs preflight numbers)
  A              : lengths up to 36, budget 40, max_changed_fraction 0.35
  B              : lengths up to 36, budget 25, max_changed_fraction 0.35
  C              : lengths up to 52, budget 40, max_changed_fraction 0.50

Writes only inside artifacts/uci287_config_diag_2026_12_26/.
No aeon. No edits to frozen artifacts / .research / explainer.py / zip.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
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
EXT = ROOT / "artifacts" / "external_uci287_2026_12_26"
sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402

warnings.filterwarnings("ignore")

CASE_SEED = 2026122706
VAL_SUBJECTS = {"7", "13"}
TEST_SUBJECTS = {"11", "14", "15"}
EXPECTED_MODEL_SHA = "4bd92cb2c3e3ace9f19d170d5bead6bb6dd039c27c4fd3ef611333ca7ac38e00"
MODEL_ARTIFACT = Path("/tmp/opencode/uci287/frozen_artifacts/model_extra_trees_current12.pkl")
PAYLOAD = Path("/tmp/opencode/uci287/worker_payload.pkl")

FROZEN_KW = dict(
    lengths=(5, 7, 9, 12, 16, 20, 24),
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
    selector="ranked_cal",
    candidate_selection="length_balanced",
    min_mask_fraction=0.0,
)

LEN36 = (5, 7, 9, 12, 16, 20, 24, 30, 36)
LEN52 = (5, 7, 9, 12, 16, 20, 24, 30, 36, 44, 52)

CONFIGS: dict[str, dict[str, Any]] = {
    "baseline_repro": dict(FROZEN_KW),
    "A": dict(FROZEN_KW, lengths=LEN36, budget=40,
              max_changed_fraction=0.35),
    "B": dict(FROZEN_KW, lengths=LEN36, budget=25,
              max_changed_fraction=0.35),
    "C": dict(FROZEN_KW, lengths=LEN52, budget=40,
              max_changed_fraction=0.50),
}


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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_WORKER_STATE: dict[str, Any] = {}


def _init_worker(payload_path: str, config_dict: dict[str, Any]) -> None:
    with open(payload_path, "rb") as fh:
        state = pickle.load(fh)
    model = state["model"]
    if hasattr(model, "clf") and hasattr(model.clf, "n_jobs"):
        model.clf.n_jobs = 1
    cfg = BeaconConfig(**config_dict)
    cfg.validate()
    ex = BeaconExplainer(
        model, state["donor_X"], state["donor_y"], config=cfg
    )
    _WORKER_STATE.update({
        "model": model,
        "donor_X": state["donor_X"],
        "donor_y": state["donor_y"],
        "val_X": state["val_X"],
        "val_y": state["val_y"],
        "recs": state["recs"],
        "ex": ex,
        "config_dict": config_dict,
    })


def _run_case(case_index: int) -> dict[str, Any]:
    st = _WORKER_STATE
    ex: BeaconExplainer = st["ex"]
    x = st["val_X"][case_index]
    rec = st["recs"][case_index]
    ci = int(rec["case_index"])
    if ci != case_index:
        raise RuntimeError("val case_index not aligned with sorted list")
    t0 = time.time()
    cfg = BeaconConfig(**st["config_dict"], seed=int(CASE_SEED + ci))
    cfg.validate()
    ex.config = cfg
    probs = ex._probs(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    card = ex.explain(x, target=target, source_id=ci)
    cd = card.to_dict()
    gates = cd.get("gates") or {}
    l3 = bool(
        cd["issued"] and gates.get("transport_pass", False)
        and gates.get("specificity_calibrated", False)
    )
    spec = cd.get("specificity") or {}
    counts = cd.get("counts") or {}
    return {
        "case_index": ci,
        "subject": str(rec["subject"]),
        "window_index": int(rec["window_index"]),
        "y": int(rec["y"]),
        "pred": pred,
        "target": target,
        "issued": bool(cd["issued"]),
        "L3plus": l3,
        "L4plus": bool(cd["strong_except_delay"]),
        "L5plus": bool(cd["strong_with_delay"]),
        "level": int(cd["verification_level"]),
        "transport_pass": bool(gates.get("transport_pass", False)),
        "specificity_calibrated": bool(
            gates.get("specificity_calibrated", False)
        ),
        "minimal": bool(gates.get("minimal", False)),
        "seam_pass": bool(gates.get("seam_pass", False)),
        "noise_stable": bool(gates.get("noise_stable", False)),
        "delay_pass_unchanged": bool(
            gates.get("delay_pass_unchanged", False)
        ),
        "failure_reason": str(cd["failure_reason"]),
        "intervals": cd["intervals"],
        "specificity_random_flip_rate_interval": float(
            spec.get("random_flip_rate_interval", 0.0)
        ),
        "counts": counts,
        "seconds": round(time.time() - t0, 3),
    }


def _count_by(items: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        k = str(it.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _rate(num: int, den: int) -> float | None:
    return float(num / den) if den > 0 else None


def _aggregate(
    rows: list[dict[str, Any]],
    val_y: np.ndarray,
    cfg: dict[str, Any],
    elapsed: float,
    workers: int,
) -> dict[str, Any]:
    n_cases = len(rows)
    issued = [r for r in rows if r["issued"]]
    l3 = [r for r in rows if r["L3plus"]]
    l4 = [r for r in rows if r["L4plus"]]
    l5 = [r for r in rows if r["L5plus"]]
    transport = [r for r in issued if r["transport_pass"]]
    spec = [r for r in issued if r["specificity_calibrated"]]
    ml_all: dict[str, int] = {}
    for r in issued:
        for (a, b) in r["intervals"]:
            k = str(int(b) - int(a))
            ml_all[k] = ml_all.get(k, 0) + 1
    metrics = {
        "n_cases": n_cases,
        "n_class0_standing": int(np.sum(val_y == 0)),
        "n_class1_walking": int(np.sum(val_y == 1)),
        "issued_count": len(issued),
        "issued_fraction": _rate(len(issued), n_cases),
        "L3plus_count": len(l3),
        "L3plus_rate": _rate(len(l3), n_cases),
        "L4plus_count": len(l4),
        "L4plus_rate": _rate(len(l4), n_cases),
        "L5plus_count": len(l5),
        "L5plus_rate": _rate(len(l5), n_cases),
        "transport_among_issued_count": len(transport),
        "transport_among_issued_rate": _rate(len(transport), len(issued)),
        "specificity_among_issued_count": len(spec),
        "specificity_among_issued_rate": _rate(len(spec), len(issued)),
        "failure_reason_counts": _count_by(rows, "failure_reason"),
        "failure_reason_counts_issued": _count_by(issued, "failure_reason"),
        "gate_pass_counts_issued": {
            g: int(sum(1 for r in issued if r[g]))
            for g in ("transport_pass", "specificity_calibrated", "minimal",
                      "seam_pass", "noise_stable",
                      "delay_pass_unchanged")
        },
        "mask_length_counts_all_issued_intervals": dict(sorted(
            ml_all.items(), key=lambda kv: int(kv[0])
        )),
        "specificity_random_flip_rate_mean_issued": (
            float(np.mean([
                r["specificity_random_flip_rate_interval"] for r in issued
            ])) if issued else None
        ),
        "mean_case_seconds": round(
            float(np.mean([r["seconds"] for r in rows])), 4
        ) if rows else None,
        "subject_breakdown": {},
    }
    for s in sorted({r["subject"] for r in rows}):
        rs = [r for r in rows if r["subject"] == s]
        metrics["subject_breakdown"][s] = {
            "n": len(rs),
            "issued": int(sum(1 for r in rs if r["issued"])),
            "L3plus": int(sum(1 for r in rs if r["L3plus"])),
            "transport_pass_issued": int(sum(
                1 for r in rs if r["issued"] and r["transport_pass"]
            )),
            "specificity_calibrated_issued": int(sum(
                1 for r in rs
                if r["issued"] and r["specificity_calibrated"]
            )),
        }
    # Stage-gate from coordinator: issued >= 0.50, L3+ >= 0.35,
    # transport >= 0.50-0.65, specificity >= 0.85.
    tr = metrics["transport_among_issued_rate"]
    sp = metrics["specificity_among_issued_rate"]
    issued_f = metrics["issued_fraction"]
    l3_r = metrics["L3plus_rate"]
    gate = {
        "issued_ge_0.50": bool(issued_f is not None and issued_f >= 0.50),
        "L3plus_ge_0.35": bool(l3_r is not None and l3_r >= 0.35),
        "transport_ge_0.50": bool(tr is not None and tr >= 0.50),
        "transport_le_0.65": bool(tr is not None and tr <= 0.65),
        "specificity_ge_0.85": bool(sp is not None and sp >= 0.85),
    }
    gate["all_pass"] = bool(
        gate["issued_ge_0.50"] and gate["L3plus_ge_0.35"]
        and gate["transport_ge_0.50"]
        and gate["specificity_ge_0.85"]
    )
    return {
        "config": _json_safe(cfg),
        "effective_max_len": int(max(2, int(
            float(cfg["max_changed_fraction"]) * 104
        ))),
        "elapsed_seconds": round(elapsed, 3),
        "workers": int(workers),
        "metrics": _json_safe(metrics),
        "stage_gate": gate,
        "cases": _json_safe(rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", default=str(PAYLOAD))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--configs", default="baseline_repro,A,B,C",
                    help="comma-separated configs from CONFIGS")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    model_sha = _sha256_file(MODEL_ARTIFACT)
    if model_sha != EXPECTED_MODEL_SHA:
        raise RuntimeError(
            f"frozen model sha mismatch: {model_sha} != {EXPECTED_MODEL_SHA}"
        )
    payload_sha = _sha256_file(Path(args.payload))

    with open(args.payload, "rb") as fh:
        state = pickle.load(fh)
    recs = state["recs"]
    val_subjects = sorted({str(r["subject"]) for r in recs})
    if not set(val_subjects) <= VAL_SUBJECTS:
        raise RuntimeError(f"unexpected val subjects: {val_subjects}")
    if set(val_subjects) & TEST_SUBJECTS:
        raise RuntimeError("TEST subject present in payload")
    val_X = state["val_X"]
    val_y = state["val_y"]
    if val_X.shape != (200, 104, 3) or val_y.shape != (200,):
        raise RuntimeError(f"unexpected val shapes: {val_X.shape}, {val_y.shape}")
    if any(int(r["case_index"]) != i for i, r in enumerate(recs)):
        raise RuntimeError("val case_index not aligned")

    results: dict[str, Any] = {
        "meta": {
            "payload_path": str(args.payload),
            "payload_sha256": payload_sha,
            "model_artifact": str(MODEL_ARTIFACT),
            "model_artifact_sha256": model_sha,
            "val_n": len(recs),
            "val_subjects": val_subjects,
            "test_subjects_read": [],
            "test_subjects_note": (
                "TEST stems 11,14,15 absent from cached payload; zip never "
                "opened by this diagnostic"
            ),
            "case_seed": CASE_SEED,
            "target_rule": "1 - pred",
            "configs": _json_safe(CONFIGS),
        },
        "configs": {},
    }
    names = [s.strip() for s in args.configs.split(",") if s.strip()]
    for name in names:
        if name not in CONFIGS:
            raise ValueError(f"unknown config {name}")
        cfg = CONFIGS[name]
        print(f"[config {name}] start {cfg}", flush=True)
        t0 = time.time()
        with cf.ProcessPoolExecutor(
            max_workers=max(1, int(args.workers)),
            initializer=_init_worker,
            initargs=(args.payload, cfg),
        ) as pool:
            futs = {pool.submit(_run_case, i): i for i in range(len(recs))}
            rows_by_i: dict[int, dict[str, Any]] = {}
            done = 0
            for fut in cf.as_completed(futs):
                res = fut.result()
                rows_by_i[int(res["case_index"])] = res
                done += 1
                if done % 50 == 0 or done == len(recs):
                    print(
                        f"[config {name}] {done}/{len(recs)} "
                        f"elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
        rows = [rows_by_i[i] for i in range(len(recs))]
        elapsed = time.time() - t0
        agg = _aggregate(rows, val_y, cfg, elapsed, args.workers)
        results["configs"][name] = agg
        m = agg["metrics"]
        print(
            f"[config {name}] elapsed={elapsed:.2f}s "
            f"issued={m['issued_count']}/{m['n_cases']} "
            f"L3+={m['L3plus_count']} L4+={m['L4plus_count']} "
            f"L5+={m['L5plus_count']} "
            f"transport={m['transport_among_issued_count']}/"
            f"{m['issued_count']} spec={m['specificity_among_issued_count']}/"
            f"{m['issued_count']} gate={agg['stage_gate']['all_pass']}",
            flush=True,
        )
        # checkpoint after each config
        (out_dir / "results.json").write_text(
            json.dumps(_json_safe(results), indent=2), encoding="utf-8"
        )

    results["total_elapsed_seconds"] = round(time.time() - t_all, 3)
    (out_dir / "results.json").write_text(
        json.dumps(_json_safe(results), indent=2), encoding="utf-8"
    )
    print(f"[done] total={time.time() - t_all:.2f}s -> {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
