"""Validate PooledTransportExplainer on the 200 fold-9 beats.

Runs the exact wrapper (m=8, k=4) through the full BeaconExplainer card path
on the same fold-1-9 data/config as artifacts/ptbxl_beat_diag_2026_12_26 and
checks that resulting issued / L3+ / L4+ / L5+ / transport / specificity match
the recomputed diagnostic in report_pool_transport_diag.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "artifacts" / "ptbxl_beat_diag_2026_12_26"
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
CACHE_DEFAULT = Path("/tmp/opencode/ptbxl")

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

import ptbxl_io as pio  # noqa: E402
from ptbxl_models import make_model  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from pool_transport_wrapper import PooledTransportExplainer  # noqa: E402


def _load_old_module():
    spec = importlib.util.spec_from_file_location(
        "beat_diag_old", OLD / "run_beat_diag.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


OLD_MOD = _load_old_module()
_STATE: dict[str, Any] = {}


def _run_case(ci: int) -> dict[str, Any]:
    st = _STATE
    model = st["model"]
    donor_X, donor_y = st["donor_X"], st["donor_y"]
    donor_records = st["donor_records"]
    x = st["val_X"][ci]
    rec = st["recs"][ci]
    if int(rec["strat_fold"]) != 9:
        raise pio.Fold10GuardError("non-fold-9 validation beat")
    t0 = time.time()
    probs = model.predict_proba(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    cfg = BeaconConfig(**st["config_kw"], seed=int(OLD_MOD.CASE_SEED + ci))
    ex = PooledTransportExplainer(
        model, donor_X, donor_y,
        donor_records=donor_records,
        config=cfg,
    )
    card = ex.explain(x, target=target, source_id=ci)
    sec = time.time() - t0
    cd = card.to_dict()
    gates = cd.get("gates") or {}
    selected_iv = [list(map(int, iv)) for iv in (cd.get("intervals") or [])]
    cand = next(
        (
            c for c in (cd.get("candidates") or [])
            if [list(map(int, iv)) for iv in (c.get("intervals") or [])]
            == selected_iv
        ),
        {},
    )
    return {
        "case_index": ci,
        "issued": bool(cd["issued"]),
        "level": int(cd["verification_level"]),
        "gates": gates,
        "failure_reason": str(cd["failure_reason"]),
        "intervals": cd["intervals"],
        "flip_count": cand.get("pooled_transport_flip_count"),
        "flip_rate": cand.get("pooled_transport_flip_rate"),
        "pooled_donor_indices": cand.get("pooled_heldout_donor_indices"),
        "seconds": round(sec, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE_DEFAULT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default=str(HERE))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    t_start = time.time()

    frozen_arms = json.loads((EXT / "frozen_arms.json").read_text())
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
            pio.guard_signal_request(r, allowed_ids, mode="TRAIN_VALIDATION")
    for r in frozen_arms["arms"]["val"]:
        if int(manifest_by_key[("val", int(r["ecg_id"]))]["strat_fold"]) != 9:
            raise pio.Fold10GuardError("val arm contains non-fold-9 record")

    sampled = {}
    for arm in ("fit", "donor", "val"):
        meta, wins, stats = OLD_MOD.build_beat_pool(
            arm, frozen_arms["arms"][arm], Path(args.cache),
            manifest_by_key, allowed_ids, verify_hashes=True,
        )
        meta_s, X = OLD_MOD.sample_beats(
            meta, wins, OLD_MOD.CAPS[arm], OLD_MOD.SEEDS[arm]
        )
        y_s = np.asarray([int(m["y"]) for m in meta_s], dtype=int)
        sampled[arm] = {"meta": meta_s, "X": X, "y": y_s}
    fit_X, fit_y = sampled["fit"]["X"], sampled["fit"]["y"]
    donor_X, donor_y = sampled["donor"]["X"], sampled["donor"]["y"]
    donor_records = [int(m["ecg_id"]) for m in sampled["donor"]["meta"]]
    val_X, val_y = sampled["val"]["X"], sampled["val"]["y"]
    val_recs = sampled["val"]["meta"]
    model = make_model("extra_trees_current12", fit_X, fit_y)
    val_acc = float(np.mean(np.argmax(model.predict_proba(val_X), axis=1) == val_y))
    if val_acc != 0.75:
        raise RuntimeError(f"unexpected val acc {val_acc}")

    _STATE.clear()
    _STATE.update({
        "model": model,
        "donor_X": donor_X,
        "donor_y": donor_y,
        "donor_records": donor_records,
        "val_X": val_X,
        "recs": val_recs,
        "config_kw": OLD_MOD.CONFIG_KW,
    })
    n_cases = len(val_recs)
    results_by_index: dict[int, dict] = {}
    t0 = time.time()
    ctx = mp.get_context("fork")
    with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        futs = {pool.submit(_run_case, i): i for i in range(n_cases)}
        done = 0
        for fut in cf.as_completed(futs):
            res = fut.result()
            results_by_index[res["case_index"]] = res
            done += 1
            if done % 25 == 0 or done == n_cases:
                print(f"[wrapper] {done}/{n_cases} elapsed={time.time()-t0:.1f}s",
                      flush=True)
    wall = round(time.time() - t0, 2)
    results = [results_by_index[i] for i in range(n_cases)]
    issued = [r for r in results if r["issued"]]
    l3 = [r for r in issued if r["gates"].get("transport_pass")
          and r["gates"].get("specificity_calibrated")]
    l4 = [r for r in results if r["level"] >= 4]
    l5 = [r for r in results if r["level"] >= 5]
    transport = [r for r in issued if r["gates"].get("transport_pass")]
    spec = [r for r in issued if r["gates"].get("specificity_calibrated")]
    summary = {
        "gate_version": "pooled_transport_m8_k4_v2",
        "val_accuracy": val_acc,
        "n_cases": len(results),
        "issued_count": len(issued),
        "L3plus_count": len(l3),
        "L3plus_rate": len(l3) / len(results),
        "L4plus_count": len(l4),
        "L4plus_rate": len(l4) / len(results),
        "L5plus_count": len(l5),
        "L5plus_rate": len(l5) / len(results),
        "transport_among_issued_count": len(transport),
        "transport_among_issued_rate": len(transport) / len(issued),
        "specificity_among_issued_count": len(spec),
        "specificity_among_issued_rate": len(spec) / len(issued),
        "wall_seconds": wall,
        "total_seconds": round(time.time() - t_start, 2),
    }

    # Compare against diagnostic recomputation.
    report = json.loads(
        (out_dir / "report_pool_transport_diag.json").read_text()
    )
    expected = next(
        t for t in report["thresholds"] if int(t["k"]) == 4
    )
    diag_cases = json.load(gzip.open(
        out_dir / "cases_pool_transport_diag.json.gz", "rt",
        encoding="utf-8",
    ))
    compare = {
        "issued_match": len(issued) == expected["issued_count"],
        "L3plus_match": len(l3) == expected["L3plus_count"],
        "L4plus_match": len(l4) == expected["L4plus_count"],
        "L5plus_match": len(l5) == expected["L5plus_count"],
        "transport_match": (
            len(transport) == expected["transport_pass_count"]
        ),
        "specificity_match": (
            len(spec) == expected["specificity_among_issued_count"]
        ),
        "per_case_flip_count_match": all(
            (None if not r["issued"] else int(r["flip_count"]))
            == (
                None if not d["issued"] else int(d["flip_count"])
            )
            for r, d in zip(results, diag_cases)
        ),
        "per_case_pooled_donor_indices_match": all(
            ([] if not r["issued"] else [int(v) for v in (r["pooled_donor_indices"] or [])])
            == (
                [] if not d["issued"]
                else [int(v) for v in d["pooled_donor_indices"]]
            )
            for r, d in zip(results, diag_cases)
        ),
    }
    summary["comparison_to_recomputed_diagnostic"] = compare
    summary["all_match"] = bool(all(compare.values()))
    summary["wrapper_results"] = results
    (out_dir / "wrapper_check.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(
        f"[wrapper-check] all_match={summary['all_match']} "
        f"L3+={len(l3)}/200 L4+={len(l4)} L5+={len(l5)} "
        f"transport={len(transport)}/{len(issued)} wall={wall}s",
        flush=True,
    )
    if not summary["all_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
