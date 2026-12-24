#!/usr/bin/env python3
"""CinC 2017 one-shot TEST runner (guarded; DO NOT RUN before lock/commit).

Mode `test` only:
1. pre-test guards: protocol FROZEN, LOCK_MANIFEST SHAs match (protocol,
   runner, wrapper, explainer, model, donor arrays, policy, thresholds),
   BURN_MANIFEST authorized + matching protocol SHA, burn log lacks
   `| CinC 2017 |`, git tree clean, test_report.json absent;
2. append exact burn row to artifacts/burned_tests.md;
3. extract/load TEST split 80-99 eligible N/A records from cached zip once,
   build T=80 beat pool (100/class cap, seed 2026122604+c), score with
   frozen extra_trees_current12 + PooledTransportExplainer m=8/k=4;
4. apply fixed margin policy (unissued = -inf, top ceil(0.25 n)), criteria 1/2,
   record-clustered bootstrap (seed 2026122610, B=2000), write
   test_report.json with official_test_arrays_read/burned true and decision
   PASS/PARTIAL/FAIL.

No TEST mode is executed by preparing this file.  No aeon.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE_DEFAULT = Path("/tmp/opencode/cinc2017")
sys.path.insert(0, str(ROOT / "artifacts" / "external_ptbxl_2026_12_26"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import cinc_io as cio  # noqa: E402
import run_preflight as rp  # noqa: E402
from pool_transport_wrapper import GATE_VERSION  # noqa: E402

PROTOCOL = HERE / "protocol.md"
LOCK = HERE / "LOCK_MANIFEST.json"
BURN_MANIFEST = HERE / "BURN_MANIFEST.json"
BURN_LOG = ROOT / "artifacts" / "burned_tests.md"
BURN_TOKEN = "| CinC 2017 |"
BURN_ROW = (
    "| CinC 2017 | 2026-12-25 | One-shot external TEST opened under frozen "
    "protocol + authorized BURN_MANIFEST (run in progress; do not reuse for "
    "tuning) | protocol.md | test_report.json | **BURNED** — TEST opened |\n"
)
TEST_CAP_PER_CLASS = 100
TEST_SEED_BASE = 2026122604
BOOTSTRAP_SEED = 2026122610
BOOTSTRAP_B = 2000
MIN_BEATS_PER_CLASS = 5

GATE_THRESHOLDS = {
    "G2_val_L3plus": 0.35,
    "G3_transport_issued": 0.65,
    "G4_specificity_issued": 0.85,
    "G5_issued_count": 20,
    "G5_issued_fraction": 0.50,
    "criterion1_min_rate": 0.30,
    "criterion1_p0": 0.20,
    "criterion1_alpha": 0.05,
    "criterion2_min_precision": 0.80,
    "criterion2_min_coverage": 0.25,
    "criterion2_k_fraction": 0.25,
    "test_cap_per_class": 100,
    "test_seed_base": 2026122604,
    "bootstrap_seed": 2026122610,
    "bootstrap_B": 2000,
    "min_beats_per_class": 5,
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


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_json_safe(obj), indent=2), encoding="utf-8")


def _sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def thresholds_sha256(thresholds: dict[str, Any] | None = None) -> str:
    d = GATE_THRESHOLDS if thresholds is None else thresholds
    blob = json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def check_protocol_frozen(protocol_path: Path) -> str:
    text = protocol_path.read_text(encoding="utf-8")
    if "FROZEN" not in text.upper():
        raise RuntimeError("TEST ABORT: protocol not FROZEN")
    return text


def check_burn_log_lacks_token(burn_log_path: Path, token: str = BURN_TOKEN) -> None:
    if not burn_log_path.is_file():
        raise RuntimeError("TEST ABORT: burn log missing")
    if token in burn_log_path.read_text(encoding="utf-8"):
        raise RuntimeError("TEST ABORT: CinC 2017 TEST already burned")


def check_git_clean(root: Path) -> None:
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(root),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if status:
        raise RuntimeError(f"TEST ABORT: git tree not clean: {status[:200]}")


def append_burn(burn_log_path: Path, row: str = BURN_ROW) -> None:
    with open(burn_log_path, "a", encoding="utf-8") as fh:
        fh.write(row)


def validate_pre_test_state(
    *,
    protocol_path: Path = PROTOCOL,
    lock_path: Path = LOCK,
    burn_manifest_path: Path = BURN_MANIFEST,
    burn_log_path: Path = BURN_LOG,
    runner_path: Path = Path(__file__).resolve(),
    wrapper_path: Path = HERE / "pool_transport_wrapper.py",
    explainer_path: Path = ROOT / "beaconxai" / "explainer.py",
    policy_path: Path = HERE / "policy_cinc2017_val.json",
    model_pkl: Path | None = None,
    donor_npz: Path | None = None,
    test_report_path: Path = HERE / "test_report.json",
    git_root: Path | None = ROOT,
    check_git: bool = True,
) -> dict[str, Any]:
    """Validate all pre-TEST guards without touching any TEST signal."""
    check_protocol_frozen(protocol_path)
    if not lock_path.is_file():
        raise RuntimeError("TEST ABORT: LOCK_MANIFEST missing")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if test_report_path.exists():
        raise RuntimeError("TEST ABORT: test_report.json exists (no retry)")
    if lock.get("gate_thresholds") != GATE_THRESHOLDS:
        raise RuntimeError("TEST ABORT: lock gate_thresholds mismatch")
    if lock.get("gate_thresholds_sha256") != thresholds_sha256():
        raise RuntimeError("TEST ABORT: lock gate_thresholds_sha256 mismatch")
    mp_path = model_pkl if model_pkl is not None else Path(
        lock.get("model_pkl_path", ""))
    dn_path = donor_npz if donor_npz is not None else Path(
        lock.get("donor_npz_path", ""))
    expected = {
        "protocol_sha256": _sha(protocol_path),
        "runner_sha256": _sha(runner_path),
        "wrapper_sha256": _sha(wrapper_path),
        "explainer_sha256": _sha(explainer_path),
        "policy_sha256": _sha(policy_path),
        "cinc_io_sha256": _sha(HERE / "cinc_io.py"),
        "preflight_runner_sha256": _sha(HERE / "run_preflight.py"),
        "gate_thresholds_sha256": thresholds_sha256(),
        "model_pkl_sha256": _sha(mp_path) if mp_path.is_file() else None,
        "donor_npz_sha256": _sha(dn_path) if dn_path.is_file() else None,
    }
    for k, v in expected.items():
        if v is None or lock.get(k) != v:
            raise RuntimeError(
                f"TEST ABORT: lock mismatch {k}: {lock.get(k)} != {v}")
    pol = json.loads(policy_path.read_text(encoding="utf-8"))
    rule = pol.get("policy", {})
    if (rule.get("type")
            != "fixed_margin_top1_top2_before_desc_among_issued"
            or rule.get("score_unissued") != "-inf"
            or rule.get("k_fraction") != 0.25
            or rule.get("top_up") is not False
            or rule.get("fitted_parameters") is not False):
        raise RuntimeError("TEST ABORT: policy artifact rule mismatch")
    if not burn_manifest_path.is_file():
        raise RuntimeError("TEST ABORT: BURN_MANIFEST missing")
    burn = json.loads(burn_manifest_path.read_text(encoding="utf-8"))
    if burn.get("protocol_sha256") != expected["protocol_sha256"]:
        raise RuntimeError("TEST ABORT: burn manifest protocol SHA mismatch")
    if burn.get("test_burn_authorized") is not True:
        raise RuntimeError("TEST ABORT: burn not authorized")
    if burn.get("dataset") != "CinC 2017":
        raise RuntimeError("TEST ABORT: burn manifest dataset mismatch")
    check_burn_log_lacks_token(burn_log_path)
    if check_git and git_root is not None:
        check_git_clean(git_root)
    return {
        "protocol_sha256": expected["protocol_sha256"],
        "lock": lock,
        "burn": burn,
        "model_pkl": str(mp_path),
        "donor_npz": str(dn_path),
        "policy": pol,
    }


def _extract_test_records(
    zip_path: Path, cache_root: Path, test_meta: list[dict[str, Any]]
) -> dict[str, Any]:
    """Extract ONLY TEST split 80-99 eligible N/A members (post-burn)."""
    rec_dir = cache_root / "records_test"
    rec_dir.mkdir(parents=True, exist_ok=True)
    allowed = {r["record_id"] for r in test_meta}
    for rec in allowed:
        if cio.arm_of(rec) != "TEST":
            raise RuntimeError(f"non-TEST record in TEST extraction: {rec}")
    files = []
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for rec in sorted(allowed):
            for ext in ("mat", "hea"):
                member = f"training2017/{rec}.{ext}"
                if member not in names:
                    raise RuntimeError(f"missing zip member {member}")
                dest = rec_dir / f"{rec}.{ext}"
                dest.write_bytes(zf.read(member))
                files.append({
                    "record_id": rec,
                    "file": f"records_test/{rec}.{ext}",
                    "bytes": dest.stat().st_size,
                    "sha256": _sha(dest),
                })
    manifest = {"n_records": len(allowed), "n_files": len(files),
                "files": files}
    mpath = cache_root / "test_manifest.json"
    _write_json(mpath, manifest)
    return {"records": len(allowed), "files": len(files),
            "manifest_path": str(mpath), "manifest_sha256": _sha(mpath)}


def _load_test_beats(
    cache_root: Path, test_meta: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    rec_dir = cache_root / "records_test"
    allowed = {r["record_id"] for r in test_meta}
    meta: list[dict[str, Any]] = []
    wins: list[np.ndarray] = []
    stats = {
        "records_in_arm": len(test_meta),
        "records_loaded": 0,
        "load_errors": 0,
        "flatline_records_E1": 0,
        "records_without_beats": 0,
        "total_peaks_raw": 0,
        "total_peaks_interior": 0,
        "nonfinite_beats_E2": 0,
        "beats_available_by_class": {"0": 0, "1": 0},
    }
    import scipy.io as sio
    for r in sorted(test_meta, key=lambda v: v["record_id"]):
        rec = r["record_id"]
        if rec not in allowed or cio.arm_of(rec) != "TEST":
            raise RuntimeError(f"non-TEST record load attempt: {rec}")
        try:
            hdr = cio.parse_hea(rec_dir / f"{rec}.hea", rec)
            mat = sio.loadmat(str(rec_dir / f"{rec}.mat"))
            arr = np.asarray(mat["val"]).reshape(-1).astype(np.float64)
            if arr.size != int(hdr["n_samp"]) or hdr["fs"] != 300.0:
                raise ValueError("header/length mismatch")
        except Exception:
            stats["load_errors"] += 1
            continue
        stats["records_loaded"] += 1
        try:
            beats, bst = rp.extract_beats(arr)
        except ValueError as exc:
            if "flatline" in str(exc):
                stats["flatline_records_E1"] += 1
            else:
                stats["load_errors"] += 1
            continue
        stats["total_peaks_raw"] += bst["total_peaks_raw"]
        stats["total_peaks_interior"] += bst["total_peaks_interior"]
        stats["nonfinite_beats_E2"] += bst["nonfinite_beats_E2"]
        if not beats:
            stats["records_without_beats"] += 1
            continue
        for peak_idx, win in beats:
            meta.append({
                "arm": "TEST", "record_id": rec,
                "record_int": int(rec[1:]), "peak_idx": int(peak_idx),
                "y": int(r["y"]),
            })
            wins.append(win)
        stats["beats_available_by_class"][str(int(r["y"]))] += len(beats)
    chosen_meta: list[dict[str, Any]] = []
    chosen_wins: list[np.ndarray] = []
    for c in (0, 1):
        idx_pool = sorted(
            [i for i, m in enumerate(meta) if int(m["y"]) == c],
            key=lambda i: (meta[i]["record_id"], meta[i]["peak_idx"]),
        )
        if len(idx_pool) < MIN_BEATS_PER_CLASS:
            raise RuntimeError(
                f"TEST class {c} available beats <{MIN_BEATS_PER_CLASS}: "
                f"{len(idx_pool)}")
        k = min(TEST_CAP_PER_CLASS, len(idx_pool))
        rng = np.random.default_rng(TEST_SEED_BASE + c)
        pick = np.sort(rng.choice(len(idx_pool), size=k, replace=False))
        for j in pick:
            i = idx_pool[int(j)]
            chosen_meta.append(dict(meta[i]))
            chosen_wins.append(wins[i])
    order = sorted(
        range(len(chosen_meta)),
        key=lambda i: (chosen_meta[i]["record_id"],
                       chosen_meta[i]["peak_idx"]),
    )
    chosen_meta = [chosen_meta[i] for i in order]
    chosen_wins = [chosen_wins[i] for i in order]
    for pos, m in enumerate(chosen_meta):
        m["case_index"] = pos
    for c in (0, 1):
        n_c = sum(1 for m in chosen_meta if int(m["y"]) == c)
        if n_c < MIN_BEATS_PER_CLASS:
            raise RuntimeError(f"TEST sampled class {c} <5: {n_c}")
    for m in chosen_meta:
        if cio.arm_of(m["record_id"]) != "TEST":
            raise RuntimeError("non-TEST sampled beat")
    X = np.asarray(chosen_wins, dtype=np.float64).reshape(-1, rp.T_BEAT, 1)
    samples = {
        "n_sampled": len(chosen_meta),
        "by_class": {str(c): int(np.sum(
            np.asarray([m["y"] for m in chosen_meta]) == c))
            for c in (0, 1)},
        "distinct_records": len({m["record_id"] for m in chosen_meta}),
        "records_by_class": {
            str(c): len({m["record_id"] for m in chosen_meta
                         if int(m["y"]) == c})
            for c in (0, 1)
        },
    }
    return chosen_meta, X, {"stats": stats, "samples": samples,
                            "beats_available_by_class":
                                stats["beats_available_by_class"]}


def record_cluster_bootstrap(
    results: list[dict[str, Any]],
    *,
    seed: int = BOOTSTRAP_SEED,
    B: int = BOOTSTRAP_B,
) -> dict[str, Any]:
    """Record-level bootstrap: resample distinct records with replacement."""
    by_rec: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_rec.setdefault(r["record_id"], []).append(r)
    records = sorted(by_rec)
    n_rec = len(records)
    if n_rec == 0:
        raise RuntimeError("bootstrap on empty results")
    rng = np.random.default_rng(seed)
    rates, precs, covs, c1s, c2s = [], [], [], [], []
    for _ in range(int(B)):
        pick = rng.integers(0, n_rec, size=n_rec)
        cases: list[dict[str, Any]] = []
        for idx in pick:
            cases.extend(by_rec[records[int(idx)]])
        n_b = len(cases)
        l3 = sum(1 for r in cases if r["L3plus_pool"])
        rate = l3 / n_b if n_b else 0.0
        pol = rp.evaluate_fixed_policy(cases)
        rates.append(rate)
        precs.append(pol["precision_hits_over_K"])
        covs.append(pol["coverage_issued_over_n"])
        c1s.append(rate >= GATE_THRESHOLDS["criterion1_min_rate"])
        c2s.append(bool(pol["all_K_issued"] and
                        pol["precision_hits_over_K"]
                        >= GATE_THRESHOLDS["criterion2_min_precision"]))

    def ci(a: list[float]) -> list[float]:
        return [float(np.percentile(a, 2.5)),
                float(np.percentile(a, 97.5))]

    return {
        "method": "record-level resample with replacement",
        "clusters_distinct_records": n_rec,
        "seed": int(seed),
        "B": int(B),
        "L3plus_rate_ci95": ci(rates),
        "L3plus_rate_boot_mean": float(np.mean(rates)),
        "policy_precision_ci95": ci(precs),
        "policy_precision_boot_mean": float(np.mean(precs)),
        "policy_coverage_ci95": ci(covs),
        "bootstrap_prob_criterion1_rate_ge_0.30": float(np.mean(c1s)),
        "bootstrap_prob_criterion2_met": float(np.mean(c2s)),
        "note": "descriptive; exact binomial remains primary decision",
    }


def run_test(cache_root: Path | None = None) -> dict[str, Any]:
    cache = CACHE_DEFAULT if cache_root is None else Path(cache_root)
    guards = validate_pre_test_state()
    lock = guards["lock"]
    model_pkl = Path(guards["model_pkl"])
    donor_npz = Path(guards["donor_npz"])
    policy = guards["policy"]
    t0 = time.time()
    # Burn row MUST be appended BEFORE any TEST signal extraction/read.
    append_burn(BURN_LOG)
    try:
        cp = cio.cache_paths(cache)
        rows = cio.verify_reference(cp["reference"])
        arms, counts = cio.split_targets(rows)
        zinfo = cio.verify_zip(cp["zip"])
        test_meta = arms["TEST"]
        if len(test_meta) != 1107:
            raise RuntimeError(f"TEST eligible count {len(test_meta)} != 1107")
        train_ids = {
            r["record_id"] for arm in ("fit", "donor", "val")
            for r in arms[arm]
        }
        test_ids = {r["record_id"] for r in test_meta}
        if train_ids & test_ids:
            raise RuntimeError("TEST overlaps fit/donor/val record ids")
        if any(cio.arm_of(r) != "TEST" for r in test_ids):
            raise RuntimeError("non-TEST id in TEST list")
        extract = _extract_test_records(cp["zip"], cache, test_meta)
        meta, X, pool_info = _load_test_beats(cache, test_meta)
        with open(model_pkl, "rb") as fh:
            model = pickle.load(fh)
        dn = np.load(donor_npz, allow_pickle=False)
        donor_X = np.asarray(dn["X"], dtype=np.float64)
        donor_y = np.asarray(dn["y"], dtype=int)
        donor_records = [int(v) for v in dn["record_int"]]
        results = rp.run_cases(model, donor_X, donor_y, donor_records,
                               X, meta)
        vm = rp.summarize_val(results, np.asarray(
            [m["y"] for m in meta], dtype=int))
        pol = rp.evaluate_fixed_policy(results)
        n = len(results)
        l3 = sum(1 for r in results if r["L3plus_pool"])
        rate = l3 / n if n else 0.0
        bt = binomtest(l3, n, p=0.20, alternative="greater")
        c1 = bool(rate >= 0.30 and float(bt.pvalue) < 0.05)
        K = pol["K"]
        c2 = bool(
            pol["all_K_issued"]
            and pol["coverage_issued_over_n"] >= 0.25 - 1e-12
            and pol["precision_hits_over_K"] >= 0.80)
        decision = ("PASS" if (c1 and c2)
                    else ("PARTIAL" if c1 else "FAIL"))
        boot = record_cluster_bootstrap(results)
        report = {
            "status": "completed_test",
            "decision": decision,
            "official_test_arrays_read": True,
            "official_test_burned": True,
            "dataset": "PhysioNet/CinC Challenge 2017 v1.0.0",
            "protocol_sha256": guards["protocol_sha256"],
            "gate_version": GATE_VERSION,
            "model": rp.MODEL_NAME,
            "config": rp.CONFIG_KW,
            "test_cap_per_class": TEST_CAP_PER_CLASS,
            "test_seed_base": TEST_SEED_BASE,
            "test_cases": n,
            "test_n_N": vm["n_N"],
            "test_n_A": vm["n_A"],
            "test_distinct_records": vm["distinct_val_records"],
            "test_records_by_class": pool_info["samples"]["records_by_class"],
            "test_extraction": extract,
            "test_pool_stats": pool_info["stats"],
            "zip_sha256": zinfo["sha256"],
            "reference_sha256": cio.REF_SHA256,
            "accuracy_descriptive": vm["accuracy"],
            "accuracy_by_class": vm["accuracy_by_class"],
            "issued_count": vm["issued_count"],
            "issued_fraction": vm["issued_fraction"],
            "L3plus_pool_count": l3,
            "L3plus_pool_rate": rate,
            "transport_among_issued_count":
                vm["transport_among_issued_count"],
            "transport_among_issued_rate":
                vm["transport_among_issued_rate"],
            "specificity_among_issued_count":
                vm["specificity_among_issued_count"],
            "specificity_among_issued_rate":
                vm["specificity_among_issued_rate"],
            "L4plus_pool_count": vm["L4plus_count"],
            "L5plus_pool_count": vm["L5plus_count"],
            "failure_reason_counts": vm["failure_reason_counts"],
            "mask_length_counts": vm["mask_length_counts"],
            "by_true_class": vm["by_true_class"],
            "stratified_pred_eq_true": vm["stratified_pred_eq_true"],
            "per_record": vm["per_record"],
            "pooled_donor_records_distinct_counts":
                vm["pooled_donor_records_distinct_counts"],
            "min_pooled_donor_records_issued":
                vm["min_pooled_donor_records_issued"],
            "criterion_1": {
                "met": c1, "k": l3, "n": n, "rate": rate,
                "min_rate": 0.30, "p0": 0.20,
                "p_one_sided": float(bt.pvalue),
            },
            "criterion_2": {
                "met": c2, "K": K,
                "selected_issued": pol["selected_issued"],
                "hits": pol["selected_hits_L3plus"],
                "precision": pol["precision_hits_over_K"],
                "coverage": pol["coverage_issued_over_n"],
                "all_K_issued": pol["all_K_issued"],
                "selected_case_indices":
                    pol["selected_case_indices"],
            },
            "policy_artifact_sha256": _sha(HERE / "policy_cinc2017_val.json"),
            "policy_rule": policy.get("policy"),
            "record_cluster_bootstrap": boot,
            "burn_row": BURN_ROW.strip(),
            "guards_lock_sha256": _sha(LOCK),
            "rows": results,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        _write_json(HERE / "test_report.json", report)
        print(json.dumps({
            "decision": decision,
            "test_cases": n,
            "test_distinct_records": vm["distinct_val_records"],
            "L3plus_pool_rate": rate,
            "criterion_1": report["criterion_1"],
            "criterion_2": report["criterion_2"],
        }, indent=2))
        return report
    except Exception as exc:
        err = {
            "status": "aborted_after_test_open",
            "official_test_arrays_read": True,
            "official_test_burned": True,
            "error": repr(exc),
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        _write_json(HERE / "aborted_report.json", err)
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test"])
    ap.add_argument("--cache", default=str(CACHE_DEFAULT))
    args = ap.parse_args()
    if args.mode == "test":
        run_test(Path(args.cache))


if __name__ == "__main__":
    main()
