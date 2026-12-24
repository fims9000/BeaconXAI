#!/usr/bin/env python3
"""PTB-XL beat-level pooled-transport (m=8,k=4) protocol runner.

Modes
-----
train-preflight : folds 1-9 only; fits ET current12 beat model, runs pooled
                  cards on fold-9 val, fits gate-blind policy artifact, writes
                  cache/beat_model.pkl and policy_fold9.json. Never reads fold 10.
test            : guarded one-shot fold-10 TEST. Requires frozen protocol +
                  lock/burn manifests + clean git; appends burn row BEFORE any
                  fold-10 metadata/signal read. Never rerun.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
import pickle
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "artifacts" / "ptbxl_beat_diag_2026_12_26"
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
CACHE_DEFAULT = Path("/tmp/opencode/ptbxl")
CACHE = CACHE_DEFAULT

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

import ptbxl_io as pio  # noqa: E402
from ptbxl_models import make_model  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from pool_transport_wrapper import PooledTransportExplainer, GATE_VERSION  # noqa: E402

spec = importlib.util.spec_from_file_location("beat_diag_old", OLD / "run_beat_diag.py")
OLD_MOD = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(OLD_MOD)

T_BEAT = OLD_MOD.T_BEAT
CONFIG_KW = OLD_MOD.CONFIG_KW
CAPS = OLD_MOD.CAPS
SEEDS = OLD_MOD.SEEDS
CASE_SEED = OLD_MOD.CASE_SEED
M_DONORS = 8
K_THRESHOLD = 4
TEST_CAP_PER_CLASS = 100
TEST_SEED_BASE = 2026122604
S3_BASE = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3"
POLICY_FEATURES = [
    "p_target_before",
    "margin_top1_top2_before",
    "log1p_n_working_candidates",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
]
PROTOCOL = HERE / "protocol.md"
LOCK = HERE / "LOCK_MANIFEST.json"
BURN_MANIFEST = HERE / "BURN_MANIFEST.json"
BURN_LOG = ROOT / "artifacts" / "burned_tests.md"
BURN_TOKEN = "| PTB-XL |"
BEAT_MODEL_PKL = CACHE / "frozen_artifacts" / "beat_model_extra_trees_current12.pkl"
POLICY_JSON = HERE / "policy_fold9.json"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_json_safe(obj), indent=2), encoding="utf-8")


def _download(rel: str, timeout: int = 60) -> None:
    dest = CACHE / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    url = f"{S3_BASE}/{rel}"
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                data = resp.read()
            if not data:
                raise IOError("empty")
            tmp = dest.with_suffix(dest.suffix + f".part{os.getpid()}")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            return
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0 * (attempt + 1))
    raise IOError(f"failed to download {rel}: {last}")


def _beat_arms(cache: Path) -> dict[str, Any]:
    frozen_arms = json.loads((EXT / "frozen_arms.json").read_text())
    manifest = json.loads((EXT / "download_manifest.json").read_text())
    manifest_by_key = {(r["arm"], int(r["ecg_id"])): r for r in manifest["records"]}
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
    pats = {
        arm: {int(r["patient_id"]) for r in frozen_arms["arms"][arm]}
        for arm in ("fit", "donor", "val")
    }
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        if pats[a] & pats[b]:
            raise RuntimeError(f"frozen arm patient overlap {a}/{b}")
    sampled: dict[str, Any] = {}
    for arm in ("fit", "donor", "val"):
        meta, wins, stats = OLD_MOD.build_beat_pool(
            arm, frozen_arms["arms"][arm], cache, manifest_by_key,
            allowed_ids, verify_hashes=True,
        )
        ms, X = OLD_MOD.sample_beats(meta, wins, CAPS[arm], SEEDS[arm])
        ys = np.asarray([int(m["y"]) for m in ms], dtype=int)
        if arm == "val":
            for pos, m in enumerate(ms):
                if int(m["case_index"]) != pos or int(m["strat_fold"]) != 9:
                    raise RuntimeError("val beat alignment/fold failure")
        sampled[arm] = {"meta": ms, "X": X, "y": ys, "stats": stats}
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        pa = {int(m["patient_id"]) for m in sampled[a]["meta"]}
        pb = {int(m["patient_id"]) for m in sampled[b]["meta"]}
        if pa & pb:
            raise RuntimeError(f"sampled patient overlap {a}/{b}")
    return sampled


def _features(card: dict, ex: PooledTransportExplainer, x: np.ndarray,
              donor_X: np.ndarray, donor_y: np.ndarray,
              donor_probs: np.ndarray, donor_pred: np.ndarray) -> dict[str, Any]:
    if not card.get("issued"):
        return {k: None for k in POLICY_FEATURES}
    probs = np.asarray(card["probabilities_before"], dtype=float)
    ps = np.sort(probs)[::-1]
    target = int(card["target_class"])
    counts = card.get("counts") or {}
    n_work = counts.get("n_working_candidates")
    intervals = card.get("intervals") or []
    total = int(sum(int(b) - int(a) for a, b in intervals))
    bank_dist = np.mean((donor_X - x[None]) ** 2, axis=(1, 2))
    bank_mean = float(bank_dist.mean())
    tm = donor_y == target
    n_t = int(tm.sum())
    correct = tm & (donor_pred == target)
    n_c = int(correct.sum())
    work_ids = [int(v) for v in card.get("working_donor_indices", [])]
    dwm = float(bank_dist[work_ids].mean()) if work_ids else None
    return {
        "p_target_before": float(card["target_probability_before"]),
        "margin_top1_top2_before": float(ps[0] - (ps[1] if len(ps) > 1 else 0.0)),
        "log1p_n_working_candidates": (float(np.log1p(n_work)) if n_work is not None else None),
        "interval_len_frac": float(total / int(ex.T)),
        "dist_work_ratio_bank": (float(dwm / bank_mean) if dwm is not None and bank_mean > 0 else None),
        "donor_p_target_work_mean": (float(donor_probs[work_ids, target].mean()) if work_ids else None),
        "target_pool_frac_correct": (float(n_c / n_t) if n_t > 0 else None),
    }


def _run_cases(model, donor_X, donor_y, donor_records, cases_X, cases_meta,
               donor_probs, donor_pred, workers: int = 1) -> list[dict[str, Any]]:
    results = []
    t0 = time.time()
    for ci in range(len(cases_meta)):
        rec = cases_meta[ci]
        x = cases_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        target = 1 - pred
        cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED + ci))
        ex = PooledTransportExplainer(
            model, donor_X, donor_y, donor_records=donor_records, config=cfg
        )
        card = ex.explain(x, target=target, source_id=ci)
        cd = card.to_dict()
        gates = cd.get("gates") or {}
        sel_iv = [list(map(int, iv)) for iv in (cd.get("intervals") or [])]
        cand = next(
            (c for c in (cd.get("candidates") or [])
             if [list(map(int, iv)) for iv in (c.get("intervals") or [])] == sel_iv),
            {},
        )
        tp = bool(cand.get("transport_pass", False))
        spec = bool(gates.get("specificity_calibrated", False))
        l3 = bool(cd.get("issued") and tp and spec)
        feats = _features(cd, ex, x, donor_X, donor_y, donor_probs, donor_pred)
        results.append({
            "case_index": ci,
            "ecg_id": int(rec["ecg_id"]),
            "patient_id": int(rec["patient_id"]),
            "y": int(rec["y"]),
            "pred": pred,
            "target": target,
            "issued": bool(cd.get("issued")),
            "L3plus_pool": l3,
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "interval_len": int(sum(int(b) - int(a) for a, b in sel_iv)),
            "features": feats,
            "failure_reason": str(cd.get("failure_reason")),
            "gates": gates,
            "intervals": sel_iv,
            "seconds": round(time.time() - t0, 3),
        })
    return results


def _fit_policy(results: list[dict[str, Any]]) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rows = [r for r in results if r["issued"]]
    pos = sum(1 for r in rows if r["L3plus_pool"])
    neg = len(rows) - pos
    if len(rows) < 40 or pos < 10 or neg < 10:
        refs = {}
        for f in POLICY_FEATURES[:3]:
            vals = sorted(
                float(r["features"][f]) for r in rows
                if r["features"].get(f) is not None
            )
            refs[f] = vals
        return {"mode": "fallback_rankavg", "features": POLICY_FEATURES[:3],
                "reference_sorted": refs, "n_rows": len(rows), "pos": pos, "neg": neg}
    X = np.asarray([[float(r["features"][f]) for f in POLICY_FEATURES] for r in rows])
    y = np.asarray([1 if r["L3plus_pool"] else 0 for r in rows], dtype=int)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.03, max_iter=1000, solver="lbfgs",
                             class_weight="balanced", random_state=0).fit(scaler.transform(X), y)
    return {
        "mode": "logistic", "features": POLICY_FEATURES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
        "n_rows": len(rows), "pos": pos, "neg": neg,
    }


def _score_policy(policy: dict[str, Any], results: list[dict[str, Any]]) -> list[float]:
    if policy["mode"] == "logistic":
        X = np.asarray([[float(r["features"][f]) if r["features"].get(f) is not None else -1.0
                         for f in policy["features"]] for r in results])
        mean = np.asarray(policy["scaler_mean"]); scale = np.asarray(policy["scaler_scale"])
        coef = np.asarray(policy["coef"]); b = float(policy["intercept"])
        return (np.clip((X - mean) / scale, -50, 50) @ coef + b).tolist()
    # fallback rankavg first 3
    scores = []
    for r in results:
        if not r["issued"]:
            scores.append(-1.0); continue
        vals = []
        for f in policy["features"]:
            v = float(r["features"][f]); ref = np.asarray(policy["reference_sorted"][f])
            vals.append(float(np.searchsorted(ref, v, side="right")) / max(len(ref), 1))
        scores.append(float(np.mean(vals)))
    return scores


def train_preflight() -> dict[str, Any]:
    t0 = time.time()
    sampled = _beat_arms(CACHE)
    fit_X, fit_y = sampled["fit"]["X"], sampled["fit"]["y"]
    donor_X, donor_y = sampled["donor"]["X"], sampled["donor"]["y"]
    donor_meta = sampled["donor"]["meta"]
    donor_records = [int(m["ecg_id"]) for m in donor_meta]
    donor_patients = [int(m["patient_id"]) for m in donor_meta]
    val_X, val_y = sampled["val"]["X"], sampled["val"]["y"]
    val_meta = sampled["val"]["meta"]
    model = make_model("extra_trees_current12", fit_X, fit_y)
    val_pred = np.argmax(model.predict_proba(val_X), axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    donor_probs = model.predict_proba(donor_X)
    donor_pred = np.argmax(donor_probs, axis=1)
    print(f"[preflight] val_acc={val_acc:.4f}", flush=True)
    results = _run_cases(model, donor_X, donor_y, donor_records, val_X, val_meta,
                         donor_probs, donor_pred)
    l3 = sum(1 for r in results if r["L3plus_pool"])
    issued = sum(1 for r in results if r["issued"])
    transport = sum(1 for r in results if r["transport_pass"])
    spec = sum(1 for r in results if r["specificity_calibrated"])
    print(f"[preflight] issued={issued} L3+pool={l3}/{len(results)} transport={transport}/{issued} spec={spec}/{issued}", flush=True)
    if len(results) != 200 or l3 != 111 or issued != 151:
        raise RuntimeError(f"fold9 reproduction mismatch: n={len(results)} l3={l3} issued={issued}")
    policy = _fit_policy(results)
    _write_json(POLICY_JSON, policy)
    BEAT_MODEL_PKL.parent.mkdir(parents=True, exist_ok=True)
    with open(BEAT_MODEL_PKL, "wb") as fh:
        pickle.dump({"model": model, "donor_X": donor_X, "donor_y": donor_y,
                     "donor_records": donor_records, "donor_patients": donor_patients,
                     "val_acc": val_acc, "T": T_BEAT,
                     "config_kw": CONFIG_KW}, fh)
    report = {
        "status": "TRAIN_PREFLIGHT_PASSED_folds1_9_only_fold10_unread",
        "val_acc": val_acc,
        "issued": issued, "L3plus_pool": l3, "n": len(results),
        "transport": transport, "specificity": spec,
        "policy": {k: v for k, v in policy.items() if k != "reference_sorted"},
        "seconds": round(time.time() - t0, 2),
        "model_pkl": str(BEAT_MODEL_PKL), "model_pkl_sha256": _sha(BEAT_MODEL_PKL),
        "policy_sha256": _sha(POLICY_JSON),
    }
    _write_json(HERE / "preflight_report.json", report)
    return report


def _append_burn() -> None:
    row = ("| PTB-XL | 2026-12-25 | One-shot external TEST opened under frozen "
           "protocol + authorized BURN_MANIFEST (run in progress; do not reuse "
           "for tuning) | protocol.md | test_report.json | **BURNED** — TEST opened |\n")
    with open(BURN_LOG, "a", encoding="utf-8") as fh:
        fh.write(row)


def _test_guards() -> dict[str, Any]:
    text = PROTOCOL.read_text(encoding="utf-8")
    if "FROZEN" not in text.upper():
        raise RuntimeError("TEST ABORT: protocol not FROZEN")
    if not LOCK.is_file():
        raise RuntimeError("TEST ABORT: LOCK_MANIFEST missing")
    lock = json.loads(LOCK.read_text())
    checks = {
        "protocol_sha256": _sha(PROTOCOL),
        "runner_sha256": _sha(Path(__file__).resolve()),
        "wrapper_sha256": _sha(HERE / "pool_transport_wrapper.py"),
        "explainer_sha256": _sha(ROOT / "beaconxai" / "explainer.py"),
        "model_pkl_sha256": _sha(BEAT_MODEL_PKL),
        "policy_sha256": _sha(POLICY_JSON),
    }
    for k, v in checks.items():
        if lock.get(k) != v:
            raise RuntimeError(f"TEST ABORT: lock mismatch {k}: {lock.get(k)} != {v}")
    if not BURN_MANIFEST.is_file():
        raise RuntimeError("TEST ABORT: BURN_MANIFEST missing")
    burn = json.loads(BURN_MANIFEST.read_text())
    if burn.get("protocol_sha256") != checks["protocol_sha256"]:
        raise RuntimeError("TEST ABORT: burn manifest protocol SHA mismatch")
    if burn.get("test_burn_authorized") is not True:
        raise RuntimeError("TEST ABORT: burn not authorized")
    if not BURN_LOG.is_file():
        raise RuntimeError("TEST ABORT: burn log missing")
    if BURN_TOKEN in BURN_LOG.read_text(encoding="utf-8"):
        raise RuntimeError("TEST ABORT: PTB-XL TEST already burned")
    status = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT),
                            check=True, capture_output=True, text=True).stdout.strip()
    if status:
        raise RuntimeError(f"TEST ABORT: git tree not clean: {status[:200]}")
    return {"protocol_sha256": checks["protocol_sha256"], "lock": lock, "burn": burn}


def _load_fold10_beats(cache: Path, frozen_arms: dict) -> tuple[list[dict], np.ndarray]:
    raw_dir = cache / "raw"
    raw_csv = raw_dir / "ptbxl_database.csv"
    scp_csv = raw_dir / "scp_statements.csv"
    _download("ptbxl_database.csv")
    _download("scp_statements.csv")
    # move downloaded to raw expected names
    if not raw_csv.exists():
        raw_csv.write_bytes((cache / "ptbxl_database.csv").read_bytes())
    if not scp_csv.exists():
        scp_csv.write_bytes((cache / "scp_statements.csv").read_bytes())
    scp = pio.load_scp_statements(scp_csv)
    train_patients = {int(r["patient_id"]) for arm in ("fit", "donor", "val")
                      for r in frozen_arms["arms"][arm]}
    fold10_rows = []
    overlap_patients = 0
    with open(raw_csv, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if int(row["strat_fold"]) != 10:
                continue
            pid = int(float(row["patient_id"]))
            if pid in train_patients:
                overlap_patients += 1
            y, st = pio.label_from_scp_codes(row["scp_codes"], scp)
            if y is None:
                continue
            fold10_rows.append({
                "ecg_id": int(row["ecg_id"]), "patient_id": pid,
                "strat_fold": 10, "y": int(y),
                "filename_lr": row["filename_lr"].strip(),
            })
    if overlap_patients:
        raise RuntimeError(f"fold10 patient overlap with folds1-9: {overlap_patients}")
    for r in fold10_rows:
        pio.check_record_path(r["filename_lr"])
    rels = []
    for r in fold10_rows:
        rels.extend([f"{r['filename_lr']}.hea", f"{r['filename_lr']}.dat"])
    missing = [rel for rel in rels if not (cache / rel).exists()]
    print(f"[fold10] eligible records={len(fold10_rows)} downloading={len(missing)} files", flush=True)
    with cf.ThreadPoolExecutor(max_workers=48) as ex:
        futs = [ex.submit(_download, rel) for rel in missing]
        for f in cf.as_completed(futs):
            f.result()
    meta, wins = [], []
    load_errors = 0
    for r in sorted(fold10_rows, key=lambda q: (q["patient_id"], q["ecg_id"])):
        hea = cache / f"{r['filename_lr']}.hea"
        dat = cache / f"{r['filename_lr']}.dat"
        try:
            lead, hdr = pio.read_format16_lead(hea, dat, 1)
            if tuple(hdr["lead_names"])[:3] != ("I", "II", "III"):
                raise ValueError("bad lead order")
            beats = OLD_MOD.extract_beats_from_lead(lead)
        except Exception:
            load_errors += 1
            continue
        for peak_idx, win in beats:
            meta.append({**r, "peak_idx": int(peak_idx)})
            wins.append(win)
    print(f"[fold10] beats={len(meta)} load_errors={load_errors}", flush=True)
    # sample cap 100/class seed TEST_SEED_BASE+c
    chosen_meta, chosen_wins = [], []
    for c in (0, 1):
        idxs = sorted([i for i, m in enumerate(meta) if int(m["y"]) == c],
                      key=lambda i: (int(meta[i]["patient_id"]), int(meta[i]["ecg_id"]), int(meta[i]["peak_idx"])))
        if len(idxs) < 5:
            raise RuntimeError(f"fold10 class {c} available beats <5: {len(idxs)}")
        k = min(TEST_CAP_PER_CLASS, len(idxs))
        rng = np.random.default_rng(TEST_SEED_BASE + c)
        pick = np.sort(rng.choice(len(idxs), size=k, replace=False))
        for j in pick:
            i = idxs[int(j)]
            chosen_meta.append(dict(meta[i])); chosen_wins.append(wins[i])
    order = sorted(range(len(chosen_meta)),
                   key=lambda i: (int(chosen_meta[i]["patient_id"]), int(chosen_meta[i]["ecg_id"]), int(chosen_meta[i]["peak_idx"])))
    chosen_meta = [chosen_meta[i] for i in order]
    chosen_wins = [chosen_wins[i] for i in order]
    for pos, m in enumerate(chosen_meta):
        m["case_index"] = pos
    for c in (0, 1):
        if sum(1 for m in chosen_meta if int(m["y"]) == c) < 5:
            raise RuntimeError(f"fold10 sampled class {c} <5")
    X = np.asarray(chosen_wins, dtype=np.float64).reshape(-1, T_BEAT, 1)
    return chosen_meta, X


def run_test() -> dict[str, Any]:
    guards = _test_guards()
    frozen_arms = json.loads((EXT / "frozen_arms.json").read_text())
    t0 = time.time()
    _append_burn()
    try:
        meta, X = _load_fold10_beats(CACHE, frozen_arms)
        with open(BEAT_MODEL_PKL, "rb") as fh:
            saved = pickle.load(fh)
        model = saved["model"]; donor_X = saved["donor_X"]; donor_y = saved["donor_y"]
        donor_records = saved["donor_records"]
        policy = json.loads(POLICY_JSON.read_text())
        donor_probs = model.predict_proba(donor_X)
        donor_pred = np.argmax(donor_probs, axis=1)
        results = _run_cases(model, donor_X, donor_y, donor_records, X, meta,
                             donor_probs, donor_pred)
        scores = _score_policy(policy, results)
        n = len(results)
        l3 = sum(1 for r in results if r["L3plus_pool"])
        from scipy.stats import binomtest
        bt = binomtest(l3, n, 0.20, alternative="greater")
        k_sel = int(math.ceil(0.25 * n))
        order = sorted(range(n), key=lambda i: (-scores[i], i))
        selected = order[:k_sel]
        hits = sum(1 for i in selected if results[i]["L3plus_pool"])
        selected_issued = sum(1 for i in selected if results[i]["issued"])
        c1 = bool(l3 / n >= 0.30 and bt.pvalue < 0.05)
        c2 = bool(selected_issued == k_sel and hits / k_sel >= 0.80)
        decision = "PASS" if (c1 and c2) else ("PARTIAL" if c1 else "FAIL")
        report = {
            "status": "completed_test",
            "decision": decision,
            "official_test_arrays_read": True,
            "official_test_burned": True,
            "gate_version": GATE_VERSION,
            "n_test": n,
            "test_subjects": sorted({str(m["patient_id"]) for m in meta}),
            "test_records": len({int(m["ecg_id"]) for m in meta}),
            "L3plus_pool_count": l3,
            "L3plus_pool_rate": l3 / n,
            "criterion_1": {"met": c1, "k": l3, "n": n, "rate": l3 / n,
                            "p_one_sided": float(bt.pvalue)},
            "criterion_2": {"met": c2, "k": k_sel, "hits": hits,
                            "precision": hits / k_sel,
                            "selected_issued": selected_issued},
            "issued": sum(1 for r in results if r["issued"]),
            "transport_among_issued": sum(1 for r in results if r["transport_pass"]),
            "specificity_among_issued": sum(1 for r in results if r["specificity_calibrated"]),
            "policy": {k: v for k, v in policy.items() if k != "reference_sorted"},
            "rows": results,
            "elapsed_seconds": round(time.time() - t0, 2),
            "guards_protocol_sha256": guards["protocol_sha256"],
        }
        _write_json(HERE / "test_report.json", report)
        print(json.dumps({k: report[k] for k in ["decision", "L3plus_pool_rate", "criterion_1", "criterion_2"]}, indent=2))
        return report
    except Exception as exc:
        err = {"status": "aborted_after_test_open", "official_test_arrays_read": True,
               "official_test_burned": True, "error": repr(exc), "elapsed_seconds": round(time.time() - t0, 2)}
        _write_json(HERE / "aborted_report.json", err)
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train-preflight", "test"])
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.mode == "train-preflight":
        print(json.dumps(train_preflight(), indent=2))
    else:
        run_test()


if __name__ == "__main__":
    main()
