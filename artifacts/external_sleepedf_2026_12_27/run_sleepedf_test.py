#!/usr/bin/env python3
"""Authorized one-shot Sleep-EDF TEST runner (frozen arch4 protocol).

Refuses to run unless:
  * BURN_MANIFEST.json has authorized == true and matches SELECTED_RECORDS TEST rows;
  * burn row for Sleep-EDF Expanded exists in artifacts/burned_tests.md;
  * LOCK_MANIFEST.json hashes match protocol/TSV/code;
  * test_report.json does not exist yet.
After those checks it downloads ONLY the 6 TEST PSG+hyp pairs, verifies SHA,
extracts epochs with frozen preprocessing, samples TEST 100/class with seed
2026122804, scores once with the frozen model/wrapper/policy, and writes
test_report.json.  No tuning/retry after first TEST read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import sleepedf_io as sio  # noqa: E402
import run_sleepedf_arch4 as pre  # noqa: E402

TEST_CACHE = Path("/tmp/opencode/sleepedf_subset_2026_12_27/test")
TEST_CAPS = 100
TEST_PER_RECORD_CAP = 25
TEST_SEED = 2026122804


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def check_authorization() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if (HERE / "test_report.json").exists():
        raise RuntimeError("test_report.json exists: one-shot TEST already used")
    rows, guard = sio.load_selected_records()
    test_rows = [r for r in rows if r["arm"] == "TEST"]
    if len(test_rows) != 6:
        raise RuntimeError(f"expected 6 TEST rows, got {len(test_rows)}")
    lock = json.loads((HERE / "LOCK_MANIFEST.json").read_text())
    if lock.get("protocol_sha256") != sio.PROTOCOL_SHA256:
        raise RuntimeError("LOCK protocol hash mismatch")
    if lock.get("selected_records_sha256") != sio.TSV_SHA256:
        raise RuntimeError("LOCK TSV hash mismatch")
    for name, expected in lock.get("files", {}).items():
        p = HERE / name
        if not p.exists() or sha(p) != expected:
            raise RuntimeError(f"LOCK file hash mismatch: {name}")
    burn = json.loads((HERE / "BURN_MANIFEST.json").read_text())
    if not burn.get("authorized"):
        raise RuntimeError("BURN_MANIFEST not authorized")
    # burn manifest TEST records must match TSV TEST rows exactly
    b_recs = burn.get("test_records", [])
    if len(b_recs) != 6:
        raise RuntimeError("burn manifest test_records != 6")
    by_code = {r["record_code"]: r for r in test_rows}
    for br in b_recs:
        tr = by_code.get(br["record_code"])
        if tr is None:
            raise RuntimeError(f"burn unknown TEST record {br['record_code']}")
        for k in ("subject", "psg_file", "hyp_file", "psg_sha256",
                  "hyp_sha256", "psg_bytes", "hyp_bytes"):
            if str(br[k]) != str(tr[k]):
                raise RuntimeError(f"burn mismatch {br['record_code']} {k}")
    burn_text = (ROOT / "artifacts" / "burned_tests.md").read_text()
    if "Sleep-EDF Expanded" not in burn_text:
        raise RuntimeError("no Sleep-EDF burn row in burned_tests.md")
    if "BURNED" not in burn_text:
        raise RuntimeError("burn row not marked BURNED")
    return test_rows, {"lock": lock, "burn": burn,
                       "guard_meta": {k: v for k, v in guard.items()
                                      if not k.startswith("_")}}


def download_test(test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    TEST_CACHE.mkdir(parents=True, exist_ok=True)
    names = set()
    for r in test_rows:
        for kind in ("psg", "hyp"):
            fname = r[f"{kind}_file"]
            names.add(fname)
            dest = TEST_CACHE / fname
            expect_bytes = int(r[f"{kind}_bytes"])
            expect_sha = r[f"{kind}_sha256"]
            if dest.exists():
                if (dest.stat().st_size == expect_bytes
                        and sha(dest) == expect_sha):
                    continue
                dest.unlink()
            sio._download_one(f"{sio.BASE_URL}/{fname}", dest, expect_bytes,
                              expect_sha)
    for r in test_rows:
        for kind in ("psg", "hyp"):
            fname = r[f"{kind}_file"]
            fp = TEST_CACHE / fname
            if not fp.exists():
                raise FileNotFoundError(fp)
            if fp.stat().st_size != int(r[f"{kind}_bytes"]):
                raise RuntimeError(f"size mismatch {fname}")
            if sha(fp) != r[f"{kind}_sha256"]:
                raise RuntimeError(f"sha mismatch {fname}")
    extra = [p.name for p in TEST_CACHE.iterdir()
             if p.is_file() and p.name not in names]
    if extra:
        raise RuntimeError(f"unexpected TEST cache files: {extra}")
    return {"test_pairs": 6, "test_files": 12,
            "test_bytes": sum(int(r["psg_bytes"]) + int(r["hyp_bytes"])
                              for r in test_rows),
            "test_hashes_verified": True}


def sample_test(meta: list[dict[str, Any]], X: np.ndarray):
    chosen_rows: list[int] = []
    per_class = {}
    for y in (0, 1):
        idx = sorted([i for i, m in enumerate(meta) if int(m["y"]) == y],
                     key=lambda i: (meta[i]["subject"],
                                    int(meta[i]["epoch_start_sample"])))
        rng = np.random.default_rng(TEST_SEED)
        perm = rng.permutation(len(idx))
        shuffled = [idx[int(j)] for j in perm]
        rec_order, queues = [], {}
        for i in shuffled:
            s = meta[i]["subject"]
            if s not in queues:
                queues[s] = []
                rec_order.append(s)
            queues[s].append(i)
        pos = {s: 0 for s in rec_order}; taken = {s: 0 for s in rec_order}
        sel: list[int] = []
        progressed = True
        while len(sel) < TEST_CAPS and progressed:
            progressed = False
            for s in rec_order:
                if len(sel) >= TEST_CAPS:
                    break
                if taken[s] >= TEST_PER_RECORD_CAP:
                    continue
                if pos[s] < len(queues[s]):
                    sel.append(queues[s][pos[s]])
                    pos[s] += 1
                    taken[s] += 1
                    progressed = True
        chosen_rows.extend(sorted(sel, key=lambda i: (
            meta[i]["subject"], int(meta[i]["epoch_start_sample"]))))
        per_class[str(y)] = {"available": len(idx),
                             "available_subjects": len({meta[i]["subject"] for i in idx}),
                             "sampled": len(sel),
                             "distinct_subjects": len({meta[i]["subject"] for i in sel}),
                             "per_subject": {s: taken[s] for s in rec_order}}
    order = sorted(chosen_rows, key=lambda j: (
        3, meta[j]["subject"], int(meta[j]["epoch_start_sample"])))
    cmeta, cX = [], []
    for k, i in enumerate(order):
        m = dict(meta[i]); m["case_index"] = k; cmeta.append(m)
        cX.append(X[i])
    Xsel = (np.asarray(cX, dtype=np.float32).reshape(-1, sio.T, 1)
            if cX else np.empty((0, sio.T, 1), dtype=np.float32))
    stats = {"sampled_total": len(cmeta), "by_class": {
        str(c): sum(1 for m in cmeta if int(m["y"]) == c) for c in (0, 1)},
        "per_class": per_class,
        "per_subject": {s: sum(1 for m in cmeta if m["subject"] == s)
                        for s in sorted({m["subject"] for m in cmeta})},
        "algorithm": "locked sorted+default_rng(seed 2026122804)+permutation+round-robin, per-record 25, cap 100/class",
        "seed": TEST_SEED}
    return cmeta, Xsel, stats


def cluster_bootstrap(results, draws=2000):
    by_s: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_s.setdefault(r["subject"], []).append(r)
    keys = sorted(by_s)
    rng = np.random.default_rng(pre.BOOTSTRAP_SEED)
    thetas, precs, accs = [], [], []
    for _ in range(draws):
        pick = rng.choice(keys, size=len(keys), replace=True)
        rows = [dict(r) for k in pick for r in by_s[k]]
        for j, r in enumerate(rows):
            r["case_index"] = j
        n = len(rows)
        thetas.append(float(np.mean([r["L3plus_pool"] for r in rows])))
        accs.append(float(np.mean([r["pred"] == r["y"] for r in rows])))
        K = int(math.ceil(0.25 * n))
        order = sorted(range(n), key=lambda i: (
            -(float(rows[i]["margin_before"]) if rows[i]["issued"] else -np.inf),
            int(rows[i]["case_index"])))
        sel = [rows[i] for i in order[:K]]
        hits = sum(1 for r in sel if r["L3plus_pool"])
        precs.append(hits / K if K else 0.0)
    def ci(a):
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else None
    return {"draws": draws, "seed": pre.BOOTSTRAP_SEED,
            "clusters": len(keys), "cluster_ids": keys,
            "L3plus_rate_ci95": ci(thetas),
            "accuracy_ci95": ci(accs),
            "fixed_policy_precision_ci95": ci(precs),
            "prob_theta_ge_0.30": float(np.mean(np.asarray(thetas) >= 0.30))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    test_rows, meta_auth = check_authorization()
    print("authorization checked: burn manifest authorized, burn row present, lock hashes ok", flush=True)
    dl = download_test(test_rows)
    print("TEST downloaded/verified:", dl, flush=True)
    # extraction (frozen parser; arm TEST only after authorization)
    meta_all, wins = [], []
    rec_stats = []
    for r in test_rows:
        m, X, st = sio.extract_record_epochs("TEST", r, TEST_CACHE)
        meta_all.extend(m)
        if len(X):
            wins.append(X)
        rec_stats.append({k: st[k] for k in (
            "subject", "record_code", "start_alignment_s", "epochs_annotated",
            "epochs_kept", "excluded_nonfinite", "excluded_flat",
            "excluded_bounds")})
        print(f"TEST record {r['record_code']}: kept={st['epochs_kept']} annotated={st['epochs_annotated']}", flush=True)
    X_all = (np.concatenate(wins, axis=0) if wins else
             np.empty((0, sio.T), dtype=np.float32))
    if len(X_all) != len(meta_all):
        raise RuntimeError("TEST pool length mismatch")
    tmeta, tX, tstats = sample_test(meta_all, X_all)
    n_wake = sum(1 for m in tmeta if int(m["y"]) == 0)
    n_sleep = sum(1 for m in tmeta if int(m["y"]) == 1)
    if n_wake < 5 or n_sleep < 5:
        raise RuntimeError(f"TEST class abort: {n_wake}/{n_sleep}")
    print(f"TEST sampled n={len(tmeta)} wake={n_wake} sleep={n_sleep}", flush=True)
    # frozen model reproduced from fit only; verify against preflight val preds first
    d = HERE / "dataset"
    fitX = np.load(d / "fit.npz")["X"].astype(np.float32)
    fity = np.load(d / "fit.npz")["y"].astype(int)
    donX = np.load(d / "donor.npz")["X"].astype(np.float32)
    dony = np.load(d / "donor.npz")["y"].astype(int)
    donor_meta = json.loads((d / "donor_meta.json").read_text())
    donor_codes = np.asarray([int(m["subject_int"]) for m in donor_meta], dtype=int)
    valX = np.load(d / "val.npz")["X"].astype(np.float32)
    val_res = json.loads((HERE / "arch4_results.json").read_text())
    model = pre.FeatureExtraTrees(n_estimators=300, seed=pre.MODEL_SEED,
                                  n_jobs=1).fit(fitX, fity)
    vp = np.argmax(model.predict_proba(valX), axis=1)
    old = np.asarray([x["pred"] for x in val_res])
    if not np.array_equal(vp, old):
        raise RuntimeError("frozen model reproduction mismatch on val; abort before TEST scoring")
    print("frozen model reproduced val preds 200/200", flush=True)
    # ONE-SHOT scoring
    results = pre.run_cases(model, donX, dony, donor_codes, tX, tmeta, args.jobs)
    y = np.asarray([int(m["y"]) for m in tmeta], dtype=int)
    vm = pre.summarize_val(results, y)
    # exact binomial H1
    from scipy.stats import binomtest
    k_l3 = int(vm["L3plus_count"]); n = int(vm["n_cases"])
    pval = float(binomtest(k_l3, n, 0.20, alternative="greater").pvalue)
    h1 = bool(vm["L3plus_rate"] >= 0.30 and pval < 0.05)
    fixed = pre.evaluate_fixed_policy(results)
    h2 = bool(fixed["all_K_issued"] and fixed["precision_hits_over_K"] >= 0.80)
    decision = ("PASS" if (h1 and h2) else ("PARTIAL" if h1 else "FAIL"))
    rand = pre.random_policy_control(results, draws=10000)
    boot = cluster_bootstrap(results, draws=2000)
    # cluster descriptive guard
    per_subj_hits = {s: v["L3plus"] for s, v in vm["per_subject"].items()}
    subj_with_hits = sum(1 for v in per_subj_hits.values() if v > 0)
    top_share = vm["L3plus_hits_top_subject_share"]
    cluster_guard = bool(subj_with_hits >= 3 and (top_share or 0) <= 0.5)
    report = {
        "dataset": "Sleep-EDF Expanded SC subset TEST (6 records/6 subjects)",
        "official_test_arrays_read": True,
        "official_test_burned": True,
        "preflight_lock_verified": True,
        "burn_manifest_authorized": True,
        "download": dl,
        "guard_metadata": meta_auth["guard_meta"],
        "per_record_extraction": rec_stats,
        "sampling": tstats,
        "n_cases": n, "n_wake": n_wake, "n_sleep": n_sleep,
        "val_summary_for_reference": json.loads((HERE / "report.json").read_text())["val_summary"],
        "test_summary": vm,
        "criterion1": {"L3plus_count": k_l3, "L3plus_rate": vm["L3plus_rate"],
                       "exact_p_one_sided_vs_0.20": pval,
                       "threshold_ge_0.30_and_p_lt_0.05": h1,
                       "nominal_epoch_level": True,
                       "cluster_guard_ge3_subjects_and_top_le0.5": cluster_guard,
                       "subjects_with_hits": subj_with_hits,
                       "top_subject_hit_share": top_share},
        "criterion2": fixed,
        "H2_ge0.80_all_K_issued": h2,
        "decision": decision,
        "random_policy_control_test": rand,
        "cluster_bootstrap_descriptive": boot,
        "seconds": round(time.time() - t0, 1),
        "hashes": {p.name: sha(p) for p in (
            HERE / "sleepedf_io.py", HERE / "arch4_wrapper.py",
            HERE / "pool_transport_wrapper.py", HERE / "run_sleepedf_arch4.py",
            HERE / "run_sleepedf_test.py", HERE / "LOCK_MANIFEST.json",
            HERE / "BURN_MANIFEST.json",
            sio.PROTOCOL_DIR / "PROTOCOL_DRAFT.md",
            sio.PROTOCOL_DIR / "SELECTED_RECORDS.tsv") if p.exists()},
    }
    with open(HERE / "test_report.json", "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    with open(HERE / "test_results.json", "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print(f"TEST result: decision={decision} H1={h1} H2={h2} L3={k_l3}/{n} p={pval:.3g} policy={fixed['selected_hits_L3plus']}/{fixed['K']} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
