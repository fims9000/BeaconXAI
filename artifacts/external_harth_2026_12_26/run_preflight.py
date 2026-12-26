#!/usr/bin/env python3
"""TRAIN-only preflight for UCI/HF HARTH external protocol DRAFT (2026-12-26).

Scope: fit/donor/val subjects ONLY (18 per-subject continuous Parquet files).
TEST subjects S012, S024, S025, S026 and windows/windows.npz are never
downloaded, opened, listed by content, or parsed.  No aeon, no edits to
beaconxai/explainer.py, no commit.  Writes only into this artifact directory
(+ Parquet cache under /tmp/opencode/harth).
"""
from __future__ import annotations

import argparse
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
PROTOCOL_DIR = ROOT / "artifacts" / "external_harth_protocol_2026_12_26"
sys.path.insert(0, "/tmp/opencode/harth_pydeps")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import harth_io as hio  # noqa: E402
import harth_windows as hwin  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from pool_transport_wrapper import PooledTransportExplainer, GATE_VERSION  # noqa: E402
from ptbxl_models import make_model  # noqa: E402

warnings.filterwarnings("ignore")

# ---- frozen protocol constants (PROTOCOL_DRAFT.md sections 2-3) ----
CAPS = {"fit": 800, "donor": 200, "val": 100}
SEED_BASE = {"fit": 2026122701, "donor": 2026122702, "val": 2026122703}
CASE_SEED = 2026122706
RANDOM_POLICY_SEED = 2026122707
BOOTSTRAP_SEED = 2026122710
LABEL_PERM_SEED = 2026122711
LENGTHS = (5, 7, 9, 12, 16, 20, 24)
CONFIG_KW = dict(
    lengths=LENGTHS,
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
MODEL_NAME = "extra_trees_current12"
GATE = {
    "G1_acc": 0.75,
    "G2_L3plus": 0.35,
    "G3_transport_issued": 0.50,
    "G4_specificity_issued": 0.85,
    "G5_issued_count": 20,
    "G5_issued_fraction": 0.50,
}
TEST_SUBJECTS = sorted(hio.TEST_SUBJECTS)
ALLOWED_SUBJECTS = sorted(
    hio.ARMS["fit"] + hio.ARMS["donor"] + hio.ARMS["val"])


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


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_cache_and_manifest(out_dir: Path, cache: Path) -> dict[str, Any]:
    """Verify cached allowed Parquet files against preflight_manifest hashes."""
    man_path = out_dir / "preflight_manifest.json"
    if not man_path.exists():
        raise RuntimeError(
            "preflight_manifest.json missing; run allowed download first")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man.get("test_subjects_accessed") != []:
        raise RuntimeError("manifest shows TEST access")
    if man.get("windows_npz_accessed") is not False:
        raise RuntimeError("manifest shows windows.npz access")
    got_subjects = sorted(f["subject"] for f in man["files"])
    if got_subjects != ALLOWED_SUBJECTS:
        raise RuntimeError("preflight manifest subjects differ from 18 allowed")
    if set(got_subjects) & hio.TEST_SUBJECTS:
        raise hio.TestGuardError("TEST subject in preflight manifest")
    for f in man["files"]:
        sid = f["subject"]
        hio.guard_subject(sid, ALLOWED_SUBJECTS)
        fp = cache / hio.file_name(sid)
        hio.guardian_check_string(str(fp))
        if not fp.exists():
            raise FileNotFoundError(f"missing cached allowed file {fp}")
        sha = hio.sha256_file(fp)
        if sha != f["sha256"]:
            raise RuntimeError(
                f"cache SHA mismatch for {sid}: {sha} != {f['sha256']}")
    return man


def verify_source_metadata() -> dict[str, Any]:
    """Check public manifest/windows metadata against frozen A1/A2/F2 facts."""
    meta = hio.fetch_json_metadata("manifest.json")
    allowed_meta = []
    for entry in meta.get("files", []):
        sid = entry.get("person")
        if sid in hio.TEST_SUBJECTS:
            continue
        if sid not in ALLOWED_SUBJECTS:
            raise RuntimeError(f"unexpected metadata person {sid}")
        if entry.get("file") != hio.file_name(sid):
            raise RuntimeError(f"metadata file path mismatch for {sid}")
        if entry.get("channels") != hio.CHANNELS:
            raise RuntimeError(f"metadata channels mismatch for {sid}")
        allowed_meta.append({
            "subject": sid, "rows": int(entry["rows"]),
            "recordings": entry.get("recordings"),
            "seconds": entry.get("seconds"),
            "channels": entry.get("channels"),
        })
    if sorted(m["subject"] for m in allowed_meta) != ALLOWED_SUBJECTS:
        raise RuntimeError("metadata missing allowed subjects")
    wjson = hio.fetch_json_metadata("windows/windows.json")
    if int(wjson.get("rate_hz", 0)) != 50 or int(
            wjson.get("length", 0)) != 100:
        raise RuntimeError("windows.json rate/length mismatch with T=100/50Hz")
    if float(wjson.get("seconds", 0)) != 2.0:
        raise RuntimeError("windows.json seconds != 2.0")
    if "walking" not in wjson.get("classes", []) or (
            "sitting" not in wjson.get("classes", [])):
        raise RuntimeError("windows.json class names missing")
    if meta.get("source_sha256") != (
            "2ab54d6b11467ddbe998dfb60355f9f1ae181b0af7a89e7c78bb7af2cf16b64a"):
        raise RuntimeError("source zip SHA-256 differs from protocol F2")
    return {
        "manifest_source_sha256": meta.get("source_sha256"),
        "manifest_people_count": len(meta.get("people", [])),
        "allowed_subject_rows": {m["subject"]: m["rows"]
                                 for m in allowed_meta},
        "windows_json": {
            "rate_hz": wjson.get("rate_hz"),
            "length": wjson.get("length"),
            "seconds": wjson.get("seconds"),
            "classes": wjson.get("classes"),
            "channels": wjson.get("channels"),
            "reserved_subjects": wjson.get("reserved_subjects"),
        },
        "note": "windows.npz never fetched/opened; windows.json metadata only",
    }


def policy_scores(results: list[dict[str, Any]]) -> tuple[np.ndarray, list[int]]:
    """Fixed gate-blind policy: issued margin, unissued -inf, ties case_index."""
    scores = np.asarray([
        float(r["margin_before"]) if r["issued"] else -np.inf
        for r in results
    ], dtype=float)
    order = sorted(
        range(len(results)),
        key=lambda i: (
            -(scores[i] if np.isfinite(scores[i]) else -np.inf),
            int(results[i]["case_index"]),
        ),
    )
    return scores, order


def evaluate_fixed_policy(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Top K=ceil(0.25 n) by fixed score; unissued = -inf; no top-up."""
    n = len(results)
    K = int(math.ceil(0.25 * n))
    scores, order = policy_scores(results)
    Q = order[:K]
    selected = [results[i] for i in Q]
    q_issued = sum(1 for r in selected if r["issued"])
    hits = sum(1 for r in selected if r["L3plus_pool"])
    coverage = q_issued / n if n else 0.0
    precision = hits / K if K else 0.0
    issued_ge_K = q_issued == K
    criterion2_descriptive_pass = bool(issued_ge_K and precision >= 0.80)
    return {
        "n": n,
        "K": K,
        "selected_case_indices": [int(results[i]["case_index"]) for i in Q],
        "selected_issued": int(q_issued),
        "selected_hits_L3plus": int(hits),
        "coverage_issued_over_n": float(coverage),
        "precision_hits_over_K": float(precision),
        "all_K_issued": bool(issued_ge_K),
        "coverage_ge_0.25": bool(coverage >= 0.25 - 1e-12),
        "criterion2_descriptive_pass_ge0.80": criterion2_descriptive_pass,
        "note": "val top-25% is descriptive only; fixed rule not tuned",
    }


def random_policy_control(
    results: list[dict[str, Any]], draws: int = 10000,
) -> dict[str, Any]:
    n = len(results)
    K = int(math.ceil(0.25 * n))
    if n == 0 or K == 0:
        return {"n": n, "K": K, "draws": draws}
    hits_arr = np.asarray(
        [1 if r["L3plus_pool"] else 0 for r in results], dtype=int)
    issued_arr = np.asarray(
        [1 if r["issued"] else 0 for r in results], dtype=int)
    rng = np.random.default_rng(RANDOM_POLICY_SEED)
    hits = np.zeros(draws, dtype=int)
    issued_sel = np.zeros(draws, dtype=int)
    for d in range(draws):
        pick = rng.choice(n, size=K, replace=False)
        hits[d] = int(hits_arr[pick].sum())
        issued_sel[d] = int(issued_arr[pick].sum())
    prec = hits / K
    return {
        "n": n, "K": K, "draws": draws, "seed": RANDOM_POLICY_SEED,
        "scope": "random subset of all cases (not restricted to issued)",
        "precision_mean": float(prec.mean()),
        "precision_p95": float(np.percentile(prec, 95)),
        "precision_p99": float(np.percentile(prec, 99)),
        "hits_mean": float(hits.mean()),
        "hits_max": int(hits.max()),
        "all_K_issued_fraction": float(np.mean(issued_sel == K)),
    }


def run_cases(
    model, donor_X: np.ndarray, donor_y: np.ndarray,
    donor_codes: list[int], val_X: np.ndarray,
    val_meta: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    t0 = time.time()
    for ci in range(len(val_meta)):
        rec = val_meta[ci]
        if int(rec["case_index"]) != ci:
            raise RuntimeError("val case_index alignment failure")
        x = val_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        target = 1 - pred
        ps = np.sort(np.asarray(probs, dtype=float))[::-1]
        margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
        cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED + ci))
        ex = PooledTransportExplainer(
            model, donor_X, donor_y, donor_records=donor_codes, config=cfg,
            transport_m=8, transport_k=4,
        )
        card = ex.explain(x, target=target, source_id=ci)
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
            raise RuntimeError(
                f"gate/candidate transport mismatch at case {ci}")
        spec = bool(gates.get("specificity_calibrated", False))
        issued = bool(cd.get("issued"))
        l3 = bool(issued and tp and spec)
        minimal = bool(gates.get("minimal", False))
        seam = bool(gates.get("seam_pass", False))
        noise = bool(gates.get("noise_stable", False))
        delay = bool(gates.get("delay_pass_unchanged", False))
        l4 = bool(l3 and minimal and seam and noise)
        l5 = bool(l4 and delay)
        donor_codes_sel = [int(v) for v in cand.get(
            "pooled_heldout_donor_records", [])]
        results.append({
            "case_index": ci,
            "subject_id": rec["subject_id"],
            "recording": rec["recording"],
            "window_start": int(rec["window_start"]),
            "window_start_time_s": float(rec["window_start_time_s"]),
            "activity": rec["activity"],
            "pre_z_std": float(rec["pre_z_std"]),
            "y": int(rec["y"]),
            "pred": pred,
            "target": target,
            "probs_before": [float(v) for v in probs],
            "margin_before": margin,
            "issued": issued,
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_donor_codes": donor_codes_sel,
            "n_distinct_pooled_donor_subjects": len(set(
                donor_codes_sel)),
            "L3plus_pool": l3,
            "L4plus_pool": l4,
            "L5plus_pool": l5,
            "level": int(cd.get("verification_level", 0)),
            "failure_reason": str(cd.get("failure_reason")),
            "gates": gates,
            "intervals": sel_iv,
            "mask_length": int(sum(b - a for a, b in sel_iv)),
            "seconds": round(time.time() - t0, 3),
        })
        if (ci + 1) % 10 == 0 or ci == 0:
            print(f"[preflight] val card {ci + 1}/{len(val_meta)} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    return results


def summarize_val(
    results: list[dict[str, Any]], val_y: np.ndarray,
) -> dict[str, Any]:
    n = len(results)
    preds = np.asarray([r["pred"] for r in results], dtype=int)
    acc = float(np.mean(preds == val_y)) if n else 0.0
    issued = [r for r in results if r["issued"]]
    n_issued = len(issued)
    n_transport = sum(1 for r in issued if r["transport_pass"])
    n_spec = sum(1 for r in issued if r["specificity_calibrated"])
    n_l3 = sum(1 for r in results if r["L3plus_pool"])
    n_l4 = sum(1 for r in results if r["L4plus_pool"])
    n_l5 = sum(1 for r in results if r["L5plus_pool"])
    reasons: dict[str, int] = {}
    for r in results:
        k = r["failure_reason"]
        reasons[k] = reasons.get(k, 0) + 1
    lengths: dict[str, int] = {}
    for r in issued:
        k = str(r["mask_length"])
        lengths[k] = lengths.get(k, 0) + 1
    by_class = {}
    for c in (0, 1):
        sub = [r for r in results if r["y"] == c]
        by_class[str(c)] = {
            "n": len(sub),
            "L3plus": sum(1 for r in sub if r["L3plus_pool"]),
            "issued": sum(1 for r in sub if r["issued"]),
            "accuracy": float(np.mean(
                [r["pred"] == r["y"] for r in sub])) if sub else None,
        }
    per_subject: dict[str, dict[str, int]] = {}
    for r in results:
        d = per_subject.setdefault(
            r["subject_id"],
            {"n": 0, "issued": 0, "L3plus": 0, "transport": 0,
             "specificity": 0, "pred_eq_true": 0},
        )
        d["n"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["transport"] += int(bool(r["transport_pass"]))
        d["specificity"] += int(bool(r["specificity_calibrated"]))
        d["pred_eq_true"] += int(r["pred"] == r["y"])
    acc_by_class = {
        str(c): (float(np.mean([r["pred"] == r["y"]
                                for r in results if r["y"] == c]))
                 if any(r["y"] == c for r in results) else None)
        for c in (0, 1)
    }
    strat = {}
    for eq, label in ((True, "pred_eq_true"), (False, "pred_ne_true")):
        sub = [r for r in results if (r["pred"] == r["y"]) == eq]
        strat[label] = {
            "n": len(sub),
            "L3plus": sum(1 for r in sub if r["L3plus_pool"]),
            "issued": sum(1 for r in sub if r["issued"]),
        }
    l3_by_subject = {k: v["L3plus"] for k, v in per_subject.items()}
    top_share = None
    if n_l3:
        top_share = max(l3_by_subject.values()) / n_l3
    return {
        "n_cases": n,
        "n_class0_sitting_standing": int(np.sum(val_y == 0)),
        "n_class1_walking": int(np.sum(val_y == 1)),
        "accuracy": acc,
        "accuracy_by_class": acc_by_class,
        "issued_count": n_issued,
        "issued_fraction": (n_issued / n) if n else 0.0,
        "transport_among_issued_count": n_transport,
        "transport_among_issued_rate": (
            n_transport / n_issued) if n_issued else 0.0,
        "specificity_among_issued_count": n_spec,
        "specificity_among_issued_rate": (
            n_spec / n_issued) if n_issued else 0.0,
        "L3plus_count": n_l3,
        "L3plus_rate": (n_l3 / n) if n else 0.0,
        "L4plus_count": n_l4,
        "L5plus_count": n_l5,
        "failure_reason_counts": dict(sorted(reasons.items())),
        "mask_length_counts": dict(sorted(lengths.items(),
                                          key=lambda kv: int(kv[0]))),
        "by_true_class": by_class,
        "stratified_pred_eq_true": strat,
        "per_subject": dict(sorted(per_subject.items())),
        "distinct_val_subjects": len(per_subject),
        "L3plus_hits_top_subject_share": top_share,
        "pooled_donor_subjects_distinct_counts": {
            str(k): sum(
                1 for r in issued
                if r["n_distinct_pooled_donor_subjects"] == k)
            for k in sorted({r["n_distinct_pooled_donor_subjects"]
                             for r in issued})
        },
        "min_pooled_donor_subjects_issued": (
            min((r["n_distinct_pooled_donor_subjects"] for r in issued),
                default=None)
        ),
        "mean_seconds_per_card": (
            float(np.mean([r["seconds"] for r in results])) if n else None),
    }


def cluster_bootstrap_descriptive(
    results: list[dict[str, Any]], draws: int = 2000,
) -> dict[str, Any]:
    """Subject-clustered bootstrap (coarse: only 2 val clusters)."""
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_subj.setdefault(r["subject_id"], []).append(r)
    keys = sorted(by_subj)
    if not keys:
        return {"draws": draws, "clusters": 0}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rates = []
    accs = []
    for _ in range(draws):
        pick = rng.choice(keys, size=len(keys), replace=True)
        rows = [r for k in pick for r in by_subj[k]]
        if not rows:
            continue
        rates.append(float(np.mean([r["L3plus_pool"] for r in rows])))
        accs.append(float(np.mean([r["pred"] == r["y"] for r in rows])))
    return {
        "draws": draws,
        "seed": BOOTSTRAP_SEED,
        "clusters": len(keys),
        "cluster_ids": keys,
        "L3plus_rate_ci95": [
            float(np.percentile(rates, 2.5)),
            float(np.percentile(rates, 97.5)),
        ] if rates else None,
        "accuracy_ci95": [
            float(np.percentile(accs, 2.5)),
            float(np.percentile(accs, 97.5)),
        ] if accs else None,
        "note": "coarse with only 2 val subject clusters; descriptive only",
    }


def render_markdown(report: dict[str, Any]) -> str:
    g = report["gate_conditions"]
    vm = report["val_metrics"]
    pol = report["fixed_policy_descriptive_val"]
    pools = report["pools"]
    s = report["source"]
    lines = [
        "# HARTH TRAIN-only preflight report",
        "",
        f"**Outcome:** `{report['status_outcome']}`",
        f"**No-burn gate:** {'PASS' if report['gate_pass'] else 'FAIL'} "
        "(fit/donor/val only; TEST subjects S012,S024,S025,S026 and "
        "windows.npz never opened/read).",
        "",
        f"- Model: `{report['model']}`; gate `{report['gate_version']}` "
        "(m=8, k=4, >=2 donor subjects)",
        f"- Source: HF mirror `{s['repo']}` commit `{s['commit']}`; "
        f"{s['n_files']} allowed per-subject Parquet files, "
        f"{s['total_bytes']} bytes; SHA-256 verified against HF "
        "`x-linked-etag`; TEST files accessed: 0; windows.npz accessed: False",
        f"- Frozen split manifest: `{s['split_manifest_sha256']}`; "
        f"protocol draft SHA-256: `{s['protocol_draft_sha256']}`",
        f"- Schema: exact A1 columns verified for all 18 allowed files; "
        f"required activity names verified; T=100, C=6, 50 Hz; "
        "windows.json rate/length/seconds confirmed; source zip SHA matches F2",
        "",
        "## Gate conditions (pre-registered; no-burn)",
        "",
        "| condition | value | threshold | pass |",
        "|---|---|---|---|",
    ]
    for k, v in g.items():
        thr = v.get("threshold", v.get("min_count", ""))
        if "fraction" in v:
            val = f"{v['value']} ({v['fraction']})"
            thr = f">={v['min_count']} and >={v['min_fraction']}"
        else:
            val = v["value"]
        lines.append(f"| {k} | {val} | {thr} | {v['pass']} |")
    lines += ["", "## Pools (windows, T=100, per-window per-channel z-score)", ""]
    for arm in ("fit", "donor", "val"):
        p = pools[arm]
        lines.append(
            f"- {arm}: sampled={p['n_sampled']} "
            f"by_class={p['sampled_by_class']} "
            f"available={p['windows_available_by_class']} "
            f"subjects_sampled={p['n_subjects_sampled']} "
            f"subjects_by_class={p['subjects_sampled_by_class']} "
            f"exclusions={p['exclusions']}"
        )
    lines += ["", "## Val metrics (T=100, standard config)", ""]
    lines += [
        f"- val accuracy: {vm['accuracy']:.4f} "
        f"(by class: {vm['accuracy_by_class']})",
        f"- issued: {vm['issued_count']}/{vm['n_cases']} = "
        f"{vm['issued_fraction']:.4f}",
        f"- L3+^pool: {vm['L3plus_count']}/{vm['n_cases']} = "
        f"{vm['L3plus_rate']:.4f}",
        f"- transport among issued: "
        f"{vm['transport_among_issued_count']}/{vm['issued_count']} = "
        f"{vm['transport_among_issued_rate']:.4f}",
        f"- specificity among issued: "
        f"{vm['specificity_among_issued_count']}/{vm['issued_count']} = "
        f"{vm['specificity_among_issued_rate']:.4f}",
        f"- L4+^pool: {vm['L4plus_count']}; L5+^pool: {vm['L5plus_count']} "
        "(secondary only)",
        f"- failure reasons: {vm['failure_reason_counts']}",
        f"- mask lengths issued: {vm['mask_length_counts']}",
        f"- pooled donor distinct subjects: "
        f"{vm['pooled_donor_subjects_distinct_counts']}; "
        f"min={vm['min_pooled_donor_subjects_issued']}",
        f"- per-class: {vm['by_true_class']}",
        f"- pred==true strat: {vm['stratified_pred_eq_true']}",
        f"- per-subject: {vm['per_subject']}",
        f"- top-1-subject share of L3+ hits: "
        f"{vm['L3plus_hits_top_subject_share']}",
        "",
        "## Fixed gate-blind policy (descriptive on val; no tuning)",
        "",
        f"- K=ceil(0.25 n)={pol['K']}; selected issued={pol['selected_issued']}; "
        f"hits={pol['selected_hits_L3plus']}; "
        f"precision={pol['precision_hits_over_K']:.4f}; "
        f"coverage={pol['coverage_issued_over_n']:.4f}; "
        f"all_K_issued={pol['all_K_issued']}; "
        f"descriptive criterion2 pass={pol['criterion2_descriptive_pass_ge0.80']}",
        f"- random top-25% control: {report['random_policy_control']}",
        "",
        "## Descriptive controls",
        "",
        f"- label-permutation fit control val accuracy: "
        f"{report['label_permutation_control']['val_accuracy']} "
        f"(seed {LABEL_PERM_SEED})",
        f"- subject-clustered bootstrap: "
        f"{report['val_cluster_bootstrap_descriptive']}",
        "",
        "## Timings (seconds)",
        "",
        f"- {report['timings']}",
        "",
        "## Blockers / not done / disclosure",
        "",
    ]
    for b in report["blockers"]:
        lines.append(f"- {b}")
    lines += [""]
    return "\n".join(lines)


def _write_abort(out_dir: Path, reason: str, detail: Any) -> None:
    _write_json(out_dir / "ABORT_REPORT.json", {
        "status_outcome": "TRAIN_PREFLIGHT_ABORT_NO_BURN",
        "reason": reason,
        "detail": detail,
        "test_subjects_accessed": [],
        "windows_npz_accessed": False,
    })
    (out_dir / "ABORT_REPORT.md").write_text(
        f"# HARTH TRAIN-only preflight ABORT\n\n- Outcome: "
        f"`TRAIN_PREFLIGHT_ABORT_NO_BURN`\n- Reason: {reason}\n"
        f"- Detail: `{detail}`\n- TEST subjects accessed: 0\n"
        f"- windows.npz accessed: False\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(hio.CACHE_DEFAULT))
    ap.add_argument("--out-dir", default=str(HERE))
    args = ap.parse_args()
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    timings: dict[str, float] = {}

    # ---- 1. verify split + cache/manifest + public metadata ----
    t0 = time.time()
    split_path = PROTOCOL_DIR / "subject_split_manifest.json"
    hio.verify_split_manifest(split_path)
    src_man = verify_cache_and_manifest(out_dir, cache)
    src_meta = verify_source_metadata()
    timings["verify_source_s"] = round(time.time() - t0, 2)
    print("[preflight] split + 18 cached files + metadata verified", flush=True)

    # ---- 2. window pools ----
    t0 = time.time()
    pools: dict[str, Any] = {}
    for arm in ("fit", "donor", "val"):
        raw = hwin.build_arm_pool(arm, str(cache), ALLOWED_SUBJECTS)
        # verify metadata rows against public manifest metadata
        for sid, st in raw["stats"]["per_subject"].items():
            exp_rows = src_meta["allowed_subject_rows"][sid]
            if int(st["rows"]) != int(exp_rows):
                raise RuntimeError(
                    f"row count mismatch for {sid}: {st['rows']} != "
                    f"{exp_rows}")
        sampled = hwin.sample_arm(raw, CAPS[arm], SEED_BASE[arm])
        avail_c = raw["stats"]["windows_available_by_class"]
        samp_c = sampled["sampled_by_class"]
        for c in ("0", "1"):
            if avail_c[c] < 5 or samp_c[c] < 5:
                msg = (f"arm {arm} class {c} <5 windows "
                       f"(avail={avail_c[c]}, sampled={samp_c[c]})")
                _write_abort(out_dir, "class_availability_abort", msg)
                raise RuntimeError(msg)
        subj_c = sampled["subjects_sampled_by_class"]
        if arm == "donor":
            if avail_c["0"] < 10 or avail_c["1"] < 10:
                msg = f"donor avail <10/class: {avail_c}"
                _write_abort(out_dir, "donor_availability_abort", msg)
                raise RuntimeError(msg)
            if samp_c["0"] < 10 or samp_c["1"] < 10:
                msg = f"donor sampled <10/class: {samp_c}"
                _write_abort(out_dir, "donor_sampling_abort", msg)
                raise RuntimeError(msg)
            if len(subj_c["0"]) < 2 or len(subj_c["1"]) < 2:
                msg = f"donor class spans <2 subjects: {subj_c}"
                _write_abort(out_dir, "donor_subject_diversity_abort", msg)
                raise RuntimeError(msg)
        if arm == "val" and sampled["n_sampled"] < 40:
            msg = f"val n={sampled['n_sampled']} < 40 power floor"
            _write_abort(out_dir, "val_n_lt_40_abort", msg)
            raise RuntimeError(msg)
        pools[arm] = sampled
        print(f"[preflight] arm={arm} avail={avail_c} sampled={samp_c} "
              f"subjects={sampled['subjects_sampled']}", flush=True)
    # arm-disjoint asserts on sampled subjects
    sampled_sets = {
        arm: {m["subject_id"] for m in pools[arm]["meta"]}
        for arm in ("fit", "donor", "val")
    }
    for arm, ids in sampled_sets.items():
        if not ids <= set(hio.ARMS[arm]):
            raise RuntimeError(f"sampled subject outside arm {arm}")
        if ids & hio.TEST_SUBJECTS:
            raise hio.TestGuardError(f"TEST subject sampled in {arm}")
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        if sampled_sets[a] & sampled_sets[b]:
            raise RuntimeError(f"sampled subject overlap {a}/{b}")
    timings["pools_s"] = round(time.time() - t0, 2)

    fit_X, fit_y = pools["fit"]["X"], pools["fit"]["y"]
    donor_X, donor_y = pools["donor"]["X"], pools["donor"]["y"]
    val_X, val_y = pools["val"]["X"], pools["val"]["y"]
    val_meta = pools["val"]["meta"]
    donor_codes = [int(m["subject_id"][1:]) for m in pools["donor"]["meta"]]

    # ---- 3. model + val cards ----
    t0 = time.time()
    model = make_model(MODEL_NAME, fit_X, fit_y)
    timings["model_fit_s"] = round(time.time() - t0, 2)
    if list(np.asarray(model.classes_).tolist()) != [0, 1]:
        raise RuntimeError("model classes_ != [0,1]")
    t0 = time.time()
    val_proba = model.predict_proba(val_X)
    val_pred = np.argmax(val_proba, axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    print(f"[preflight] val_acc={val_acc:.4f}", flush=True)
    results = run_cases(model, donor_X, donor_y, donor_codes,
                        val_X, val_meta)
    timings["val_cards_s"] = round(time.time() - t0, 2)
    vm = summarize_val(results, val_y)
    policy = evaluate_fixed_policy(results)
    rand_ctrl = random_policy_control(results)
    boot = cluster_bootstrap_descriptive(results)

    # descriptive label-permutation fit control (never used for decisions)
    t0 = time.time()
    rng_perm = np.random.default_rng(LABEL_PERM_SEED)
    fit_y_perm = rng_perm.permutation(fit_y)
    model_perm = make_model(MODEL_NAME, fit_X, fit_y_perm)
    perm_val_acc = float(np.mean(
        np.argmax(model_perm.predict_proba(val_X), axis=1) == val_y))
    timings["label_permutation_s"] = round(time.time() - t0, 2)
    print(f"[preflight] perm_val_acc={perm_val_acc:.4f}", flush=True)

    # ---- 4. gate + artifacts ----
    gate_conditions = {
        "G1_val_acc_ge_0.75": {
            "value": round(vm["accuracy"], 6),
            "threshold": GATE["G1_acc"],
            "pass": bool(vm["accuracy"] >= GATE["G1_acc"]),
        },
        "G2_val_L3plus_ge_0.35": {
            "value": round(vm["L3plus_rate"], 6),
            "count": vm["L3plus_count"],
            "threshold": GATE["G2_L3plus"],
            "threshold_0.30_descriptive_pass": bool(
                vm["L3plus_rate"] >= 0.30),
            "pass": bool(vm["L3plus_rate"] >= GATE["G2_L3plus"]),
        },
        "G3_transport_issued_ge_0.50": {
            "value": round(vm["transport_among_issued_rate"], 6),
            "count": vm["transport_among_issued_count"],
            "denom": vm["issued_count"],
            "threshold": GATE["G3_transport_issued"],
            "pass": bool(vm["transport_among_issued_rate"]
                         >= GATE["G3_transport_issued"]),
        },
        "G4_specificity_issued_ge_0.85": {
            "value": round(vm["specificity_among_issued_rate"], 6),
            "count": vm["specificity_among_issued_count"],
            "denom": vm["issued_count"],
            "threshold": GATE["G4_specificity_issued"],
            "pass": bool(vm["specificity_among_issued_rate"]
                         >= GATE["G4_specificity_issued"]),
        },
        "G5_issued_count_and_fraction": {
            "value": vm["issued_count"],
            "fraction": round(vm["issued_fraction"], 6),
            "min_count": GATE["G5_issued_count"],
            "min_fraction": GATE["G5_issued_fraction"],
            "pass": bool(
                vm["issued_count"] >= GATE["G5_issued_count"]
                and vm["issued_fraction"] >= GATE["G5_issued_fraction"]),
        },
    }
    gate_pass = all(v["pass"] for v in gate_conditions.values())
    status_outcome = (
        "TRAIN_PREFLIGHT_PASSED_TEST_LOCK_ELIGIBLE" if gate_pass
        else "TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN"
    )

    # save model + donor bank inside artifact dir (lock draft hashes them)
    frozen_dir = out_dir / "frozen_artifacts"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    model_pkl = frozen_dir / "model_extra_trees_current12_harth.pkl"
    with open(model_pkl, "wb") as fh:
        pickle.dump(model, fh)
    donor_npz = frozen_dir / "donor_windows_harth.npz"
    np.savez(
        donor_npz,
        X=donor_X, y=donor_y,
        donor_codes=np.asarray(donor_codes, dtype=int),
        subject_id=np.asarray(
            [m["subject_id"] for m in pools["donor"]["meta"]]),
        recording=np.asarray(
            [m["recording"] for m in pools["donor"]["meta"]]),
        window_start=np.asarray(
            [m["window_start"] for m in pools["donor"]["meta"]],
            dtype=int),
    )
    _write_json(out_dir / "preflight_results.json", results)

    timings["total_s"] = round(time.time() - t_start, 2)
    blockers = [
        "Protocol remains DRAFT; no human approval / FROZEN status yet; "
        "no git commit made.",
        "TEST subjects S012,S024,S025,S026 and windows.npz were never "
        "downloaded, opened, parsed, or scored; TEST remains unread/unburned; "
        "no burn-log row created.",
        "TEST runner not implemented/executed; one-shot burn requires lock + "
        "human authorization after gate PASS.",
        "Source is third-party HF mirror conversion at pinned commit; file "
        "SHA-256 verified against HF x-linked-etag and schema/rows checked for "
        "the 18 allowed files only; all rows were not independently recomputed "
        "against the official UCI zip.",
        "Windows are non-overlapping 100-row blocks from continuous rows; "
        "this deliberately differs from the mirror's pre-segmented "
        "windows.npz/2 s majority-vote windows and from the original 1 s "
        "har paper; results are not a reproduction of mirror benchmark "
        "numbers.",
        "S006 10 ms timestamp anomaly is disclosed, windowed by row count; "
        "median time diffs per subject reported in pools stats.",
        "Static Sitting/Standing windows may be amplified sensor noise after "
        "per-window z-score; pre-z std quantiles reported in pool stats.",
        "Val has only 2 subject clusters and TEST has only 4; exact binomial "
        "and case-level criteria ignore clustering and are anti-conservative; "
        "subject-clustered bootstrap is coarse.",
        "LOCK_MANIFEST_DRAFT.json is a draft; independent Reviewer/Hookkeeper "
        "sign-off not yet recorded; no TEST open authorized by this report.",
    ]
    report: dict[str, Any] = {
        "dataset": "HARTH (UCI 779)",
        "model": MODEL_NAME,
        "gate_version": GATE_VERSION,
        "status_outcome": status_outcome,
        "gate_pass": bool(gate_pass),
        "status": "TRAIN_ONLY_PREFLIGHT_NOT_FROZEN",
        "protocol_draft": str(
            PROTOCOL_DIR / "PROTOCOL_DRAFT.md"),
        "source": {
            "repo": hio.REPO,
            "commit": hio.COMMIT,
            "license": "CC BY 4.0",
            "doi": "10.24432/C5NC90",
            "allowed_subjects": ALLOWED_SUBJECTS,
            "n_files": len(src_man["files"]),
            "total_bytes": int(src_man["total_bytes"]),
            "files": src_man["files"],
            "split_manifest_sha256": _sha(split_path),
            "protocol_draft_sha256": _sha(
                PROTOCOL_DIR / "PROTOCOL_DRAFT.md"),
            "metadata_checks": src_meta,
            "test_subjects_accessed": [],
            "windows_npz_accessed": False,
        },
        "config": {
            "T": hio.T,
            "C": len(hio.CHANNELS),
            "channels": hio.CHANNELS,
            "activity_map": hio.SELECTED_ACTIVITY_TO_Y,
            "gap_threshold_s": hio.GAP_THRESHOLD,
            "caps_per_class": CAPS,
            "seed_base": SEED_BASE,
            "case_seed": CASE_SEED,
            "random_policy_seed": RANDOM_POLICY_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "label_permutation_seed": LABEL_PERM_SEED,
            "beacon_config_kwargs": CONFIG_KW,
            "pooled_transport_m": 8,
            "pooled_transport_k": 4,
            "gate_thresholds": GATE,
            "fixed_policy": {
                "score": "margin_top1_top2_before if issued else -inf",
                "K": "ceil(0.25*n)",
                "top_up": False,
                "fitted_parameters": False,
            },
        },
        "pools": {
            arm: {
                "n_sampled": pools[arm]["n_sampled"],
                "sampled_by_class": pools[arm]["sampled_by_class"],
                "windows_available_by_class": pools[arm]["stats"][
                    "windows_available_by_class"],
                "windows_available_total": pools[arm]["stats"][
                    "windows_available_total"],
                "n_subjects_read": pools[arm]["stats"]["n_subjects_read"],
                "subjects_read": pools[arm]["stats"]["subjects_read"],
                "n_subjects_sampled": pools[arm]["n_subjects_sampled"],
                "subjects_sampled": pools[arm]["subjects_sampled"],
                "subjects_sampled_by_class": pools[arm][
                    "subjects_sampled_by_class"],
                "subjects_with_windows_by_class": pools[arm]["stats"][
                    "subjects_with_windows_by_class"],
                "exclusions": pools[arm]["stats"]["exclusions"],
                "per_subject_stats": pools[arm]["stats"]["per_subject"],
            }
            for arm in ("fit", "donor", "val")
        },
        "val_metrics": vm,
        "gate_conditions": gate_conditions,
        "fixed_policy_descriptive_val": policy,
        "random_policy_control": rand_ctrl,
        "label_permutation_control": {
            "seed": LABEL_PERM_SEED,
            "val_accuracy": perm_val_acc,
            "note": "descriptive control; never used for decisions",
        },
        "val_cluster_bootstrap_descriptive": boot,
        "timings": timings,
        "blockers": blockers,
    }
    _write_json(out_dir / "report.json", report)
    (out_dir / "TRAIN_PREFLIGHT_REPORT.md").write_text(
        render_markdown(report), encoding="utf-8")

    # fixed policy artifact (descriptive on val only)
    _write_json(out_dir / "policy_harth_val_descriptive.json", {
        "policy": {
            "type": "fixed_margin_top1_top2_before_desc_among_issued",
            "score_unissued": "-inf",
            "k_fraction": 0.25,
            "top_up": False,
            "fitted_parameters": False,
            "coefficients": None,
        },
        "val_descriptive": {
            "n": vm["n_cases"],
            "issued": vm["issued_count"],
            "L3plus_pool": vm["L3plus_count"],
            "transport_among_issued": vm[
                "transport_among_issued_count"],
            "specificity_among_issued": vm[
                "specificity_among_issued_count"],
            "val_accuracy_descriptive_only": vm["accuracy"],
            "K": policy["K"],
            "selected_issued": policy["selected_issued"],
            "selected_hits_L3plus": policy["selected_hits_L3plus"],
            "precision_hits_over_K": policy["precision_hits_over_K"],
            "coverage_issued_over_n": policy["coverage_issued_over_n"],
        },
        "source_preflight_report_sha256": _sha(out_dir / "report.json"),
    })

    wrapper_sha = _sha(HERE / "pool_transport_wrapper.py")
    lock_draft = {
        "status": "DRAFT_NOT_FROZEN_NOT_COMMITTED_NO_TEST_AUTHORIZED",
        "dataset": "HARTH (UCI 779)",
        "repo": hio.REPO,
        "commit": hio.COMMIT,
        "license": "CC BY 4.0",
        "doi": "10.24432/C5NC90",
        "split_salt": hio.SALT,
        "arms": {arm: sorted(ids) for arm, ids in hio.ARMS.items()},
        "arm_fingerprints": hio.FINGERPRINTS,
        "subject_split_manifest_sha256": _sha(split_path),
        "protocol_draft_sha256": _sha(PROTOCOL_DIR / "PROTOCOL_DRAFT.md"),
        "runner_sha256": _sha(HERE / "run_preflight.py"),
        "harth_io_sha256": _sha(HERE / "harth_io.py"),
        "harth_windows_sha256": _sha(HERE / "harth_windows.py"),
        "wrapper_sha256": wrapper_sha,
        "explainer_sha256": _sha(ROOT / "beaconxai" / "explainer.py"),
        "ptbxl_models_sha256": _sha(HERE / "ptbxl_models.py"),
        "policy_sha256": _sha(
            out_dir / "policy_harth_val_descriptive.json"),
        "model_pkl_sha256": _sha(model_pkl),
        "donor_npz_sha256": _sha(donor_npz),
        "model_pkl_path": str(model_pkl),
        "donor_npz_path": str(donor_npz),
        "model": MODEL_NAME,
        "gate_version": GATE_VERSION,
        "gate_thresholds": GATE,
        "config": report["config"],
        "source_files": src_man["files"],
        "val_descriptive": {
            "n": vm["n_cases"],
            "accuracy": vm["accuracy"],
            "issued": vm["issued_count"],
            "L3plus_pool": vm["L3plus_count"],
            "transport_among_issued": vm[
                "transport_among_issued_count"],
            "specificity_among_issued": vm[
                "specificity_among_issued_count"],
        },
        "gate_pass": bool(gate_pass),
        "status_outcome": status_outcome,
        "test_subjects_accessed": [],
        "windows_npz_accessed": False,
        "test_burn_authorized": False,
        "not_done": blockers,
    }
    _write_json(out_dir / "LOCK_MANIFEST_DRAFT.json", lock_draft)

    (out_dir / "BLOCKERS.md").write_text(
        "# HARTH TRAIN-only preflight blockers / disclosures\n\n"
        f"**Outcome:** `{status_outcome}`\n\n"
        + "\n".join(f"- {b}" for b in blockers) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(_json_safe({
        "gate_pass": gate_pass,
        "status_outcome": status_outcome,
        "counts_sampled": {a: pools[a]["n_sampled"]
                           for a in ("fit", "donor", "val")},
        "val_accuracy": vm["accuracy"],
        "L3plus_rate": vm["L3plus_rate"],
        "L3plus_count": vm["L3plus_count"],
        "issued": [vm["issued_count"], vm["n_cases"]],
        "transport_issued": vm["transport_among_issued_rate"],
        "specificity_issued": vm["specificity_among_issued_rate"],
        "policy_top25": {
            "K": policy["K"],
            "selected_issued": policy["selected_issued"],
            "hits": policy["selected_hits_L3plus"],
            "precision": policy["precision_hits_over_K"],
            "coverage": policy["coverage_issued_over_n"],
        },
        "total_seconds": timings["total_s"],
    }), indent=2))


if __name__ == "__main__":
    main()
