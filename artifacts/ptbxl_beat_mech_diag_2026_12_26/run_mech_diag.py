"""Run artifact-local PTB-XL beat-level mechanical selection diagnostics.

Folds 1-9 ONLY, fold 10 never read/downloaded/listed. Same 200 fold-9 val
beats, model, donor bank, and BeaconConfig as artifacts/ptbxl_beat_diag_
2026_12_26; only the candidate-selection wrapper differs. Writes ONLY into
artifacts/ptbxl_beat_mech_diag_2026_12_26/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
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
OLD = ROOT / "artifacts" / "ptbxl_beat_diag_2026_12_26"
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
CACHE_DEFAULT = Path("/tmp/opencode/ptbxl")

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

import ptbxl_io as pio  # noqa: E402
from ptbxl_models import make_model  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402
from mech_wrappers import SELECTION_MODES, ConsensusExplainer  # noqa: E402


def _load_old_module():
    spec = importlib.util.spec_from_file_location(
        "beat_diag_old", OLD / "run_beat_diag.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


OLD_MOD = _load_old_module()
T_BEAT = OLD_MOD.T_BEAT
CAPS = OLD_MOD.CAPS
SEEDS = OLD_MOD.SEEDS
CASE_SEED = OLD_MOD.CASE_SEED
CONFIG_KW = OLD_MOD.CONFIG_KW

_STATE: dict[str, Any] = {}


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


def _run_case(args: tuple[str, int]) -> dict[str, Any]:
    mode, ci = args
    st = _STATE
    model = st["model"]
    donor_X = st["donor_X"]
    donor_y = st["donor_y"]
    donor_records = st["donor_records"]
    x = st["val_X"][ci]
    rec = st["recs"][ci]
    if int(rec["case_index"]) != ci:
        raise RuntimeError("val case_index not aligned")
    if int(rec["strat_fold"]) != 9:
        raise pio.Fold10GuardError("non-fold-9 validation beat")
    t0 = time.time()
    probs = model.predict_proba(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED + ci))
    ex = ConsensusExplainer(
        model, donor_X, donor_y,
        donor_records=donor_records,
        selection_mode=mode,
        config=cfg,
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
    cand = (cd.get("candidates") or [{}])[0]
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
        "specificity_calibrated": bool(
            gates.get("specificity_calibrated", False)
        ),
        "gates": gates,
        "failure_reason": str(cd["failure_reason"]),
        "intervals": cd["intervals"],
        "specificity": cd.get("specificity", {}),
        "audit": cd.get("audit", {}),
        "counts": cd.get("counts", {}),
        "working_donor_indices": cd.get("working_donor_indices", []),
        "heldout_donor_indices": cd.get("heldout_donor_indices", []),
        "consensus_donor_indices": cand.get("consensus_donor_indices", []),
        "consensus_records": cand.get("consensus_records", []),
        "consensus_flip_count": cand.get("consensus_flip_count"),
        "consensus_n_donors": cand.get("consensus_n_donors"),
        "consensus_n_records": cand.get("consensus_n_records"),
        "random_proxy_flip_rate": cand.get("random_proxy_flip_rate"),
        "selection_score": cand.get("selection_score"),
        "selection_mode": mode,
        "target_probability_before": cd["target_probability_before"],
        "target_probability_after": cd["target_probability_after"],
        "seconds": round(sec, 3),
    }


def _summarize(results: list[dict], expected: int) -> dict[str, Any]:
    n = len(results)
    issued = [r for r in results if r["issued"]]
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
    fr_all: dict[str, int] = {}
    fr_un: dict[str, int] = {}
    fr_is: dict[str, int] = {}
    for r in results:
        reason = str(r["failure_reason"])
        fr_all[reason] = fr_all.get(reason, 0) + 1
        if r["issued"]:
            fr_is[reason] = fr_is.get(reason, 0) + 1
        else:
            fr_un[reason] = fr_un.get(reason, 0) + 1
    level_counts = {str(k): 0 for k in range(6)}
    for r in results:
        level_counts[str(int(r["level"]))] += 1
    mask_counts: dict[str, int] = {}
    mask_lengths: list[int] = []
    for r in issued:
        length = int(sum(int(b) - int(a) for a, b in r["intervals"]))
        mask_lengths.append(length)
        key = str(length)
        mask_counts[key] = mask_counts.get(key, 0) + 1
    gate_names = (
        "transport_pass", "specificity_calibrated", "minimal",
        "seam_pass", "noise_stable", "delay_pass_unchanged",
    )
    cons_counts = [
        int(r["consensus_flip_count"])
        for r in issued if r.get("consensus_flip_count") is not None
    ]
    proxy_rates = [
        float(r["random_proxy_flip_rate"])
        for r in issued if r.get("random_proxy_flip_rate") is not None
    ]
    cons_nd = sorted({
        int(r["consensus_n_donors"]) for r in issued
        if r.get("consensus_n_donors") is not None
    })
    cons_nr = sorted({
        int(r["consensus_n_records"]) for r in issued
        if r.get("consensus_n_records") is not None
    })
    return {
        "n_cases": n,
        "n_expected": expected,
        "complete_all_expected": bool(n == expected),
        "n_norm": int(sum(1 for r in results if int(r["y"]) == 0)),
        "n_abnormal": int(sum(1 for r in results if int(r["y"]) == 1)),
        "issued_count": len(issued),
        "issued_fraction": rate(len(issued), n),
        "L3plus_count": int(sum(1 for r in results if r["L3plus"])),
        "L3plus_rate": rate(
            sum(1 for r in results if r["L3plus"]), n
        ),
        "L4plus_count": int(
            sum(1 for r in results if int(r["level"]) >= 4)
        ),
        "L4plus_rate": rate(
            sum(1 for r in results if int(r["level"]) >= 4), n
        ),
        "L5plus_count": int(sum(1 for r in results if int(r["level"]) >= 5)),
        "L5plus_rate": rate(
            sum(1 for r in results if int(r["level"]) >= 5), n
        ),
        "transport_among_issued_count": len(transport_issued),
        "transport_among_issued_rate": rate(
            len(transport_issued), len(issued)
        ),
        "specificity_among_issued_count": len(spec_issued),
        "specificity_among_issued_rate": rate(
            len(spec_issued), len(issued)
        ),
        "failure_reason_counts": dict(sorted(fr_all.items())),
        "failure_reason_counts_unissued": dict(sorted(fr_un.items())),
        "failure_reason_counts_issued": dict(sorted(fr_is.items())),
        "level_counts": level_counts,
        "gate_pass_counts_issued": {
            g: int(sum(1 for r in issued if (r.get("gates") or {}).get(g)))
            for g in gate_names
        },
        "mask_length_counts_issued": dict(
            sorted(mask_counts.items(), key=lambda kv: int(kv[0]))
        ),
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
                "count": int(sum(
                    1 for r in results if r["y"] == c and r["L3plus"]
                )),
                "n": int(sum(1 for r in results if r["y"] == c)),
            }
            for c in (0, 1)
        },
        "L3plus_stratified_pred_eq_true": {
            "correct_pred": {
                "L3plus": int(sum(
                    1 for r in results
                    if r["pred"] == r["y"] and r["L3plus"]
                )),
                "n": int(sum(
                    1 for r in results if r["pred"] == r["y"]
                )),
            },
            "wrong_pred": {
                "L3plus": int(sum(
                    1 for r in results
                    if r["pred"] != r["y"] and r["L3plus"]
                )),
                "n": int(sum(
                    1 for r in results if r["pred"] != r["y"]
                )),
            },
        },
        "selection_diagnostics": {
            "consensus_flip_count_issued_dist": {
                str(k): int(cons_counts.count(k))
                for k in sorted(set(cons_counts))
            },
            "consensus_flip_count_issued_mean": (
                float(np.mean(cons_counts)) if cons_counts else None
            ),
            "consensus_n_donors_values": cons_nd,
            "consensus_n_records_values": cons_nr,
            "random_proxy_flip_rate_issued_mean": (
                float(np.mean(proxy_rates)) if proxy_rates else None
            ),
            "random_proxy_flip_rate_issued_median": (
                float(np.median(proxy_rates)) if proxy_rates else None
            ),
            "random_proxy_zero_fraction_issued": (
                float(np.mean(np.asarray(proxy_rates) == 0.0))
                if proxy_rates else None
            ),
        },
        "seconds_per_case": {
            "mean": (
                float(np.mean([r["seconds"] for r in results]))
                if results else None
            ),
            "median": (
                float(np.median([r["seconds"] for r in results]))
                if results else None
            ),
            "max": (
                float(max(r["seconds"] for r in results))
                if results else None
            ),
        },
    }


def _compare_to_baseline(
    results: list[dict], base: list[dict]
) -> dict[str, Any]:
    bmap = {int(r["case_index"]): r for r in base}
    same_mask = 0
    changed = 0
    l3_gain = 0
    l3_loss = 0
    transport_gain = 0
    transport_loss = 0
    spec_gain = 0
    spec_loss = 0
    both_issued_l3_both = 0
    for r in results:
        b = bmap[int(r["case_index"])]
        if r["issued"] == b["issued"]:
            if r["issued"]:
                if r["intervals"] == b["intervals"]:
                    same_mask += 1
                else:
                    changed += 1
        if r["L3plus"] and not b["L3plus"]:
            l3_gain += 1
        if b["L3plus"] and not r["L3plus"]:
            l3_loss += 1
        if r["issued"] and b["issued"]:
            if r["transport_pass"] and not b["transport_pass"]:
                transport_gain += 1
            if b["transport_pass"] and not r["transport_pass"]:
                transport_loss += 1
            if r["specificity_calibrated"] and not b["specificity_calibrated"]:
                spec_gain += 1
            if b["specificity_calibrated"] and not r["specificity_calibrated"]:
                spec_loss += 1
            if r["L3plus"] and b["L3plus"]:
                both_issued_l3_both += 1
    return {
        "same_interval_count": same_mask,
        "changed_interval_count": changed,
        "L3plus_gained_vs_baseline": l3_gain,
        "L3plus_lost_vs_baseline": l3_loss,
        "transport_gained_vs_baseline": transport_gain,
        "transport_lost_vs_baseline": transport_loss,
        "specificity_gained_vs_baseline": spec_gain,
        "specificity_lost_vs_baseline": spec_loss,
        "both_L3plus_count": both_issued_l3_both,
    }


def _render_markdown(report: dict) -> str:
    lines = [
        "# PTB-XL beat-level mechanical selection diagnostic (EXPLORATORY)",
        "",
        "**Status:** exploratory fold-9 diagnostic (selection on fold 9); "
        "NOT confirmatory. Fold 10 untouched; folds 1-9 only.",
        "",
        f"- Generated at unix: {report['generated_at_unix']}",
        f"- Model: `{report['model']['name']}`; fold-9 val acc = "
        f"{report['model']['val_accuracy']} (unchanged; threshold 0.70).",
        f"- Beat windows: T={T_BEAT} (0.8 s at 100 Hz), Lead II, fold-9 "
        "val = 200 beats (100/class), same as beat diagnostic.",
        f"- Donor bank: same 1000 donor beats (500/class); base working 2 "
        "nearest correct target donors; held-out 2 next nearest correct "
        "target donors (same as baseline).",
        f"- Consensus working donors: >=4 correct target-class donors from "
        ">=2 distinct donor records, disjoint from held-out donor indices; "
        "fixed before ranking. Values observed: donors="
        f"{report['consensus_donor_setup']['n_donors_values']}, "
        f"records={report['consensus_donor_setup']['n_records_values']}.",
        "- Config kept: lengths `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, "
        "n_random 100, specificity_threshold 0.10, taper 2, noise 0.10/5, "
        "delay 0.10, max_changed_fraction 0.35, max_intervals 1, "
        "selector `ranked_cal` / candidate_selection `length_balanced` "
        "(config unchanged; custom selection replaces selector choice).",
        "- Candidate pool for wrappers: ALL working-success masks (both base "
        "working donors flip to target; lengths 4..24; single interval). "
        "Selected mask audited with the unmodified parent gate definitions.",
        "- A `consensus_A`: rank by consensus flip count; tie shorter, then "
        "lexicographic; no gate outcomes/post-edit terms.",
        "- B `consensus_specificity_B`: score = consensus flip count - "
        "8.0 * random_proxy_flip_rate; 20 random same-length intervals on "
        "query (own interval excluded; RNG seed offset 50000, disjoint from "
        "gate seeds), base 2 working donors, both-must-flip; model calls "
        "only; tie shorter, then lexicographic.",
        "",
        "## Results",
        "",
    ]
    rows = [
        ("val accuracy", "accuracy"),
        ("issued count", "issued_count"),
        ("issued fraction", "issued_fraction"),
        ("L3+ count", "L3plus_count"),
        ("L3+ rate", "L3plus_rate"),
        ("L4+ count", "L4plus_count"),
        ("L5+ count", "L5plus_count"),
        ("transport (issued count)", "transport_among_issued_count"),
        ("transport (issued rate)", "transport_among_issued_rate"),
        ("specificity (issued count)", "specificity_among_issued_count"),
        ("specificity (issued rate)", "specificity_among_issued_rate"),
    ]
    hdr = "| metric | baseline | A consensus | B robust |"
    lines += [hdr, "|---|---|---|---|"]
    for label, key in rows:
        b = report["baseline_metrics"].get(key)
        a = report["mode_A"]["metrics"].get(key)
        bb = report["mode_B"]["metrics"].get(key)
        lines.append(f"| {label} | {b} | {a} | {bb} |")
    lines += ["", "## Failure reasons (all cases)", ""]
    for tag, key in (
        ("baseline", "baseline_metrics"),
        ("A consensus", "mode_A"),
        ("B robust", "mode_B"),
    ):
        m = report[key].get("metrics") if key != "baseline_metrics" else report[key]
        lines.append(f"- {tag}: `{m['failure_reason_counts']}`")
    lines += ["", "## Levels (0..5)", ""]
    for tag, m in (
        ("baseline", report["baseline_metrics"]),
        ("A consensus", report["mode_A"]["metrics"]),
        ("B robust", report["mode_B"]["metrics"]),
    ):
        lines.append(f"- {tag}: `{m['level_counts']}`")
    lines += ["", "## Gates on issued", ""]
    for tag, m in (
        ("baseline", report["baseline_metrics"]),
        ("A consensus", report["mode_A"]["metrics"]),
        ("B robust", report["mode_B"]["metrics"]),
    ):
        lines.append(f"- {tag}: `{m['gate_pass_counts_issued']}`")
    lines += ["", "## Mask lengths (issued)", ""]
    for tag, m in (
        ("baseline", report["baseline_metrics"]),
        ("A consensus", report["mode_A"]["metrics"]),
        ("B robust", report["mode_B"]["metrics"]),
    ):
        lines.append(
            f"- {tag}: counts=`{m['mask_length_counts_issued']}`"
        )
    lines += ["", "## Selection diagnostics", ""]
    for tag, key in (("A consensus", "mode_A"), ("B robust", "mode_B")):
        mm = report[key]["metrics"]
        lines.append(
            f"- {tag}: selection_diagnostics=`{mm['selection_diagnostics']}`; "
            f"seconds_per_case=`{mm['seconds_per_case']}`; "
            f"wall_seconds={report[key]['wall_seconds']}"
        )
    lines += ["", "## Per-case changes vs baseline", ""]
    for tag, key in (("A consensus", "mode_A"), ("B robust", "mode_B")):
        lines.append(
            f"- {tag}: `{report[key]['vs_baseline']}`"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- Exploratory fold-9 diagnostic only; any config/selection choice "
        "informed by fold 9 needs a NEW protocol freeze before a one-shot "
        "fold-10 test.",
        "- Fold-10 metadata/signals never read/downloaded/listed; no frozen "
        "artifact or `.research` file edited; `beaconxai/explainer.py` "
        "untouched; no commit; no aeon.",
        "- Writes only into artifacts/ptbxl_beat_mech_diag_2026_12_26/.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE_DEFAULT))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-hash-check", action="store_true")
    ap.add_argument("--skip-validate", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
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
        entry = manifest_by_key[("val", int(r["ecg_id"]))]
        if int(entry["strat_fold"]) != 9:
            raise pio.Fold10GuardError("val arm contains non-fold-9 record")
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
    sampled = {}
    extraction = {}
    for arm in ("fit", "donor", "val"):
        t0 = time.time()
        meta, wins, stats = OLD_MOD.build_beat_pool(
            arm, frozen_arms["arms"][arm], cache, manifest_by_key,
            allowed_ids, verify_hashes=verify,
        )
        meta_s, X = OLD_MOD.sample_beats(
            meta, wins, CAPS[arm], SEEDS[arm]
        )
        y_s = np.asarray([int(m["y"]) for m in meta_s], dtype=int)
        if arm == "val":
            for pos, m in enumerate(meta_s):
                if int(m["case_index"]) != pos:
                    raise RuntimeError("val case_index not aligned")
                if int(m["strat_fold"]) != 9:
                    raise pio.Fold10GuardError("sampled val beat not fold 9")
        sampled[arm] = {"meta": meta_s, "X": X, "y": y_s}
        stats["seconds"] = round(time.time() - t0, 2)
        extraction[arm] = stats
        print(
            f"[beats:{arm}] pool={stats['total_beats_kept']} "
            f"sampled={len(y_s)} seconds={stats['seconds']}",
            flush=True,
        )

    fit_X, fit_y = sampled["fit"]["X"], sampled["fit"]["y"]
    donor_X, donor_y = sampled["donor"]["X"], sampled["donor"]["y"]
    val_X, val_y = sampled["val"]["X"], sampled["val"]["y"]
    val_recs = sampled["val"]["meta"]
    donor_records = np.asarray(
        [int(m["ecg_id"]) for m in sampled["donor"]["meta"]], dtype=int
    )
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        pa = {int(m["patient_id"]) for m in sampled[a]["meta"]}
        pb = {int(m["patient_id"]) for m in sampled[b]["meta"]}
        if pa & pb:
            raise RuntimeError(f"sampled beat patient overlap {a}/{b}")

    # Load baseline cases for reproducibility checks.
    with gzip.open(OLD / "cases_beat_diag.json.gz", "rt", encoding="utf-8") as fh:
        base_results = json.load(fh)
    bmap = {int(r["case_index"]): r for r in base_results}

    t0 = time.time()
    model = make_model("extra_trees_current12", fit_X, fit_y)
    fit_s = time.time() - t0
    val_probs = model.predict_proba(val_X)
    val_pred = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    print(
        f"[model] extra_trees_current12 fit={fit_s:.2f}s "
        f"val_acc={val_acc:.4f} n_val={len(val_y)}",
        flush=True,
    )
    # Reproducibility validation vs baseline cases/model/recs.
    val_check = {
        "val_acc_baseline": 0.75,
        "val_acc_reproduced": val_acc,
        "pred_match_all": bool(
            all(int(val_pred[i]) == int(bmap[i]["pred"]) for i in range(200))
        ),
        "y_match_all": bool(
            all(int(val_y[i]) == int(bmap[i]["y"]) for i in range(200))
        ),
        "probs_allclose_1e-8": bool(
            all(
                np.allclose(
                    val_probs[i], np.asarray(bmap[i]["probs_before"]),
                    atol=1e-8, rtol=0.0,
                ) for i in range(200)
            )
        ),
        "recs_match_all": bool(
            all(
                int(val_recs[i]["ecg_id"]) == int(bmap[i]["ecg_id"])
                and int(val_recs[i]["patient_id"])
                == int(bmap[i]["patient_id"])
                and int(val_recs[i]["peak_idx"]) == int(bmap[i]["peak_idx"])
                for i in range(200)
            )
        ),
    }
    # Donor pool check for all 200 cases (base working/heldout unchanged).
    ex_tmp = BeaconExplainer(
        model, donor_X, donor_y,
        config=BeaconConfig(**CONFIG_KW, seed=CASE_SEED),
    )
    donor_pool_ok = True
    for ci in range(200):
        x = val_X[ci]
        target = 1 - int(val_pred[ci])
        pool = ex_tmp._donor_indices(target, x)
        b = bmap[ci]
        if not b["issued"]:
            continue
        if [int(v) for v in pool[:2]] != [
            int(v) for v in b["working_donor_indices"]
        ] or [int(v) for v in pool[2:4]] != [
            int(v) for v in b["heldout_donor_indices"]
        ]:
            donor_pool_ok = False
            break
    val_check["donor_pool_match_all_issued"] = bool(donor_pool_ok)
    # Gate audit equivalence on 3 issued cases with baseline-selected mask.
    audit_checks = []
    if not args.skip_validate:
        for ci in (0, 1, 2):
            b = bmap[ci]
            if not b["issued"]:
                continue
            x = val_X[ci]
            probs = model.predict_proba(x[None])[0]
            pred = int(np.argmax(probs))
            target = 1 - pred
            cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED + ci))
            ex = BeaconExplainer(model, donor_X, donor_y, config=cfg)
            pool = ex._donor_indices(target, x)
            work_ids, held_ids = pool[:2], pool[2:4]
            wrong_groups = ex._wrong_groups(pred, target, x)
            base_mask = tuple(
                (int(a), int(b)) for a, b in b["intervals"]
            )
            aud = ex._audit_selected(
                x, work_ids, held_ids, wrong_groups, target, [base_mask]
            )
            c0 = aud["candidates"][0]
            bg = b["gates"]
            keys = (
                "transport_pass", "specificity_calibrated", "minimal",
                "seam_pass", "noise_stable", "delay_pass_unchanged",
            )
            audit_checks.append({
                "case_index": ci,
                "match": bool(all(c0[k] == bool(bg[k]) for k in keys)),
            })
    val_check["audit_gate_equivalence_checks"] = audit_checks
    val_check["audit_gate_equivalence_all"] = bool(
        all(c["match"] for c in audit_checks)
    )
    print(f"[validate] {json.dumps(val_check)}", flush=True)
    if not (
        val_check["pred_match_all"]
        and val_check["probs_allclose_1e-8"]
        and val_check["donor_pool_match_all_issued"]
        and val_check["audit_gate_equivalence_all"]
    ):
        raise RuntimeError(f"reproducibility validation failed: {val_check}")

    _STATE.clear()
    _STATE.update({
        "model": model,
        "donor_X": donor_X,
        "donor_y": donor_y,
        "val_X": val_X,
        "recs": val_recs,
        "donor_records": donor_records,
    })

    modes = {
        "consensus_A": "mode_A",
        "consensus_specificity_B": "mode_B",
    }
    mode_reports: dict[str, Any] = {}
    results_by_mode: dict[str, list[dict]] = {}
    for mode, key in modes.items():
        t0 = time.time()
        results_by_index: dict[int, dict] = {}
        ctx = mp.get_context("fork")
        with cf.ProcessPoolExecutor(
            max_workers=max(1, int(args.workers)), mp_context=ctx
        ) as pool:
            futs = [
                pool.submit(_run_case, (mode, ci)) for ci in range(200)
            ]
            done = 0
            for fut in cf.as_completed(futs):
                res = fut.result()
                results_by_index[res["case_index"]] = res
                done += 1
                if done % 20 == 0 or done == 200:
                    print(
                        f"[{mode}] {done}/200 elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
        wall = round(time.time() - t0, 2)
        results = [results_by_index[i] for i in sorted(results_by_index)]
        results_by_mode[mode] = results
        metrics = _summarize(results, 200)
        vs = _compare_to_baseline(results, base_results)
        mode_reports[key] = {
            "mode": mode,
            "metrics": metrics,
            "vs_baseline": vs,
            "wall_seconds": wall,
            "partial": bool(len(results) < 200),
            "n_cases_run": len(results),
        }
        with gzip.open(
            out_dir / f"cases_{mode}.json.gz", "wt", encoding="utf-8"
        ) as fh:
            json.dump(_json_safe(results), fh)
        print(
            f"[{mode}] wall={wall}s issued={metrics['issued_count']}/200 "
            f"L3+={metrics['L3plus_count']}/200="
            f"{metrics['L3plus_rate']} "
            f"transport={metrics['transport_among_issued_rate']} "
            f"spec={metrics['specificity_among_issued_rate']}",
            flush=True,
        )

    base_metrics = _summarize(base_results, 200)
    consensus_n_donors = sorted({
        int(r.get("consensus_n_donors"))
        for mode in results_by_mode.values() for r in mode
        if r.get("consensus_n_donors") is not None
    })
    consensus_n_records = sorted({
        int(r.get("consensus_n_records"))
        for mode in results_by_mode.values() for r in mode
        if r.get("consensus_n_records") is not None
    })
    report: dict[str, Any] = {
        "status": (
            "EXPLORATORY fold-9 beat-level mechanical selection diagnostic "
            "(selection on fold 9); NOT confirmatory; fold 10 untouched "
            "(folds 1-9 only)"
        ),
        "generated_at_unix": time.time(),
        "workers": int(args.workers),
        "window_T": T_BEAT,
        "model": {
            "name": "extra_trees_current12",
            "fit_seconds": round(fit_s, 2),
            "val_accuracy": val_acc,
        },
        "config_kept": {
            **{
                k: (list(v) if isinstance(v, tuple) else v)
                for k, v in CONFIG_KW.items()
            },
            "case_seed": f"{CASE_SEED}+ci",
            "target": "1-pred",
        },
        "candidate_pool": (
            "all working-success masks (both base working donors flip); "
            "lengths 4..24 from config; single interval (max_intervals=1); "
            "selected mask audited with unmodified parent gates"
        ),
        "consensus_donor_setup": {
            "rule": (
                "first >=4 correct target-class donors in nearest-first pool "
                "disjoint from held-out donor indices; extend until >=2 "
                "distinct ecg_ids"
            ),
            "n_donors_values": consensus_n_donors,
            "n_records_values": consensus_n_records,
        },
        "selection_modes": {
            "consensus_A": (
                "rank all working-success masks by consensus flip count; "
                "tie shorter then lexicographic; no gates/post-edit"
            ),
            "consensus_specificity_B": (
                "score = consensus flip count - 8.0 * random proxy flip rate; "
                "20 random same-length intervals on query, own excluded, "
                "RNG offset 50000, base 2 working donors both-flip; "
                "model calls only; tie shorter then lexicographic"
            ),
        },
        "reproducibility_validation": val_check,
        "beat_extraction": extraction,
        "baseline_metrics": base_metrics,
        **mode_reports,
        "total_seconds": round(time.time() - t_start, 2),
    }
    (out_dir / "report_mech_diag.json").write_text(
        json.dumps(_json_safe(report), indent=2)
    )
    (out_dir / "REPORT_MECH_DIAG.md").write_text(_render_markdown(report))
    print(f"[done] total={report['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
