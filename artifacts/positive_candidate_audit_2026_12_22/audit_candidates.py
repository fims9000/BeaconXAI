#!/usr/bin/env python3
"""Read-only audit of saved official-TRAIN development artifacts.

Produces candidate_audit.json and audit_tables.md under this directory.
Never imports aeon and never loads/requests any official TEST array.
All inputs are existing saved JSON/MD artifacts read strictly read-only.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / "artifacts"

INPUTS = {
    "next_clean_report": ART / "next_clean_candidate_2026_12_19/report.json",
    "next_clean_summary": ART / "next_clean_candidate_2026_12_19/summary.md",
    "next_clean_final_policy_report": ART / "next_clean_candidate_2026_12_19/final_policy_report.json",
    "replication_report": ART / "replication_candidate_2026_12_19/report.json",
    "replication_summary": ART / "replication_candidate_2026_12_19/summary.md",
    "fresh_report": ART / "fresh_dataset_search_2026_12_19/report.json",
    "fresh_summary": ART / "fresh_dataset_search_2026_12_19/summary.md",
    "spi_report": ART / "selective_policy_improvement_2026_12_20/report.json",
    "spi_old_sensitivity": ART / "selective_policy_improvement_2026_12_20/old_sensitivity_report.json",
    "spi_summary": ART / "selective_policy_improvement_2026_12_20/summary.md",
    "multidonor_report": ART / "multidonor_consensus_2026_12_20/report.json",
    "multidonor_summary": ART / "multidonor_consensus_2026_12_20/summary.md",
    "local_substrate_report": ART / "local_substrate_2026_12_20/report.json",
    "local_substrate_summary": ART / "local_substrate_2026_12_20/summary.md",
    "selective_calibration_report": ART / "selective_calibration_2026_12_19/report.json",
    "selective_calibration_summary": ART / "selective_calibration_2026_12_19/summary.md",
    "burned_tests": ART / "burned_tests.md",
    "weak_t720_report": ART / "weak_t720_exploration_2026_12_19/report.json",
    "weak_t720_summary": ART / "weak_t720_exploration_2026_12_19/summary.md",
}

FAMILY = {
    "proximal_phalanx_tw": "bone-age phalanx outline family (shares family with burned MPAG/PPAG and TRAIN-only PPOC/PhalangesOutlinesCorrect; own TEST unburned)",
    "distal_phalanx_outline_age_group": "bone-age phalanx outline family (shares family with burned MPAG/PPAG and TRAIN-only PPOC/PhalangesOutlinesCorrect; own TEST unburned)",
    "middle_phalanx_outline_correct": "bone-age phalanx outline family (shares family with burned MPAG/PPAG and TRAIN-only PPOC/PhalangesOutlinesCorrect; own TEST unburned)",
    "distal_phalanx_outline_correct": "bone-age phalanx outline family (shares family with burned MPAG/PPAG and TRAIN-only PPOC/PhalangesOutlinesCorrect; own TEST unburned)",
    "middle_phalanx_outline_age_group": "bone-age phalanx outline family; burned positive confirmatory TEST 2026-12-19",
    "semg_hand_subject_ch2": "EMG family (shares family with SemgHandMovementCh2, used on official TRAIN only per burned_tests.md; own TEST unburned)",
    "computers": "UCR device/sensor T=720 family with burned ElectricDevices/LargeKitchenAppliances/ScreenType/RefrigerationDevices; burned TEST 2026-12-21",
    "refrigeration_devices": "UCR device/sensor T=720 family (shares family with burned ElectricDevices, burned LargeKitchenAppliances, unburned ScreenType, burned Computers); own TEST unburned",
    "screen_type": "UCR device/sensor T=720 family (shares family with burned ElectricDevices, burned LargeKitchenAppliances, unburned RefrigerationDevices, burned Computers); own TEST unburned",
    "electric_devices": "UCR device family; burned confirmatory TEST 2026-12-19",
    "large_kitchen_appliances": "UCR device family; burned confirmatory TEST 2026-12-19",
    "wafer": "semiconductor process monitoring; burned confirmatory TEST 2026-12-19",
    "synthetic_control": "synthetic 6-class T=60; burned clean TEST 2026-12-19 (failed criterion 2)",
    "electric_device_detection": "device-named UCR binary T=256 dataset; distinct from burned ElectricDevices (different dataset/split), no documented split overlap; own TEST unburned",
    "star_light_curves": "UCR astronomy light curves (distinct family); own TEST unburned",
    "yoga": "UCR image-outline family (distinct dataset); own TEST unburned",
    "earthquakes": "UCR seismic/sensor family (distinct); own TEST unburned",
    "chlorine_concentration": "UCR simulated chemical sensor family (distinct); own TEST unburned",
    "share_price_increase": "UCR financial time series (distinct); own TEST unburned",
    "blink": "4-channel EEG family (distinct); own TEST unburned",
    "mixed_shapes": "UCR image family (distinct; not available in aeon 1.5 download list; not screened); own TEST unburned per metadata check",
}

AEON_NAME = {
    "proximal_phalanx_tw": "ProximalPhalanxTW",
    "distal_phalanx_outline_age_group": "DistalPhalanxOutlineAgeGroup",
    "middle_phalanx_outline_correct": "MiddlePhalanxOutlineCorrect",
    "distal_phalanx_outline_correct": "DistalPhalanxOutlineCorrect",
    "middle_phalanx_outline_age_group": "MiddlePhalanxOutlineAgeGroup",
    "semg_hand_subject_ch2": "SemgHandSubjectCh2",
    "computers": "Computers",
    "refrigeration_devices": "RefrigerationDevices",
    "screen_type": "ScreenType",
    "electric_devices": "ElectricDevices",
    "large_kitchen_appliances": "LargeKitchenAppliances",
    "wafer": "Wafer",
    "synthetic_control": "SyntheticControl",
    "electric_device_detection": "ElectricDeviceDetection",
    "star_light_curves": "StarLightCurves",
    "yoga": "Yoga",
    "earthquakes": "Earthquakes",
    "chlorine_concentration": "ChlorineConcentration",
    "share_price_increase": "SharePriceIncrease",
    "blink": "Blink",
    "mixed_shapes": "MixedShapes",
}
NAME_TO_KEY = {v.lower(): k for k, v in AEON_NAME.items()}
NAME_TO_KEY.update({k: k for k in AEON_NAME})
NAME_TO_KEY.update({
    "proximal_phalanx_outline_age_group": "proximal_phalanx_outline_age_group",
})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jload(path: Path) -> Any:
    return json.loads(path.read_text())


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"low": max(0.0, center - half), "high": min(1.0, center + half)}


def compact_metric(m: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(m, dict):
        return None
    keys = [
        "selected", "coverage", "L3_hits", "L3_precision", "L3_wilson_95",
        "L4_hits", "L4_precision", "L4_wilson_95", "pass_L3", "pass_L4",
        "unissued_selected", "n_seeds_prec_ge_0.80", "per_seed_precision_mean",
        "hits_by_true_class", "selected_by_true_class", "topup_added",
        "threshold_selected_count", "topup_used",
    ]
    out = {k: m.get(k) for k in keys if k in m}
    # Alternate Wilson naming in selective_calibration
    if "precision_wilson_95" in m:
        out["precision_wilson_95"] = m["precision_wilson_95"]
    if "hits" in m and "L3_hits" not in out:
        out["hits"] = m["hits"]
        out["k"] = m.get("k")
    return out


def extract_policy(report: dict[str, Any], block: str, mode: str, score: str, policy: str):
    try:
        pm = report["results"][block][mode][score]["policy_metrics"][policy]
    except KeyError:
        return None
    return compact_metric(pm)


def load_blocks():
    spi = jload(INPUTS["spi_report"])
    blocks = {}
    for bk, meta in spi["blocks"].items():
        entry = {
            "block_key": bk,
            "dataset": meta["dataset"],
            "aeon_name": meta["aeon_name"],
            "model": meta["model"],
            "config_name": meta["config_name"],
            "source": meta.get("source"),
            "feature_file": meta.get("feature_file"),
            "n_pairs": meta.get("n_pairs"),
            "n_unique_train_windows": meta.get("n_unique_train_windows"),
            "issued_count": meta.get("issued_count"),
            "issued_rate": meta.get("issued_rate"),
            "L3_count": meta.get("L3_count"),
            "L3_rate": meta.get("L3_rate"),
            "L4_count": meta.get("L4_count"),
            "L4_rate": meta.get("L4_rate"),
            "L5_count": meta.get("L5_count"),
            "L5_rate": meta.get("L5_rate"),
            "T": meta.get("T"),
            "C": meta.get("C"),
            "n_train_official": meta.get("n_train_official"),
            "eligible_L3_rate_ge_0.30": meta.get("eligible_L3_rate_ge_0.30"),
            "feasible_L3_count_ge_12": meta.get("feasible_L3_count_ge_12"),
            "per_seed": meta.get("per_seed"),
            "crossfit": {},
        }
        for mode in ("loso", "window_grouped"):
            entry["crossfit"][mode] = {}
            for score, policies in (
                ("SC12_C0.03", ("top25_pooled", "top25_seed", "iso_tau05_topup", "iso_tau05_raw", "empq25_topup")),
                ("SC6_rankavg", ("top25_pooled", "top25_seed", "empq25_topup", "iso_tau05_topup")),
                ("SC4_C0.03", ("top25_pooled", "top25_seed", "empq25_topup")),
                ("W", ("top25_pooled", "top25_seed")),
            ):
                m = {}
                for pol in policies:
                    mm = extract_policy(spi, bk, mode, score, pol)
                    if mm is not None:
                        m[pol] = mm
                if m:
                    entry["crossfit"][mode][score] = m
            try:
                rr = spi["results"][bk][mode]["SC12_C0.03"]["ranking_raw"]
                entry["crossfit"][mode]["ranking_SC12_raw"] = {
                    k: rr.get(k) for k in ("auc_among_issued_L3", "ap_among_issued_L3", "auc_among_issued_L4", "ap_among_issued_L4")
                }
            except KeyError:
                pass
            try:
                rr = spi["results"][bk][mode]["SC6_rankavg"]["ranking_raw"]
                entry["crossfit"][mode]["ranking_SC6_raw"] = {
                    k: rr.get(k) for k in ("auc_among_issued_L3", "ap_among_issued_L3", "auc_among_issued_L4", "ap_among_issued_L4")
                }
            except KeyError:
                pass
        # Which policies pass L3 gate (>=80% precision, >=25% coverage) in BOTH modes
        pass_both = []
        for score, policies in (
            ("SC12_C0.03", ("iso_tau05_topup", "top25_pooled", "top25_seed", "empq25_topup")),
            ("SC6_rankavg", ("top25_pooled", "top25_seed", "empq25_topup")),
            ("SC4_C0.03", ("empq25_topup", "top25_pooled", "top25_seed")),
            ("W", ("top25_pooled", "top25_seed")),
        ):
            for pol in policies:
                a = entry["crossfit"]["loso"].get(score, {}).get(pol)
                b = entry["crossfit"]["window_grouped"].get(score, {}).get(pol)
                if a and b and a.get("pass_L3") and b.get("pass_L3"):
                    pass_both.append(f"{score}/{pol}")
        entry["policies_pass_L3_both_modes"] = pass_both
        blocks[bk] = entry
    return blocks, spi


def extract_burned():
    burned_md = INPUTS["burned_tests"].read_text()
    rows = []
    for line in burned_md.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6 or cells[0] in ("Dataset", "---") or set(cells[0]) <= set("-: "):
            continue
        rows.append({
            "dataset": cells[0],
            "date_opened": cells[1],
            "purpose": cells[2],
            "protocol": cells[3],
            "report": cells[4],
            "status": cells[5],
        })
    table_names = {r["dataset"] for r in rows}
    # scan every report JSON with official_test_arrays_read true
    scan = []
    for p in sorted(ART.glob("**/report*.json")):
        try:
            d = jload(p)
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        if d.get("official_test_arrays_read") is True:
            names = set()

            def walk(o, dep=0):
                if dep > 6:
                    return
                if isinstance(o, dict):
                    for k, v in o.items():
                        if k in ("dataset", "aeon_name") and isinstance(v, str):
                            names.add(v)
                        elif isinstance(v, (dict, list)):
                            walk(v, dep + 1)
                elif isinstance(o, list):
                    for it in o[:80]:
                        if isinstance(it, (dict, list)):
                            walk(it, dep + 1)

            walk(d)
            scan.append({
                "path": str(p.relative_to(ROOT)),
                "datasets_found": sorted(names),
            })
    # explicit earlier-series datasets (from burned_tests.md note + their reports)
    earlier = {
        "ECG5000": "beacon_cd_2026_12_18/report.json (official_test_arrays_read true via frozen_splits/report scan)",
        "SelfRegulationSCP1": "beacon_cd_2026_12_18",
        "SelfRegulationSCP2": "beacon_cd_2026_12_18",
        "FingerMovements": "beacon_cd_2026_12_18",
        "Plane": "class_description_study_v3_test_2026_12_18",
        "LSST": "class_description_study_v3_test_2026_12_18",
        "ArticularyWordRecognition": "class_description_study_v3_test_2026_12_18",
        "Handwriting": "class_description_study_v3_test_2026_12_18",
    }
    # scan includes beacon_cd? it has flag None in report.json, so add from note
    burned_names = set(table_names) | set(earlier)
    for s in scan:
        for nm in s["datasets_found"]:
            # normalize known aliases (lowercase/snake -> map)
            key = NAME_TO_KEY.get(nm.lower()) or NAME_TO_KEY.get(nm)
            if key and key != "proximal_phalanx_outline_age_group":
                burned_names.add(AEON_NAME[key])
            elif nm in earlier:
                burned_names.add(nm)
    return {
        "table_rows": rows,
        "table_names": sorted(table_names),
        "earlier_series": earlier,
        "reports_with_official_test_arrays_read_true": scan,
        "burned_names_effective": sorted(burned_names),
    }


def extract_next_clean():
    d = jload(INPUTS["next_clean_report"])
    out = {}
    for bk, b in d["blocks"].items():
        cf = b.get("crossfit", {}).get("SC_core", {}).get("L3", {})
        cfw = b.get("crossfit_window_grouped", {}).get("SC_core", {}).get("L3", {})
        out[bk] = {
            "block_key": bk,
            "dataset": b["dataset"],
            "aeon_name": b["aeon_name"],
            "model": b["model"],
            "config_name": b["config_name"],
            "issued": b["issued_count"],
            "L3": b["L3_count"],
            "L3_rate": b["L3_rate"],
            "L4": b["L4_count"],
            "L4_rate": b["L4_rate"],
            "L5": b["L5_count"],
            "L5_rate": b["L5_rate"],
            "val_accuracy": b["model_accuracy"]["val_accuracy_mean"],
            "donor_accuracy": b["model_accuracy"]["donor_accuracy_mean"],
            "n_unique_windows": b.get("n_unique_train_windows"),
            "w_thresholds_L3": {
                tau: {k: b["w_thresholds"]["L3"][tau].get(k) for k in ("selected", "coverage", "hits", "precision")}
                for tau in b["w_thresholds"]["L3"]
            },
            "simple_scores_top25_L3": {
                s: {k: b["simple_scores"][s]["L3"].get("top25_pooled", {}).get(k) for k in ("hits", "k", "precision")}
                for s in b["simple_scores"]
            },
            "next_clean_crossfit_LOSO_SCcore_L3": {
                "top25_seed_stratified": compact_metric(cf.get("top25_seed_stratified")),
                "top25_pooled": compact_metric(cf.get("top25_pooled")),
                "threshold_0.5": compact_metric(cf.get("thresholds_probability", {}).get("0.5")),
                "nested_coverage_policy": compact_metric(cf.get("nested_coverage_policy")),
            },
            "next_clean_crossfit_WG_SCcore_L3": {
                "top25_seed_stratified": compact_metric(cfw.get("top25_seed_stratified")),
                "top25_pooled": compact_metric(cfw.get("top25_pooled")),
                "threshold_0.5": compact_metric(cfw.get("thresholds_probability", {}).get("0.5")),
            },
        }
    return {"n_blocks": d["n_blocks"], "official_test_arrays_read": d["official_test_arrays_read"], "blocks": out}


def extract_replication():
    d = jload(INPUTS["replication_report"])
    out = {}
    for b in d["blocks"]:
        bk = b["block_key"]
        fr = b["fixed_recipe"]
        out[bk] = {
            "block_key": bk,
            "dataset": b["dataset"],
            "aeon_name": b["aeon_name"],
            "model": b["model"],
            "config_name": b["config_name"],
            "issued": b["issued_count"],
            "L3": b["L3_count"],
            "L3_rate": b["L3_rate"],
            "L4": b["L4_count"],
            "L4_rate": b["L4_rate"],
            "L5": b["L5_count"],
            "L5_rate": b["L5_rate"],
            "n_unique_windows": b.get("n_unique_train_windows"),
            "feature_file": b.get("feature_file"),
            "feature_file_sha256": b.get("feature_file_sha256"),
            "val_accuracy": b["model_accuracy"]["val_accuracy_mean"],
            "donor_accuracy": b["model_accuracy"]["donor_accuracy_mean"],
            "fixed_recipe_LOSO": {
                "iso_tau05_topup": compact_metric(fr["loso"]["isotonic_threshold_0.5_topup"]),
                "iso_tau05_raw": compact_metric(fr["loso"]["isotonic_threshold_0.5_raw"]),
                "top25_seed_stratified_raw": compact_metric(fr["loso"].get("top25_seed_stratified")),
                "top25_seed_stratified_iso": compact_metric(fr["loso"].get("isotonic_top25_seed_stratified")),
            },
            "fixed_recipe_WG": {
                "iso_tau05_topup": compact_metric(fr["window_grouped"]["isotonic_threshold_0.5_topup"]),
                "iso_tau05_raw": compact_metric(fr["window_grouped"]["isotonic_threshold_0.5_raw"]),
                "top25_seed_stratified_raw": compact_metric(fr["window_grouped"].get("top25_seed_stratified")),
                "top25_seed_stratified_iso": compact_metric(fr["window_grouped"].get("isotonic_top25_seed_stratified")),
            },
            "gate": b.get("gate"),
        }
    return {
        "official_test_arrays_read": d["official_test_arrays_read"],
        "fixed_recipe": d["fixed_recipe"],
        "blocks": out,
    }


def extract_fresh():
    d = jload(INPUTS["fresh_report"])

    def summarize_run(run):
        s = run["summary"]
        sel = s.get("selective_L3plus", {})
        sel4 = s.get("selective_L4plus", {})
        out = {
            "dataset": run.get("dataset"),
            "aeon_name": run.get("aeon_name"),
            "model": run.get("model"),
            "config_name": run.get("config_name"),
            "seeds": run.get("seeds"),
            "n_pairs": s.get("n_pairs"),
            "issued_count": s.get("issued_count"),
            "issued_rate": s.get("issued_rate"),
            "L3_count": s.get("valid_portable_L3plus_count"),
            "L3_rate": s.get("valid_portable_L3plus_rate"),
            "L4_count": s.get("strong_except_delay_count"),
            "L4_rate": s.get("strong_except_delay_rate"),
            "L5_count": s.get("strong_with_delay_count"),
            "L5_rate": s.get("strong_with_delay_rate"),
            "val_accuracy": (s.get("model_accuracy") or {}).get("val_accuracy_mean"),
            "donor_accuracy": (s.get("model_accuracy") or {}).get("donor_accuracy_mean"),
            "mean_model_calls": s.get("mean_model_calls"),
            "mean_seconds_per_card": s.get("mean_seconds_per_card"),
            "selective_L3_thresholds": {
                t: {k: v.get(k) for k in ("selected", "coverage", "precision")}
                for t, v in (sel.get("thresholds") or {}).items()
            },
            "selective_L3_top25": sel.get("top25_coverage"),
            "seed_stratified_top25": s.get("seed_stratified_top25"),
            "selective_L4_thresholds": {
                t: {k: v.get(k) for k in ("selected", "coverage", "precision")}
                for t, v in (sel4.get("thresholds") or {}).items()
            },
            "selective_L4_top25": sel4.get("top25_coverage"),
            "per_class": s.get("per_class"),
            "per_seed": run.get("per_seed"),
        }
        return out

    screens = {}
    for ds, dv in d.get("screens", {}).items():
        runs = {}
        for rk, rv in dv.get("runs", {}).items():
            runs[rk] = summarize_run(rv)
        screens[ds] = {
            "aeon_name": dv.get("aeon_name"),
            "T": dv.get("T"),
            "C": dv.get("C"),
            "n_train_official": dv.get("n_train_official"),
            "classes": dv.get("classes"),
            "class_counts_train": dv.get("class_counts_train"),
            "runs": runs,
        }
    confirmations = {}
    for ds, dv in d.get("confirmations", {}).items():
        runs = {}
        for rk, rv in dv.get("runs", {}).items():
            runs[rk] = summarize_run(rv)
        confirmations[ds] = {
            "aeon_name": dv.get("aeon_name"),
            "T": dv.get("T"),
            "C": dv.get("C"),
            "n_train_official": dv.get("n_train_official"),
            "classes": dv.get("classes"),
            "class_counts_train": dv.get("class_counts_train"),
            "runs": runs,
        }
    return {
        "official_test_arrays_read": d.get("official_test_arrays_read"),
        "candidate_metadata": d.get("candidate_metadata"),
        "screens": screens,
        "confirmations": confirmations,
        "search_summary": d.get("search_summary"),
    }


def extract_local_substrate():
    d = jload(INPUTS["local_substrate_report"])
    out = {}
    for ds, dv in d.get("datasets", {}).items():
        runs = {}
        for rk, rv in dv.get("runs", {}).items():
            s = rv.get("summary", {})
            runs[rk] = {
                "dataset": rv.get("dataset"),
                "aeon_name": rv.get("aeon_name"),
                "model": rv.get("model"),
                "config_name": rv.get("config_name"),
                "candidate_selection": rv.get("candidate_selection"),
                "target_selection": rv.get("target_selection"),
                "seeds": rv.get("seeds"),
                "n_seeds": len(rv.get("seeds") or []),
                "n_pairs": rv.get("n_pairs"),
                "n_unique_train_windows": rv.get("n_unique_train_windows"),
                "issued_count": s.get("issued_count"),
                "issued_rate": s.get("issued_rate"),
                "L3_count": s.get("valid_portable_L3plus_count"),
                "L3_rate": s.get("valid_portable_L3plus_rate"),
                "L4_count": s.get("strong_except_delay_count"),
                "L4_rate": s.get("strong_except_delay_rate"),
                "L5_count": s.get("strong_with_delay_count"),
                "L5_rate": s.get("strong_with_delay_rate"),
                "selective_L3_thresholds": {
                    t: {k: v.get(k) for k in ("selected", "coverage", "precision")}
                    for t, v in ((s.get("selective_L3plus") or {}).get("thresholds") or {}).items()
                },
                "selective_L3_top25": (s.get("selective_L3plus") or {}).get("top25_coverage"),
                "selective_L4_top25": (s.get("selective_L4plus") or {}).get("top25_coverage"),
                "crossfit_selective": s.get("crossfit_selective"),
                "model_accuracy": s.get("model_accuracy"),
                "mean_model_calls": s.get("mean_model_calls"),
                "mean_seconds_per_card": s.get("mean_seconds_per_card"),
                "failure_reason_counts": s.get("failure_reason_counts"),
            }
        out[ds] = {
            "aeon_name": dv.get("aeon_name"),
            "T": dv.get("T"),
            "C": dv.get("C"),
            "n_train_official": dv.get("n_train_official"),
            "classes": dv.get("classes"),
            "runs": runs,
        }
    return {
        "official_test_arrays_read": d.get("official_test_arrays_read"),
        "datasets": out,
    }


def extract_old():
    d = jload(INPUTS["selective_calibration_report"])
    old_sens = jload(INPUTS["spi_old_sensitivity"])
    block_out = {}
    for bk in d["block_keys"]:
        parts = bk.split("__")
        dataset = parts[0]
        model = parts[1] if len(parts) > 1 else None
        config = "__".join(parts[2:]) if len(parts) > 2 else None
        loso = d["loso"]["blocks"][bk]["L3"]
        wl = d["baseline_W"]["blocks"][bk]["L3"]["W"]
        pt = d.get("pretransport_loso", {}).get("blocks", {}).get(bk, {}).get("L3", {})
        entry = {
            "block_key": bk,
            "dataset": dataset,
            "aeon_name": AEON_NAME.get(dataset, dataset),
            "model": model,
            "config_name": config,
            "leakage_marked": True,
            "leakage_reason": "old selective_calibration blocks lack target_selection/candidate_selection and use explain_best_target default whose ranking includes verification_level (transport); legacy candidate selection",
            "L3_count": loso.get("SC-core", {}).get("label_count"),
            "L4_count": d["loso"]["blocks"][bk]["L4"].get("SC-core", {}).get("label_count"),
            "issued_count": loso.get("SC-core", {}).get("issued_count"),
            "loso_SCcore_L3": {
                "top25_seed_stratified": compact_metric(loso.get("SC-core", {}).get("top25_seed_stratified")),
                "top25_pooled_raw_oof": compact_metric(loso.get("SC-core", {}).get("top25_pooled_raw_oof")),
                "nested_coverage_policy": compact_metric(loso.get("SC-core", {}).get("nested_coverage_policy")),
                "thresholds_probability": {
                    t: compact_metric(v) for t, v in (loso.get("SC-core", {}).get("thresholds_probability") or {}).items()
                },
            },
            "loso_W_baseline_L3": {
                "top25_seed_stratified": compact_metric(wl.get("top25_seed_stratified")),
                "top25_pooled_raw_oof": compact_metric(wl.get("top25_pooled_raw_oof")),
            },
            "loso_SCcore_L3_pretransport_working_target_sensitivity": {
                "top25_seed_stratified": compact_metric((pt.get("SC-core") or {}).get("top25_seed_stratified")),
                "top25_pooled_raw_oof": compact_metric((pt.get("SC-core") or {}).get("top25_pooled_raw_oof")),
            } if pt else None,
        }
        block_out[bk] = entry
    sensitivity = {}
    for view in ("main_leaky", "pretransport"):
        sensitivity[view] = {}
        for bk, b in old_sens["views"][view].items():
            e = {
                "dataset": b.get("dataset"),
                "model": b.get("model"),
                "config_name": b.get("config_name"),
                "L3_count": b.get("L3_count"),
                "L4_count": b.get("L4_count"),
                "issued_count": b.get("issued_count"),
                "modes": {},
            }
            for mode in ("loso", "window_grouped"):
                mr = b.get(mode, {})
                mm = {}
                for score in ("SC12_C0.03", "SC6_rankavg", "SC4_C0.03", "W"):
                    if score in mr:
                        mm[score] = {
                            pol: compact_metric(mr[score]["policy_metrics"].get(pol))
                            for pol in ("top25_pooled", "top25_seed", "iso_tau05_topup", "empq25_topup")
                            if pol in mr[score].get("policy_metrics", {})
                        }
                e["modes"][mode] = mm
            sensitivity[view][bk] = e
    return {
        "official_test_arrays_read": d.get("official_test_arrays_read"),
        "warning": old_sens.get("warning"),
        "blocks": block_out,
        "sensitivity": sensitivity,
    }


def extract_multidonor():
    d = jload(INPUTS["multidonor_report"])
    out = {}
    for combo, methods in d.get("summary", {}).items():
        entry = {}
        for m, v in methods.items():
            sel_suite = v.get("selective_suite", {})
            sc6 = sel_suite.get("SC6_rankavg", {})
            w = sel_suite.get("W", {})
            entry[m] = {
                "n_pairs": v.get("n_pairs"),
                "issued_count": v.get("issued_count"),
                "issued_rate": v.get("issued_rate"),
                "L3plus_count": v.get("L3plus_count"),
                "L3plus_rate": v.get("L3plus_rate"),
                "L4plus_count": v.get("L4plus_count"),
                "L4plus_rate": v.get("L4plus_rate"),
                "L5plus_count": v.get("L5plus_count"),
                "L5plus_rate": v.get("L5plus_rate"),
                "donor_insufficient_count": v.get("donor_insufficient_count"),
                "budget_skipped_total": v.get("budget_skipped_total"),
                "SC6_top25_pooled_L3": {
                    mode: compact_metric((sc6.get(mode) or {}).get("top25_pooled"))
                    for mode in ("loso", "wg")
                },
                "W_top25_pooled_L3": compact_metric((w or {}).get("top25_pooled")),
            }
        out[combo] = entry
    return {
        "official_test_arrays_read": d.get("official_test_arrays_read"),
        "target_selection": d.get("target_selection"),
        "candidate_selection": d.get("candidate_selection"),
        "experiments": d.get("experiments"),
        "summary": out,
        "pooled_summary": {
            k: {kk: v.get(kk) for kk in ("n_pairs", "issued_count", "L3plus_count", "L3plus_rate", "L4plus_count", "L4plus_rate", "L5plus_count", "L5plus_rate")}
            for k, v in d.get("pooled_summary", {}).items()
        },
    }


def best_block(runs, metric="L3_count"):
    return max(runs.items(), key=lambda kv: (kv[1].get(metric) or 0, kv[1].get("L4_count") or 0))[0]


def main():
    inputs_sha = {k: {"path": str(p.relative_to(ROOT)), "sha256": sha256(p)} for k, p in INPUTS.items() if p.exists()}
    burned = extract_burned()
    next_clean = extract_next_clean()
    replication = extract_replication()
    fresh = extract_fresh()
    local = extract_local_substrate()
    old = extract_old()
    multidonor = extract_multidonor()
    blocks, spi = load_blocks()

    burned_names = set(burned["burned_names_effective"])
    # canonical dataset inventory from the 7 audited sources
    all_keys = set()
    all_keys.update(b["dataset"] for b in next_clean["blocks"].values())
    all_keys.update(b["dataset"] for b in replication["blocks"].values())
    all_keys.update(s["aeon_name"] and NAME_TO_KEY.get(s["aeon_name"].lower(), s["aeon_name"].lower()) or ds for ds, s in fresh["screens"].items())
    all_keys.update(s["aeon_name"] and NAME_TO_KEY.get(s["aeon_name"].lower(), s["aeon_name"].lower()) or ds for ds, s in fresh["confirmations"].items())
    all_keys.update(b["dataset"] for b in blocks.values())
    all_keys.update(local["datasets"].keys())
    all_keys.update(b["dataset"] for b in old["blocks"].values())

    unburned = {}
    for key in sorted(all_keys):
        aeon = AEON_NAME.get(key, key)
        is_burned = aeon in burned_names or key in burned_names
        # find official_test_arrays_read true reports mentioning name/key
        mentions = []
        for s in burned["reports_with_official_test_arrays_read_true"]:
            found = {x for x in s["datasets_found"] if x.lower() in (aeon.lower(), key)}
            if found:
                mentions.append(s["path"])
        # also check earlier list
        if aeon in burned["earlier_series"]:
            mentions.append(burned["earlier_series"][aeon])
        unburned[key] = {
            "dataset_key": key,
            "aeon_name": aeon,
            "unburned": not is_burned,
            "burned_in_registry": is_burned,
            "official_test_arrays_read_true_report_mentions": sorted(set(mentions)),
            "family_overlap": FAMILY.get(key, "not separately documented"),
            "sources_present": sorted({
                "next_clean" for b in next_clean["blocks"].values() if b["dataset"] == key
            } | {
                "replication_candidate" for b in replication["blocks"].values() if b["dataset"] == key
            } | {
                "fresh_dataset_search" for ds, s in fresh["screens"].items() if (s.get("aeon_name") or "").lower() == aeon.lower() or ds == key
            } | {
                "selective_policy_improvement" for b in blocks.values() if b["dataset"] == key
            } | {
                "selective_calibration_old_leaky" for b in old["blocks"].values() if b["dataset"] == key
            } | {
                "local_substrate" for ds in local["datasets"] if ds == key
            } | {
                "multidonor_consensus" for combo in multidonor["summary"] if combo.split("::")[0] == key
            }),
        }

    # attach source cross-checks to clean blocks
    next_by_key = {b["block_key"]: b for b in next_clean["blocks"].values()}
    rep_by_key = {b["block_key"]: b for b in replication["blocks"].values()}
    for bk, b in blocks.items():
        if b["block_key"] in next_by_key:
            b["next_clean_report_crosscheck"] = next_by_key[bk]
        if b["block_key"] in rep_by_key:
            b["replication_report_crosscheck"] = rep_by_key[bk]

    # candidate summary per dataset
    summary = []
    for key in sorted(all_keys):
        aeon = AEON_NAME.get(key, key)
        ds_blocks = {bk: b for bk, b in blocks.items() if b["dataset"] == key}
        if ds_blocks:
            # choose best block: prefer policies passing both modes + highest L3 count
            def block_rank(kv):
                bk, b = kv
                pass_both = len(b["policies_pass_L3_both_modes"])
                return (pass_both > 0, pass_both, b["L3_count"] or 0, b["L4_count"] or 0)

            best_bk, best = max(ds_blocks.items(), key=block_rank)
            summary.append({
                "dataset": key,
                "aeon_name": aeon,
                "unburned": unburned.get(key, {}).get("unburned"),
                "family_overlap": FAMILY.get(key),
                "best_block": best_bk,
                "best_model": best["model"],
                "best_config": best["config_name"],
                "n_blocks_clean": len(ds_blocks),
                "best_L3_count": best["L3_count"],
                "best_L3_rate": best["L3_rate"],
                "best_L4_count": best["L4_count"],
                "best_L4_rate": best["L4_rate"],
                "best_L5_count": best["L5_count"],
                "best_issued": best["issued_count"],
                "best_policies_pass_L3_both_modes": best["policies_pass_L3_both_modes"],
                "blocks_with_any_policy_pass_both_L3": sorted(
                    bk for bk, b in ds_blocks.items() if b["policies_pass_L3_both_modes"]
                ),
                "best_block_crossfit": {
                    mode: {
                        score: {
                            pol: (m.get("L3_hits"), m.get("selected"), m.get("coverage"), m.get("L3_precision"))
                            for pol, m in pols.items()
                        }
                        for score, pols in d.get(score, {}).items()
                    } if False else None
                    for mode, d in best["crossfit"].items()
                },
            })
        elif key in local["datasets"]:
            runs = local["datasets"][key]["runs"]
            rk = best_block(runs, "L3_count")
            r = runs[rk]
            summary.append({
                "dataset": key,
                "aeon_name": aeon,
                "unburned": unburned.get(key, {}).get("unburned"),
                "family_overlap": FAMILY.get(key),
                "best_block": rk,
                "best_model": r["model"],
                "best_config": r["config_name"],
                "n_blocks_clean": 0,
                "best_L3_count": r["L3_count"],
                "best_L3_rate": r["L3_rate"],
                "best_L4_count": r["L4_count"],
                "best_L4_rate": r["L4_rate"],
                "best_L5_count": r["L5_count"],
                "best_issued": r["issued_count"],
                "best_policies_pass_L3_both_modes": [],
                "note": "clean working-selection rerun in local_substrate (5-seed if available; ScreenType only 1-seed screen); no clean 5-seed cross-fit gate pass",
            })

    report = {
        "audit_meta": {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "scope": "read-only audit of saved official-TRAIN development artifacts; official TEST never loaded/requested; no aeon import",
            "official_test_arrays_read": False,
            "inputs_sha256": inputs_sha,
        },
        "burned": burned,
        "unburned_check": unburned,
        "clean_42_blocks": blocks,
        "next_clean": next_clean,
        "replication_candidate": replication,
        "fresh_dataset_search": fresh,
        "local_substrate": local,
        "old_leaky_blocks": old,
        "multidonor_consensus": multidonor,
        "candidate_summary": summary,
    }
    out_json = HERE / "candidate_audit.json"
    out_json.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {out_json} ({out_json.stat().st_size} bytes)")

    # ---- compact markdown tables ----
    lines = []
    lines.append("# Audit tables (generated from saved JSON; no TEST access)\n")
    lines.append("All values read from saved official-TRAIN-only artifacts. `SC12` = 12-feature SC-core L2 logistic C=0.03; `iso` = inner-OOF isotonic threshold 0.50 + top-up to ceil(0.25*n)=15; `top25p` = pooled top-15 by cross-fitted score; `top25s` = seed-stratified top-3/seed; `SC6rk` = SC6 equal-weight training-ECDF rank average; `SC4` = 4-feature logistic; `W` = working-gate proxy (partly circular). Cells `hits/selected(cox,prec)`; `PASS` in JSON when precision>=0.80 and coverage>=0.25.\n")
    lines.append("## Unburned status\n")
    lines.append("| dataset key | aeon name | unburned | burned registry | family overlap | sources |")
    lines.append("|---|---|---:|---|---|---|")
    for key in sorted(unburned):
        u = unburned[key]
        lines.append(f"| {key} | {u['aeon_name']} | {u['unburned']} | {u['burned_in_registry']} | {u['family_overlap']} | {', '.join(u['sources_present'])} |")
    lines.append("\n## Clean 42-block cross-fit table (all blocks; source: selective_policy_improvement)\n")
    lines.append("| block | L3 | L4 | L5 | iss | SC12 iso LOSO | SC12 iso WG | SC12 t25p L/W | SC12 t25s L/W | SC6 t25p L/W | SC6 t25s L/W | SC4 empq L/W | W t25p L/W | both-mode L3 pass policies |")
    lines.append("|---|---:|---:|---:|---:|---|---|---|---|---|---|---|---|---|")

    def cell(blocks_, bk, mode, score, pol):
        m = blocks_[bk]["crossfit"].get(mode, {}).get(score, {}).get(pol)
        if not m or not m.get("selected"):
            return "0/0"
        return f"{m.get('L3_hits')}/{m.get('selected')}({m.get('coverage'):.2f},{m.get('L3_precision') or 0:.2f})"

    for bk in sorted(blocks, key=lambda k: (blocks[k]["dataset"], blocks[k]["model"], blocks[k]["config_name"])):
        b = blocks[bk]
        lines.append(
            f"| {b['dataset']} / {b['model']} / {b['config_name']} | {b['L3_count']} | {b['L4_count']} | {b['L5_count']} | {b['issued_count']} | "
            f"{cell(blocks,bk,'loso','SC12_C0.03','iso_tau05_topup')} | {cell(blocks,bk,'window_grouped','SC12_C0.03','iso_tau05_topup')} | "
            f"{cell(blocks,bk,'loso','SC12_C0.03','top25_pooled')} / {cell(blocks,bk,'window_grouped','SC12_C0.03','top25_pooled')} | "
            f"{cell(blocks,bk,'loso','SC12_C0.03','top25_seed')} / {cell(blocks,bk,'window_grouped','SC12_C0.03','top25_seed')} | "
            f"{cell(blocks,bk,'loso','SC6_rankavg','top25_pooled')} / {cell(blocks,bk,'window_grouped','SC6_rankavg','top25_pooled')} | "
            f"{cell(blocks,bk,'loso','SC6_rankavg','top25_seed')} / {cell(blocks,bk,'window_grouped','SC6_rankavg','top25_seed')} | "
            f"{cell(blocks,bk,'loso','SC4_C0.03','empq25_topup')} / {cell(blocks,bk,'window_grouped','SC4_C0.03','empq25_topup')} | "
            f"{cell(blocks,bk,'loso','W','top25_pooled')} / {cell(blocks,bk,'window_grouped','W','top25_pooled')} | "
            f"{', '.join(b['policies_pass_L3_both_modes']) or '-'} |"
        )
    lines.append("\n## Fresh dataset search confirmations (5 seeds; no cross-fit SC policy in report)\n")
    lines.append("| dataset | model | config | n | issued | L3 | L4 | L5 | W1 prec@cov | top25 W L3 | seed-strat top25 L3 |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
    for ds, dv in fresh["confirmations"].items():
        for rk, r in dv["runs"].items():
            w1 = (r["selective_L3_thresholds"] or {}).get("1.0") or {}
            top = r["selective_L3_top25"] or {}
            ss = r["seed_stratified_top25"] or {}
            lines.append(
                f"| {ds} | {r['model']} | {r['config_name']} | {r['n_pairs']} | {r['issued_count']} | {r['L3_count']} ({r['L3_rate']:.2f}) | {r['L4_count']} ({r['L4_rate']:.2f}) | {r['L5_count']} | "
                f"{w1.get('precision')}@{w1.get('coverage')} | {top.get('hits')}/15 ({top.get('precision')}) | {ss.get('L3plus_hits')}/15 ({ss.get('L3plus_precision')}) |"
            )
    lines.append("\n## Local substrate clean working-selection 5-seed blocks\n")
    lines.append("| dataset | model | seeds | n | issued | L3 | L4 | L5 | SC10 crossfit LOSO top25 | SC10 crossfit WG top25 | W top25 L3 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|---|")
    for ds, dv in local["datasets"].items():
        if ds == "computers":
            continue
        for rk, r in dv["runs"].items():
            if r["n_seeds"] < 5:
                continue
            cf = r.get("crossfit_selective") or {}
            loso = (cf.get("L3_or_L4_L3_LOSO") or {})
            wg = (cf.get("L3_or_L4_L3_WG") or {})
            top = r.get("selective_L3_top25") or {}
            lines.append(
                f"| {ds} | {r['model']} | {r['n_seeds']} | {r['n_pairs']} | {r['issued_count']} | {r['L3_count']} ({r['L3_rate']:.2f}) | {r['L4_count']} ({r['L4_rate']:.2f}) | {r['L5_count']} | "
                f"{(loso.get('seed_stratified') or {}).get('hits')}/15 | {(wg.get('pooled_top25') or {}).get('hits')}/15 | {top.get('hits')}/15 |"
            )
    lines.append("\n## Old leakage-marked 5-seed blocks (selective_calibration; NOT clean)\n")
    lines.append("| block | L3 | L4 | issued | SC-core top25 seed (leaky) | SC-core top25 seed pretransport | W top25 seed (leaky) |")
    lines.append("|---|---:|---:|---:|---|---|---|")
    for bk, b in old["blocks"].items():
        l = b["loso_SCcore_L3"]
        seed = (l.get("top25_seed_stratified") or {})
        pt = ((b.get("loso_SCcore_L3_pretransport_working_target_sensitivity") or {}).get("top25_seed_stratified") or {})
        wl = (b["loso_W_baseline_L3"].get("top25_seed_stratified") or {})
        lines.append(
            f"| {bk} | {b['L3_count']} | {b['L4_count']} | {b['issued_count']} | {seed.get('hits')}/15 ({seed.get('precision')}) | {pt.get('hits')}/15 ({pt.get('precision')}) | {wl.get('hits')}/15 ({wl.get('precision')}) |"
        )
    out_md = HERE / "audit_tables.md"
    out_md.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_md} ({out_md.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
