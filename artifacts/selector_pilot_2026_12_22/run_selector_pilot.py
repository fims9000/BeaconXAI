#!/usr/bin/env python3
"""Bounded pilot: post-audit working-only candidate selector analysis.

Reads only four saved BEACON report.json artifacts (no aeon import, no TEST
arrays), verifies field mappings and selector reproduction, evaluates
pre-specified working-only selector variants, and writes report.json and
summary.md next to this script. Existing repository files are never written.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
PROTOCOL_PATH = OUT_DIR / "protocol.md"
REPORT_PATH = OUT_DIR / "report.json"
SUMMARY_PATH = OUT_DIR / "summary.md"

INPUTS = {
    "motif_intervals": {
        "path": "artifacts/card_motif_intervals_2026_12_19/report.json",
        "label": "card_motif_intervals_2026_12_19",
        "dataset": "ElectricDevices",
        "model": "current12:ExtraTrees (per protocol)",
        "primary_endpoint": "interval_calibrated_rate_le_0.10",
        "candidate_schema": "single_interval_25_candidate_budget",
    },
    "boundary_external_phalanges": {
        "path": "artifacts/card_boundary_external_phalanges_2026_12_19/report.json",
        "label": "card_boundary_external_phalanges_2026_12_19",
        "dataset": "PhalangesOutlinesCorrect",
        "model": "current12:ExtraTrees",
        "primary_endpoint": "robust",
        "candidate_schema": "local_refinement_bin_and_interval_controls",
    },
    "local_multiscale": {
        "path": "artifacts/card_local_multiscale_2026_12_19/report.json",
        "label": "card_local_multiscale_2026_12_19",
        "dataset": "ElectricDevices",
        "model": "local_multiscale_et",
        "primary_endpoint": "calibrated",
        "candidate_schema": "10bin_all_working_success_bin30_interval30",
    },
    "raw_et": {
        "path": "artifacts/card_raw_et_2026_12_19/report.json",
        "label": "card_raw_et_2026_12_19",
        "dataset": "ElectricDevices",
        "model": "raw_et",
        "primary_endpoint": "calibrated",
        "candidate_schema": "10bin_all_working_success_bin30_interval30",
    },
}

# ---------------------------------------------------------------------------
# Selector key definitions (working-only fields only)
# ---------------------------------------------------------------------------

# Mapped primitives:
#   spec_rank    working-only ranking specificity (bool -> int)
#   seam_working seam_working_pass (int)
#   minimal      minimal (int)
#   noise_rank   noise_ranking_both_flip (int 0..5)
#   margin       min_target_margin_working (float)
#   total        length (motif) / total_changed_samples (others)
#   nmask        1 (motif single interval) / mask_size (others)

VARIANT_ORDER = [
    "seam_first",
    "margin_first",
    "noise_first",
    "length_first",
    "spec_margin_first",
    "spec_no_minimal",
    "spec_seam_margin_noise",
    "seam_margin_first",
    "no_spec",
]

VARIANTS: dict[str, tuple[str, Callable[[dict[str, Any]], tuple]]] = {
    "seam_first": (
        "(seam, spec, minimal, noise, margin, -total, -nmask)",
        lambda p: (p["seam"], p["spec"], p["minimal"], p["noise"],
                   p["margin"], -p["total"], -p["nmask"]),
    ),
    "margin_first": (
        "(margin, spec, seam, minimal, noise, -total, -nmask)",
        lambda p: (p["margin"], p["spec"], p["seam"], p["minimal"],
                   p["noise"], -p["total"], -p["nmask"]),
    ),
    "noise_first": (
        "(noise, spec, seam, minimal, margin, -total, -nmask)",
        lambda p: (p["noise"], p["spec"], p["seam"], p["minimal"],
                   p["margin"], -p["total"], -p["nmask"]),
    ),
    "length_first": (
        "(-total, spec, seam, minimal, noise, margin, -nmask)",
        lambda p: (-p["total"], p["spec"], p["seam"], p["minimal"],
                   p["noise"], p["margin"], -p["nmask"]),
    ),
    "spec_margin_first": (
        "(spec, margin, seam, minimal, noise, -total, -nmask)",
        lambda p: (p["spec"], p["margin"], p["seam"], p["minimal"],
                   p["noise"], -p["total"], -p["nmask"]),
    ),
    "spec_no_minimal": (
        "(spec, seam, noise, margin, -total, -nmask)",
        lambda p: (p["spec"], p["seam"], p["noise"], p["margin"],
                   -p["total"], -p["nmask"]),
    ),
    "spec_seam_margin_noise": (
        "(spec, seam, margin, minimal, noise, -total, -nmask)",
        lambda p: (p["spec"], p["seam"], p["margin"], p["minimal"],
                   p["noise"], -p["total"], -p["nmask"]),
    ),
    "seam_margin_first": (
        "(seam, margin, spec, minimal, noise, -total, -nmask)",
        lambda p: (p["seam"], p["margin"], p["spec"], p["minimal"],
                   p["noise"], -p["total"], -p["nmask"]),
    ),
    "no_spec": (
        "(seam, minimal, noise, margin, -total, -nmask)",
        lambda p: (p["seam"], p["minimal"], p["noise"], p["margin"],
                   -p["total"], -p["nmask"]),
    ),
}

KEY_COMMON_EXPLAINER = lambda p: (
    p["spec"], p["seam"], p["minimal"], p["noise"], p["margin"], -p["total"]
)
KEY_MOTIF_ARTIFACT = lambda p: (
    p["spec"], p["seam"], p["noise"], p["margin"], -p["total"]
)
KEY_CAL_ARTIFACT = lambda p: (
    p["spec"], p["seam"], p["minimal"], p["noise"], p["margin"],
    -p["nmask"], -p["total"], p["low_rate"],
)
KEY_PHAL_ARTIFACT = lambda p: (
    p["spec"], p["seam"], p["minimal"], p["noise"], p["margin"],
    -p["nmask"], -p["total"],
)


# ---------------------------------------------------------------------------
# Candidate primitives and level definitions
# ---------------------------------------------------------------------------

def prims_motif(c: dict[str, Any], ep: str | None = None) -> dict[str, Any]:
    return {
        "spec": int(bool(c["specificity_calibrated_ranking"])),
        "seam": int(bool(c["seam_working_pass"])),
        "minimal": int(bool(c["minimal"])),
        "noise": int(c["noise_ranking_both_flip"]),
        "margin": float(c["min_target_margin_working"]),
        "total": int(c["length"]),
        "nmask": 1,
        "low_rate": -float(c["random_ranking_flip_rate_interval"]),
    }


def level_motif(c: dict[str, Any], ep: str | None = None) -> int:
    transport = bool(c["transport_pass"])
    spec = bool(c["specificity_calibrated"])
    level = 1
    if transport:
        level = 2
    if transport and spec:
        level = 3
    if bool(c["strong_except_delay"]):
        level = 4
    if bool(c["strong_with_delay"]):
        level = 5
    return level


CAL_ENDPOINTS: dict[str, dict[str, Any]] = {
    "calibrated": {
        "final_spec_field": "specificity_calibrated",
        "strong_field": "strong_calibrated",
        "delay_field": "strong_calibrated_with_delay",
        "ranking_spec_field": "specificity_calibrated_ranking",
        "definition": (
            "calibrated interval-control random flip rate <= 0.10, N=100; "
            "L4=strong_calibrated; L5=strong_calibrated_with_delay"
        ),
    },
    "bin30": {
        "final_spec_field": "specificity_bin30",
        "strong_field": "strong_except_delay_bin30",
        "delay_field": "strong_with_delay_bin30",
        "ranking_spec_field": "specificity_ranking_bin30",
        "definition": (
            "bin30 zero-flip random controls (not calibrated rate); "
            "L4=strong_except_delay_bin30; L5=strong_with_delay_bin30"
        ),
    },
    "interval30": {
        "final_spec_field": "specificity_interval30",
        "strong_field": "strong_except_delay_interval30",
        "delay_field": "strong_with_delay_interval30",
        "ranking_spec_field": "specificity_ranking_interval30",
        "definition": (
            "interval30 zero-flip random controls (== specificity_zero100); "
            "L4=strong_except_delay_interval30; L5=strong_with_delay_interval30"
        ),
    },
    "dual30": {
        "final_spec_field": "specificity_dual30",
        "strong_field": "strong_except_delay_dual30",
        "delay_field": "strong_with_delay_dual30",
        "ranking_spec_field": "specificity_ranking_bin30 and specificity_ranking_interval30",
        "definition": (
            "dual30 zero-flip bin30 AND interval30 controls; "
            "L4=strong_except_delay_dual30; L5=strong_with_delay_dual30"
        ),
    },
    "zero100": {
        "final_spec_field": "specificity_zero100",
        "strong_field": "strong_zero100",
        "delay_field": None,  # derived: strong_zero100 and delay_pass_unchanged
        "ranking_spec_field": "(not wrong_any) and int_ranking_both_flip == 0 (same as specificity_ranking_interval30)",
        "definition": (
            "zero100 (wrong-class clear + zero interval-control flips); "
            "L4=strong_zero100; L5 derived = strong_zero100 and delay_pass_unchanged"
        ),
    },
}


def prims_cal(c: dict[str, Any], ep: str = "calibrated") -> dict[str, Any]:
    if ep == "calibrated":
        spec = bool(c["specificity_calibrated_ranking"])
    elif ep == "bin30":
        spec = bool(c["specificity_ranking_bin30"])
    elif ep == "interval30":
        spec = bool(c["specificity_ranking_interval30"])
    elif ep == "dual30":
        spec = bool(c["specificity_ranking_bin30"] and c["specificity_ranking_interval30"])
    elif ep == "zero100":
        spec = bool((not c["wrong_any"]) and int(c["int_ranking_both_flip"]) == 0)
    else:
        raise ValueError(ep)
    return {
        "spec": int(spec),
        "seam": int(bool(c["seam_working_pass"])),
        "minimal": int(bool(c["minimal"])),
        "noise": int(c["noise_ranking_both_flip"]),
        "margin": float(c["min_target_margin_working"]),
        "total": int(c["total_changed_samples"]),
        "nmask": int(c["mask_size"]),
        "low_rate": -float(c["random_ranking_flip_rate_interval"]),
    }


def level_cal(c: dict[str, Any], ep: str = "calibrated") -> int:
    cfg = CAL_ENDPOINTS[ep]
    transport = bool(c["transport_pass"])
    spec = bool(c[cfg["final_spec_field"]])
    level = 1
    if transport:
        level = 2
    if transport and spec:
        level = 3
    if bool(c[cfg["strong_field"]]):
        level = 4
    if cfg["delay_field"] is None:
        delay = bool(c["strong_zero100"] and c["delay_pass_unchanged"])
    else:
        delay = bool(c[cfg["delay_field"]])
    if delay:
        level = 5
    return level


PHAL_ENDPOINTS: dict[str, dict[str, Any]] = {
    "bin": {
        "final_spec": "specificity_pass",
        "strong_field": "strong_except_delay",
        "delay_field": "strong_with_delay",
        "ranking_spec_field": "specificity_ranking_pass",
        "definition": (
            "bin (10-bin) controls zero-flip (~8-10 tested); "
            "L4=strong_except_delay; L5=strong_with_delay"
        ),
    },
    "interval": {
        "final_spec": "specificity_interval_pass",
        "strong_field": "strong_except_delay_interval",
        "delay_field": "strong_with_delay_interval",
        "ranking_spec_field": "specificity_ranking_interval_pass",
        "definition": (
            "interval-length controls zero-flip (~10 tested); "
            "L4=strong_except_delay_interval; L5=strong_with_delay_interval"
        ),
    },
    "robust": {
        "final_spec": "specificity_pass and specificity_interval_pass",
        "strong_field": "strong_except_delay_robust",
        "delay_field": "strong_with_delay_robust",
        "ranking_spec_field": (
            "specificity_ranking_pass and specificity_ranking_interval_pass"
        ),
        "definition": (
            "both bin and interval controls zero-flip (~8-10 tested); "
            "L4=strong_except_delay_robust; L5=strong_with_delay_robust"
        ),
    },
}


def prims_phal(c: dict[str, Any], ep: str = "robust") -> dict[str, Any]:
    if ep == "bin":
        spec = bool(c["specificity_ranking_pass"])
    elif ep == "interval":
        spec = bool(c["specificity_ranking_interval_pass"])
    elif ep == "robust":
        spec = bool(c["specificity_ranking_pass"] and c["specificity_ranking_interval_pass"])
    else:
        raise ValueError(ep)
    return {
        "spec": int(spec),
        "seam": int(bool(c["seam_working_pass"])),
        "minimal": int(bool(c["minimal"])),
        "noise": int(c["noise_ranking_both_flip"]),
        "margin": float(c["min_target_margin_working"]),
        "total": int(c["total_changed_samples"]),
        "nmask": int(c["mask_size"]),
        "low_rate": 0.0,
    }


def level_phal(c: dict[str, Any], ep: str = "robust") -> int:
    cfg = PHAL_ENDPOINTS[ep]
    if ep == "robust":
        spec = bool(c["specificity_pass"] and c["specificity_interval_pass"])
    else:
        spec = bool(c[cfg["final_spec"]])
    transport = bool(c["transport_pass"])
    level = 1
    if transport:
        level = 2
    if transport and spec:
        level = 3
    if bool(c[cfg["strong_field"]]):
        level = 4
    if bool(c[cfg["delay_field"]]):
        level = 5
    return level


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def pair_key(r: dict[str, Any]) -> tuple[int, int]:
    return (int(r["seed"]), int(r["validation_position"]))


def pair_list(k: tuple[int, int]) -> list[int]:
    return [int(k[0]), int(k[1])]


def is_issued(r: dict[str, Any]) -> bool:
    return bool(r.get("issued")) and bool(r.get("candidates"))


def candidate_id(c: dict[str, Any]) -> tuple:
    if "intervals" in c:
        return tuple(tuple(int(x) for x in iv) for iv in c["intervals"])
    return ((int(c["start"]), int(c["end"])),)


def sorted_pair_lists(pairs: Any) -> list[list[int]]:
    if pairs is None:
        return []
    return sorted([[int(p[0]), int(p[1])] for p in pairs])


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_mcnemar_p(gained: int, lost: int) -> float:
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, p))


def bootstrap_ci(base: np.ndarray, variant: np.ndarray,
                 n_boot: int = 2000, seed: int = 20261219) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(base)
    out = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        out[i] = float((variant[idx] - base[idx]).mean() * 100.0)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def selector_summary(levels: dict[tuple[int, int], int],
                     records: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [pair_key(r) for r in records]
    issued_keys = [pair_key(r) for r in records if is_issued(r)]
    n_pairs = len(keys)
    n_issued = len(issued_keys)
    out: dict[str, Any] = {
        "n_pairs": n_pairs,
        "n_issued": n_issued,
    }
    for thr, name in ((3, "L3_plus"), (4, "L4_plus"), (5, "L5_plus")):
        pairs = [pair_list(k) for k in keys if levels.get(k, 0) >= thr]
        out[name] = {
            "count": len(pairs),
            "rate_all": len(pairs) / n_pairs if n_pairs else None,
            "rate_issued": len(pairs) / n_issued if n_issued else None,
            "pairs": pairs,
        }
    out["level_distribution_issued"] = {
        str(level): count for level, count in sorted(
            Counter(levels.get(k, 0) for k in issued_keys).items()
        )
    }
    out["level_distribution_all_records"] = {
        str(level): count for level, count in sorted(
            Counter(levels.get(k, 0) for k in keys).items()
        )
    }
    out["mean_level_all"] = float(statistics.fmean(
        [levels.get(k, 0) for k in keys]
    )) if keys else None
    out["mean_level_issued"] = float(statistics.fmean(
        [levels.get(k, 0) for k in issued_keys]
    )) if issued_keys else None
    return out


def oracle_levels(records: list[dict[str, Any]],
                  level_fn: Callable[[dict[str, Any]], int]) -> dict[tuple[int, int], int]:
    out: dict[tuple[int, int], int] = {}
    for r in records:
        k = pair_key(r)
        if is_issued(r):
            out[k] = max(level_fn(c) for c in r["candidates"])
        else:
            out[k] = 0
    return out


def selected_levels(records: list[dict[str, Any]],
                    select_fn: Callable[[list[dict[str, Any]]], dict[str, Any]],
                    level_fn: Callable[[dict[str, Any]], int]
                    ) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], dict[str, Any] | None]]:
    levels: dict[tuple[int, int], int] = {}
    selected: dict[tuple[int, int], dict[str, Any] | None] = {}
    for r in records:
        k = pair_key(r)
        if is_issued(r):
            c = select_fn(r["candidates"])
            levels[k] = level_fn(c)
            selected[k] = c
        else:
            levels[k] = 0
            selected[k] = None
    return levels, selected


def paired_vs_baseline(records: list[dict[str, Any]],
                       base_levels: dict[tuple[int, int], int],
                       variant_levels: dict[tuple[int, int], int]
                       ) -> dict[str, Any]:
    keys = [pair_key(r) for r in records]
    n_pairs = len(keys)
    n_issued = sum(1 for r in records if is_issued(r))
    out: dict[str, Any] = {}
    for thr, name in ((3, "L3_plus"), (4, "L4_plus"), (5, "L5_plus")):
        b = np.asarray([1.0 if base_levels.get(k, 0) >= thr else 0.0 for k in keys])
        v = np.asarray([1.0 if variant_levels.get(k, 0) >= thr else 0.0 for k in keys])
        gained_pairs = [pair_list(k) for k in keys
                        if variant_levels.get(k, 0) >= thr and base_levels.get(k, 0) < thr]
        lost_pairs = [pair_list(k) for k in keys
                      if variant_levels.get(k, 0) < thr and base_levels.get(k, 0) >= thr]
        base_count = int(b.sum())
        variant_count = int(v.sum())
        delta = variant_count - base_count
        out[name] = {
            "base_count": base_count,
            "variant_count": variant_count,
            "delta_count": int(delta),
            "delta_pp_all": float(delta / n_pairs * 100.0) if n_pairs else None,
            "delta_pp_issued": float(delta / n_issued * 100.0) if n_issued else None,
            "gained": len(gained_pairs),
            "lost": len(lost_pairs),
            "gained_pairs": gained_pairs,
            "lost_pairs": lost_pairs,
            "exact_mcnemar_p": exact_mcnemar_p(len(gained_pairs), len(lost_pairs)),
            "ci95_delta_pp_all": bootstrap_ci(b, v),
        }
    return out


def candidate_level_counts(records: list[dict[str, Any]],
                           level_fn: Callable[[dict[str, Any]], int]) -> dict[str, int]:
    counts = Counter()
    total = 0
    for r in records:
        if not is_issued(r):
            continue
        for c in r["candidates"]:
            total += 1
            counts[level_fn(c)] += 1
    out = {"total": total}
    for level in range(1, 6):
        out[f"level_{level}"] = counts.get(level, 0)
    out["level_ge_2"] = sum(counts.get(l, 0) for l in (2, 3, 4, 5))
    out["level_ge_3"] = sum(counts.get(l, 0) for l in (3, 4, 5))
    out["level_ge_4"] = sum(counts.get(l, 0) for l in (4, 5))
    out["level_ge_5"] = counts.get(5, 0)
    return out


def add_check(checks: list[dict[str, Any]], name: str,
              recomputed: Any, reported: Any) -> None:
    def norm(v: Any) -> Any:
        if isinstance(v, list):
            try:
                return sorted_pair_lists(v)
            except Exception:
                return v
        return v
    checks.append({
        "check": name,
        "recomputed": norm(recomputed),
        "reported": norm(reported),
        "match": norm(recomputed) == norm(reported),
    })


def record_selection_caveat_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    sizes = [len(r["candidates"]) for r in records if is_issued(r)]
    return {
        "n_issued": len(sizes),
        "n_refusals": len(records) - len(sizes),
        "total_candidates": int(sum(sizes)),
        "candidates_per_issued_min": int(min(sizes)) if sizes else 0,
        "candidates_per_issued_median": float(statistics.median(sizes)) if sizes else 0.0,
        "candidates_per_issued_max": int(max(sizes)) if sizes else 0,
    }


# ---------------------------------------------------------------------------
# Artifact-specific analysis
# ---------------------------------------------------------------------------

def analyse_motif(rep: dict[str, Any], cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records = rep["records"]
    ep = "interval_calibrated_rate_le_0.10"
    checks: list[dict[str, Any]] = []
    prims = lambda c: prims_motif(c)
    lvl = lambda c: level_motif(c)

    select_ff = lambda cs: min(cs, key=lambda c: (int(c["length"]), int(c["start"]), int(c["end"])))
    select_rc_artifact = lambda cs: max(cs, key=lambda c: KEY_MOTIF_ARTIFACT(prims(c)))
    select_rc_common = lambda cs: max(cs, key=lambda c: KEY_COMMON_EXPLAINER(prims(c)))

    ff_levels, _ = selected_levels(records, select_ff, lvl)
    rc_levels, rc_selected = selected_levels(records, select_rc_artifact, lvl)
    rc_common_levels, rc_common_selected = selected_levels(records, select_rc_common, lvl)
    orc_levels = oracle_levels(records, lvl)

    # identity check common/explainer vs artifact key
    identity_diffs = 0
    for k in rc_selected:
        if rc_selected[k] is None:
            continue
        if candidate_id(rc_selected[k]) != candidate_id(rc_common_selected[k]):
            identity_diffs += 1

    # reproduction against report
    for sel_name, levels in (("first_fit", ff_levels), ("ranked_cal", rc_levels)):
        summ = selector_summary(levels, records)
        rep_sel = rep["selections"][sel_name]
        add_check(checks, f"{sel_name}.strong_except_delay_count",
                  summ["L4_plus"]["count"], rep_sel["strong_except_delay_count"])
        add_check(checks, f"{sel_name}.strong_pairs",
                  summ["L4_plus"]["pairs"], rep_sel.get("strong_pairs", []))
        add_check(checks, f"{sel_name}.strong_with_delay_count",
                  summ["L5_plus"]["count"], rep_sel["strong_with_delay_count"])

    orc_summ = selector_summary(orc_levels, records)
    rep_orc = rep["selections"]["oracle"]
    add_check(checks, "oracle.strong_except_delay_count",
              orc_summ["L4_plus"]["count"], rep_orc["strong_except_delay_count"])
    add_check(checks, "oracle.strong_pairs",
              orc_summ["L4_plus"]["pairs"], rep_orc.get("strong_pairs", []))
    add_check(checks, "oracle.strong_with_delay_count",
              orc_summ["L5_plus"]["count"], rep_orc["strong_with_delay_count"])
    add_check(checks, "oracle.strong_with_delay_pairs",
              orc_summ["L5_plus"]["pairs"], rep_orc.get("strong_with_delay_pairs", []))

    cand_counts = candidate_level_counts(records, lvl)
    ct = rep.get("candidate_tiers", {})
    add_check(checks, "candidate_tiers.total",
              cand_counts["total"], ct.get("total"))
    add_check(checks, "candidate_tiers.strong_except_delay(level>=4)",
              cand_counts["level_ge_4"], ct.get("strong_except_delay"))
    add_check(checks, "candidate_tiers.strong_with_delay(level>=5)",
              cand_counts["level_ge_5"], ct.get("strong_with_delay"))

    selectors: dict[str, Any] = {
        "first_fit": selector_summary(ff_levels, records),
        "ranked_cal": selector_summary(rc_levels, records),
        "oracle": orc_summ,
    }
    paired: dict[str, Any] = {}
    variant_levels_map: dict[str, dict[tuple[int, int], int]] = {}
    for vname in VARIANT_ORDER:
        key_fn = VARIANTS[vname][1]
        sel = lambda cs, kf=key_fn: max(cs, key=lambda c: kf(prims(c)))
        lvls, _ = selected_levels(records, sel, lvl)
        variant_levels_map[vname] = lvls
        selectors[vname] = selector_summary(lvls, records)
        paired[vname] = paired_vs_baseline(records, rc_levels, lvls)

    gap = {
        "L3_plus": orc_summ["L3_plus"]["count"] - selectors["ranked_cal"]["L3_plus"]["count"],
        "L4_plus": orc_summ["L4_plus"]["count"] - selectors["ranked_cal"]["L4_plus"]["count"],
        "L5_plus": orc_summ["L5_plus"]["count"] - selectors["ranked_cal"]["L5_plus"]["count"],
        "missed_pairs_L3_plus": sorted(
            [p for p in orc_summ["L3_plus"]["pairs"]
             if p not in selectors["ranked_cal"]["L3_plus"]["pairs"]]
        ),
        "missed_pairs_L4_plus": sorted(
            [p for p in orc_summ["L4_plus"]["pairs"]
             if p not in selectors["ranked_cal"]["L4_plus"]["pairs"]]
        ),
        "missed_pairs_L5_plus": sorted(
            [p for p in orc_summ["L5_plus"]["pairs"]
             if p not in selectors["ranked_cal"]["L5_plus"]["pairs"]]
        ),
    }

    result = {
        "artifact": cfg["label"],
        "dataset": rep.get("dataset"),
        "model": cfg["model"],
        "status": rep.get("status"),
        "seeds": rep.get("seeds"),
        "n_pairs": len(records),
        "n_issued": sum(1 for r in records if is_issued(r)),
        "n_refusals": sum(1 for r in records if not is_issued(r)),
        "candidate_pool": record_selection_caveat_summary(records),
        "candidate_schema": cfg["candidate_schema"],
        "candidate_schema_caveats": [
            "single-interval candidates only; minimal exists and is always True; no bin30/dual30 fields",
            "candidate list is fixed top-25 working-margin budget per pair (all if fewer); conditional on that audited pool",
            "specificity_calibrated uses wrong_any over other-class training donor groups and N=100 interval controls at rate <= 0.10; ranking variant uses disjoint ranking controls",
            "first_fit = min (length,start,end); ranked_cal artifact key = (specificity_calibrated_ranking, seam_working_pass, noise_ranking_both_flip, min_target_margin_working, -length), matching BeaconExplainer common key because minimal is constant True",
        ],
        "primary_endpoint": ep,
        "selectors": selectors,
        "variant_levels_L3_L4_L5": {
            v: {
                "L3_plus": selectors[v]["L3_plus"]["count"],
                "L4_plus": selectors[v]["L4_plus"]["count"],
                "L5_plus": selectors[v]["L5_plus"]["count"],
            } for v in VARIANT_ORDER
        },
        "paired_vs_ranked_cal": paired,
        "oracle_gap": gap,
        "candidate_level_counts": cand_counts,
        "endpoint_sensitivity": {
            "available_endpoints": [ep],
            "note": "motif schema has no bin30/dual30 fields; only the interval-rate-calibrated endpoint exists",
        },
        "reproduction_checks": checks,
        "mapped_explainer_key": {
            "identity_mismatches_vs_artifact_key": identity_diffs,
            "strong_outcome_count_mismatches_vs_artifact_key": sum(
                1 for k in rc_levels if rc_levels[k] != rc_common_levels[k]
            ),
            "note": "BeaconExplainer common key includes minimal (constant True) and -total_samples; artifact motif key is otherwise identical",
        },
        "_rc_levels": rc_levels,
        "_orc_levels": orc_levels,
        "_first_fit_levels": ff_levels,
        "_variant_levels": variant_levels_map,
    }
    return result, checks


def analyse_calibrated(rep: dict[str, Any], cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records = rep["records"]
    ep = "calibrated"
    checks: list[dict[str, Any]] = []
    prims = lambda c, ep_=ep: prims_cal(c, ep_)
    lvl = lambda c, ep_=ep: level_cal(c, ep_)

    select_ff = lambda cs: cs[0]
    select_ff_explainer = lambda cs: min(
        cs, key=lambda c: (int(c["total_changed_samples"]),
                           candidate_id(c))
    )
    select_rc_artifact = lambda cs: max(
        cs, key=lambda c: KEY_CAL_ARTIFACT(prims_cal(c, ep))
    )
    select_rc_common = lambda cs: max(
        cs, key=lambda c: KEY_COMMON_EXPLAINER(prims_cal(c, ep))
    )

    ff_levels, _ = selected_levels(records, select_ff, lvl)
    ff_exp_levels, _ = selected_levels(records, select_ff_explainer, lvl)
    rc_levels, rc_selected = selected_levels(records, select_rc_artifact, lvl)
    rc_common_levels, rc_common_selected = selected_levels(records, select_rc_common, lvl)
    orc_levels = oracle_levels(records, lvl)

    identity_diffs_rc = sum(
        1 for k in rc_selected
        if rc_selected[k] is not None
        and candidate_id(rc_selected[k]) != candidate_id(rc_common_selected[k])
    )
    _, ff_selected = selected_levels(records, select_ff, lvl)
    _, ff_exp_selected = selected_levels(records, select_ff_explainer, lvl)
    ff_identity_diffs = sum(
        1 for k in ff_selected
        if ff_selected[k] is not None
        and candidate_id(ff_selected[k]) != candidate_id(ff_exp_selected[k])
    )
    ff_outcome_diffs = sum(1 for k in ff_levels if ff_levels[k] != ff_exp_levels[k])

    for sel_name, levels in (("first_fit", ff_levels), ("ranked_cal", rc_levels)):
        summ = selector_summary(levels, records)
        rep_sel = rep["selections"][sel_name]
        add_check(checks, f"{sel_name}.strong_except_delay_count",
                  summ["L4_plus"]["count"], rep_sel["strong_except_delay_count"])
        add_check(checks, f"{sel_name}.strong_pairs",
                  summ["L4_plus"]["pairs"], rep_sel.get("strong_pairs", []))
        add_check(checks, f"{sel_name}.strong_with_delay_count",
                  summ["L5_plus"]["count"], rep_sel["strong_with_delay_count"])

    orc_summ = selector_summary(orc_levels, records)
    rep_orc = rep["oracles"]["strong_calibrated"]
    add_check(checks, "oracle.strong_except_delay_count",
              orc_summ["L4_plus"]["count"], rep_orc["strong_except_delay_count"])
    add_check(checks, "oracle.strong_pairs",
              orc_summ["L4_plus"]["pairs"], rep_orc.get("strong_pairs", []))
    add_check(checks, "oracle.strong_with_delay_count",
              orc_summ["L5_plus"]["count"], rep_orc["strong_with_delay_count"])
    add_check(checks, "oracle.strong_with_delay_pairs",
              orc_summ["L5_plus"]["pairs"], rep_orc.get("strong_with_delay_pairs", []))

    cand_counts = candidate_level_counts(records, lvl)
    ct = rep.get("candidate_tiers", {})
    add_check(checks, "candidate_tiers.total",
              cand_counts["total"], ct.get("total"))
    add_check(checks, "candidate_tiers.strong_calibrated(level>=4)",
              cand_counts["level_ge_4"], ct.get("strong_calibrated"))
    add_check(checks, "candidate_tiers.strong_calibrated_with_delay(level>=5)",
              cand_counts["level_ge_5"], ct.get("strong_calibrated_with_delay"))
    zero_level_counts = candidate_level_counts(
        records, lambda c: level_cal(c, "zero100")
    )
    add_check(checks, "candidate_tiers.strong_zero100(level>=4 zero100)",
              zero_level_counts["level_ge_4"], ct.get("strong_zero100"))

    selectors: dict[str, Any] = {
        "first_fit": selector_summary(ff_levels, records),
        "first_fit_explainer_min_total_samples": selector_summary(ff_exp_levels, records),
        "ranked_cal": selector_summary(rc_levels, records),
        "oracle": orc_summ,
    }
    paired: dict[str, Any] = {}
    variant_levels_map: dict[str, dict[tuple[int, int], int]] = {}
    for vname in VARIANT_ORDER:
        key_fn = VARIANTS[vname][1]
        sel = lambda cs, kf=key_fn: max(cs, key=lambda c: kf(prims_cal(c, ep)))
        lvls, _ = selected_levels(records, sel, lvl)
        variant_levels_map[vname] = lvls
        selectors[vname] = selector_summary(lvls, records)
        paired[vname] = paired_vs_baseline(records, rc_levels, lvls)

    gap = {
        "L3_plus": orc_summ["L3_plus"]["count"] - selectors["ranked_cal"]["L3_plus"]["count"],
        "L4_plus": orc_summ["L4_plus"]["count"] - selectors["ranked_cal"]["L4_plus"]["count"],
        "L5_plus": orc_summ["L5_plus"]["count"] - selectors["ranked_cal"]["L5_plus"]["count"],
        "missed_pairs_L3_plus": sorted(
            [p for p in orc_summ["L3_plus"]["pairs"]
             if p not in selectors["ranked_cal"]["L3_plus"]["pairs"]]
        ),
        "missed_pairs_L4_plus": sorted(
            [p for p in orc_summ["L4_plus"]["pairs"]
             if p not in selectors["ranked_cal"]["L4_plus"]["pairs"]]
        ),
        "missed_pairs_L5_plus": sorted(
            [p for p in orc_summ["L5_plus"]["pairs"]
             if p not in selectors["ranked_cal"]["L5_plus"]["pairs"]]
        ),
    }

    # endpoint sensitivity incl. alternate ranking specificity where available
    endpoint_sensitivity: dict[str, Any] = {}
    for ep_name in ("calibrated", "bin30", "interval30", "dual30", "zero100"):
        p_fn = lambda c, e=ep_name: prims_cal(c, e)
        l_fn = lambda c, e=ep_name: level_cal(c, e)
        o_lv = oracle_levels(records, l_fn)
        o_s = selector_summary(o_lv, records)
        rc_ep_sel = lambda cs, e=ep_name: max(
            cs, key=lambda c: KEY_CAL_ARTIFACT(prims_cal(c, e))
        )
        rc_ep_lv, _ = selected_levels(records, rc_ep_sel, l_fn)
        rc_ep_s = selector_summary(rc_ep_lv, records)
        ff_ep_lv, _ = selected_levels(records, select_ff, l_fn)
        ff_ep_s = selector_summary(ff_ep_lv, records)
        var_ep_counts: dict[str, Any] = {}
        for vname in VARIANT_ORDER:
            kf = VARIANTS[vname][1]
            vsel = lambda cs, kf=kf, e=ep_name: max(cs, key=lambda c: kf(prims_cal(c, e)))
            vlv, _ = selected_levels(records, vsel, l_fn)
            vs = selector_summary(vlv, records)
            var_ep_counts[vname] = {
                "L3_plus": vs["L3_plus"]["count"],
                "L4_plus": vs["L4_plus"]["count"],
                "L5_plus": vs["L5_plus"]["count"],
            }
        endpoint_sensitivity[ep_name] = {
            "definition": CAL_ENDPOINTS[ep_name]["definition"],
            "final_spec_field": CAL_ENDPOINTS[ep_name]["final_spec_field"],
            "ranking_spec_field": CAL_ENDPOINTS[ep_name]["ranking_spec_field"],
            "oracle": o_s,
            "ranked_cal_mapped_artifact_key": rc_ep_s,
            "first_fit": ff_ep_s,
            "variants_L3_L4_L5": var_ep_counts,
            "candidate_level_counts": candidate_level_counts(records, l_fn),
        }

    result = {
        "artifact": cfg["label"],
        "dataset": rep.get("dataset"),
        "model": rep.get("model_kind"),
        "status": rep.get("status"),
        "seeds": rep.get("seeds"),
        "n_pairs": len(records),
        "n_issued": sum(1 for r in records if is_issued(r)),
        "n_refusals": sum(1 for r in records if not is_issued(r)),
        "candidate_pool": record_selection_caveat_summary(records),
        "candidate_schema": cfg["candidate_schema"],
        "candidate_schema_caveats": [
            "10-bin mask candidates; all working-success candidates are audited (no top-25 budget); candidate pool sizes differ from motif and phalanges",
            "primary strong_calibrated uses specificity_calibrated = interval-control random flip rate <= 0.10 (N=100); stored *_bin30/*_interval30/*_dual30 and strong_zero100 use zero-flip criteria, not the <=0.10 rate; they are schema sensitivity endpoints only",
            "specificity_interval30 == specificity_zero100; specificity_dual30 = specificity_bin30 AND specificity_interval30; specificity_calibrated_ranking uses interval ranking controls at rate <=0.10",
            "first_fit in the source script is candidate[0] (artifact bin-mask order), not min total_changed_samples; BeaconExplainer-style first_fit min(total_changed_samples, intervals) differs on some candidates (recorded below), with identical strong counts",
            "ranked_cal artifact key includes -mask_size, -total_changed_samples, -random_ranking_flip_rate_interval as tie-breakers after min_target_margin_working; BeaconExplainer common key drops -mask_size and low_rate and selects the same candidate on all issued pairs here",
        ],
        "primary_endpoint": ep,
        "selectors": selectors,
        "variant_levels_L3_L4_L5": {
            v: {
                "L3_plus": selectors[v]["L3_plus"]["count"],
                "L4_plus": selectors[v]["L4_plus"]["count"],
                "L5_plus": selectors[v]["L5_plus"]["count"],
            } for v in VARIANT_ORDER
        },
        "paired_vs_ranked_cal": paired,
        "oracle_gap": gap,
        "candidate_level_counts": cand_counts,
        "endpoint_sensitivity": endpoint_sensitivity,
        "reproduction_checks": checks,
        "mapped_explainer_key": {
            "ranked_cal_identity_mismatches_vs_artifact_key": identity_diffs_rc,
            "ranked_cal_strong_outcome_count_mismatches_vs_artifact_key": sum(
                1 for k in rc_levels if rc_levels[k] != rc_common_levels[k]
            ),
            "first_fit_identity_mismatches_artifact_cands0_vs_explainer_min_total": ff_identity_diffs,
            "first_fit_level_mismatches_artifact_cands0_vs_explainer_min_total": ff_outcome_diffs,
        },
        "_rc_levels": rc_levels,
        "_orc_levels": orc_levels,
        "_first_fit_levels": ff_levels,
        "_variant_levels": variant_levels_map,
    }
    return result, checks


def analyse_phalanges(rep: dict[str, Any], cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records = rep["records"]
    ep = "robust"
    checks: list[dict[str, Any]] = []
    prims = lambda c, ep_="robust": prims_phal(c, ep_)
    lvl = lambda c: level_phal(c, "robust")

    def find_original(cs: list[dict[str, Any]], flag: str) -> dict[str, Any]:
        for c in cs:
            if c.get(flag):
                return c
        raise RuntimeError(f"missing {flag} candidate")

    def select_ff(cs: list[dict[str, Any]]) -> dict[str, Any]:
        return min(
            cs,
            key=lambda c: (int(c["mask_size"]), int(c["total_changed_samples"]),
                           candidate_id(c)),
        )

    def rank_selector(ep_name: str) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
        return lambda cs: max(
            cs, key=lambda c: KEY_PHAL_ARTIFACT(prims_phal(c, ep_name))
        )

    select_common_robust = lambda cs: max(
        cs, key=lambda c: KEY_COMMON_EXPLAINER(prims_phal(c, "robust"))
    )

    def source_selectors() -> dict[str, Callable[[list[dict[str, Any]]], dict[str, Any]]]:
        return {
            "original_first_fit": lambda cs: find_original(cs, "is_original_first_fit"),
            "original_ranked": lambda cs: find_original(cs, "is_original_ranked"),
            "refined_first_fit": select_ff,
            "refined_ranked_bin": rank_selector("bin"),
            "refined_ranked_interval": rank_selector("interval"),
            "refined_ranked_robust": rank_selector("robust"),
        }

    source_sels = source_selectors()
    # evaluate source selectors under all endpoints for sensitivity
    endpoint_sensitivity: dict[str, Any] = {}
    for ep_name in ("bin", "interval", "robust"):
        l_fn = lambda c, e=ep_name: level_phal(c, e)
        o_lv = oracle_levels(records, l_fn)
        o_s = selector_summary(o_lv, records)
        sel_sums: dict[str, Any] = {}
        for sname, sfn in source_sels.items():
            lv, _ = selected_levels(records, sfn, l_fn)
            sel_sums[sname] = selector_summary(lv, records)
        # variants under this endpoint (spec ranking mapped to endpoint)
        var_counts: dict[str, Any] = {}
        for vname in VARIANT_ORDER:
            kf = VARIANTS[vname][1]
            vsel = lambda cs, kf=kf, e=ep_name: max(
                cs, key=lambda c: kf(prims_phal(c, e))
            )
            vlv, _ = selected_levels(records, vsel, l_fn)
            vs = selector_summary(vlv, records)
            var_counts[vname] = {
                "L3_plus": vs["L3_plus"]["count"],
                "L4_plus": vs["L4_plus"]["count"],
                "L5_plus": vs["L5_plus"]["count"],
            }
        endpoint_sensitivity[ep_name] = {
            "definition": PHAL_ENDPOINTS[ep_name]["definition"],
            "final_spec": PHAL_ENDPOINTS[ep_name]["final_spec"],
            "ranking_spec_field": PHAL_ENDPOINTS[ep_name]["ranking_spec_field"],
            "oracle": o_s,
            "selectors": sel_sums,
            "variants_L3_L4_L5": var_counts,
            "candidate_level_counts": candidate_level_counts(records, l_fn),
        }

    # primary endpoint = robust
    lvl = lambda c: level_phal(c, "robust")
    prims = lambda c: prims_phal(c, "robust")
    rc_levels, rc_selected = selected_levels(records, source_sels["refined_ranked_robust"], lvl)
    rc_common_levels, rc_common_selected = selected_levels(records, select_common_robust, lvl)
    orc_levels = oracle_levels(records, lvl)
    orc_summ = selector_summary(orc_levels, records)
    ff_levels, ff_selected = selected_levels(records, source_sels["refined_first_fit"], lvl)
    ff_orig_levels, _ = selected_levels(records, source_sels["original_first_fit"], lvl)
    orig_ranked_levels, _ = selected_levels(records, source_sels["original_ranked"], lvl)

    identity_diffs_rc = sum(
        1 for k in rc_selected
        if rc_selected[k] is not None
        and candidate_id(rc_selected[k]) != candidate_id(rc_common_selected[k])
    )

    # reproduction: all source selectors x all endpoints + oracles + stored selected_by_selector identity
    for ep_name in ("bin", "interval", "robust"):
        for sname, sfn in source_sels.items():
            l_fn = lambda c, e=ep_name: level_phal(c, e)
            lv, _ = selected_levels(records, sfn, l_fn)
            summ = selector_summary(lv, records)
            rep_sel = rep["selections_by_endpoint"][ep_name][sname]
            add_check(checks, f"{ep_name}.{sname}.strong_except_delay_count",
                      summ["L4_plus"]["count"], rep_sel["strong_except_delay_count"])
            add_check(checks, f"{ep_name}.{sname}.strong_pairs",
                      summ["L4_plus"]["pairs"], rep_sel.get("strong_pairs", []))
            add_check(checks, f"{ep_name}.{sname}.strong_with_delay_count",
                      summ["L5_plus"]["count"], rep_sel["strong_with_delay_count"])
        rep_orc = rep["oracles_by_endpoint"][ep_name]
        o_lv = oracle_levels(records, lambda c, e=ep_name: level_phal(c, e))
        o_s = selector_summary(o_lv, records)
        add_check(checks, f"{ep_name}.oracle.strong_except_delay_count",
                  o_s["L4_plus"]["count"], rep_orc["strong_except_delay_count"])
        add_check(checks, f"{ep_name}.oracle.strong_pairs",
                  o_s["L4_plus"]["pairs"], rep_orc.get("strong_pairs", []))
        add_check(checks, f"{ep_name}.oracle.strong_with_delay_count",
                  o_s["L5_plus"]["count"], rep_orc["strong_with_delay_count"])
        add_check(checks, f"{ep_name}.oracle.strong_with_delay_pairs",
                  o_s["L5_plus"]["pairs"], rep_orc.get("strong_with_delay_pairs", []))

    # selected_by_selector identity check against stored masks (per-record)
    stored_mismatches = 0
    for r in records:
        if not is_issued(r):
            continue
        stored = r.get("selected_by_selector", {})
        for sname, sfn in source_sels.items():
            if sname not in stored:
                continue
            chosen = sfn(r["candidates"])
            chosen_iv = [[int(a), int(b)] for a, b in candidate_id(chosen)]
            if chosen_iv != stored[sname]["intervals"]:
                stored_mismatches += 1

    cand_counts = candidate_level_counts(records, lvl)
    ct = rep.get("candidate_tiers_local", {})
    add_check(checks, "candidate_tiers_local.total", cand_counts["total"], ct.get("total"))
    for ep_name, key in (("bin", "strong_except_delay_bin"),
                         ("interval", "strong_except_delay_interval"),
                         ("robust", "strong_except_delay_robust")):
        cnt = candidate_level_counts(records, lambda c, e=ep_name: level_phal(c, e))
        add_check(checks, f"candidate_tiers_local.{key}(level>=4 {ep_name})",
                  cnt["level_ge_4"], ct.get(key))

    selectors: dict[str, Any] = {
        "first_fit": selector_summary(ff_levels, records),
        "original_first_fit": selector_summary(ff_orig_levels, records),
        "original_ranked": selector_summary(orig_ranked_levels, records),
        "ranked_cal": selector_summary(rc_levels, records),
        "oracle": orc_summ,
    }
    paired: dict[str, Any] = {}
    variant_levels_map: dict[str, dict[tuple[int, int], int]] = {}
    for vname in VARIANT_ORDER:
        key_fn = VARIANTS[vname][1]
        sel = lambda cs, kf=key_fn: max(cs, key=lambda c: kf(prims_phal(c, "robust")))
        lvls, _ = selected_levels(records, sel, lvl)
        variant_levels_map[vname] = lvls
        selectors[vname] = selector_summary(lvls, records)
        paired[vname] = paired_vs_baseline(records, rc_levels, lvls)

    gap = {
        "L3_plus": orc_summ["L3_plus"]["count"] - selectors["ranked_cal"]["L3_plus"]["count"],
        "L4_plus": orc_summ["L4_plus"]["count"] - selectors["ranked_cal"]["L4_plus"]["count"],
        "L5_plus": orc_summ["L5_plus"]["count"] - selectors["ranked_cal"]["L5_plus"]["count"],
        "missed_pairs_L3_plus": sorted(
            [p for p in orc_summ["L3_plus"]["pairs"]
             if p not in selectors["ranked_cal"]["L3_plus"]["pairs"]]
        ),
        "missed_pairs_L4_plus": sorted(
            [p for p in orc_summ["L4_plus"]["pairs"]
             if p not in selectors["ranked_cal"]["L4_plus"]["pairs"]]
        ),
        "missed_pairs_L5_plus": sorted(
            [p for p in orc_summ["L5_plus"]["pairs"]
             if p not in selectors["ranked_cal"]["L5_plus"]["pairs"]]
        ),
    }

    result = {
        "artifact": cfg["label"],
        "dataset": rep.get("dataset"),
        "model": cfg["model"],
        "status": rep.get("status"),
        "seeds": rep.get("seeds"),
        "n_pairs": len(records),
        "n_issued": sum(1 for r in records if is_issued(r)),
        "n_refusals": sum(1 for r in records if not is_issued(r)),
        "candidate_pool": record_selection_caveat_summary(records),
        "candidate_schema": cfg["candidate_schema"],
        "candidate_schema_caveats": [
            "candidate list merges original baseline masks (is_original_* flags) with local boundary-refined variants; not a full 175-mask grid; candidate count varies per pair (2-85)",
            "two classes (PhalangesOutlinesCorrect): wrong_any is always False / no wrong-class donor groups",
            "bin and interval specificity controls are zero-flip with small random_tested (8-10), not N=100 rate <= 0.10 calibrated controls; this makes specificity_pass/ranking_pass noisy and not equivalent to motif/calibrated specificity definitions",
            "no single ranked_cal label in source artifact: original_ranked was selected by baseline 175-mask audit; refined_ranked_bin/interval/robust are local-list selectors by endpoint-specific ranking pass; primary endpoint mapping is refined_ranked_robust",
            "first_fit mapping = refined_first_fit min (mask_size,total_changed_samples,intervals); original_first_fit reported separately; BeaconExplainer-style min(total_samples,intervals) is checked and agrees on these candidates",
        ],
        "primary_endpoint": ep,
        "selectors": selectors,
        "variant_levels_L3_L4_L5": {
            v: {
                "L3_plus": selectors[v]["L3_plus"]["count"],
                "L4_plus": selectors[v]["L4_plus"]["count"],
                "L5_plus": selectors[v]["L5_plus"]["count"],
            } for v in VARIANT_ORDER
        },
        "paired_vs_ranked_cal": paired,
        "oracle_gap": gap,
        "candidate_level_counts": cand_counts,
        "endpoint_sensitivity": endpoint_sensitivity,
        "reproduction_checks": checks,
        "mapped_explainer_key": {
            "ranked_cal_identity_mismatches_vs_artifact_key": identity_diffs_rc,
            "ranked_cal_strong_outcome_count_mismatches_vs_artifact_key": sum(
                1 for k in rc_levels if rc_levels[k] != rc_common_levels[k]
            ),
            "selected_by_selector_mask_mismatches": stored_mismatches,
            "first_fit_identity_mismatches_refined_vs_explainer_min_total": _phalanges_first_fit_total_mismatch(records),
        },
        "missed_oracle_pair_examples": _phalanges_missed_examples(rep, records),
        "_rc_levels": rc_levels,
        "_orc_levels": orc_levels,
        "_first_fit_levels": ff_levels,
        "_variant_levels": variant_levels_map,
    }
    return result, checks


def _phalanges_first_fit_total_mismatch(records: list[dict[str, Any]]) -> int:
    mismatches = 0
    for r in records:
        if not is_issued(r):
            continue
        cs = r["candidates"]
        refined = min(
            cs,
            key=lambda c: (int(c["mask_size"]), int(c["total_changed_samples"]),
                           candidate_id(c)),
        )
        explainer_style = min(
            cs,
            key=lambda c: (int(c["total_changed_samples"]), candidate_id(c)),
        )
        if candidate_id(refined) != candidate_id(explainer_style):
            mismatches += 1
    return mismatches


def _phalanges_missed_examples(rep: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"L4_plus": [], "L3_plus_only": []}
    by_key = {pair_key(r): r for r in records}
    # robust oracle candidates
    def lvl(c: dict[str, Any]) -> int:
        return level_phal(c, "robust")

    def spec(c: dict[str, Any]) -> bool:
        return bool(c["specificity_ranking_pass"] and c["specificity_ranking_interval_pass"])

    def select_base(cs: list[dict[str, Any]]) -> dict[str, Any]:
        return max(cs, key=lambda c: (int(spec(c)), int(c["seam_working_pass"]),
                                      int(c["minimal"]), int(c["noise_ranking_both_flip"]),
                                      float(c["min_target_margin_working"]),
                                      -int(c["mask_size"]), -int(c["total_changed_samples"])))

    def brief(c: dict[str, Any], lv: int) -> dict[str, Any]:
        return {
            "intervals": [[int(a), int(b)] for a, b in c["intervals"]],
            "level_robust": lv,
            "working_only": {
                "specificity_ranking_pass": bool(c["specificity_ranking_pass"]),
                "specificity_ranking_interval_pass": bool(c["specificity_ranking_interval_pass"]),
                "seam_working_pass": bool(c["seam_working_pass"]),
                "minimal": bool(c["minimal"]),
                "noise_ranking_both_flip": int(c["noise_ranking_both_flip"]),
                "min_target_margin_working": float(c["min_target_margin_working"]),
                "mask_size": int(c["mask_size"]),
                "total_changed_samples": int(c["total_changed_samples"]),
            },
            "evaluation_gates_not_used_for_ranking": {
                "transport_pass": bool(c["transport_pass"]),
                "specificity_pass": bool(c["specificity_pass"]),
                "specificity_interval_pass": bool(c["specificity_interval_pass"]),
                "seam_pass": bool(c["seam_pass"]),
                "noise_stable": bool(c["noise_stable"]),
                "delay_pass_unchanged": bool(c["delay_pass_unchanged"]),
            },
        }

    for k, r in by_key.items():
        if not is_issued(r):
            continue
        cs = r["candidates"]
        base_c = select_base(cs)
        base_lv = lvl(base_c)
        l4 = [c for c in cs if lvl(c) >= 4]
        l3 = [c for c in cs if lvl(c) >= 3]
        if l4 and base_lv < 4:
            l4_sorted = sorted(l4, key=lambda c: -float(c["min_target_margin_working"]))
            out["L4_plus"].append({
                "pair": list(k),
                "n_candidates": len(cs),
                "selected_base": brief(base_c, base_lv),
                "oracle_L4_candidates_count": len(l4),
                "oracle_L4_examples": [brief(c, lvl(c)) for c in l4_sorted[:2]],
            })
        elif l3 and base_lv < 3:
            l3_sorted = sorted(l3, key=lambda c: -float(c["min_target_margin_working"]))
            out["L3_plus_only"].append({
                "pair": list(k),
                "n_candidates": len(cs),
                "selected_base": brief(base_c, base_lv),
                "oracle_L3_candidates_count": len(l3),
                "oracle_L3_examples": [brief(c, lvl(c)) for c in l3_sorted[:2]],
            })
    return out


def _motif_raw_missed_examples(key: str, rep: dict[str, Any],
                               records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compact examples for L3+ missed pairs in motif/calibrated primary."""
    out: dict[str, Any] = {"L3_plus_missed": []}
    if key == "motif_intervals":
        prims = lambda c: prims_motif(c)
        lvl = lambda c: level_motif(c)
        def spec(c: dict[str, Any]) -> bool:
            return bool(c["specificity_calibrated_ranking"])
        def base_sel(cs: list[dict[str, Any]]) -> dict[str, Any]:
            return max(cs, key=lambda c: (
                int(spec(c)), int(c["seam_working_pass"]),
                int(c["noise_ranking_both_flip"]),
                float(c["min_target_margin_working"]), -int(c["length"])))
        def brief(c: dict[str, Any]) -> dict[str, Any]:
            return {
                "intervals": [[int(c["start"]), int(c["end"])]],
                "level": lvl(c),
                "working_only": {
                    "specificity_calibrated_ranking": bool(c["specificity_calibrated_ranking"]),
                    "seam_working_pass": bool(c["seam_working_pass"]),
                    "noise_ranking_both_flip": int(c["noise_ranking_both_flip"]),
                    "min_target_margin_working": float(c["min_target_margin_working"]),
                    "length": int(c["length"]),
                },
                "evaluation_gates_not_used_for_ranking": {
                    "transport_pass": bool(c["transport_pass"]),
                    "specificity_calibrated": bool(c["specificity_calibrated"]),
                    "seam_pass": bool(c["seam_pass"]),
                    "noise_stable": bool(c["noise_stable"]),
                    "strong_except_delay": bool(c["strong_except_delay"]),
                },
            }
        for r in records:
            if not is_issued(r):
                continue
            cs = r["candidates"]
            base = base_sel(cs)
            if lvl(base) < 3:
                l3 = [c for c in cs if lvl(c) >= 3]
                if l3:
                    out["L3_plus_missed"].append({
                        "pair": pair_list(pair_key(r)),
                        "selected_base": brief(base),
                        "oracle_L3_count": len(l3),
                        "oracle_L3_examples": [brief(c) for c in l3[:2]],
                    })
    else:
        def base_sel(cs: list[dict[str, Any]]) -> dict[str, Any]:
            return max(cs, key=lambda c: (
                int(bool(c["specificity_calibrated_ranking"])),
                int(bool(c["seam_working_pass"])), int(bool(c["minimal"])),
                int(c["noise_ranking_both_flip"]),
                float(c["min_target_margin_working"]),
                -int(c["mask_size"]), -int(c["total_changed_samples"]),
                -float(c["random_ranking_flip_rate_interval"])))
        def brief(c: dict[str, Any]) -> dict[str, Any]:
            return {
                "mask_bins": [int(x) for x in c["mask_bins"]],
                "level": level_cal(c, "calibrated"),
                "working_only": {
                    "specificity_calibrated_ranking": bool(c["specificity_calibrated_ranking"]),
                    "seam_working_pass": bool(c["seam_working_pass"]),
                    "minimal": bool(c["minimal"]),
                    "noise_ranking_both_flip": int(c["noise_ranking_both_flip"]),
                    "min_target_margin_working": float(c["min_target_margin_working"]),
                    "mask_size": int(c["mask_size"]),
                    "total_changed_samples": int(c["total_changed_samples"]),
                },
                "evaluation_gates_not_used_for_ranking": {
                    "transport_pass": bool(c["transport_pass"]),
                    "specificity_calibrated": bool(c["specificity_calibrated"]),
                    "minimal_gate": bool(c["minimal"]),
                    "seam_pass": bool(c["seam_pass"]),
                    "noise_stable": bool(c["noise_stable"]),
                    "strong_calibrated": bool(c["strong_calibrated"]),
                },
            }
        for r in records:
            if not is_issued(r):
                continue
            cs = r["candidates"]
            base = base_sel(cs)
            if level_cal(base, "calibrated") < 3:
                l3 = [c for c in cs if level_cal(c, "calibrated") >= 3]
                if l3:
                    out["L3_plus_missed"].append({
                        "pair": pair_list(pair_key(r)),
                        "selected_base": brief(base),
                        "oracle_L3_count": len(l3),
                        "oracle_L3_examples": [brief(c) for c in l3[:2]],
                    })
    return out


# ---------------------------------------------------------------------------
# Pooled descriptive summary
# ---------------------------------------------------------------------------

def build_pooled(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    order = ["motif_intervals", "local_multiscale", "raw_et", "boundary_external_phalanges"]
    all_items: list[tuple[str, tuple[int, int], int, int, int, dict[str, int]]] = []
    # (artifact, pair, base, firstfit, oracle, variant level dict)
    for key in order:
        art = results[key]
        records = art["_records"]
        for r in records:
            pk = pair_key(r)
            base_lv = art["_rc_levels"].get(pk, 0)
            ff_lv = art["_first_fit_levels"].get(pk, 0)
            orc_lv = art["_orc_levels"].get(pk, 0)
            var_lv = {v: art["_variant_levels"][v].get(pk, 0) for v in VARIANT_ORDER}
            all_items.append((key, pk, base_lv, ff_lv, orc_lv, var_lv))
    n = len(all_items)

    def counts(level_picker: Callable[[tuple], int]) -> dict[str, int]:
        vals = [level_picker(x) for x in all_items]
        return {
            "L3_plus": sum(1 for v in vals if v >= 3),
            "L4_plus": sum(1 for v in vals if v >= 4),
            "L5_plus": sum(1 for v in vals if v >= 5),
        }

    base_counts = counts(lambda x: x[2])
    ff_counts = counts(lambda x: x[3])
    orc_counts = counts(lambda x: x[4])
    var_counts: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    for v in VARIANT_ORDER:
        vc = counts(lambda x, v=v: x[5][v])
        var_counts[v] = vc
        p: dict[str, Any] = {}
        for thr, name in ((3, "L3_plus"), (4, "L4_plus"), (5, "L5_plus")):
            gained = [x for x in all_items if x[5][v] >= thr and x[2] < thr]
            lost = [x for x in all_items if x[5][v] < thr and x[2] >= thr]
            p[name] = {
                "base_count": base_counts[name],
                "variant_count": vc[name],
                "delta_count": vc[name] - base_counts[name],
                "delta_pp_all": (vc[name] - base_counts[name]) / n * 100.0,
                "gained": len(gained),
                "lost": len(lost),
                "gained_items": [[x[0], x[1][0], x[1][1]] for x in gained],
                "lost_items": [[x[0], x[1][0], x[1][1]] for x in lost],
                "exact_mcnemar_p": exact_mcnemar_p(len(gained), len(lost)),
            }
        paired[v] = p

    def gained_oracle():
        return [[x[0], x[1][0], x[1][1]] for x in all_items if x[4] >= 4 and x[2] < 4]

    return {
        "note": "Descriptive only: 4 heterogeneous artifacts (3 ElectricDevices variants + Phalanges; different candidate schemas and primary endpoints); pairs not assumed independent; not a confirmatory pooled test.",
        "n_pairs": n,
        "n_issued_total": sum(1 for key in order for r in results[key]["_records"] if is_issued(r)),
        "n_candidates_total": sum(results[k]["candidate_level_counts"]["total"] for k in order),
        "first_fit": ff_counts,
        "ranked_cal": base_counts,
        "oracle": orc_counts,
        "oracle_gap": {k: orc_counts[k] - base_counts[k] for k in ("L3_plus", "L4_plus", "L5_plus")},
        "variants": var_counts,
        "paired_vs_ranked_cal": paired,
        "oracle_gap_L4_items": gained_oracle(),
    }


# ---------------------------------------------------------------------------
# Verdict and summary writer
# ---------------------------------------------------------------------------

def build_verdict(results: dict[str, dict[str, Any]], pooled: dict[str, Any]) -> dict[str, Any]:
    per: dict[str, Any] = {}
    for key, art in results.items():
        rc = art["selectors"]["ranked_cal"]
        orc = art["selectors"]["oracle"]
        best_l4 = max(v["L4_plus"] for v in art["variant_levels_L3_L4_L5"].values())
        best_l4_names = [v for v, c in art["variant_levels_L3_L4_L5"].items()
                         if c["L4_plus"] == best_l4]
        best_l3 = max(v["L3_plus"] for v in art["variant_levels_L3_L4_L5"].values())
        best_l3_names = [v for v, c in art["variant_levels_L3_L4_L5"].items()
                         if c["L3_plus"] == best_l3]
        per[key] = {
            "ranked_cal_L3_L4_L5": [rc["L3_plus"]["count"], rc["L4_plus"]["count"], rc["L5_plus"]["count"]],
            "oracle_L3_L4_L5": [orc["L3_plus"]["count"], orc["L4_plus"]["count"], orc["L5_plus"]["count"]],
            "oracle_gap_L3_L4_L5": [art["oracle_gap"]["L3_plus"], art["oracle_gap"]["L4_plus"], art["oracle_gap"]["L5_plus"]],
            "best_variant_L4_plus_count": best_l4,
            "best_variant_L4_plus_names": best_l4_names,
            "best_variant_L4_plus_gain_vs_ranked_cal": best_l4 - rc["L4_plus"]["count"],
            "best_variant_L3_plus_count": best_l3,
            "best_variant_L3_plus_names": best_l3_names,
            "best_variant_L3_plus_gain_vs_ranked_cal": best_l3 - rc["L3_plus"]["count"],
        }
    # Dynamic verdict text built from observed numbers (kept factual).
    phal = results["boundary_external_phalanges"]
    phal_rc = per["boundary_external_phalanges"]["ranked_cal_L3_L4_L5"]
    phal_orc = per["boundary_external_phalanges"]["oracle_L3_L4_L5"]
    phal_best_l4 = per["boundary_external_phalanges"]["best_variant_L4_plus_count"]
    ed_clean = all(
        per[k]["oracle_gap_L3_L4_L5"][1] == 0 and per[k]["oracle_gap_L3_L4_L5"][2] == 0
        for k in ("motif_intervals", "local_multiscale", "raw_et")
    )
    ed_l3_gaps = {
        k: per[k]["oracle_gap_L3_L4_L5"][0]
        for k in ("motif_intervals", "local_multiscale", "raw_et")
    }
    return {
        "per_artifact": per,
        "electricdevices_L4_L5_oracle_fully_closed_by_ranked_cal": bool(ed_clean),
        "pooled_descriptive": {
            "ranked_cal_L3_L4_L5": [pooled["ranked_cal"][k] for k in ("L3_plus", "L4_plus", "L5_plus")],
            "oracle_L3_L4_L5": [pooled["oracle"][k] for k in ("L3_plus", "L4_plus", "L5_plus")],
            "oracle_gap_L3_L4_L5": [pooled["oracle_gap"][k] for k in ("L3_plus", "L4_plus", "L5_plus")],
        },
        "answer": (
            "No broad post-audit selector improvement is supported by these four artifacts. "
            "ranked_cal already matches oracle L4+/L5+ on all three ElectricDevices artifacts "
            f"(motif {per['motif_intervals']['ranked_cal_L3_L4_L5'][1]}/{per['motif_intervals']['oracle_L3_L4_L5'][1]} L4+, "
            f"{per['motif_intervals']['ranked_cal_L3_L4_L5'][2]}/{per['motif_intervals']['oracle_L3_L4_L5'][2]} L5+; "
            f"local_multiscale {per['local_multiscale']['ranked_cal_L3_L4_L5'][1]}/{per['local_multiscale']['oracle_L3_L4_L5'][1]} L4+, "
            f"{per['local_multiscale']['ranked_cal_L3_L4_L5'][2]}/{per['local_multiscale']['oracle_L3_L4_L5'][2]} L5+; "
            f"raw_et {per['raw_et']['ranked_cal_L3_L4_L5'][1]}/{per['raw_et']['oracle_L3_L4_L5'][1]} L4+, "
            f"{per['raw_et']['ranked_cal_L3_L4_L5'][2]}/{per['raw_et']['oracle_L3_L4_L5'][2]} L5+); "
            f"their remaining L3+ oracle gaps are motif {ed_l3_gaps['motif_intervals']} pair, "
            f"local_multiscale {ed_l3_gaps['local_multiscale']}, raw_et {ed_l3_gaps['raw_et']} pairs, "
            "and no pre-specified variant improves them. "
            "The only nominal L4+ oracle gap is Phalanges local-refinement (robust endpoint): "
            f"ranked_cal L3+/L4+/L5+ = {phal_rc[0]}/{phal_rc[1]}/{phal_rc[2]} vs oracle {phal_orc[0]}/{phal_orc[1]}/{phal_orc[2]} "
            f"(gaps {phal_orc[0]-phal_rc[0]}/{phal_orc[1]-phal_rc[1]}/{phal_orc[2]-phal_rc[2]}), "
            f"while the best pre-specified working-only variant reaches L4+ = {phal_best_l4}/60 "
            f"(gain {phal_best_l4-phal_rc[1]} pair only; oracle gap remains {phal_orc[1]-phal_best_l4}); "
            "the best variant for L3+ reaches only "
            f"{per['boundary_external_phalanges']['best_variant_L3_plus_count']}/60 vs oracle {phal_orc[0]}/60. "
            "Positive counts are tiny, Phalanges specificity controls are zero-flip with only 8-10 random draws, "
            "and missed-oracle candidates mostly differ on held-out transport/final seam/final specificity outcomes "
            "that working-only selectors must not use. Candidate-level evidence supports at most a small, "
            "pre-registered, TRAIN-only follow-up on Phalanges-like local-refinement candidate pools; it does not "
            "support a broad selector redesign or any held-out gate change."
        ),
        "supports_next_train_only_experiment": "weak_conditional_phalanges_like_local_candidates_only",
    }


def write_summary(report: dict[str, Any]) -> str:
    res = report["artifacts"]
    order = ["motif_intervals", "local_multiscale", "raw_et", "boundary_external_phalanges"]
    lines: list[str] = []
    lines.append("# Post-audit working-only candidate selector pilot summary (22 Dec 2026)")
    lines.append("")
    lines.append("Protocol: `artifacts/selector_pilot_2026_12_22/protocol.md`. "
                 "Bounded, read-only-data exploratory pilot on four saved report.json artifacts; "
                 "official TEST and aeon data were never loaded; no existing repository file was modified; "
                 "no commit/push. All new files are under `artifacts/selector_pilot_2026_12_22/`.")
    lines.append("")
    lines.append("## Scope, input checks, and disclosure")
    lines.append("")
    issued_desc = ", ".join(
        f"{res[k]['artifact']}={res[k]['n_issued']}" for k in order
    )
    lines.append(f"- Accepted records per input: 60 pairs each (issued: {issued_desc}); "
                 "all four inputs declare `official_test_arrays_read: false`.")
    lines.append("- `ranked_cal` currently uses **working-only** gate diagnostics: "
                 "`specificity_calibrated_ranking` (specificity_ranking), `seam_working_pass`, "
                 "`minimal`, `noise_ranking_both_flip`, plus `min_target_margin_working` and length "
                 "tie-breakers. It does not use held-out `transport_pass`, final specificity, "
                 "`seam_pass`, `noise_stable`, delay fields, or `strong_*` outcomes.")
    lines.append("- All nine proposed selector variants use only allowed working-only fields "
                 "(mapped specificity_ranking, seam_working_pass, minimal, noise_ranking_both_flip, "
                 "min_target_margin_working, length/mask_size geometry). No proposed selector uses "
                 "held-out or final-gate fields.")
    lines.append("- Schema caveats are explicit: motif is single-interval with top-25 working-margin "
                 "budget and N=100 interval-rate controls (<=0.10); local_multiscale/raw_et are all "
                 "working-success 10-bin masks where primary calibrated endpoint uses interval rate "
                 "<=0.10 while stored bin30/interval30/dual30/zero100 endpoints use zero-flip criteria; "
                 "Phalanges is local boundary-refinement around original masks with bin+interval "
                 "zero-flip controls and only ~8-10 random draws, 2 classes (no wrong-class groups), "
                 "and no single `ranked_cal` label (primary mapping is `refined_ranked_robust`).")
    lines.append("")
    lines.append("## Inputs and reproduction")
    lines.append("")
    lines.append("| Artifact | Dataset / model | Pairs (issued) | Candidates | Primary endpoint | Reported selections reproduced |")
    lines.append("|---|---|---:|---:|---|---|")
    for key in order:
        a = res[key]
        rep = report["reproduction"][key]
        lines.append(
            f"| {a['artifact']} | {a['dataset']} / {a['model']} | "
            f"{a['n_pairs']} ({a['n_issued']}) | {a['candidate_pool']['total_candidates']} | "
            f"{a['primary_endpoint']} | "
            f"{'yes (' + str(rep['n_checks']) + ' checks, ' + str(rep['n_mismatches']) + ' mismatches)' if rep['all_match'] else 'NO (' + str(rep['n_mismatches']) + ' mismatches)'} |"
        )
    lines.append("")
    mfk_local = report["reproduction"]["local_multiscale"]["mapped_explainer_key"]
    mfk_raw = report["reproduction"]["raw_et"]["mapped_explainer_key"]
    lines.append("All source-reported selection/oracle counts and pair lists reproduced exactly "
                 "(0 mismatches across all checks). Mapping notes: motif ranked_cal artifact key "
                 "matches the BeaconExplainer common key (minimal constant True); local/raw "
                 "ranked_cal artifact key selects the same candidate as the BeaconExplainer common "
                 "key on all issued pairs (0 identity differences); Phalanges `refined_ranked_*` "
                 "matches the translated key and stored selected masks (0 mask mismatches). "
                 "The source-script `first_fit` for calibrated artifacts is `candidates[0]`, which "
                 "differs in candidate identity from BeaconExplainer-style `min(total_changed_samples, "
                 f"intervals)` on {mfk_local['first_fit_identity_mismatches_artifact_cands0_vs_explainer_min_total']}/"
                 f"{res['local_multiscale']['n_issued']} local_multiscale and "
                 f"{mfk_raw['first_fit_identity_mismatches_artifact_cands0_vs_explainer_min_total']}/"
                 f"{res['raw_et']['n_issued']} raw_et issued pairs; L4+ strong counts are identical, "
                 f"but the selected level differs on {mfk_local['first_fit_level_mismatches_artifact_cands0_vs_explainer_min_total']} "
                 f"local_multiscale and {mfk_raw['first_fit_level_mismatches_artifact_cands0_vs_explainer_min_total']} "
                 "raw_et issued pair(s) (e.g. raw_et level 1 vs level 2; L3+/L4+/L5+ counts are identical "
                 "under both mappings); documented as a caveat.")
    lines.append("")
    lines.append("## Selector counts and oracle gaps (primary endpoint)")
    lines.append("")
    lines.append("Counts are out of 60 pairs (refusals count as not reaching any level); "
                 "issued-denominator counts are in `report.json`. "
                 "`ranked_cal` is the reproduced baseline; oracle = any audited candidate at level.")
    lines.append("")
    lines.append("| Artifact | ranked_cal L3+/L4+/L5+ | first_fit L3+/L4+/L5+ | oracle L3+/L4+/L5+ | oracle gap L3+/L4+/L5+ | missed pairs L4+ |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for key in order:
        a = res[key]
        def trip(s: dict[str, Any]) -> str:
            return f"{s['L3_plus']['count']}/{s['L4_plus']['count']}/{s['L5_plus']['count']}"
        missed = a["oracle_gap"]["missed_pairs_L4_plus"]
        lines.append(
            f"| {a['artifact']} | {trip(a['selectors']['ranked_cal'])} | "
            f"{trip(a['selectors']['first_fit'])} | {trip(a['selectors']['oracle'])} | "
            f"{a['oracle_gap']['L3_plus']}/{a['oracle_gap']['L4_plus']}/{a['oracle_gap']['L5_plus']} | "
            f"{missed if missed else 'none'} |"
        )
    lines.append("")
    lines.append("Selected level distributions (issued pairs) for `ranked_cal`:")
    lines.append("")
    for key in order:
        a = res[key]
        lines.append(f"- `{a['artifact']}`: {a['selectors']['ranked_cal']['level_distribution_issued']}")
    lines.append("")
    lines.append("## Pre-specified working-only selector variants (primary endpoint)")
    lines.append("")
    lines.append("Each variant is a pre-specified lexicographic order over working-only fields "
                 "(see protocol). Counts L3+/L4+/L5+ are out of 60; Δ and discordant (gained/lost) "
                 "pairs are vs `ranked_cal` at L4+ (exact two-sided McNemar p from discordant pairs). "
                 "All variants are shown; no cherry-picking.")
    lines.append("")
    for key in order:
        a = res[key]
        lines.append(f"### {a['artifact']} (primary endpoint `{a['primary_endpoint']}`)")
        lines.append("")
        lines.append("| Variant | L3+ | L4+ | L5+ | L4+ gained/lost | L4+ Δ pp (all 60) | exact McNemar p (L4+) |")
        lines.append("|---|---:|---:|---:|---|---:|---:|")
        for v in VARIANT_ORDER:
            c = a["variant_levels_L3_L4_L5"][v]
            p = a["paired_vs_ranked_cal"][v]["L4_plus"]
            lines.append(
                f"| {v} | {c['L3_plus']} | {c['L4_plus']} | {c['L5_plus']} | "
                f"{p['gained']}/{p['lost']} | {p['delta_pp_all']:+.2f} | {p['exact_mcnemar_p']:.3f} |"
            )
        lines.append("")
    ph = res["boundary_external_phalanges"]
    sm_l4 = ph["paired_vs_ranked_cal"]["seam_margin_first"]["L4_plus"]
    sm_l3 = ph["paired_vs_ranked_cal"]["seam_margin_first"]["L3_plus"]
    mf_l3 = ph["paired_vs_ranked_cal"]["margin_first"]["L3_plus"]
    ns_l4 = ph["paired_vs_ranked_cal"]["no_spec"]["L4_plus"]
    lines.append("Phalanges robust paired L3+/L4+ detail for the top variants: "
                 f"`seam_margin_first` L3+ {sm_l3['base_count']} -> {sm_l3['variant_count']} "
                 f"(gained {sm_l3['gained']}, lost {sm_l3['lost']}, exact p={sm_l3['exact_mcnemar_p']:.3f}, "
                 f"bootstrap 95% CI {sm_l3['ci95_delta_pp_all']} pp all pairs), "
                 f"L4+ {sm_l4['base_count']} -> {sm_l4['variant_count']} "
                 f"(gained {sm_l4['gained']}, lost {sm_l4['lost']}, p={sm_l4['exact_mcnemar_p']:.3f}, "
                 f"CI {sm_l4['ci95_delta_pp_all']} pp); "
                 f"`margin_first` L3+ {mf_l3['base_count']} -> {mf_l3['variant_count']} "
                 f"(gained {mf_l3['gained']}, lost {mf_l3['lost']}, p={mf_l3['exact_mcnemar_p']:.3f}) "
                 "but L4+ 2 (gained 1, lost 1); "
                 f"`no_spec` L4+ {ns_l4['base_count']} -> {ns_l4['variant_count']} "
                 f"(gained {ns_l4['gained']}, lost {ns_l4['lost']}, p={ns_l4['exact_mcnemar_p']:.3f}, "
                 f"CI {ns_l4['ci95_delta_pp_all']} pp). "
                 "No variant increases L5+ counts in any artifact (base L5+: motif 1, local 1, "
                 "raw 0, phalanges 0; some variants lose L5+). L4+ discordant pair identities and "
                 "L3+ details for every variant are in `report.json` (`paired_vs_ranked_cal` includes "
                 "gained_pairs, lost_pairs, bootstrap 95% CI, delta_pp_issued and exact p for L3+/L4+/L5+).")
    lines.append("")
    lines.append("## Schema endpoint sensitivity")
    lines.append("")
    lines.append("### Calibrated (local_multiscale, raw_et)")
    lines.append("")
    lines.append("| Artifact | Endpoint | Oracle L3+/L4+/L5+ | ranked_cal(ep) L3+/L4+/L5+ | first_fit L4+ | candidate L4+ |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for key in ("local_multiscale", "raw_et"):
        a = res[key]
        for ep in ("calibrated", "bin30", "interval30", "dual30", "zero100"):
            es = a["endpoint_sensitivity"][ep]
            def trip2(s: dict[str, Any]) -> str:
                return f"{s['L3_plus']['count']}/{s['L4_plus']['count']}/{s['L5_plus']['count']}"
            lines.append(
                f"| {a['artifact']} | {ep} | {trip2(es['oracle'])} | "
                f"{trip2(es['ranked_cal_mapped_artifact_key'])} | "
                f"{es['first_fit']['L4_plus']['count']} | {es['candidate_level_counts']['level_ge_4']} |"
            )
    lines.append("")
    lines.append("`specificity_interval30` equals `specificity_zero100`; bin30/interval30/dual30 are "
                 "zero-flip control definitions, not the calibrated rate<=0.10 endpoint. "
                 "For local_multiscale, calibrated oracle L4+/L5+ 1/1 collapses to 0/0 under "
                 "interval30/dual30/zero100; for raw_et calibrated oracle L4+ 2 collapses to 0 under "
                 "interval30/dual30/zero100 while bin30 retains 2. This is a major schema caveat.")
    lines.append("")
    lines.append("### Phalanges endpoints (bin / interval / robust)")
    lines.append("")
    lines.append("| Endpoint | Oracle L3+/L4+/L5+ | ranked_cal(ep) L3+/L4+/L5+ | original_ff L4+ | original_ranked L4+ | refined_ff L4+ | refined_ranked_bin L4+ | refined_ranked_interval L4+ | refined_ranked_robust L4+ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    a = res["boundary_external_phalanges"]
    for ep in ("bin", "interval", "robust"):
        es = a["endpoint_sensitivity"][ep]
        def trip3(s: dict[str, Any]) -> str:
            return f"{s['L3_plus']['count']}/{s['L4_plus']['count']}/{s['L5_plus']['count']}"
        sel = es["selectors"]
        lines.append(
            f"| {ep} | {trip3(es['oracle'])} | {trip3(sel['refined_ranked_' + ep])} | "
            f"{sel['original_first_fit']['L4_plus']['count']} | "
            f"{sel['original_ranked']['L4_plus']['count']} | "
            f"{sel['refined_first_fit']['L4_plus']['count']} | "
            f"{sel['refined_ranked_bin']['L4_plus']['count']} | "
            f"{sel['refined_ranked_interval']['L4_plus']['count']} | "
            f"{sel['refined_ranked_robust']['L4_plus']['count']} |"
        )
    lines.append("")
    lines.append("Phalanges L5+ is 0 for all endpoints/selectors (no strong_with_delay candidates). "
                 "Controls are zero-flip with ~8-10 random draws, so `specificity_*_pass` and "
                 "`specificity_ranking_*_pass` are noisy and not equivalent to N=100 rate<=0.10 "
                 "calibrated controls.")
    lines.append("")
    lines.append("## Pooled descriptive summary (heterogeneous; not confirmatory)")
    lines.append("")
    p = report["pooled_descriptive"]
    lines.append(f"- Pairs: {p['n_pairs']} (issued {p['n_issued_total']}); candidates: {p['n_candidates_total']}.")
    lines.append(f"- first_fit L3+/L4+/L5+: {p['first_fit']['L3_plus']}/{p['first_fit']['L4_plus']}/{p['first_fit']['L5_plus']}; "
                 f"ranked_cal: {p['ranked_cal']['L3_plus']}/{p['ranked_cal']['L4_plus']}/{p['ranked_cal']['L5_plus']}; "
                 f"oracle: {p['oracle']['L3_plus']}/{p['oracle']['L4_plus']}/{p['oracle']['L5_plus']}; "
                 f"oracle gap L3+/L4+/L5+: {p['oracle_gap']['L3_plus']}/{p['oracle_gap']['L4_plus']}/{p['oracle_gap']['L5_plus']}.")
    lines.append("- Pooled L4+ count by variant: " + ", ".join(
        f"{v}={p['variants'][v]['L4_plus']}" for v in VARIANT_ORDER
    ) + ". No variant improves pooled L4+ above ranked_cal; all nominal L4+ gap (4 pairs) is from Phalanges robust.")
    lines.append("")
    lines.append("## Missed-oracle / candidate-level evidence")
    lines.append("")
    for key in order:
        a = res[key]
        g = a["oracle_gap"]
        lines.append(f"- `{a['artifact']}`: missed L3+ pairs {g['missed_pairs_L3_plus']}; "
                     f"missed L4+ pairs {g['missed_pairs_L4_plus']}; missed L5+ pairs {g['missed_pairs_L5_plus']}.")
    lines.append("")
    lines.append("Concrete failure modes in missed pairs:")
    lines.append("- motif (20261221,4) missed L3+: `ranked_cal` selected a candidate with "
                 "`seam_working_pass=True` but `transport_pass=False`; L3+ candidates have "
                 "`transport_pass=True` but `seam_working_pass=False` and lower working margin. "
                 "Transport is held-out; dropping seam_working loses L3+ pairs elsewhere.")
    lines.append("- raw_et (20261219,0) and (20261219,3) missed L3+: selected candidates pass "
                 "working specificity ranking/seam/minimal/noise/margin ordering but fail held-out "
                 "transport; L3+ candidates either have `minimal=False` or lower margin and/or "
                 "ranking-specificity False — working-only fields do not prefer them.")
    lines.append("- Phalanges robust missed L4+ pairs (20261239,0), (20261241,1), (20261242,0), "
                 "(20261242,1): missed L4+ candidates pass final seam/specificity/transport in "
                 "different combinations, while selected candidates fail `seam_pass` (includes "
                 "held-out edits), final specificity (`specificity_pass`/interval), or transport; "
                 "several L4+ candidates have lower working margin or fail ranking specificity "
                 "(different RNG control seeds than final specificity). Example: pair (20261241,1) "
                 "selected candidate passes both ranking specificity gates but fails final "
                 "specificity, while 13 L4+ candidates pass final gates but fail ranking "
                 "specificity and have lower margin. Pair (20261242,0) is the single L4+ pair "
                 "recovered by `margin_first`/`seam_margin_first`/`no_spec` because its L4+ "
                 "candidate has slightly higher working margin (0.380 vs 0.360) but fails one "
                 "ranking specificity pass; `ranked_cal` weights ranking specificity first and "
                 "misses it. Full compact examples are in `report.json` "
                 "(`missed_oracle_pair_examples`).")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Tiny positive counts: L4+ counts per artifact are 1-8 (base) and 1-8 (oracle; "
                 "motif 8, local_multiscale 1, raw_et 2, Phalanges 6); paired differences of 1-2 pairs "
                 "are statistically uninformative (wide bootstrap "
                 "CIs; exact McNemar p is 1.0 or 0.5 for most variant comparisons and small only "
                 "for clearly harmful reorderings, e.g. motif `margin_first`/`seam_margin_first` "
                 "L4+ p=0.008 and L3+ p=0.004, `length_first` L4+ p=0.016).")
    lines.append("- Artifacts are not a common experiment: candidate pools (top-25 budget vs all "
                 "working-success vs local refinement), specificity control definitions (rate<=0.10 "
                 "vs zero-flip with ~8-10 draws), model families, datasets, and endpoints differ; "
                 "pooled rows are descriptive only and share ElectricDevices splits across 3 artifacts.")
    lines.append("- No aeon data or TEST split was loaded; only stored candidate-level summaries "
                 "were reanalysed. Candidate selector evaluation conditions on already-audited "
                 "candidates; pre-audit candidate-budget policy is out of scope.")
    lines.append("- The protocol was written after schema inspection/reproduction checks and before "
                 "the final script run; no variant was selected by outcome counts, all are reported, "
                 "and no multiple-comparison adjustment is claimed.")
    lines.append("- `wrong_any` in motif/calibrated comes from wrong-class training donor groups, not "
                 "held-out target donors; Phalanges has no wrong-class groups. Working-only here means "
                 "no held-out verification target donor or delay gate, not necessarily only the two "
                 "working target donors.")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    v = report["verdict"]
    lines.append(v["answer"])
    lines.append("")
    lines.append(f"- Supports next TRAIN-only experiment: **{v['supports_next_train_only_experiment']}**.")
    lines.append(f"- Pooled descriptive ranked_cal vs oracle L3+/L4+/L5+: "
                 f"{v['pooled_descriptive']['ranked_cal_L3_L4_L5']} vs "
                 f"{v['pooled_descriptive']['oracle_L3_L4_L5']} "
                 f"(gap {v['pooled_descriptive']['oracle_gap_L3_L4_L5']}).")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.time()
    # Read protocol for hash / existence only; never write existing files.
    protocol_sha = sha256_file(PROTOCOL_PATH) if PROTOCOL_PATH.is_file() else None

    input_meta: dict[str, Any] = {}
    raw_reports: dict[str, dict[str, Any]] = {}
    for key, cfg in INPUTS.items():
        path = ROOT / cfg["path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        rep = json.loads(path.read_text(encoding="utf-8"))
        raw_reports[key] = rep
        if rep.get("official_test_arrays_read") is not False:
            raise RuntimeError(f"{cfg['path']}: official_test_arrays_read is not false")
        input_meta[key] = {
            "path": cfg["path"],
            "sha256": sha256_file(path),
            "status": rep.get("status"),
            "dataset": rep.get("dataset"),
            "aeon_name": rep.get("aeon_name"),
            "model_kind": rep.get("model_kind", cfg["model"]),
            "official_test_arrays_read": rep.get("official_test_arrays_read"),
            "n_pairs": rep.get("n_pairs"),
            "n_records": len(rep.get("records", [])),
        }

    # Analyse artifacts
    analyses: dict[str, dict[str, Any]] = {}
    all_checks: dict[str, list[dict[str, Any]]] = {}
    analyses["motif_intervals"], all_checks["motif_intervals"] = analyse_motif(
        raw_reports["motif_intervals"], INPUTS["motif_intervals"]
    )
    analyses["local_multiscale"], all_checks["local_multiscale"] = analyse_calibrated(
        raw_reports["local_multiscale"], INPUTS["local_multiscale"]
    )
    analyses["raw_et"], all_checks["raw_et"] = analyse_calibrated(
        raw_reports["raw_et"], INPUTS["raw_et"]
    )
    analyses["boundary_external_phalanges"], all_checks["boundary_external_phalanges"] = analyse_phalanges(
        raw_reports["boundary_external_phalanges"],
        INPUTS["boundary_external_phalanges"],
    )

    # Attach raw records for pooled calculation (removed before JSON serialization)
    for key in analyses:
        analyses[key]["_records"] = raw_reports[key]["records"]

    # Add compact missed-oracle examples for motif/raw_et
    analyses["motif_intervals"]["missed_oracle_pair_examples"] = _motif_raw_missed_examples(
        "motif_intervals", raw_reports["motif_intervals"],
        raw_reports["motif_intervals"]["records"],
    )
    analyses["raw_et"]["missed_oracle_pair_examples"] = _motif_raw_missed_examples(
        "raw_et", raw_reports["raw_et"], raw_reports["raw_et"]["records"]
    )
    analyses["local_multiscale"]["missed_oracle_pair_examples"] = _motif_raw_missed_examples(
        "local_multiscale", raw_reports["local_multiscale"],
        raw_reports["local_multiscale"]["records"],
    )

    # Reproduction summaries (checks were computed inside analysis)
    reproduction: dict[str, Any] = {}
    for key in INPUTS:
        checks = all_checks[key]
        mismatches = [c for c in checks if not c["match"]]
        reproduction[key] = {
            "n_checks": len(checks),
            "n_mismatches": len(mismatches),
            "all_match": len(mismatches) == 0,
            "mismatches": mismatches,
            "checks": checks,
            "mapped_explainer_key": analyses[key]["mapped_explainer_key"],
            "reported_selection_sources": {
                "motif_intervals": "report['selections'] first_fit/ranked_cal/oracle",
                "local_multiscale": "report['selections'] first_fit/ranked_cal and report['oracles']['strong_calibrated']",
                "raw_et": "report['selections'] first_fit/ranked_cal and report['oracles']['strong_calibrated']",
                "boundary_external_phalanges": "report['selections_by_endpoint'] all 6 selectors x 3 endpoints and report['oracles_by_endpoint']",
            }[key],
        }

    # Candidate tiers reproduction checks (extra)
    for key in INPUTS:
        rep = raw_reports[key]
        if key == "motif_intervals":
            ct = rep.get("candidate_tiers", {})
            extra = [
                ("transport_pass", analyses[key]["candidate_level_counts"]["level_ge_2"], ct.get("transport_pass")),
                ("specificity_calibrated", sum(
                    1 for r in rep["records"] if is_issued(r)
                    for c in r["candidates"] if bool(c["specificity_calibrated"])
                ), ct.get("specificity_calibrated")),
                ("seam_pass", sum(
                    1 for r in rep["records"] if is_issued(r)
                    for c in r["candidates"] if bool(c["seam_pass"])
                ), ct.get("seam_pass")),
                ("noise_stable", sum(
                    1 for r in rep["records"] if is_issued(r)
                    for c in r["candidates"] if bool(c["noise_stable"])
                ), ct.get("noise_stable")),
            ]
        elif key in ("local_multiscale", "raw_et"):
            ct = rep.get("candidate_tiers", {})
            extras: list[tuple[str, Any, Any]] = [
                ("transport_pass", sum(
                    1 for r in rep["records"] if is_issued(r)
                    for c in r["candidates"] if bool(c["transport_pass"])
                ), ct.get("transport_pass")),
                ("specificity_calibrated", sum(
                    1 for r in rep["records"] if is_issued(r)
                    for c in r["candidates"] if bool(c["specificity_calibrated"])
                ), ct.get("specificity_calibrated")),
                ("minimal", sum(
                    1 for r in rep["records"] if is_issued(r)
                    for c in r["candidates"] if bool(c["minimal"])
                ), ct.get("minimal")),
                ("seam_pass", sum(
                    1 for r in rep["records"] if is_issued(r)
                    for c in r["candidates"] if bool(c["seam_pass"])
                ), ct.get("seam_pass")),
                ("noise_stable", sum(
                    1 for r in rep["records"] if is_issued(r)
                    for c in r["candidates"] if bool(c["noise_stable"])
                ), ct.get("noise_stable")),
            ]
            extra = extras
        else:
            ct = rep.get("candidate_tiers_local", {})
            issued_cands = [c for r in rep["records"] if is_issued(r) for c in r["candidates"]]
            extra = [
                ("transport_pass", sum(1 for c in issued_cands if bool(c["transport_pass"])), ct.get("transport_pass")),
                ("specificity_bin_pass", sum(1 for c in issued_cands if bool(c["specificity_pass"])), ct.get("specificity_bin_pass")),
                ("specificity_interval_pass", sum(1 for c in issued_cands if bool(c["specificity_interval_pass"])), ct.get("specificity_interval_pass")),
                ("specificity_both_pass", sum(1 for c in issued_cands if bool(c["specificity_pass"] and c["specificity_interval_pass"])), ct.get("specificity_both_pass")),
                ("minimal", sum(1 for c in issued_cands if bool(c["minimal"])), ct.get("minimal")),
                ("seam_pass", sum(1 for c in issued_cands if bool(c["seam_pass"])), ct.get("seam_pass")),
                ("noise_stable", sum(1 for c in issued_cands if bool(c["noise_stable"])), ct.get("noise_stable")),
                ("strong_with_delay_bin", sum(1 for c in issued_cands if bool(c["strong_with_delay"])), ct.get("strong_with_delay_bin")),
                ("strong_with_delay_robust", sum(1 for c in issued_cands if bool(c["strong_with_delay_robust"])), ct.get("strong_with_delay_robust")),
            ]
        for name, rec_v, reported_v in extra:
            add_check(reproduction[key]["checks"], f"candidate_tiers.{name}", rec_v, reported_v)
        reproduction[key]["n_checks"] = len(reproduction[key]["checks"])
        reproduction[key]["n_mismatches"] = sum(1 for c in reproduction[key]["checks"] if not c["match"])
        reproduction[key]["all_match"] = reproduction[key]["n_mismatches"] == 0
        reproduction[key]["mismatches"] = [c for c in reproduction[key]["checks"] if not c["match"]]

    # Candidate-pool checks
    pool_checks: dict[str, Any] = {}
    for key in INPUTS:
        rep = raw_reports[key]
        n_issued_counts = sum(1 for r in rep["records"] if is_issued(r))
        if key == "motif_intervals":
            expected_issued = rep.get("n_issued")
        elif key == "boundary_external_phalanges":
            expected_issued = rep.get("n_issued_baseline")
        else:
            expected_issued = rep.get("selections", {}).get("first_fit", {}).get("n_issued")
        ct_total = (
            rep.get("candidate_tiers", {}).get("total")
            if key != "boundary_external_phalanges"
            else rep.get("candidate_tiers_local", {}).get("total")
        )
        pool_checks[key] = {
            "n_records": len(rep["records"]),
            "unique_pairs": len({pair_key(r) for r in rep["records"]}),
            "n_issued_recomputed": n_issued_counts,
            "n_issued_reported": expected_issued,
            "issued_match": n_issued_counts == expected_issued,
            "total_candidates_recomputed": sum(
                len(r["candidates"]) for r in rep["records"] if is_issued(r)
            ),
            "total_candidates_reported": ct_total,
            "candidates_total_match": (
                sum(len(r["candidates"]) for r in rep["records"] if is_issued(r))
                == ct_total
            ),
        }

    # Pooled descriptive
    pooled = build_pooled(analyses)

    # Remove internal fields for serialization
    public_artifacts: dict[str, Any] = {}
    for key in INPUTS:
        public_artifacts[key] = {
            k: v for k, v in analyses[key].items() if not k.startswith("_")
        }

    verdict = build_verdict(analyses, pooled)
    report: dict[str, Any] = {
        "status": "complete_exploratory_pilot",
        "pilot": "post_audit_working_only_candidate_selector_pilot_2026_12_22",
        "date": "2026-12-22",
        "protocol": "artifacts/selector_pilot_2026_12_22/protocol.md",
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "aeon_data_loaded": False,
        "no_existing_files_modified": True,
        "no_commit_or_push": True,
        "wall_seconds": round(time.time() - t0, 3),
        "inputs": input_meta,
        "input_checks": pool_checks,
        "all_input_checks_pass": all(
            c["n_records"] == 60 and c["unique_pairs"] == 60
            and c["issued_match"] and c["candidates_total_match"]
            for c in pool_checks.values()
        ),
        "definitions": {
            "levels": {
                "L0": "refusal / no audited candidate",
                "L1": "issued candidate (flips both working donors by construction)",
                "L2": "L1 + transport_pass (held-out donors)",
                "L3": "L2 + final specificity pass for schema/endpoint",
                "L4": "L3 + minimal + seam_pass + noise_stable (= stored strong_except_delay* / strong_calibrated)",
                "L5": "L4 + delay_pass_unchanged (= stored strong_with_delay* / strong_calibrated_with_delay)",
                "L3_plus": "level >= 3",
                "L4_plus": "level >= 4 (= strong_except_delay; L4+ name)",
                "L5_plus": "level >= 5 (= strong_with_delay; L5+ name)",
            },
            "denominators": "counts over all 60 pairs per artifact (refusals count as 0), plus rate_issued over issued pairs",
            "working_only_fields_used_in_selectors": [
                "specificity_calibrated_ranking (motif/calibrated) or specificity_ranking_pass / specificity_ranking_interval_pass (phalanges endpoints)",
                "seam_working_pass",
                "minimal",
                "noise_ranking_both_flip",
                "min_target_margin_working",
                "length / total_changed_samples / mask_size / intervals geometry",
            ],
            "excluded_from_selector_ranking": [
                "transport_pass (held-out donors)",
                "specificity_calibrated / specificity_pass / specificity_interval_pass / specificity_bin30 / specificity_interval30 / specificity_dual30 / specificity_zero100 (final specificity)",
                "seam_pass (uses held-out donor edits), seam_max_ratio_q99, range_out_values (working+held-out edits)",
                "noise_stable (final noise seeds)",
                "delay_pass_unchanged / delay_pass_equivariant (delay gate)",
                "all strong_* outcome fields",
            ],
            "ranked_cal_disclosure": (
                "Current BeaconExplainer._select_candidate 'ranked_cal' uses only working-only gate diagnostics: "
                "specificity_calibrated_ranking (specificity_ranking), seam_working_pass, minimal, "
                "noise_ranking_both_flip, plus min_target_margin_working and -total_samples tie-break; "
                "it does NOT use held-out transport/specificity final/seam final/noise final/delay gates."
            ),
            "schema_caveat_summary": {
                "motif_intervals": "single interval; N=100 interval controls rate<=0.10; top-25 working-margin budget; minimal constant True; no bin30/dual30 fields",
                "local_multiscale/raw_et": "10-bin all-working-success candidates; primary calibrated interval rate<=0.10 endpoint; stored bin30/interval30/dual30/zero100 endpoints use zero-flip controls (not rate<=0.10); specificity_interval30==specificity_zero100",
                "boundary_external_phalanges": "local refinement incl. originals; bin+interval zero-flip controls with only ~8-10 random draws; 2 classes/no wrong-class groups; endpoints bin/interval/robust; no single ranked_cal label (primary refined_ranked_robust)",
            },
        },
        "selector_variants": {
            name: {
                "key_expression": VARIANTS[name][0],
                "fields": [
                    "spec_rank", "seam_working_pass", "minimal",
                    "noise_ranking_both_flip", "min_target_margin_working",
                    "total_changed_samples/length", "mask_size",
                ],
                "working_only": True,
            } for name in VARIANT_ORDER
        },
        "selector_variant_order": VARIANT_ORDER,
        "reproduction": reproduction,
        "artifacts": public_artifacts,
        "pooled_descriptive": pooled,
        "verdict": verdict,
    }

    # Write report.json (new file in own directory only)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(write_summary(report), encoding="utf-8")

    print(json.dumps({
        "status": report["status"],
        "wall_seconds": report["wall_seconds"],
        "all_input_checks_pass": report["all_input_checks_pass"],
        "reproduction_mismatches": {
            k: reproduction[k]["n_mismatches"] for k in reproduction
        },
        "pooled_descriptive": report["pooled_descriptive"]["ranked_cal"],
        "pooled_oracle": report["pooled_descriptive"]["oracle"],
        "verdict_support": verdict["supports_next_train_only_experiment"],
        "outputs": [str(REPORT_PATH), str(SUMMARY_PATH)],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
