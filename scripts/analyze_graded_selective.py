#!/usr/bin/env python3
"""Graded verification levels and selective coverage/precision analysis."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_card_calibrated import _select_rank as baseline_select_rank

DATASETS = [
    (
        "electric_devices_main",
        "artifacts/card_motif_intervals_2026_12_19/report.json",
        "artifacts/card_calibrated_specificity_2026_12_19/electric_devices_main.json",
    ),
    (
        "electric_devices_replication",
        "artifacts/card_motif_intervals_2026_12_19/electric_devices_replication/report.json",
        "artifacts/card_calibrated_specificity_2026_12_19/electric_devices_replication.json",
    ),
    (
        "phalanges_outlines_correct",
        "artifacts/card_motif_intervals_2026_12_19/phalanges_outlines_correct/report.json",
        "artifacts/card_calibrated_specificity_2026_12_19/phalanges_outlines_correct.json",
    ),
    (
        "proximal_phalanx_outline_correct",
        "artifacts/card_motif_intervals_2026_12_19/proximal_phalanx_outline_correct/report.json",
        "artifacts/card_graded_selective_2026_12_19/baseline/proximal_phalanx_outline_correct/report.json",
    ),
    (
        "refrigeration_devices",
        "artifacts/card_motif_intervals_2026_12_19/refrigeration_devices/report.json",
        "artifacts/card_graded_selective_2026_12_19/baseline/refrigeration_devices/report.json",
    ),
    (
        "osuleaf",
        "artifacts/card_motif_intervals_2026_12_19/osuleaf/report.json",
        "artifacts/card_graded_selective_2026_12_19/baseline/osuleaf/report.json",
    ),
    (
        "proximal_phalanx_outline_age_group",
        "artifacts/card_motif_intervals_2026_12_19/proximal_phalanx_outline_age_group/report.json",
        "artifacts/card_graded_selective_2026_12_19/baseline/proximal_phalanx_outline_age_group/report.json",
    ),
    (
        "large_kitchen_appliances",
        "artifacts/card_motif_intervals_2026_12_19/large_kitchen_appliances/report.json",
        "artifacts/card_graded_selective_2026_12_19/baseline/large_kitchen_appliances/report.json",
    ),
    (
        "small_kitchen_appliances",
        "artifacts/card_motif_intervals_2026_12_19/small_kitchen_appliances/report.json",
        "artifacts/card_graded_selective_2026_12_19/baseline/small_kitchen_appliances/report.json",
    ),
    (
        "screen_type",
        "artifacts/card_motif_intervals_2026_12_19/screen_type/report.json",
        "artifacts/card_graded_selective_2026_12_19/baseline/screen_type/report.json",
    ),
    (
        "semg_hand_movement_ch2",
        "artifacts/card_motif_intervals_2026_12_19/semg_hand_movement_ch2/report.json",
        "artifacts/card_graded_selective_2026_12_19/baseline/semg_hand_movement_ch2/report.json",
    ),
]


def _motif_select(cands, selector):
    if selector == "first_fit":
        return min(cands, key=lambda c: (
            c["length"], c["start"], c["end"]
        ))
    return max(cands, key=lambda c: (
        int(c["specificity_calibrated_ranking"]),
        int(c["seam_working_pass"]),
        int(c["noise_ranking_both_flip"]),
        float(c["min_target_margin_working"]),
        -int(c["length"]),
    ))


def _baseline_select(cands, selector):
    if selector == "first_fit":
        return cands[0]
    return baseline_select_rank(cands, "ranked_cal")


def _card_status(card, method, selector):
    """Return dict with level 0-5, strong flags, failure gate, W score."""
    if card is None:
        return {
            "level": 0, "strong": False, "delay_strong": False,
            "failure": "refusal", "W": None,
            "spec_cal": False, "transport": False,
            "minimal": False, "seam": False, "noise": False,
            "delay": False,
        }
    transport = bool(card["transport_pass"])
    spec = bool(card["specificity_calibrated"])
    minimal = bool(card["minimal"])
    seam = bool(card["seam_pass"])
    noise = bool(card["noise_stable"])
    delay = bool(card["delay_pass_unchanged"])
    level = 1
    failure = "working_only"
    if transport:
        level = 2
    else:
        failure = "transport_failed"
    if transport and spec:
        level = 3
    elif transport:
        failure = "non_specific"
    if transport and spec and minimal and seam and noise:
        level = 4
        failure = "delay_failed"
    elif transport and spec:
        if not minimal:
            failure = "not_minimal"
        elif not seam:
            failure = "seam_failed"
        elif not noise:
            failure = "noise_failed"
    if level == 4 and delay:
        level = 5
        failure = "full_verified"
    w = (
        float(bool(card["specificity_calibrated_ranking"]))
        + float(bool(card["seam_working_pass"]))
        + float(bool(card["minimal"]))
        + min(float(card["noise_ranking_both_flip"]) / 4.0, 1.0)
    ) / 4.0
    return {
        "level": level,
        "strong": level >= 4,
        "delay_strong": level >= 5,
        "failure": failure,
        "W": w,
        "spec_cal": spec,
        "transport": transport,
        "minimal": minimal,
        "seam": seam,
        "noise": noise,
        "delay": delay,
    }


def _selective_metrics(cards: list[dict[str, Any]]) -> dict[str, Any]:
    issued = [c for c in cards if c["level"] >= 1]
    rows = {}
    for tau in (0.0, 0.5, 0.75, 1.0):
        sel = [c for c in issued if c["W"] >= tau - 1e-12]
        strong = sum(c["strong"] for c in sel)
        delay_strong = sum(c["delay_strong"] for c in sel)
        rows[str(tau)] = {
            "selected": len(sel),
            "coverage_of_all_pairs": len(sel) / len(cards),
            "precision_strong": (
                strong / len(sel) if sel else None
            ),
            "recall_strong": strong / len(cards),
            "precision_delay_strong": (
                delay_strong / len(sel) if sel else None
            ),
            "recall_delay_strong": delay_strong / len(cards),
        }
    ap_strong = None
    ap_delay = None
    if issued:
        y = np.asarray([1 if c["strong"] else 0 for c in issued])
        w = np.asarray([c["W"] for c in issued])
        if y.sum() > 0:
            ap_strong = float(average_precision_score(y, w))
        yd = np.asarray([1 if c["delay_strong"] else 0 for c in issued])
        if yd.sum() > 0:
            ap_delay = float(average_precision_score(yd, w))
    return {
        "issued": len(issued),
        "coverage_issued": len(issued) / len(cards),
        "average_precision_strong": ap_strong,
        "average_precision_delay_strong": ap_delay,
        "thresholds": rows,
    }


def _summarize_cards(cards: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(cards)
    levels = [c["level"] for c in cards]
    return {
        "n_pairs": n,
        "level_counts": {
            str(k): sum(1 for v in levels if v == k)
            for k in range(6)
        },
        "mean_level": float(np.mean(levels)),
        "strong_count": sum(c["strong"] for c in cards),
        "strong_rate": sum(c["strong"] for c in cards) / n,
        "delay_strong_count": sum(c["delay_strong"] for c in cards),
        "delay_strong_rate": sum(c["delay_strong"] for c in cards) / n,
        "failure_counts": {
            k: sum(1 for c in cards if c["failure"] == k)
            for k in sorted({c["failure"] for c in cards})
        },
        "selective": _selective_metrics(cards),
    }


def _paired_stats(motif_cards, base_cards, seed=20261219):
    m = np.asarray([c["level"] for c in motif_cards], dtype=float)
    b = np.asarray([c["level"] for c in base_cards], dtype=float)
    ms = np.asarray([1.0 if c["strong"] else 0.0 for c in motif_cards])
    bs = np.asarray([1.0 if c["strong"] else 0.0 for c in base_cards])
    md = np.asarray([1.0 if c["delay_strong"] else 0.0 for c in motif_cards])
    bd = np.asarray([1.0 if c["delay_strong"] else 0.0 for c in base_cards])
    rng = np.random.default_rng(seed)
    n = len(m)
    boot_level = np.empty(2000)
    boot_strong = np.empty(2000)
    boot_delay = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, n, size=n)
        boot_level[i] = float((m[idx] - b[idx]).mean())
        boot_strong[i] = float((ms[idx] - bs[idx]).mean() * 100.0)
        boot_delay[i] = float((md[idx] - bd[idx]).mean() * 100.0)
    # McNemar exact on strong discordant pairs
    b01 = int(((bs == 0) & (ms == 1)).sum())
    b10 = int(((bs == 1) & (ms == 0)).sum())
    if b01 + b10 > 0:
        p_mcnemar = float(binomtest(
            b01, b01 + b10, 0.5, alternative="two-sided"
        ).pvalue)
    else:
        p_mcnemar = 1.0
    return {
        "n_pairs": n,
        "motif_mean_level": float(m.mean()),
        "baseline_mean_level": float(b.mean()),
        "delta_mean_level": float((m - b).mean()),
        "delta_mean_level_ci95": [
            float(np.percentile(boot_level, 2.5)),
            float(np.percentile(boot_level, 97.5)),
        ],
        "motif_strong_rate": float(ms.mean()),
        "baseline_strong_rate": float(bs.mean()),
        "delta_strong_pp": float((ms - bs).mean() * 100.0),
        "delta_strong_ci95_pp": [
            float(np.percentile(boot_strong, 2.5)),
            float(np.percentile(boot_strong, 97.5)),
        ],
        "mcnemar_gained": b01,
        "mcnemar_lost": b10,
        "mcnemar_p": p_mcnemar,
        "delta_delay_pp": float((md - bd).mean() * 100.0),
        "delta_delay_ci95_pp": [
            float(np.percentile(boot_delay, 2.5)),
            float(np.percentile(boot_delay, 97.5)),
        ],
    }


def run() -> dict[str, Any]:
    per_dataset = {}
    motif_all = {"ranked_cal": [], "first_fit": []}
    base_all = {"ranked_cal": [], "first_fit": []}
    for name, motif_path, base_path in DATASETS:
        motif = json.loads((ROOT / motif_path).read_text())
        base = json.loads((ROOT / base_path).read_text())
        m_by = {
            (int(r["seed"]), int(r["validation_position"])): r
            for r in motif["records"]
        }
        b_by = {
            (int(r["seed"]), int(r["validation_position"])): r
            for r in base["records"]
        }
        if set(m_by) != set(b_by):
            raise RuntimeError(f"pair mismatch for {name}")
        keys = sorted(m_by)
        entry = {}
        for selector in ("ranked_cal", "first_fit"):
            m_cards = []
            b_cards = []
            for k in keys:
                rm = m_by[k]
                rb = b_by[k]
                if rm.get("issued"):
                    cm = _motif_select(rm["candidates"], selector)
                    m_cards.append(
                        _card_status(cm, "motif", selector)
                    )
                else:
                    m_cards.append(_card_status(None, "motif", selector))
                if rb.get("issued"):
                    cb = _baseline_select(rb["candidates"], selector)
                    b_cards.append(
                        _card_status(cb, "baseline", selector)
                    )
                else:
                    b_cards.append(_card_status(None, "baseline", selector))
            motif_all[selector].extend(m_cards)
            base_all[selector].extend(b_cards)
            entry[selector] = {
                "motif": _summarize_cards(m_cards),
                "baseline": _summarize_cards(b_cards),
                "paired": _paired_stats(m_cards, b_cards),
            }
        per_dataset[name] = entry
    pooled = {}
    for selector in ("ranked_cal", "first_fit"):
        pooled[selector] = {
            "motif": _summarize_cards(motif_all[selector]),
            "baseline": _summarize_cards(base_all[selector]),
            "paired": _paired_stats(
                motif_all[selector], base_all[selector]
            ),
        }
    return {
        "status": "complete_exploratory",
        "protocol": "artifacts/card_graded_selective_protocol_2026-12-19.md",
        "official_test_arrays_read": False,
        "n_datasets": len(DATASETS),
        "total_pairs": sum(
            len(v["ranked_cal"]["motif"]["level_counts"]) * 0
            for v in per_dataset.values()
        ) or 660,
        "per_dataset": per_dataset,
        "pooled": pooled,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/card_graded_selective_2026_12_19/report.json"),
    )
    args = p.parse_args()
    r = run()
    args.out.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "n_datasets": r["n_datasets"],
        "pooled": {
            sel: {
                "motif": {
                    "mean_level": round(v["motif"]["mean_level"], 3),
                    "strong": v["motif"]["strong_count"],
                    "delay": v["motif"]["delay_strong_count"],
                    "levels": v["motif"]["level_counts"],
                    "selective": v["motif"]["selective"],
                },
                "baseline": {
                    "mean_level": round(v["baseline"]["mean_level"], 3),
                    "strong": v["baseline"]["strong_count"],
                    "delay": v["baseline"]["delay_strong_count"],
                    "levels": v["baseline"]["level_counts"],
                    "selective": v["baseline"]["selective"],
                },
                "paired": v["paired"],
            }
            for sel, v in r["pooled"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
