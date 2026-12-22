#!/usr/bin/env python3
"""Analyze 5-seed 60-card TRAIN dev blocks with frozen SC-core cross-fit logic.

Imports the unmodified `artifacts/next_clean_candidate_2026_12_19/
analyze_selective.py` evaluation code (SC-core/SC-full LOSO and window-grouped
cross-fit, W thresholds, top-25% selective metrics) and writes our report.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN_ANALYSIS = ROOT / "artifacts/next_clean_candidate_2026_12_19/analyze_selective.py"


def _load_frozen_analysis():
    spec = importlib.util.spec_from_file_location(
        "expanded_frozen_analyze_selective", FROZEN_ANALYSIS
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features-dir", type=Path, default=HERE / "dev" / "features")
    p.add_argument("--out", type=Path, default=HERE / "dev_report.json")
    args = p.parse_args()
    frozen = _load_frozen_analysis()
    files = sorted(Path(args.features_dir).glob("*.json"))
    if not files:
        raise SystemExit(f"no feature files in {args.features_dir}")
    blocks = {}
    compact = []
    for fp in files:
        payload = json.loads(fp.read_text())
        if payload.get("official_test_arrays_read") is not False:
            raise ValueError(f"bad official_test_arrays_read in {fp}")
        if payload.get("target_selection") != "working":
            raise ValueError(f"bad target_selection in {fp}")
        res = frozen.analyze_block(payload)
        blocks[res["block_key"]] = res
        wl3 = res["w_thresholds"]["L3"]["1.00"]
        wl4 = res["w_thresholds"]["L4"]["1.00"]
        top_w = res["simple_scores"]["W"]["L3"]["top25_seed_stratified"]
        top_gf = res["simple_scores"]["gf_min_margin"]["L3"]["top25_seed_stratified"]
        top_cc = res["crossfit"]["SC_core"]["L3"]["top25_seed_stratified"]
        top_cf = res["crossfit"]["SC_full"]["L3"]["top25_seed_stratified"]
        top_cc4 = res["crossfit"]["SC_core"]["L4"]["top25_seed_stratified"]
        wg_cc = res["crossfit_window_grouped"]["SC_core"]["L3"]["top25_seed_stratified"]
        wg_cf = res["crossfit_window_grouped"]["SC_full"]["L3"]["top25_seed_stratified"]
        wg_cc4 = res["crossfit_window_grouped"]["SC_core"]["L4"]["top25_seed_stratified"]
        top25_p = res["simple_scores"]["W"]["L4"]["top25_seed_stratified"]
        compact.append({
            "block_key": res["block_key"],
            "dataset": res["dataset"],
            "model": res["model"],
            "config_name": res["config_name"],
            "candidate_selection": res["candidate_selection"],
            "issued": res["issued_count"],
            "L3": res["L3_count"], "L3_rate": res["L3_rate"],
            "L4": res["L4_count"], "L4_rate": res["L4_rate"],
            "L5": res["L5_count"], "L5_rate": res["L5_rate"],
            "val_acc": res["model_accuracy"]["val_accuracy_mean"],
            "donor_acc": res["model_accuracy"]["donor_accuracy_mean"],
            "W1_L3": [wl3["hits"], wl3["selected"], wl3["coverage"], wl3["precision"]],
            "W1_L4": [wl4["hits"], wl4["selected"], wl4["coverage"], wl4["precision"]],
            "top25_W_L3": [top_w["hits"], top_w["k"], top_w["precision"], top_w["n_seeds_ge_0_80"]],
            "top25_W_L4": [top25_p["hits"], top25_p["k"], top25_p["precision"], top25_p["n_seeds_ge_0_80"]],
            "top25_gf_L3": [top_gf["hits"], top_gf["k"], top_gf["precision"], top_gf["n_seeds_ge_0_80"]],
            "top25_SCcore_L3": [top_cc["hits"], top_cc["k"], top_cc["precision"], top_cc["n_seeds_ge_0_80"], top_cc["n_true_classes_with_hits"]],
            "top25_SCfull_L3": [top_cf["hits"], top_cf["k"], top_cf["precision"], top_cf["n_seeds_ge_0_80"], top_cf["n_true_classes_with_hits"]],
            "top25_SCcore_L4": [top_cc4["hits"], top_cc4["k"], top_cc4["precision"], top_cc4["n_seeds_ge_0_80"]],
            "top25_wg_SCcore_L3": [wg_cc["hits"], wg_cc["k"], wg_cc["precision"], wg_cc["n_seeds_ge_0_80"]],
            "top25_wg_SCfull_L3": [wg_cf["hits"], wg_cf["k"], wg_cf["precision"], wg_cf["n_seeds_ge_0_80"]],
            "top25_wg_SCcore_L4": [wg_cc4["hits"], wg_cc4["k"], wg_cc4["precision"], wg_cc4["n_seeds_ge_0_80"]],
            "n_unique_windows": res["n_unique_train_windows"],
            "any_gate_pass": res["any_gate_pass"],
            "gate_checks": res["gate_checks"],
            "mean_calls": res["mean_model_calls"],
            "mean_s_per_card": res["mean_seconds_per_card"],
            "wall_seconds": res["wall_seconds"],
        })
        print(json.dumps(compact[-1]), flush=True)
    report = {
        "protocol": "artifacts/expanded_fresh_search_2026_12_22/protocol.md",
        "official_test_arrays_read": False,
        "target_selection": "working",
        "candidate_selection": "length_balanced",
        "frozen_analysis_imported": "artifacts/next_clean_candidate_2026_12_19/analyze_selective.py",
        "n_blocks": len(blocks),
        "compact": compact,
        "blocks": blocks,
    }
    Path(args.out).write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(json.dumps({
        "wrote": str(Path(args.out).relative_to(ROOT)),
        "n_blocks": len(blocks),
        "any_gate_pass_blocks": [c["block_key"] for c in compact if c["any_gate_pass"]],
    }, indent=2))


if __name__ == "__main__":
    main()
