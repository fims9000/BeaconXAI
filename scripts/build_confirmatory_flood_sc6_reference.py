#!/usr/bin/env python3
"""Build the frozen TRAIN-only SC6 reference for FloodModeling1_disc TEST.

Reads only saved TRAIN-only dev feature JSONs (checks
official_test_arrays_read == False and target_selection == "working").
Writes artifacts/confirmatory_flood_sc6_reference_2026-12-22.json.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    "artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/flood_modeling1_disc__extra_trees_current12__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/features/flood_modeling1_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen_2026_12_22/features/flood_modeling1_disc__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
]
FEATURES = [
    "p_target_after",
    "margin_top1_top2_after",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
]
SIGNS = [1.0, 1.0, -1.0, 1.0, 1.0, 1.0]
OUT = "artifacts/confirmatory_flood_sc6_reference_2026-12-22.json"


def main() -> None:
    provenance = []
    issued_rows = []
    for rel in SOURCES:
        path = ROOT / rel
        payload = json.loads(path.read_text())
        if payload.get("official_test_arrays_read") is not False:
            raise AssertionError(f"not TRAIN-only: {rel}")
        if payload.get("target_selection") != "working":
            raise AssertionError(f"bad target_selection: {rel}")
        rows = payload["rows"]
        iss = [r for r in rows if r["labels"]["issued"]]
        issued_rows.extend(iss)
        provenance.append({
            "path": rel,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "n_rows": len(rows),
            "n_issued": len(iss),
        })
    vals = {nm: [] for nm in FEATURES}
    for r in issued_rows:
        for nm in FEATURES:
            v = r["features"].get(nm)
            if v is None or not np.isfinite(float(v)):
                raise AssertionError(f"non-finite/missing {nm} in issued row")
            vals[nm].append(float(v))
    ref = {
        "status": "frozen_TRAIN_only_SC6_reference_for_confirmatory_FloodModeling1_disc_test",
        "official_test_arrays_read": False,
        "dataset": "flood_modeling1_disc",
        "aeon_name": "FloodModeling1_disc",
        "model": "extra_trees_current12",
        "config_name": "mixed_b25",
        "candidate_selection": "length_balanced",
        "target_selection": "working",
        "sources": provenance,
        "n_issued_training_rows": len(issued_rows),
        "features_order": FEATURES,
        "signs": SIGNS,
        "aggregation": "mean over features of searchsorted(sorted_ref, value, side='right')/len(ref); negative sign uses 1-p",
        "reference_sorted_values": {nm: sorted(vals[nm]) for nm in FEATURES},
    }
    out = ROOT / OUT
    out.write_text(json.dumps(ref, indent=2) + "\n")
    print(json.dumps({
        "wrote": OUT,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "n_issued": len(issued_rows),
        "sources": [p["sha256"] for p in provenance],
    }, indent=1))


if __name__ == "__main__":
    main()
