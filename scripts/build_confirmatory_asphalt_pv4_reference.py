#!/usr/bin/env python3
"""Build frozen TRAIN-only PV4 reference for AsphaltRegularityUni TEST."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev/features/asphalt_regularity_uni__extra_trees_current12__mixed_b25__length_balanced.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_regularity_uni__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    "artifacts/tsc_missing_metadata_screen3_2026_12_22/dev_extra/features/asphalt_regularity_uni__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
]
FEATURES = ["dist_work_ratio_target_pool", "cand_margin_std", "donor_p_target_work_mean"]
SIGNS = [1.0, 1.0, 1.0]
OUT = "artifacts/confirmatory_asphalt_pv4_reference_2026-12-22.json"


def main() -> None:
    prov, issued = [], []
    for rel in SOURCES:
        p = ROOT / rel
        d = json.loads(p.read_text())
        assert d.get("official_test_arrays_read") is False, rel
        assert d.get("target_selection") == "working", rel
        iss = [r for r in d["rows"] if r["labels"]["issued"]]
        issued.extend(iss)
        prov.append({"path": rel, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_rows": len(d["rows"]), "n_issued": len(iss)})
    vals = {nm: [] for nm in FEATURES}
    for r in issued:
        for nm in FEATURES:
            v = r["features"].get(nm)
            assert v is not None and np.isfinite(float(v)), f"bad {nm}"
            vals[nm].append(float(v))
    ref = {
        "status": "frozen_TRAIN_only_PV4_reference_for_confirmatory_AsphaltRegularityUni_test",
        "official_test_arrays_read": False,
        "dataset": "asphalt_regularity_uni", "aeon_name": "AsphaltRegularityUni",
        "model": "extra_trees_current12", "config_name": "mixed_b25",
        "candidate_selection": "length_balanced", "target_selection": "working",
        "sources": prov, "n_issued_training_rows": len(issued),
        "features_order": FEATURES, "signs": SIGNS,
        "aggregation": "mean over features of searchsorted(sorted_ref, value, side='right')/len(ref)",
        "reference_sorted_values": {nm: sorted(vals[nm]) for nm in FEATURES},
    }
    out = ROOT / OUT
    out.write_text(json.dumps(ref, indent=2) + "\n")
    print(json.dumps({"wrote": OUT, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "n_issued": len(issued), "sources": [p["sha256"] for p in prov]}, indent=1))


if __name__ == "__main__":
    main()
