import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_replication_candidate_negative_report():
    r = json.loads(
        (ROOT / "artifacts/replication_candidate_2026_12_19/report.json").read_text()
    )
    assert r["official_test_arrays_read"] is False
    assert r["loader_rejects_non_train"] is True
    assert r["n_blocks"] == 24
    assert set(r["fixed_recipe"].keys()) >= {
        "feature_names", "C", "threshold", "topup_min_coverage"
    }
    assert r["fixed_recipe"]["C"] == 0.03
    blocks = r["blocks"]
    assert len(blocks) == 24
    assert all(
        b["gate"]["primary_crossfit_both_cv"] is False for b in blocks
    )
    # Best near-miss L3+ count is 25/60 for DistalPhalanxOutlineAgeGroup ET short7.
    distal = [
        b for b in blocks
        if b["dataset"] == "distal_phalanx_outline_age_group"
        and b["model"] == "extra_trees_current12"
        and b["config_name"] == "short7_b25"
    ]
    assert len(distal) == 1
    assert distal[0]["L3_count"] == 25
    assert distal[0]["L4_count"] == 3
    summary = (
        ROOT / "artifacts/replication_candidate_2026_12_19/summary.md"
    ).read_text()
    assert "0/24" in summary or "No block meets" in summary
    doc = (ROOT / "docs/beacon_2026/replication_negative_ru.md").read_text()
    assert "0 из 24" in doc or "0/24" in doc
