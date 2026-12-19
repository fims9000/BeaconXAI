import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_competitor_baselines_report_and_negative_ablation():
    r = json.loads(
        (
            ROOT / "artifacts/competitor_baselines_2026_12_19/report.json"
        ).read_text()
    )
    assert r["status"] == "complete_exploratory"
    assert r["official_test_arrays_read"] is False
    assert r["budget_cap_per_case"] == 5000
    assert len(r["rows"]) == 900
    assert len(r["summary"]) == 3
    assert set(r["methods"]) == {
        "beacon_fixed", "random_geometry_matched",
        "native_guide_occlusion", "shap_interval_donor",
        "lime_interval_donor",
    }
    # All rows within cap and all actual calls <= cap.
    assert max(x["model_calls"] for x in r["rows"]) <= 5000
    # Pooled table must preserve the honest random-matched ablation result:
    # random candidate auditing >= margin-ranked beacon_fixed on L4+.
    def pooled(method, key):
        return sum(
            combo[method]["summary"][key]
            for combo in r["summary"].values()
        )
    assert pooled("beacon_fixed", "L4plus_count") == 63
    assert pooled("random_geometry_matched", "L4plus_count") == 65
    assert pooled("random_geometry_matched", "L3plus_count") == 82
    assert pooled("beacon_fixed", "L3plus_count") == 74
    # Proxies have high raw validity but much lower verified L4+.
    assert pooled("native_guide_occlusion", "raw_flip_count") == 180
    assert pooled("native_guide_occlusion", "L4plus_count") == 16
    assert pooled("shap_interval_donor", "L4plus_count") == 18
    assert pooled("lime_interval_donor", "L4plus_count") == 1
    doc = (ROOT / "docs/beacon_2026/competitor_baselines_ru.md").read_text()
    assert "random_geometry_matched" in doc
    assert "negative" in doc.lower() or "отрицательный" in doc.lower()
