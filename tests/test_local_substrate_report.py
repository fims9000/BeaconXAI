import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_local_substrate_negative_report():
    r = json.loads(
        (ROOT / "artifacts/local_substrate_2026_12_20/report.json").read_text()
    )
    assert r["official_test_arrays_read"] is False
    assert r["status"] == "complete_exploratory"
    assert set(r["datasets"]) == {
        "computers", "refrigeration_devices", "screen_type"
    }
    doc = (ROOT / "docs/beacon_2026/local_substrate_negative_ru.md").read_text()
    assert "комбинированное улучшение не получено" in doc.lower()
