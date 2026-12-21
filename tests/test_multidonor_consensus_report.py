import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_multidonor_consensus_report():
    r = json.loads(
        (ROOT / "artifacts/multidonor_consensus_2026_12_20/report.json").read_text()
    )
    assert r["official_test_arrays_read"] is False
    assert r["ks"] == [2, 3, 4]
    assert len(r["rows"]) == 900
    prem = r["pooled_summary"]
    assert prem["consensus_k2"]["issued_count"] == 203
    assert prem["consensus_k4"]["issued_count"] == 169
    assert prem["consensus_k4"]["L3plus_count"] == 111
    assert prem["consensus_k4"]["L4plus_count"] == 73
    doc = (ROOT / "docs/beacon_2026/multidonor_consensus_ru.md").read_text()
    assert "условное улучшение" in doc.lower() or "conditional" in doc.lower()
    assert "k=3" in doc
