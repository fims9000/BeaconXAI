import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_candidate_audit_improvement_negative():
    r = json.loads(
        (
            ROOT
            / "artifacts/candidate_audit_improvement_2026_12_20/report.json"
        ).read_text()
    )
    assert r.get("official_test_arrays_read") is False
    doc = (
        ROOT
        / "docs/beacon_2026/candidate_audit_improvement_negative_ru.md"
    ).read_text()
    assert "length_balanced" in doc
    assert "90" in doc and "76" in doc
    summary = (
        ROOT
        / "artifacts/candidate_audit_improvement_2026_12_20/summary.md"
    ).read_text()
    assert "Negative result" in summary or "negative" in summary.lower()
