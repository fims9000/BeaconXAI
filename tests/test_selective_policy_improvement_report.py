import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_selective_policy_improvement_negative():
    r = json.loads(
        (
            ROOT
            / "artifacts/selective_policy_improvement_2026_12_20/report.json"
        ).read_text()
    )
    assert r["official_test_arrays_read"] is False
    assert r["primary_clean_blocks"] == 42
    summary = (
        ROOT
        / "artifacts/selective_policy_improvement_2026_12_20/summary.md"
    ).read_text()
    assert "no broadly generalizing" in summary.lower() or "negative" in summary.lower()
    assert "SC6_rankavg" in summary
    doc = (
        ROOT
        / "docs/beacon_2026/selective_policy_improvement_negative_ru.md"
    ).read_text()
    assert "8/42" in doc and "9/42" in doc
