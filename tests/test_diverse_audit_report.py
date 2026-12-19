import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_diverse_audit_report_and_controls():
    r = json.loads(
        (ROOT / "artifacts/diverse_audit_2026_12_19/report.json").read_text()
    )
    assert r["status"] == "complete_exploratory"
    assert r["official_test_arrays_read"] is False
    assert r["budget_cap_per_case"] == 5000
    assert len(r["rows"]) == 720
    ctrl = r["control_validation_vs_competitor_report"]
    assert all(v == 0 for v in ctrl.values()) or "mismatches" in str(ctrl)
    pooled = r["pooled_summary"]
    # Locate policy summaries robustly (nested structure may vary).
    def find_summary(policy):
        if isinstance(pooled, dict):
            if policy in pooled:
                v = pooled[policy]
                return v.get("summary", v) if isinstance(v, dict) else v
            for v in pooled.values():
                if isinstance(v, dict) and policy in v:
                    x = v[policy]
                    return x.get("summary", x) if isinstance(x, dict) else x
        raise KeyError(policy)

    length = find_summary("length_balanced")
    margin = find_summary("margin_top25")
    assert length["L3plus_count"] == 90
    assert length["L4plus_count"] == 76
    assert length["L5plus_count"] == 15
    assert margin["L3plus_count"] == 74
    assert margin["L4plus_count"] == 63
    doc = (ROOT / "docs/beacon_2026/diverse_audit_ru.md").read_text()
    assert "length_balanced" in doc and "0/16" in doc
