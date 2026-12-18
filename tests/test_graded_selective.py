import json
from pathlib import Path

from scripts.validate_method_search_reports import validate_method_report

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "artifacts/card_graded_selective_2026_12_19/baseline"
REPORT = ROOT / "artifacts/card_graded_selective_2026_12_19/report.json"


def test_graded_selective_report_key_results():
    report = json.loads(REPORT.read_text())
    pooled = report["pooled"]["ranked_cal"]
    assert pooled["motif"]["strong_count"] == 40
    assert pooled["baseline"]["strong_count"] == 22
    assert pooled["paired"]["mcnemar_p"] < 0.01
    assert pooled["motif"]["delay_strong_count"] == 6
    assert pooled["baseline"]["delay_strong_count"] == 1
    sel_m = pooled["motif"]["selective"]["thresholds"]["1.0"]
    sel_b = pooled["baseline"]["selective"]["thresholds"]["1.0"]
    assert sel_m["precision_strong"] > sel_b["precision_strong"]
    assert sel_m["coverage_of_all_pairs"] > sel_b["coverage_of_all_pairs"]


def test_graded_baseline_reports_pass_validator():
    files = sorted(BASELINE_DIR.glob("*/report.json"))
    assert len(files) == 8
    for path in files:
        assert validate_method_report(json.loads(path.read_text())) == [], path
