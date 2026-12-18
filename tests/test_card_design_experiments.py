import copy
import json
from pathlib import Path

from scripts.validate_card_design_reports import (
    validate_card_design_report,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = [
    ROOT / "artifacts/card_design_ablation_2026_12_18/report.json",
    ROOT / "artifacts/card_coalesce_ablation_2026_12_18/report.json",
    ROOT / "artifacts/card_proxy_ranking_2026_12_18/report.json",
    ROOT / "artifacts/card_boundary_refinement_2026_12_18/report.json",
    ROOT / "artifacts/card_boundary_replication_2026_12_19/report.json",
    ROOT / "artifacts/card_boundary_external_osuleaf_2026_12_19/report.json",
    ROOT / "artifacts/card_boundary_external_ppag_2026_12_19/report.json",
    ROOT / "artifacts/card_boundary_external_phalanges_2026_12_19/report.json",
    ROOT / "artifacts/card_boundary_stabilized_2026_12_19/electric_devices_main.json",
    ROOT / "artifacts/card_boundary_stabilized_2026_12_19/electric_devices_replication.json",
    ROOT / "artifacts/card_boundary_stabilized_2026_12_19/phalanges_outlines_correct.json",
]


def test_card_design_and_proxy_reports_pass_invariants():
    for path in REPORTS:
        report = json.loads(path.read_text())
        assert validate_card_design_report(report) == [], path


def test_validator_detects_tampered_variant_summary():
    report = json.loads(REPORTS[0].read_text())
    bad = copy.deepcopy(report)
    first = bad["variants"][0]["name"]
    bad["variants_summary"][first]["n_issued"] += 1
    assert validate_card_design_report(bad)


def test_validator_detects_tampered_proxy_selector():
    report = json.loads(REPORTS[2].read_text())
    bad = copy.deepcopy(report)
    bad["selectors"]["baseline_ranked"]["strong_except_delay_count"] += 1
    assert validate_card_design_report(bad)


def test_validator_detects_tampered_boundary_report():
    report = json.loads(REPORTS[3].read_text())
    bad = copy.deepcopy(report)
    bad["selections"]["refined_ranked"]["strong_except_delay_count"] += 1
    assert validate_card_design_report(bad)


def test_validator_detects_tampered_external_report():
    report = json.loads(REPORTS[-4].read_text())
    bad = copy.deepcopy(report)
    bad["selections_by_endpoint"]["robust"]["original_ranked"][
        "strong_except_delay_count"
    ] += 1
    assert validate_card_design_report(bad)


def test_validator_detects_tampered_stabilized_report():
    report = json.loads(REPORTS[-1].read_text())
    bad = copy.deepcopy(report)
    bad["selections_by_endpoint"]["interval30"]["original_ranked"][
        "strong_except_delay_count"
    ] += 1
    assert validate_card_design_report(bad)
