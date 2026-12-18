import copy
import json
from pathlib import Path

from scripts.validate_method_search_reports import validate_method_report

ROOT = Path(__file__).resolve().parents[1]
REPORTS = [
    ROOT / "artifacts/card_prototype_donor_2026_12_19/report.json",
    ROOT / "artifacts/card_linear_model_ablation_2026_12_19/report.json",
    ROOT / "artifacts/card_calibrated_specificity_2026_12_19/electric_devices_main.json",
    ROOT / "artifacts/card_calibrated_specificity_2026_12_19/electric_devices_replication.json",
    ROOT / "artifacts/card_calibrated_specificity_2026_12_19/phalanges_outlines_correct.json",
    ROOT / "artifacts/card_calibrated_specificity_2026_12_19/proximal_phalanx_outline_correct.json",
    ROOT / "artifacts/card_calibrated_specificity_2026_12_19/refrigeration_devices.json",
    ROOT / "artifacts/card_local_multiscale_2026_12_19/report.json",
    ROOT / "artifacts/card_local_multiscale_2026_12_19/electric_devices_replication/report.json",
    ROOT / "artifacts/card_local_multiscale_2026_12_19/phalanges_outlines_correct/report.json",
    ROOT / "artifacts/card_raw_et_2026_12_19/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/electric_devices_replication/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/phalanges_outlines_correct/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/proximal_phalanx_outline_correct/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/refrigeration_devices/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/osuleaf/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/proximal_phalanx_outline_age_group/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/large_kitchen_appliances/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/small_kitchen_appliances/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/screen_type/report.json",
    ROOT / "artifacts/card_motif_intervals_2026_12_19/semg_hand_movement_ch2/report.json",
]


def test_new_method_reports_pass_invariants():
    for path in REPORTS:
        report = json.loads(path.read_text())
        assert validate_method_report(report) == [], path


def test_validator_detects_tampered_calibrated_report():
    report = json.loads(REPORTS[2].read_text())
    bad = copy.deepcopy(report)
    bad["selections"]["ranked_cal"]["strong_except_delay_count"] += 1
    assert validate_method_report(bad)
