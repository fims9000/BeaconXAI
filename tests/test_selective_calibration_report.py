import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(rel):
    return json.loads((ROOT / rel).read_text())


def test_selective_calibration_report_and_erratum():
    r = _load("artifacts/selective_calibration_2026_12_19/report.json")
    assert r["status"] == "complete_exploratory"
    assert r["official_test_arrays_read"] is False
    assert r["n_blocks"] == 15
    assert r["n_rows"] == 900
    assert "pretransport_loso" in r
    # Sanity check matched stored development reports (except 21 failure strings).
    sanity = r["sanity_check_vs_existing_reports"]
    assert len(sanity) == 15
    # Circularity evidence: W=1 cards are largely gate-defined; check some
    # reported pretransport blocks are lower than all-target development.
    pt = r["pretransport_loso"]["blocks"]
    st = pt["screen_type__logreg_flat__adaptive6_b25"]["L3"]
    # Under strict pretransport, no reported SC-core reaches 0.8 @ top25 on ScreenType.
    for k, v in st.items():
        if isinstance(v, dict) and "top25_seed_stratified" in v:
            prec = v["top25_seed_stratified"]["precision"]
            if k not in {"GateProxy_core"}:
                assert prec is None or prec <= 0.8
    doc = (ROOT / "docs/beacon_2026/selection_leakage_correction_ru.md").read_text()
    assert "verification_level" in doc
    assert "selection=\"working\"" in doc or 'selection="working"' in doc
    sel_doc = (ROOT / "docs/beacon_2026/selective_calibration_ru.md").read_text()
    assert "70.2%" in sel_doc and "0.867" in sel_doc and "≤80%" in sel_doc or "80%" in sel_doc
    # Confirmatory docs carry the erratum warning.
    for f in (
        "docs/beacon_2026/confirmatory_electric_devices_test_ru.md",
        "docs/beacon_2026/confirmatory_wafer_test_ru.md",
        "docs/beacon_2026/confirmatory_large_kitchen_test_ru.md",
    ):
        txt = (ROOT / f).read_text()
        assert "Erratum" in txt
        assert "selection_leakage_correction_ru.md" in txt
