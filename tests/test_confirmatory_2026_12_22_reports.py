import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(rel):
    return json.loads((ROOT / rel).read_text())


def test_dpag_h1_clean_test_report():
    r = _load("artifacts/confirmatory_dpag_h1_test_2026_12_22/report.json")
    assert r["status"] == "complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True
    assert r["official_test_burned"] is True
    assert r["protocol_sha256"] == (
        "4fe7f0b9627859280433d1529585e98540b6038daaa7e2f7c84be7f040b9969a"
    )
    assert r["split"]["n_selected_test_cases"] == 55
    assert r["train_preflight"]["checked_rows"] == 12
    assert r["train_preflight"]["mismatches"] == []
    crit = r["primary_criteria"]
    c1 = crit["criterion1_L3plus_rate_ge_030_binom_p_lt_005_vs_020"]
    c2 = crit["criterion2_H1_top25_L3plus_precision_ge_080_coverage_ge_025"]
    assert c1["passed"] is True and c1["L3plus_count"] == 25
    assert c2["passed"] is False
    assert c2["selected"] == 14 and c2["L3_hits"] == 11
    assert crit["both_passed"] is False
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "| DistalPhalanxOutlineAgeGroup |" in burn
    assert r["protocol_sha256"] in burn


def test_powercons_shortmask_clean_test_report():
    r = _load("artifacts/confirmatory_powercons_test_2026_12_22/report.json")
    assert r["status"] == "complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True
    assert r["official_test_burned"] is True
    assert r["protocol_sha256"] == (
        "ec04d3178a3f3794580ce6ee09771543d8b845c7671168bff3c0888479ae998b"
    )
    assert r["split"]["n_selected_test_cases"] == 120
    assert r["split"]["selected_per_class"] == {"0": 60, "1": 60}
    assert r["train_preflight"]["checked_rows"] == 24
    assert r["train_preflight"]["mismatches"] == []
    crit = r["primary_criteria"]
    c1 = crit["criterion1_L3plus_rate_ge_030_binom_p_lt_005_vs_020"]
    c2 = crit[
        "criterion2_shortmask_top25_L3plus_precision_ge_080_coverage_ge_025"
    ]
    assert c1["passed"] is True and c1["L3plus_count"] == 68
    assert c2["passed"] is False
    assert c2["selected"] == 30 and c2["L3_hits"] == 22
    assert crit["both_passed"] is False
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "| PowerCons |" in burn
    assert r["protocol_sha256"] in burn


def test_proximal_phalanx_tw_aborted_burn():
    r = _load(
        "artifacts/confirmatory_proximal_h4_test_2026_12_22/"
        "aborted_report.json"
    )
    assert r["status"] == "protocol_aborted_after_opening_test"
    assert r["official_test_arrays_read"] is True
    assert r["official_test_burned"] is True
    assert r["cards_evaluated"] == 0
    assert "class 0 has only 2 TEST windows" in r["reason"]
    assert not (
        ROOT / "artifacts/confirmatory_proximal_h4_test_2026_12_22/report.json"
    ).exists()
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "| ProximalPhalanxTW |" in burn
    assert r["protocol_sha256"] in burn


def test_middle_phalanx_tw_h4_clean_test_positive():
    r = _load("artifacts/confirmatory_mtw_h4_test_2026_12_22/report.json")
    assert r["status"] == "complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True
    assert r["official_test_burned"] is True
    assert r["protocol_sha256"] == (
        "d3244ce79ba5ef56096fc1918b7a3cf1358fa5e9f2071b8ea56ccf80f339e213"
    )
    assert r["script_sha256"] == (
        "90c98002e4b3c990cdc2c588c171e4d0867b4c462b83328647de560cd61a1af8"
    )
    assert r["frozen_artifacts"]["h4_model"]["sha256"] == (
        "cc37a7d0b77b904f19e77e7ba822dbf831168183e055114adb34a27dec288a7c"
    )
    assert r["split"]["n_selected_test_cases"] == 128
    assert r["split"]["selected_per_class"] == {
        "0": 25, "1": 30, "2": 23, "3": 11, "4": 9, "5": 30
    }
    assert r["train_preflight"]["checked_rows"] == 24
    assert r["train_preflight"]["mismatches"] == []
    crit = r["primary_criteria"]
    c1 = crit["criterion1_L3plus_rate_ge_030_binom_p_lt_005_vs_020"]
    c2 = crit[
        "criterion2_H4_top25_L3plus_precision_ge_080_coverage_ge_025"
    ]
    assert c1["passed"] is True and c1["L3plus_count"] == 83
    assert c2["passed"] is True
    assert c2["selected"] == 32 and c2["L3_hits"] == 32
    assert c2["L3_precision"] == 1.0
    assert crit["both_passed"] is True
    ev = r["primary_evaluation"]
    assert ev["L3plus_count"] == 83 and ev["n"] == 128
    assert ev["L4plus_count"] == 56 and ev["L5plus_count"] == 20
    assert ev["h4_transport_rank_top25"]["L4_hits"] == 32
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "| MiddlePhalanxTW |" in burn
    assert r["protocol_sha256"] in burn
    doc = (ROOT / "docs/beacon_2026/confirmatory_mtw_h4_test_ru.md").read_text()
    assert "оба критерия PASS" in doc
    assert "32/32 = 100%" in doc
    assert "64.8%" in doc
    assert "89/90" in doc
    audit = (ROOT / "docs/beacon_2026/audit_benchmark_ru.md").read_text()
    assert "MiddlePhalanxTW" in audit
    usage = (ROOT / "artifacts/test_usage_audit_2026_12_22.md").read_text()
    assert "FreezerRegularTrain" in usage
    assert "36 aeon/UCR/UEA datasets" in usage
    tr = _load("artifacts/mtw_h4_cross_seed_transfer_2026_12_22.json")
    assert tr["official_test_arrays_read"] is False
    cross = [v for k, v in tr["pairs"].items() if k.startswith("fit_")]
    assert len(cross) == 6
    assert all(v["L3_hits"] >= 29 and v["L4_hits"] >= 29 for v in cross)
