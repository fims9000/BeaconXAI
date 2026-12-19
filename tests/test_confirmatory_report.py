import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(rel):
    return json.loads((ROOT / rel).read_text())


def test_confirmatory_one_shot_report_and_burn_notice():
    r = _load("artifacts/confirmatory_electric_devices_test_2026_12_19/report.json")
    assert r["status"] == "complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True
    assert r["official_test_burned"] is True
    assert r["primary_model"] == "mlp_flat"
    assert r["split"]["n_selected_test_cases"] == 140
    assert len(r["selected_test_indices"]) == 140
    assert len(set(r["selected_test_indices"])) == 140
    assert r["protocol_sha256"] == (
        "706d12707997db8f0675dedac96648146e8e54c15f4c1f11a5aad360a48ec112"
    )
    prim = r["models"]["mlp_flat"]["summary"]
    assert prim["valid_portable_L3plus_count"] == 78
    assert prim["strong_except_delay_count"] == 69
    assert prim["strong_with_delay_count"] == 23
    crit = r["primary_criteria"]
    assert crit["both_passed"] is True
    assert crit[
        "criterion1_L3plus_rate_ge_030_and_binom_p_lt_005_vs_020"
    ]["passed"] is True
    assert crit[
        "criterion2_selective_W1_L3plus_precision_ge_080_coverage_ge_025"
    ]["passed"] is True
    w1 = prim["selective_L3plus"]["thresholds"]["1.0"]
    assert w1["selected"] == 82
    assert abs(w1["precision"] - 69 / 82) < 1e-12
    assert abs(w1["coverage"] - 82 / 140) < 1e-12
    # Secondary models present and reported honestly (ET accuracy higher, cards worse).
    lr = r["models"]["logreg_flat"]["summary"]
    et = r["models"]["extra_trees_current12"]["summary"]
    assert lr["valid_portable_L3plus_count"] == 70
    assert et["valid_portable_L3plus_count"] == 19
    assert r["models"]["extra_trees_current12"]["accuracy_on_test_cases"] > (
        r["models"]["mlp_flat"]["accuracy_on_test_cases"]
    )
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "ElectricDevices" in burn and "BURNED" in burn
    doc = (ROOT / "docs/beacon_2026/confirmatory_electric_devices_test_ru.md").read_text()
    assert "55.7%" in doc and "84.1%" in doc and "0.493" in doc
    assert "9.60e-15" in doc
    ppag = _load("artifacts/confirmatory_ppag_test_2026_12_19/aborted_report.json")
    assert ppag["status"] == "protocol_aborted_after_opening_test"
    assert ppag["official_test_arrays_read"] is True
    assert ppag["official_test_burned"] is True
    assert ppag["cards_evaluated"] == 0
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "ProximalPhalanxOutlineAgeGroup" in burn
    assert "BURNED (aborted, no evaluation)" in burn
    assert "| Wafer |" in burn


def test_confirmatory_wafer_test_report_and_burn_notice():
    r = _load("artifacts/confirmatory_wafer_test_2026_12_19/report.json")
    assert r["status"] == "complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True
    assert r["official_test_burned"] is True
    assert r["primary_model"] == "logreg_flat"
    assert r["split"]["n_selected_test_cases"] == 40
    assert r["split"]["selected_per_class_actual"] == {"0": 20, "1": 20}
    assert len(r["selected_test_indices"]) == 40
    assert r["protocol_sha256"] == (
        "23bd1943b6a82c4e8b96250790afb0e17101d190a72c03246f7a9bf1148daa4c"
    )
    assert r["run_started_utc"] < r["run_finished_utc"]
    prim = r["models"]["logreg_flat"]["summary"]
    assert prim["valid_portable_L3plus_count"] == 23
    assert prim["strong_except_delay_count"] == 23
    assert prim["strong_with_delay_count"] == 12
    crit = r["primary_criteria"]
    assert crit["both_passed"] is True
    assert crit["criterion1_L3plus_rate_ge_030_and_binom_p_lt_005_vs_020"]["passed"]
    assert crit["criterion2_selective_top25_L3plus_precision_ge_080"]["passed"]
    top = prim["selective_L3plus"]["top25_coverage"]
    assert top["k"] == 10 and top["hits"] == 8
    assert abs(top["precision"] - 0.8) < 1e-12
    # Honest secondary comparisons: ET/MLP have higher accuracy but fewer cards.
    et = r["models"]["extra_trees_current12"]
    mlp = r["models"]["mlp_flat"]
    assert et["accuracy_on_test_cases"] > r["models"]["logreg_flat"]["accuracy_on_test_cases"]
    assert et["summary"]["valid_portable_L3plus_count"] == 9
    assert mlp["summary"]["valid_portable_L3plus_count"] == 13
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "23bd1943b6a82c4e8b96250790afb0e17101d190a72c03246f7a9bf1148daa4c" in burn
    doc = (ROOT / "docs/beacon_2026/confirmatory_wafer_test_ru.md").read_text()
    assert "57.5%" in doc and "80.0%" in doc and "30.0%" in doc and "n=40" in doc


def test_confirmatory_large_kitchen_test_report_and_burn_notice():
    r = _load("artifacts/confirmatory_large_kitchen_test_2026_12_19/report.json")
    assert r["status"] == "complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True
    assert r["official_test_burned"] is True
    assert r["primary_model"] == "logreg_flat"
    assert r["split"]["n_selected_test_cases"] == 60
    assert r["split"]["selected_per_class_actual"] == {"0": 20, "1": 20, "2": 20}
    assert r["protocol_sha256"] == (
        "9850b35c622cb76c5dde839466fe9b18522bcdc04b7543739f78beef338547fe"
    )
    assert r["run_started_utc"] < r["run_finished_utc"]
    prim = r["models"]["logreg_flat"]["summary"]
    assert prim["valid_portable_L3plus_count"] == 26
    assert prim["strong_except_delay_count"] == 22
    assert prim["strong_with_delay_count"] == 5
    crit = r["primary_criteria"]
    assert crit["both_passed"] is True
    assert crit["criterion1_L3plus_rate_ge_030_and_binom_p_lt_005_vs_020"]["passed"]
    assert crit["criterion2_selective_top25_L3plus_precision_ge_080"]["passed"]
    top = prim["selective_L3plus"]["top25_coverage"]
    assert top["k"] == 15 and top["hits"] == 15
    assert abs(top["precision"] - 1.0) < 1e-12
    # Secondary adaptive ET did NOT replicate its development advantage on TEST.
    et_ad = r["models"]["extra_trees_adaptive"]["summary"]
    assert et_ad["valid_portable_L3plus_count"] == 15
    assert et_ad["strong_except_delay_count"] == 10
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "9850b35c622cb76c5dde839466fe9b18522bcdc04b7543739f78beef338547fe" in burn
    doc = (ROOT / "docs/beacon_2026/confirmatory_large_kitchen_test_ru.md").read_text()
    assert "43.3%" in doc and "100.0%" in doc and "15/60" in doc


def test_confirmatory_synthetic_control_test_clean_failure():
    r = _load("artifacts/confirmatory_synthetic_control_test_2026_12_19/report.json")
    assert r["status"] == "complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True
    assert r["official_test_burned"] is True
    assert r["primary_config"] == "logreg_mixed"
    assert r["config_specs"]["logreg_mixed"]["target_selection"] == "working"
    assert r["config_specs"]["logreg_mixed"]["candidate_selection"] == "margin_top"
    assert r["split"]["n_selected_test_cases"] == 120
    assert r["split"]["selected_per_class_actual"] == {
        str(c): 20 for c in range(6)
    }
    assert r["protocol_sha256"] == (
        "e24e64a323395b0bb8c62d21221def698843c6e02b08533ab19c5f7bc2d17c00"
    )
    prim = r["configs"]["logreg_mixed"]["summary"]
    assert prim["valid_portable_L3plus_count"] == 60
    assert prim["strong_except_delay_count"] == 57
    assert prim["strong_with_delay_count"] == 5
    crit = r["primary_criteria"]
    assert crit["criterion1_L3plus_rate_ge_030_and_binom_p_lt_005_vs_020"]["passed"] is True
    assert crit["criterion2_selective_W1_L3plus_precision_ge_080_coverage_ge_025"]["passed"] is False
    assert crit["both_passed"] is False
    w1 = prim["selective_L3plus"]["thresholds"]["1.0"]
    assert w1["selected"] == 86 and w1["hits"] == 58
    # Secondary top-25% looks better but must not replace the failed primary.
    top = prim["selective_L3plus"]["top25_coverage"]
    assert top["k"] == 30 and top["hits"] == 25
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "e24e64a323395b0bb8c62d21221def698843c6e02b08533ab19c5f7bc2d17c00" in burn
    assert "criterion 2 FAIL" in burn
    doc = (ROOT / "docs/beacon_2026/confirmatory_synthetic_control_test_ru.md").read_text()
    assert "67.4%" in doc and "50.0%" in doc and "FAIL" in doc


def test_confirmatory_mpag_test_clean_positive():
    r = _load("artifacts/confirmatory_mpag_test_2026_12_19/report.json")
    assert r["status"] == "complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True
    assert r["official_test_burned"] is True
    assert r["primary_model"] == "extra_trees_current12"
    assert r["primary_config"] == "short7_b25"
    assert r["candidate_selection"] == "length_balanced"
    assert r["target_selection"] == "working"
    assert r["split"]["n_selected_test_cases"] == 60
    assert r["split"]["selected_per_class_actual"] == {"0": 20, "1": 20, "2": 20}
    assert r["protocol_sha256"] == (
        "304069b76b6d5bc0dc1b247f475c2ca319865a963cebab040280255362d9bb34"
    )
    prim = r["primary"]
    assert prim["L3plus_count"] == 29
    assert prim["L4plus_count"] == 15
    assert prim["L5plus_count"] == 10
    crit = r["primary_criteria"]
    assert crit["both_passed"] is True
    assert crit["criterion1_L3plus_rate_ge_030_and_binom_p_lt_005_vs_020"]["passed"]
    assert crit["criterion2_selective_L3plus_precision_ge_080_coverage_ge_025"]["passed"]
    sel = prim["primary_selective_policy"]
    assert sel["selected"] == 21 and sel["hits"] == 19
    assert sel["topup_added"] == 0
    assert abs(sel["precision"] - 19 / 21) < 1e-12
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "304069b76b6d5bc0dc1b247f475c2ca319865a963cebab040280255362d9bb34" in burn
    assert "both criteria PASS" in burn
    doc = (ROOT / "docs/beacon_2026/confirmatory_mpag_test_ru.md").read_text()
    assert "48.3%" in doc and "90.5%" in doc and "Criterion 2 PASS" in doc
