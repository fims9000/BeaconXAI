import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_confirmatory_computers_k4_clean_test():
    r = json.loads(
        (
            ROOT
            / "artifacts/confirmatory_computers_k4_test_2026_12_21/report.json"
        ).read_text()
    )
    assert r["status"] == "complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True
    assert r["official_test_burned"] is True
    assert r["protocol_sha256"] == (
        "80d70a29b71d8ad2451e9cf8d102686d0de29ab51d6c8dddf5cb81459ed1692a"
    )
    assert r["split"]["n_selected_test_cases"] == 60
    assert r["split"]["selected_per_class"] == {"0": 30, "1": 30}
    assert r["train_preflight"]["checked_rows"] == 24
    assert r["train_preflight"]["mismatches"] == 0
    assert r["train_preflight"]["sc6_reference_matches_archived_train"] is True
    k4 = r["primary_consensus_k4"]
    k2 = r["baseline_consensus_k2"]
    assert k4["issued_count"] == 55
    assert k4["L3plus_count"] == 41
    assert k4["L4plus_count"] == 38
    assert k4["L5plus_count"] == 8
    assert k4["transport_pass_among_issued"]["count"] == 49
    assert k4["transport_pass_among_issued"]["issued"] == 55
    crit = r["primary_criteria"]
    c1 = crit["criterion1_validity_and_mechanism"]
    c2 = crit["criterion2_selective_SC6"]
    assert c1["passed"] is True
    assert c1["L3plus_rate"] == 41 / 60
    assert c1["transport_among_issued"]["rate"] == 49 / 55
    assert c2["passed"] is False
    assert c2["top25"]["selected"] == 15
    assert c2["top25"]["L3_hits"] == 11
    assert abs(c2["top25"]["L3_precision"] - 11 / 15) < 1e-12
    assert crit["both_passed"] is False
    # Critical honest negative: k=2 baseline has slightly fewer L3+ but much
    # more L5+ and better frozen-SC6 top-25% precision on the same TEST cases.
    assert k2["issued_count"] == 56
    assert k2["L3plus_count"] == 40
    assert k2["L5plus_count"] == 18
    assert k2["frozen_SC6_rankavg"]["top25_L3"]["L3_hits"] == 13
    assert k2["frozen_SC6_rankavg"]["top25_L3"]["L3_precision"] == 13 / 15
    assert k2["cost"]["mean_model_calls"] < k4["cost"]["mean_model_calls"]
    assert k4["cost"]["budget_skipped_total"] == 18
    paired = r["paired_k4_vs_k2"]
    assert paired["L3plus"]["discordant_ref_only"] == 6
    assert paired["L3plus"]["discordant_method_only"] == 7
    assert paired["L5plus"]["ref_count"] == 18
    assert paired["L5plus"]["method_count"] == 8
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    assert "| Computers |" in burn
    assert (
        "80d70a29b71d8ad2451e9cf8d102686d0de29ab51d6c8dddf5cb81459ed1692a"
        in burn
    )
    doc = (
        ROOT / "docs/beacon_2026/confirmatory_computers_test_ru.md"
    ).read_text()
    assert "criterion 1 PASS" in doc
    assert "criterion 2 FAIL" in doc
    assert "73.3%" in doc
    assert "68.3%" in doc
    assert "13/15" in doc
    assert "не подтвердил" in doc
    assert "Оба co-primary" not in doc
    assert "3 `seam_failed`" not in doc
    assert "2 `seam_failed`" in doc
    assert "10/15" in doc
    assert "6/15" in doc
