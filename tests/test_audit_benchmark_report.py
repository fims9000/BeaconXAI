import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_audit_benchmark_consolidation():
    r = json.loads(
        (ROOT / "artifacts/audit_benchmark_2026_12_19/report.json").read_text()
    )
    assert r["status"] == "complete_read_only_audit_benchmark"
    assert r["official_test_arrays_read"] is False
    assert r["n_rows_total"] == 82
    assert r["split_scope_counts"]["confirmatory_clean_test"] == 15
    assert r["split_scope_counts"]["confirmatory_policy_level_test"] == 10
    assert r["split_scope_counts"]["development_train_clean"] == 42
    corr = r["correlations_accuracy_vs_validity"]["clean_development_all"]
    assert corr["l3_rate"]["n"] == 42
    assert abs(corr["l3_rate"]["spearman"]) < 0.1
    assert corr["l4_rate"]["pearson"] < -0.5
    plus = r["correlations_accuracy_vs_validity"][
        "clean_development_plus_clean_tests"
    ]
    assert plus["l4_rate"]["n"] == 57
    assert plus["l4_rate"]["pearson"] < -0.15
    primary_plus = r["correlations_accuracy_vs_validity"][
        "clean_development_plus_primary_clean_tests"
    ]
    assert primary_plus["l4_rate"]["n"] == 52
    assert primary_plus["l4_rate"]["pearson"] < -0.15
    assert primary_plus["l4_rate"]["p_spearman"] > 0.05
    fam = r["clean_dev_model_family_summary"]
    assert fam["extra_trees_current12"]["mean_accuracy"] > fam["logreg_flat"]["mean_accuracy"]
    assert fam["logreg_flat"]["max_L4_rate"] > fam["extra_trees_current12"]["max_L4_rate"]
    gate = r["clean_dev_gate_pass_counts"]
    assert gate["replication_fixed_recipe_gate_pass"] == 0
    assert gate["replication_n_blocks"] == 24
    assert r["competitor_proxy_totals"]["beacon_fixed"]["L4plus"] == 63
    assert r["competitor_proxy_totals"]["random_geometry_matched"]["L4plus"] == 65
    assert r["diverse_audit_totals"]["length_balanced"]["L4plus"] == 76
    clean = r["confirmatory_clean_tests"]
    mpag = [x for x in clean if x["dataset"] == "middle_phalanx_outline_age_group"
            and x["extra"].get("primary")]
    assert len(mpag) == 1 and mpag[0]["extra"]["criterion1"] is True
    assert mpag[0]["extra"]["criterion2"] is True
    syn = [x for x in clean if x["dataset"] == "synthetic_control"
           and x["extra"].get("primary")]
    assert len(syn) == 1 and syn[0]["extra"]["criterion2"] is False
    comp4 = [x for x in clean if x["dataset"] == "computers"
             and x["extra"].get("role") == "primary"]
    assert len(comp4) == 1
    assert comp4[0]["extra"]["criterion1"] is True
    assert comp4[0]["extra"]["criterion2"] is False
    assert comp4[0]["extra"]["L3_count"] == 41
    comp2 = [x for x in clean if x["dataset"] == "computers"
             and x["extra"].get("role") == "baseline"]
    assert len(comp2) == 1
    assert comp2[0]["extra"]["frozen_policy_precision"] > comp4[0]["extra"]["frozen_policy_precision"]
    dpag = [x for x in clean if x["dataset"] == "distal_phalanx_outline_age_group"]
    assert len(dpag) == 1
    assert dpag[0]["extra"]["criterion1"] is True
    assert dpag[0]["extra"]["criterion2"] is False
    assert dpag[0]["extra"]["frozen_policy_L3_hits"] == 11
    power = [x for x in clean if x["dataset"] == "power_cons"]
    assert len(power) == 1
    assert power[0]["extra"]["criterion1"] is True
    assert power[0]["extra"]["criterion2"] is False
    assert power[0]["extra"]["frozen_policy_L3_hits"] == 22
    mtw = [x for x in clean if x["dataset"] == "middle_phalanx_tw"]
    assert len(mtw) == 1
    assert mtw[0]["extra"]["criterion1"] is True
    assert mtw[0]["extra"]["criterion2"] is True
    assert mtw[0]["extra"]["frozen_policy_L3_hits"] == 32
    assert mtw[0]["n"] == 128
    flood = [x for x in clean if x["dataset"] == "flood_modeling1_disc"]
    assert len(flood) == 1
    assert flood[0]["extra"]["criterion1"] is True
    assert flood[0]["extra"]["criterion2"] is True
    assert flood[0]["extra"]["frozen_policy_L3_hits"] == 19
    assert flood[0]["n"] == 80
    flood3 = [x for x in clean if x["dataset"] == "flood_modeling3_disc"]
    assert len(flood3) == 1
    assert flood3[0]["extra"]["criterion1"] is True
    assert flood3[0]["extra"]["criterion2"] is True
    assert flood3[0]["extra"]["frozen_policy_L3_hits"] == 19
    asphalt = [x for x in clean if x["dataset"] == "asphalt_regularity_uni"]
    assert len(asphalt) == 1
    assert asphalt[0]["extra"]["criterion1"] is True
    assert asphalt[0]["extra"]["criterion2"] is False
    assert asphalt[0]["extra"]["frozen_policy_L3_hits"] == 12
    flood2 = [x for x in clean if x["dataset"] == "flood_modeling2_disc"]
    assert len(flood2) == 1
    assert flood2[0]["extra"]["criterion1"] is False
    assert flood2[0]["extra"]["criterion2"] is False
    assert flood2[0]["extra"]["frozen_policy_L3_hits"] == 11
    assert flood2[0]["n"] == 55
    doc = (ROOT / "docs/beacon_2026/audit_benchmark_ru.md").read_text()
    assert "Accuracy ≠ counterfactual validity" in doc
    assert "0/24" in doc
