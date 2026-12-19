import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(rel):
    return json.loads((ROOT / rel).read_text())


def test_faithfulness_v1_archived_negative_result():
    r = _load("artifacts/faithfulness_benchmark_2026_12_19/report.json")
    assert r["status"] == "complete_exploratory"
    assert r["official_test_arrays_read"] is False
    assert r["n_cases"] == 12
    assert Path(ROOT / r["protocol"]).exists()
    for method in ("beacon_occlusion", "shap_kernel_512", "lime_tabular_512",
                   "shap_kernel_4096", "lime_tabular_4096"):
        assert method in r["summary"]
    # Honest negative result: occlusion deletion AUC worse than SHAP512.
    c = r["comparisons_beacon_minus_baseline"]["shap_kernel_512"]["deletion_auc"]
    assert c["mean_diff"] > 0
    assert c["ci95_low"] > 0


def test_faithfulness_v2_beacon_shapley_parity_and_report():
    r = _load("artifacts/faithfulness_benchmark_v2_2026_12_19/report.json")
    assert r["status"] == "complete_exploratory"
    assert r["official_test_arrays_read"] is False
    assert r["n_cases"] == 12
    assert r["primary_beacon_method"] == "beacon_shapley_512"
    assert Path(ROOT / r["protocol"]).exists()
    for method in ("beacon_shapley_512", "beacon_occlusion",
                   "shap_kernel_512", "lime_tabular_512",
                   "shap_kernel_4096", "lime_tabular_4096"):
        assert method in r["summary"]
        assert "cost" in r["summary"][method]
    assert r["summary"]["beacon_shapley_512"]["cost"]["mean_windows"] == 512
    comp = r["comparisons_beacon_minus_baseline"]["shap_kernel_512"]
    for key in ("deletion_auc", "insertion_auc",
                "comprehensiveness_at_3", "sufficiency_at_3",
                "stability_spearman"):
        c = comp[key]
        assert c["ci95_low"] <= 0.0 <= c["ci95_high"] or abs(c["mean_diff"]) < 0.01
    # Against LIME 512 insertion is clearly better.
    lime_ins = r["comparisons_beacon_minus_baseline"]["lime_tabular_512"]["insertion_auc"]
    assert lime_ins["mean_diff"] > 0
    assert lime_ins["ci95_low"] > 0
    # Occlusion reference retained in v2.
    occ = r["summary"]["beacon_occlusion"]["cost"]["mean_windows"]
    assert occ == 14
    md = (ROOT / "artifacts/faithfulness_benchmark_v2_2026_12_19/report.md").read_text()
    assert "BEACON interval Shapley" in md
