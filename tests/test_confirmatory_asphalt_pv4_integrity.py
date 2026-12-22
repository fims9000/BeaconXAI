import json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def _load(rel): return json.loads((ROOT/rel).read_text())
def _sha(rel): return hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()

def test_asphalt_pv4_clean_test_report():
    proto = "artifacts/confirmatory_asphalt_pv4_test_protocol_2026-12-22.md"
    script = "scripts/run_confirmatory_asphalt_pv4_test.py"
    ref = "artifacts/confirmatory_asphalt_pv4_reference_2026-12-22.json"
    report = "artifacts/confirmatory_asphalt_pv4_test_2026_12_22/report.json"
    assert _sha(proto) == "e643dadbc73b49500cdb096c3387481454c2b9c5cdf26804001fe9e7c582a8bd"
    assert _sha(script) == "6a4654457ea2df0149b96e747aff10cb82af7c9154c1663a21e8576b1027486f"
    assert _sha(ref) == "97be9cac76b082f2c7e697c81c39e70f6db4962122dd7973a1d8eab8c19ace28"
    assert _sha(report) == "379193872f1a2bd0f425372b7470e93cb707156dce1b6bc235b936c790df0e47"
    r = _load(report)
    assert r["status"] == "complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True and r["official_test_burned"] is True
    assert r["protocol_sha256"] == _sha(proto)
    assert r["split"]["n_selected_test_cases"] == 80
    assert r["split"]["selected_per_class"] == {"0": 40, "1": 40}
    assert r["split"]["test_class_counts"] == {"0": 370, "1": 381}
    assert r["train_preflight"]["checked_rows"] == 12
    assert r["train_preflight"]["mismatches"] == []
    ev = r["primary_evaluation"]
    assert ev["n"] == 80 and ev["issued_count"] == 74
    assert ev["L3plus_count"] == 27 and ev["L4plus_count"] == 24 and ev["L5plus_count"] == 7
    assert ev["pv4_top25"]["selected"] == 20
    assert ev["pv4_top25"]["L3_hits"] == 12
    assert ev["pv4_top25"]["L4_hits"] == 9
    assert ev["pv4_top25"]["L5_hits"] == 0
    crit = r["primary_criteria"]
    c1 = crit["criterion1_L3plus_rate_ge_030_binom_p_lt_005_vs_020"]
    c2 = crit["criterion2_PV4_top25_L3plus_precision_ge_080_coverage_ge_025"]
    assert c1["passed"] is True and c2["passed"] is False
    assert crit["both_passed"] is False
    pc = ev["per_true_class"]
    assert pc["0"]["L3plus"] == 20 and pc["1"]["L3plus"] == 7
    burn = (ROOT/"artifacts/burned_tests.md").read_text()
    assert "| AsphaltRegularityUni |" in burn and r["protocol_sha256"] in burn
    assert report in burn

def test_asphalt_pv4_reference_reproduces_and_static_guard():
    ref = _load("artifacts/confirmatory_asphalt_pv4_reference_2026-12-22.json")
    features = ["dist_work_ratio_target_pool", "cand_margin_std", "donor_p_target_work_mean"]
    assert ref["features_order"] == features and ref["signs"] == [1.0, 1.0, 1.0]
    rows = []
    for s in ref["sources"]:
        assert _sha(s["path"]) == s["sha256"]
        d = _load(s["path"])
        assert d["official_test_arrays_read"] is False
        rows.extend(r for r in d["rows"] if r["labels"]["issued"])
    assert len(rows) == 148
    for nm in features:
        vals = sorted(float(r["features"][nm]) for r in rows)
        assert vals == ref["reference_sorted_values"][nm]
    script = (ROOT/"scripts/run_confirmatory_asphalt_pv4_test.py").read_text()
    assert "BLOCKED non-TRAIN aeon split request" in script
    assert "RAGGED_T_CAP = 1500" in script
    assert "PV4_FEATURES" in script and "cand_margin_std" in script
