import json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def _load(rel): return json.loads((ROOT/rel).read_text())
def _sha(rel): return hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()

def test_flood2_sc6_clean_test_report():
    proto="artifacts/confirmatory_flood2_sc6_test_protocol_2026-12-22.md"
    script="scripts/run_confirmatory_flood2_sc6_test.py"
    ref="artifacts/confirmatory_flood2_sc6_reference_2026-12-22.json"
    report="artifacts/confirmatory_flood2_sc6_test_2026_12_22/report.json"
    assert _sha(proto)=="d3600457535f26d0ccb5f12460c574981eb08bc3b432d6345040a9749943e14f"
    assert _sha(script)=="7258821d7fba8aa73dfdc57866e64318d410e072cd255afeb905b83b5b0475ee"
    assert _sha(report)=="72e3a8275322ac55a40cdabc137dc99d3452efe9eafaba1ccdbe81ce0434ea05"
    r=_load(report)
    assert r["status"]=="complete_confirmatory_one_shot"
    assert r["official_test_arrays_read"] is True and r["official_test_burned"] is True
    assert r["protocol_sha256"]==_sha(proto)
    assert r["split"]["n_selected_test_cases"]==55
    assert r["split"]["selected_per_class"]=={"0":40,"1":15}
    assert r["split"]["test_class_counts"]=={"0":186,"1":15}
    assert r["train_preflight"]["checked_rows"]==12 and r["train_preflight"]["mismatches"]==[]
    ev=r["primary_evaluation"]
    assert ev["n"]==55 and ev["issued_count"]==28
    assert ev["L3plus_count"]==12 and ev["L4plus_count"]==12 and ev["L5plus_count"]==1
    assert ev["sc6_top25"]["selected"]==14 and ev["sc6_top25"]["L3_hits"]==11
    assert ev["per_true_class"]["0"]["L3plus"]==0 and ev["per_true_class"]["1"]["L3plus"]==12
    c=r["primary_criteria"]
    assert c["criterion1_L3plus_rate_ge_030_binom_p_lt_005_vs_020"]["passed"] is False
    assert c["criterion2_SC6_top25_L3plus_precision_ge_080_coverage_ge_025"]["passed"] is False
    assert c["both_passed"] is False
    burn=(ROOT/"artifacts/burned_tests.md").read_text()
    assert "| FloodModeling2_disc |" in burn and r["protocol_sha256"] in burn and report in burn
    script_text=(ROOT/script).read_text()
    assert "BLOCKED non-TRAIN aeon split request" in script_text and "SC6_FEATURES" in script_text
