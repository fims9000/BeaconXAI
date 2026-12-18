import numpy as np

from scripts import run_counterfactual_card_audit as audit


def test_select_cases_is_deterministic_and_covers_classes():
    y = np.array([0] * 5 + [1] * 5 + [2] * 5)
    val_idx = np.arange(15, dtype=int)
    selected = audit._select_cases(val_idx, y, 3, limit=5)
    assert len(selected) == 5
    assert len(set(selected)) == 5
    assert selected[:3] == [0, 5, 10]
    assert audit._select_cases(val_idx, y, 3, limit=5) == selected


def test_aggregate_reports_status_rates_and_funnel():
    records = [
        {"status": "strong_except_delay", "issued": True,
         "strong_except_delay": True, "strong_with_delay": False,
         "transport_pass": True, "specificity_pass": True, "minimal": True,
         "seam_pass": True, "noise_stable": True, "delay_pass": False,
         "wrong_flip_classes": 0, "random_both_flip": 0,
         "model_calls": 10},
        {"status": "refusal", "issued": False,
         "strong_except_delay": False, "strong_with_delay": False,
         "model_calls": 5},
        {"status": "transport_failed", "issued": True,
         "strong_except_delay": False, "strong_with_delay": False,
         "transport_pass": False, "specificity_pass": True,
         "minimal": True, "seam_pass": True, "noise_stable": True,
         "delay_pass": False, "wrong_flip_classes": 0,
         "random_both_flip": 0, "model_calls": 7},
    ]
    agg = audit._aggregate(records)
    assert agg["n_pairs"] == 3
    assert agg["n_issued"] == 2
    assert agg["coverage"] == 2 / 3
    assert agg["status_counts"]["refusal"] == 1
    assert agg["strong_except_delay_rate_all"] == 1 / 3
    assert agg["strong_with_delay_rate_all"] == 0.0
    assert agg["transport_rate_issued"] == 0.5
    assert agg["mean_model_calls_all"] == (10 + 5 + 7) / 3
    f = agg["funnel"]
    assert f["pairs"]["total"] == 3
    assert f["issued"]["pass"] == 2 and f["issued"]["fail"] == 1
    assert f["transport"]["pass"] == 1 and f["transport"]["fail"] == 1
    assert f["transport"]["skip"] == 1
    assert f["minimal"]["skip"] == 2
    assert f["specificity"]["pass"] == 1 and f["specificity"]["skip"] == 2
    assert f["strong_except_delay"]["pass"] == 1
    assert f["delay"]["pass"] == 0 and f["delay"]["fail"] == 1
    assert f["strong_with_delay"]["pass"] == 0


def test_validate_report_accepts_consistent_report():
    from scripts.validate_report import validate_report
    records = [
        {"status": "strong_except_delay", "issued": True,
         "strong_except_delay": True, "strong_with_delay": False,
         "transport_pass": True, "specificity_pass": True, "minimal": True,
         "seam_pass": True, "noise_stable": True, "delay_pass": False,
         "dataset": "d", "model_calls": 10},
        {"status": "refusal", "issued": False,
         "strong_except_delay": False, "strong_with_delay": False,
         "dataset": "d", "model_calls": 5},
    ]
    report = {
        "n_records": 2,
        "records": records,
        "overall": audit._aggregate(records),
        "per_dataset": {"d": audit._aggregate(records)},
    }
    assert validate_report(report) == []
    bad = {**report, "n_records": 3}
    assert validate_report(bad)
