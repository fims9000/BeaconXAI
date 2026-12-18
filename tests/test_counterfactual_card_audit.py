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


def test_aggregate_reports_status_rates():
    records = [
        {"status": "strong_verified", "issued": True,
         "strong_verified": True, "transport_pass": True,
         "specificity_pass": True, "minimal": True, "seam_pass": True,
         "noise_stable": True, "delay_pass": False,
         "wrong_flip_classes": 0, "random_both_flip": 0,
         "model_calls": 10},
        {"status": "refusal", "issued": False, "model_calls": 5},
        {"status": "transport_failed", "issued": True,
         "strong_verified": False, "transport_pass": False,
         "specificity_pass": True, "minimal": True, "seam_pass": True,
         "noise_stable": True, "delay_pass": False,
         "wrong_flip_classes": 0, "random_both_flip": 0,
         "model_calls": 7},
    ]
    agg = audit._aggregate(records)
    assert agg["n_pairs"] == 3
    assert agg["n_issued"] == 2
    assert agg["coverage"] == 2 / 3
    assert agg["status_counts"]["refusal"] == 1
    assert agg["strong_rate_all"] == 1 / 3
    assert agg["transport_rate_issued"] == 0.5
    assert agg["mean_model_calls_all"] == (10 + 5 + 7) / 3
