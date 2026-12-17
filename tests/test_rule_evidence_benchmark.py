import numpy as np
import pytest
from sklearn.datasets import make_blobs

from beaconxai.rule_evidence import RuleEvidenceArchitecture
from scripts import run_rule_evidence_benchmark as bench


def _toy_model():
    X, y = make_blobs(
        n_samples=120, n_features=5, centers=3, cluster_std=0.5,
        random_state=5,
    )
    X = X.astype(float)
    y = y.astype(int)
    rng = np.random.default_rng(5)
    order = rng.permutation(len(y))
    train, test = order[:90], order[90:]
    model = RuleEvidenceArchitecture(
        max_depth=3, min_samples_leaf=3, max_rules_per_class=5,
        min_precision=0.5, min_class_support=0.0, C=1.0, seed=9,
    )
    model.fit(X[train], y[train], feature_names=[f"f{j}" for j in range(X.shape[1])])
    return model, X, y, train, test


def test_helper_metrics_and_shift_auroc():
    assert bench._metrics(np.array([0, 1, 1]), np.array([0, 1, 2])) == {
        "accuracy": pytest.approx(2 / 3),
        "balanced_accuracy": pytest.approx(0.75),
        "macro_f1": pytest.approx((1.0 + 2 / 3 + 0.0) / 3),
    }
    clean = np.array([0.0, 0.1, 0.2, 0.3])
    shifted = np.array([2.0, 3.0, 4.0, 5.0])
    assert bench._shift_detection_auroc(clean, shifted) == pytest.approx(1.0)
    assert bench._shift_detection_auroc(
        clean, shifted, higher_shifted=False
    ) == pytest.approx(0.0)
    assert bench._shift_detection_auroc(
        np.ones(4), np.ones(4)
    ) == pytest.approx(0.5)
    assert len(bench._feature_names(3)) == 36
    assert bench._feature_names(2)[0] == "mean_ch0"
    assert bench._feature_names(2)[-1] == "fft3_ch1"


def test_risk_coverage_orders_safest_samples_first():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    pred = np.array([0, 0, 0, 0, 0, 0, 0, 0])
    # Low risk: first four all correct; high risk: last four all wrong.
    risk = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    rc = bench._risk_coverage(y, pred, risk)
    assert rc["accuracy_at_50_coverage"] == pytest.approx(1.0)
    assert rc["selective_gain_at_50"] == pytest.approx(0.5)
    assert rc["full_risk"] == pytest.approx(0.5)
    assert rc["aurc"] < rc["full_risk"]
    # Reversing risk removes the selective advantage.
    rc_bad = bench._risk_coverage(y, pred, -risk)
    assert rc_bad["selective_gain_at_50"] < 0.0


def test_explanation_report_and_stability_integration():
    model, X, y, _, test = _toy_model()
    Xte, yte = X[test], y[test]
    exp = bench._explanation_report(model, Xte, yte)
    assert exp["metrics"]["accuracy"] > 0.5
    assert exp["summary"]["all_native_checks_passed"]
    assert exp["summary"]["exact_decomposition_max_abs_error"] < 1e-10
    assert exp["summary"]["counterfactual_rule_available_fraction"] == pytest.approx(1.0)
    assert 0.0 <= exp["summary"]["predicted_class_rule_coverage_fraction"] <= 1.0

    pred_idx, indicators, top_rule = bench._prediction_top_rules(model, Xte)
    assert np.array_equal(model.classes_[pred_idx], exp["predicted_labels"])
    assert np.array_equal(indicators, model.rule_indicators(Xte))
    for i, rec in enumerate(exp["records"]):
        expected = rec["top_rules"][0]["rule_id"] if rec["top_rules"] else -1
        assert top_rule[i] == expected

    stab1 = bench._explanation_stability(
        model, Xte, exp, seed=123,
        feature_scale=model.feature_scale_,
    )
    stab2 = bench._explanation_stability(
        model, Xte, exp, seed=123,
        feature_scale=model.feature_scale_,
    )
    assert stab1 == stab2
    assert 0.0 <= stab1["prediction_agreement"] <= 1.0
    assert 0.0 <= stab1["mean_fired_rule_jaccard"] <= 1.0
    if stab1["top_rule_agreement"] is not None:
        assert 0.0 <= stab1["top_rule_agreement"] <= 1.0

    retained = bench._cross_shift_explanation_retention(exp, exp)
    assert retained["prediction_agreement"] == pytest.approx(1.0)
    assert retained["mean_fired_rule_jaccard"] == pytest.approx(1.0)

    risk = bench._risk_coverage_report(exp, yte)
    assert bench.PRIMARY_SHIFT_SCORE in risk
    assert all("aurc" in v for v in risk.values())


def test_rule_card_summary_fields():
    model, _, _, _, _ = _toy_model()
    summary = bench._class_card_summary(model)
    assert summary["n_rules_total"] == model.n_rules_
    assert summary["all_classes_have_rule_card"]
    assert summary["min_rules_per_class"] >= 1
    assert summary["mean_literals_per_rule"] >= 1.0
    assert 0.0 <= summary["mean_train_precision_over_rules"] <= 1.0
    assert summary["mean_train_lift_over_rules"] >= 0.0
