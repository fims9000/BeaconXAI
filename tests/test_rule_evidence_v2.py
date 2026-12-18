import numpy as np
import pytest
from sklearn.datasets import make_blobs

from beaconxai.rule_evidence_v2 import (
    CATCH22_FEATURE_NAMES,
    EnsembleRuleArchitecture,
    extract_catch22_features,
    wilson_lower_bound,
)


def test_wilson_lower_bound_basic_properties():
    assert float(wilson_lower_bound(0, 0)) == 0.0
    lo_small = float(wilson_lower_bound(3, 3))
    lo_large = float(wilson_lower_bound(30, 30))
    assert 0.0 < lo_small < lo_large <= 1.0
    assert float(wilson_lower_bound(0, 10)) == 0.0
    lo = float(wilson_lower_bound(5, 10))
    assert 0.0 < lo < 0.5
    arr = wilson_lower_bound(np.array([5, 10]), np.array([10, 10]))
    assert arr.shape == (2,)
    with pytest.raises(ValueError):
        wilson_lower_bound(11, 10)
    with pytest.raises(ValueError):
        wilson_lower_bound(1, 2, z=0.0)


def test_extract_catch22_feature_shapes_and_finiteness():
    rng = np.random.default_rng(0)
    windows = rng.normal(size=(8, 32, 2))
    windows[:, :, 0] += 3.0
    X24, names24 = extract_catch22_features(windows, include_mean_std=True)
    X22, names22 = extract_catch22_features(windows, include_mean_std=False)
    assert X24.shape == (8, 48)
    assert X22.shape == (8, 44)
    assert len(names24) == 48 and len(names22) == 44
    assert len(set(names24)) == 48
    assert np.isfinite(X24).all() and np.isfinite(X22).all()
    # The first 22 features of each channel must be identical between modes.
    assert np.allclose(X24[:, :22], X22[:, :22])
    assert np.allclose(X24[:, 24:46], X22[:, 22:44])
    assert CATCH22_FEATURE_NAMES[0] == "DN_HistogramMode_5"
    # Constant channel should be handled through replace_nans.
    const = np.zeros((3, 20, 1))
    Xc, names = extract_catch22_features(const)
    assert Xc.shape == (3, 24)
    assert np.isfinite(Xc).all()
    with pytest.raises(ValueError):
        extract_catch22_features(np.zeros((3, 20)))
    with pytest.raises(ValueError):
        extract_catch22_features(np.full((3, 20, 1), np.nan))


def test_ensemble_rule_architecture_fit_predict_and_cards():
    X, y = make_blobs(
        n_samples=150, n_features=6, centers=3, cluster_std=0.7,
        random_state=4,
    )
    rng = np.random.default_rng(4)
    order = rng.permutation(len(y))
    tr, te = order[:110], order[110:]
    names = [f"x{j}" for j in range(X.shape[1])]
    model = EnsembleRuleArchitecture(
        n_estimators=12, max_depth=3, min_samples_leaf=3,
        max_candidates_per_class=20, max_rules_per_class=4,
        stability_splits=3, min_stability=0.5, seed=7,
    ).fit(X[tr], y[tr], feature_names=names)
    assert model.n_rules_ > 0
    assert set(model.class_cards()) == set(map(int, np.unique(y[tr])))
    assert all(card["rule_count"] >= 1 for card in model.class_cards().values())
    cards = model.rule_cards()
    assert len(cards) == model.n_rules_
    for card in cards:
        assert card["conditions"]
        assert 0.0 <= card["wilson_lower"] <= 1.0
        assert 0.0 <= card["stability"] <= 1.0
        assert card["train_precision"] >= model.min_precision - 1e-12
    ind = model.rule_indicators(X[te]).astype(float)
    logits = model.class_evidence(X[te])
    assert np.allclose(ind @ model.rule_weights_ + model.intercept_, logits)
    probs = model.predict_proba(X[te])
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs.shape == (len(te), 3)
    pred = model.predict(X[te])
    assert pred.shape == (len(te),)
    cov = model.own_class_coverage(X[te])
    assert cov["accepted"].shape == (len(te),)
    assert cov["max_probability"].shape == (len(te),)
    assert set(np.unique(cov["predicted_labels"])).issubset(set(np.unique(y[tr])))
    firing = model.class_rule_firing(X[te], int(np.unique(y[tr])[0]))
    assert firing.dtype == bool and firing.shape == (len(te),)
    stats = model.rule_bank_stats_
    assert stats["per_class"]
    with pytest.raises(RuntimeError):
        EnsembleRuleArchitecture().predict(X[:2])
    with pytest.raises(ValueError):
        EnsembleRuleArchitecture(n_estimators=0)
    with pytest.raises(ValueError):
        EnsembleRuleArchitecture(stability_splits=0, stability_fraction=0.2)
