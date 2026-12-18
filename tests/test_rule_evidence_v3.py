import numpy as np
import pytest
from sklearn.datasets import make_blobs

from beaconxai.rule_evidence_v3 import (
    HybridRuleArchitecture,
    extract_local_multichannel_features,
)


def test_local_multichannel_features_shapes_and_finiteness():
    rng = np.random.default_rng(0)
    windows = rng.normal(size=(6, 40, 3))
    windows[:, :, 0] += 2.0
    X, names = extract_local_multichannel_features(
        windows, n_segments=4, max_channels_for_pairs=12
    )
    assert X.shape[1] == len(names)
    assert len(set(names)) == len(names)
    assert np.isfinite(X).all()
    # 4 segments * (3 channels * 7 stats + 2 coupling) + 3 pairs * 2
    assert X.shape[1] == 4 * (3 * 7 + 2) + 3 * 2
    # High-channel mode skips pair-specific features.
    wide = rng.normal(size=(4, 24, 5))
    Xw, nw = extract_local_multichannel_features(
        wide, n_segments=3, max_channels_for_pairs=2
    )
    assert Xw.shape == (4, len(nw)) and np.isfinite(Xw).all()
    assert not any("local_pair_" in n for n in nw)
    # Short/constant windows still work.
    short = np.zeros((2, 4, 2))
    Xs, ns = extract_local_multichannel_features(short, n_segments=6)
    assert Xs.shape == (2, len(ns)) and np.isfinite(Xs).all()
    with pytest.raises(ValueError):
        extract_local_multichannel_features(np.zeros((2, 10)))
    with pytest.raises(ValueError):
        extract_local_multichannel_features(
            np.full((2, 10, 1), np.nan)
        )


def test_hybrid_rule_architecture_fit_and_exact_decomposition():
    X, y = make_blobs(
        n_samples=150, n_features=6, centers=3, cluster_std=0.7,
        random_state=4,
    )
    rng = np.random.default_rng(4)
    order = rng.permutation(len(y))
    tr, te = order[:110], order[110:]
    names = [f"x{j}" for j in range(X.shape[1])]
    model = HybridRuleArchitecture(
        n_estimators=10, max_depth=3, min_samples_leaf=3,
        max_candidates_per_class=15, max_rules_per_class=4,
        stability_splits=2, min_stability=0.5,
        base_top_k=4, readout_C=0.5, seed=7,
    ).fit(X[tr], y[tr], feature_names=names)
    assert model.n_rules_ > 0
    assert len(model.base_feature_indices_) == 4
    assert model.base_weights_.shape == (4, 3)
    assert model.rule_readout_weights_.shape == (model.n_rules_, 3)
    assert model.decomposition_error(X[te]) < 1e-10
    logits = model.class_evidence(X[te])
    assert logits.shape == (len(te), 3)
    probs = model.predict_proba(X[te])
    assert np.allclose(probs.sum(axis=1), 1.0)
    pred = model.predict(X[te])
    assert pred.shape == (len(te),)
    cov = model.own_class_coverage(X[te])
    assert cov["accepted"].shape == (len(te),)
    cards = model.rule_cards()
    assert len(cards) == model.n_rules_
    assert all("weights" in c and c["conditions"] for c in cards)
    assert set(model.class_cards()) == set(map(int, np.unique(y[tr])))
    with pytest.raises(RuntimeError):
        HybridRuleArchitecture().predict(X[:2])
    with pytest.raises(ValueError):
        HybridRuleArchitecture(base_top_k=0)
    with pytest.raises(ValueError):
        HybridRuleArchitecture(readout_C=0.0)
