import numpy as np
import pytest
from sklearn.datasets import make_blobs

from beaconxai.class_descriptions_v4 import (
    BinnedQuantileDescriptionModel,
    MultiScaleDependencyRepresentation,
    SupervisedTemporalFragmentRepresentation,
)
from beaconxai.class_descriptions_study import (
    TemporalFragmentRepresentation,
)


def _windows(N=60, T=40, C=3, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], N // 3)
    t = np.linspace(0, 1, T)
    X = rng.normal(0, 0.2, size=(N, T, C))
    for i in range(N):
        if y[i] == 0:
            X[i, :, 0] += np.sin(2 * np.pi * 2 * t)
            X[i, :, 1] += np.sin(2 * np.pi * 2 * t)
        elif y[i] == 1:
            X[i, :, 0] += np.sin(2 * np.pi * 5 * t)
            if C > 2:
                X[i, :, 2] += np.cos(2 * np.pi * 3 * t)
        else:
            X[i, :, 1] += (t - 0.5) * 3
    return X, y


def test_multiscale_dependency_representation_shapes_and_finiteness():
    X, y = _windows()
    tr, te = np.arange(40), np.arange(40, 60)
    rep = MultiScaleDependencyRepresentation(n_segments=3).fit(X[tr], y[tr])
    Ztr = rep.transform(X[tr])
    Zte = rep.transform(X[te])
    assert Ztr.shape == (len(tr), rep.n_features_)
    assert Zte.shape == (len(te), rep.n_features_)
    assert len(rep.feature_names_) == rep.n_features_
    assert np.isfinite(Ztr).all() and np.isfinite(Zte).all()
    # Univariate should also work without pair/graph features.
    rep1 = MultiScaleDependencyRepresentation(n_segments=3).fit(
        X[tr, :, :1], y[tr]
    )
    Z1 = rep1.transform(X[te, :, :1])
    assert Z1.shape == (len(te), rep1.n_features_)
    assert np.isfinite(Z1).all()
    with pytest.raises(RuntimeError):
        MultiScaleDependencyRepresentation().transform(X[te])
    with pytest.raises(ValueError):
        MultiScaleDependencyRepresentation(n_segments=0)


def test_supervised_fragment_representation_is_deterministic_and_grounded():
    X, y = _windows(N=60, T=48, C=2, seed=2)
    tr, te = np.arange(40), np.arange(40, 60)
    rep1 = SupervisedTemporalFragmentRepresentation(
        n_fragments=4, fragment_length=8, max_candidates=80,
        max_score_windows=30, seed=5,
    ).fit(X[tr], y[tr])
    rep2 = SupervisedTemporalFragmentRepresentation(
        n_fragments=4, fragment_length=8, max_candidates=80,
        max_score_windows=30, seed=5,
    ).fit(X[tr], y[tr])
    assert rep1.fragments_.shape == (4, 8)
    assert np.allclose(rep1.transform(X[te]), rep2.transform(X[te]))
    Z = rep1.transform(X[te])
    assert np.isfinite(Z).all()
    assert len(rep1.feature_names_) == rep1.n_features_
    # Fallback without y uses unsupervised parent behavior.
    rep3 = SupervisedTemporalFragmentRepresentation(
        n_fragments=3, fragment_length=8, max_candidates=50, seed=1
    ).fit(X[tr])
    assert np.isfinite(rep3.transform(X[te])).all()
    with pytest.raises(ValueError):
        SupervisedTemporalFragmentRepresentation().fit(
            X[tr], y[:10]
        )


def test_binned_quantile_description_model_fit_and_transforms():
    X, y = make_blobs(
        n_samples=140, n_features=5, centers=3, cluster_std=0.7,
        random_state=4,
    )
    names = [f"f{j}" for j in range(X.shape[1])]
    rng = np.random.default_rng(1)
    order = rng.permutation(len(y))
    tr, te = order[:100], order[100:]
    model = BinnedQuantileDescriptionModel(
        n_bins=4, max_features_per_class=4, pool_size=10,
        min_bin_count=2, stability_splits=3,
        selection_stability_splits=2, seed=7,
    ).fit(X[tr], y[tr], feature_names=names)
    assert model.selected_union_
    assert model.used_features_
    OHtr = model.transform_onehot(X[tr])
    OHte = model.transform_onehot(X[te])
    assert OHtr.shape == (len(tr), len(model.selected_union_) * 4)
    assert OHte.shape == (len(te), len(model.selected_union_) * 4)
    assert set(np.unique(OHte)).issubset({0.0, 1.0})
    Cte = model.transform_selected_continuous(X[te])
    assert Cte.shape == (len(te), len(model.used_features_))
    stats = model.description_stats()
    assert stats["n_selected_union_features"] == len(model.selected_union_)
    assert 0.0 <= stats["selection_stability_jaccard"] <= 1.0
    with pytest.raises(RuntimeError):
        BinnedQuantileDescriptionModel().transform_onehot(X)
    with pytest.raises(ValueError):
        BinnedQuantileDescriptionModel(n_bins=1)
