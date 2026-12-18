import numpy as np
import pytest
from sklearn.datasets import make_blobs

from beaconxai.class_descriptions_study import (
    ClassDescriptionModel,
    DependencyRepresentation,
    StatRepresentation,
    TemporalFragmentRepresentation,
    apply_transform,
    class_specific_select_features,
    classification_metrics,
    description_jaccard,
    fisher_ratio,
    mrmr_select_features,
    quantile_discretize,
)


def _windows(seed=0):
    rng = np.random.default_rng(seed)
    N, T, C = 60, 40, 3
    y = np.repeat([0, 1, 2], N // 3)
    t = np.linspace(0, 1, T)
    X = rng.normal(0, 0.2, size=(N, T, C))
    for i in range(N):
        if y[i] == 0:
            X[i, :, 0] += np.sin(2 * np.pi * 2 * t)
            X[i, :, 1] += np.sin(2 * np.pi * 2 * t)
        elif y[i] == 1:
            X[i, :, 0] += np.sin(2 * np.pi * 5 * t)
            X[i, :, 2] += np.cos(2 * np.pi * 3 * t)
        else:
            X[i, :, 1] += (t - 0.5) * 3
    return X, y


def test_representations_fit_transform_shapes_and_determinism():
    X, y = _windows()
    tr, te = np.arange(40), np.arange(40, 60)
    reps = [
        StatRepresentation().fit(X[tr], y[tr]),
        DependencyRepresentation().fit(X[tr], y[tr]),
        TemporalFragmentRepresentation(
            n_fragments=4, fragment_length=8, max_candidates=200, seed=5
        ).fit(X[tr], y[tr]),
    ]
    for rep in reps:
        Ztr = rep.transform(X[tr])
        Zte = rep.transform(X[te])
        assert Ztr.shape == (len(tr), rep.n_features_)
        assert Zte.shape == (len(te), rep.n_features_)
        assert Ztr.shape[1] == len(rep.feature_names_)
        assert np.isfinite(Ztr).all() and np.isfinite(Zte).all()
    # Deterministic fragment representation.
    f1 = TemporalFragmentRepresentation(
        n_fragments=4, fragment_length=8, max_candidates=200, seed=5
    ).fit(X[tr], y[tr])
    f2 = TemporalFragmentRepresentation(
        n_fragments=4, fragment_length=8, max_candidates=200, seed=5
    ).fit(X[tr], y[tr])
    assert np.allclose(f1.transform(X[te]), f2.transform(X[te]))
    with pytest.raises(RuntimeError):
        TemporalFragmentRepresentation().transform(X[te])
    with pytest.raises(ValueError):
        StatRepresentation().fit(np.zeros((2, 4)))
    with pytest.raises(ValueError):
        DependencyRepresentation().fit(np.full((2, 4, 1), np.nan))


def test_class_description_model_and_characteristics():
    X, y = make_blobs(
        n_samples=120, n_features=6, centers=3, cluster_std=0.8,
        random_state=3,
    )
    names = [f"f{j}" for j in range(X.shape[1])]
    rng = np.random.default_rng(1)
    order = rng.permutation(len(y))
    tr, te = order[:90], order[90:]
    model = ClassDescriptionModel(
        max_features_per_class=4, lambda_cost=0.01, stability_weight=0.05,
        min_support_count=2, pool_size=30, stability_splits=3,
        selection_stability_splits=2, seed=7,
    ).fit(X[tr], y[tr], feature_names=names)
    assert model.classes_.tolist() == sorted(np.unique(y).tolist())
    assert len(model.selected_union_) >= 1
    assert len(model.used_features_) >= 1
    Dtr = model.transform_description(X[tr])
    Dte = model.transform_description(X[te])
    assert Dtr.shape == (len(tr), len(model.selected_union_))
    assert Dte.shape == (len(te), len(model.selected_union_))
    assert set(np.unique(Dte)).issubset({0, 1})
    stats = model.description_stats()
    assert stats["n_classes"] == model.n_classes_
    assert stats["n_selected_union_characteristics"] == len(model.selected_union_)
    assert stats["n_unique_underlying_features"] == len(model.used_features_)
    assert 0.0 <= stats["selection_stability_jaccard"] <= 1.0
    assert stats["mean_selected_characteristics"] >= 1.0
    with pytest.raises(ValueError):
        ClassDescriptionModel().fit(X[:1], y[:1])
    with pytest.raises(ValueError):
        ClassDescriptionModel().fit(X, y[:, None])
    with pytest.raises(ValueError):
        model.transform_description(X[:, :2])


def test_class_description_model_tree_conjunctions_and_bic_penalty():
    rng = np.random.default_rng(5)
    X = np.vstack([rng.normal(0, 1, size=(80, 4)),
                   rng.normal(0, 1, size=(80, 4))])
    X[:40, 0] += 2.0
    X[:40, 1] += 2.0
    X[40:80, 0] -= 2.0
    X[40:80, 1] -= 2.0
    y = np.array([0] * 40 + [1] * 40 + [0] * 40 + [1] * 40)
    names = [f"f{j}" for j in range(4)]
    model = ClassDescriptionModel(
        max_features_per_class=5, lambda_cost=0.0,
        complexity_penalty="bic", bic_multiplier=1.0,
        use_tree_conjunctions=True, tree_depth=2, min_tree_leaf=3,
        min_support_count=3, pool_size=30, stability_splits=3,
        selection_stability_splits=2, seed=3,
    ).fit(X, y, feature_names=names)
    assert any(len(c.literals) >= 1 for c in model.characteristics_)
    D = model.transform_description(X)
    assert D.shape == (len(X), len(model.selected_union_))
    assert set(np.unique(D)).issubset({0, 1})
    stats = model.description_stats()
    assert stats["n_unique_underlying_features"] >= 1
    with pytest.raises(ValueError):
        ClassDescriptionModel(complexity_penalty="bogus")


def test_stability_selection_option_preserves_outputs():
    rng = np.random.default_rng(11)
    X = np.vstack([rng.normal(0, 1, size=(60, 4)),
                   rng.normal(0, 1, size=(60, 4))])
    X[:30, 0] += 2.0
    X[30:60, 1] += 2.0
    X[60:90, 2] -= 2.0
    y = np.array([0] * 30 + [1] * 30 + [0] * 30 + [1] * 30)
    names = [f"f{j}" for j in range(4)]
    model = ClassDescriptionModel(
        max_features_per_class=4, lambda_cost=0.0,
        complexity_penalty="bic", bic_multiplier=1.0,
        stability_selection_splits=2,
        stability_selection_threshold=0.5,
        min_support_count=3, pool_size=30, stability_splits=2,
        selection_stability_splits=2, seed=3,
    ).fit(X, y, feature_names=names)
    assert model.selected_union_
    D = model.transform_description(X)
    assert D.shape == (len(X), len(model.selected_union_))
    stats = model.description_stats()
    assert 0.0 <= stats["selection_stability_jaccard"] <= 1.0
    assert model.stability_inclusion_frequency_


def test_selection_baselines_and_metrics():
    X, y = make_blobs(
        n_samples=80, n_features=8, centers=3, cluster_std=0.7,
        random_state=4,
    )
    K, _ = quantile_discretize(X, X[:3], n_bins=4)
    assert K.shape == X.shape
    assert K.min() >= 0
    m = mrmr_select_features(X, y, k=4)
    c = class_specific_select_features(X, y, k=4)
    assert len(m) == 4 and len(set(m)) == 4
    assert len(c) == 4 and len(set(c)) == 4
    assert all(0 <= i < X.shape[1] for i in m + c)
    met = classification_metrics(np.array([0, 1, 1]), np.array([0, 1, 2]))
    assert met["accuracy"] == pytest.approx(2 / 3)
    assert 0.0 <= met["balanced_accuracy"] <= 1.0
    assert 0.0 <= met["macro_f1"] <= 1.0
    assert fisher_ratio(X, y) > 0.0
    a = np.array([[1, 0, 1], [0, 1, 0]], dtype=bool)
    b = np.array([[1, 1, 0], [0, 1, 0]], dtype=bool)
    jac = description_jaccard(a, b)
    assert jac["mean_object_jaccard"] == pytest.approx((1 / 3 + 1.0) / 2)
    assert jac["firing_rate_abs_change"] >= 0.0


def test_robustness_transforms_are_finite_and_applicable():
    X, y = _windows()
    train_std = X[:40].std(axis=(0, 1))
    for kind in ("noise", "amplitude", "time_shift",
                 "channel_dropout", "dependency_change"):
        Xt = apply_transform(X[40:], kind, train_std=train_std, seed=3)
        assert Xt.shape == X[40:].shape
        assert np.isfinite(Xt).all()
    dropout = apply_transform(
        X[40:], "channel_dropout", train_std=train_std
    )
    assert np.all(dropout[:, :, 1] == 0.0)
    dep = apply_transform(
        X[40:], "dependency_change", train_std=train_std
    )
    # Pair energy is preserved by orthogonal mixing.
    e0 = np.sum(X[40:, :, 0] ** 2 + X[40:, :, 1] ** 2)
    e1 = np.sum(dep[:, :, 0] ** 2 + dep[:, :, 1] ** 2)
    assert e1 == pytest.approx(e0)
    with pytest.raises(ValueError):
        apply_transform(X[40:, :, :1], "channel_dropout", train_std=train_std[0:1])
    with pytest.raises(ValueError):
        apply_transform(X[40:], "unknown", train_std=train_std)
