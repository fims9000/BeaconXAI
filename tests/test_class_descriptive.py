import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression

from beaconxai.class_descriptive import BeaconCD


def _toy(seed=7):
    X, y = make_blobs(
        n_samples=240, n_features=8, centers=3, cluster_std=1.0,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    tr, te = order[:180], order[180:]
    names = [f"f{j}" for j in range(X.shape[1])]
    return X.astype(float), y.astype(int), tr, te, names


def _model(**kwargs):
    params = dict(
        max_pair_features=4, max_class_features=4, max_global_features=3,
        lambda_cost=0.01, min_gain=0.0, min_support_count=3,
        pool_size=40, adaptive_budget=3, adaptive_pool_size=40,
        stability_splits=3, seed=11, tree_depth_pair=2,
        tree_depth_class=2, min_tree_leaf=2,
    )
    params.update(kwargs)
    return BeaconCD(**params)


def test_validation_and_errors():
    X, y, tr, te, names = _toy()
    for bad in (
        {"alpha": 0.0}, {"max_pair_features": 0}, {"lambda_cost": -1.0},
        {"min_gain": -1.0}, {"min_support_count": 0}, {"pool_size": 0},
        {"adaptive_budget": 0}, {"stability_fraction": 0.5},
        {"stability_splits": 0}, {"logistic_C": 0.0},
        {"quantiles": (0.0, 0.5)}, {"quantiles": ()},
        {"tree_depth_pair": 0}, {"tree_depth_class": 0},
        {"min_tree_leaf": 0},
    ):
        with pytest.raises(ValueError):
            _model(**bad)
    model = _model()
    with pytest.raises(RuntimeError):
        model.transform(X[:2])
    with pytest.raises(ValueError):
        model.fit(X[:, :0], y)
    with pytest.raises(ValueError):
        model.fit(X, y[:, None])
    with pytest.raises(ValueError):
        model.fit(X, np.zeros(len(y), dtype=int))
    with pytest.raises(ValueError):
        model.fit(X, y, feature_names=names[:-1])
    model.fit(X[tr], y[tr], feature_names=names)
    with pytest.raises(ValueError):
        model.transform(X[:, :2])
    with pytest.raises(ValueError):
        model.audit(X[te], base_pred=y[te], mode="nope")
    with pytest.raises(ValueError):
        model.audit(X[te], base_pred=y[te], aggregation="nope")
    with pytest.raises(ValueError):
        model.audit(X[te], base_pred=y[te], mode="adaptive_pairwise",
                    aggregation="logistic")
    with pytest.raises(ValueError):
        model.audit(X[te], base_pred=y[te], budget=0)
    with pytest.raises(ValueError):
        model.audit(X[te])


def test_fit_descriptions_and_statistics():
    X, y, tr, te, names = _toy()
    model = _model().fit(X[tr], y[tr], feature_names=names)
    assert model.classes_.tolist() == sorted(np.unique(y[tr]).tolist())
    assert model.n_features_ == X.shape[1]
    assert model.n_characteristics_ > 0
    R = model.transform(X[te])
    assert R.shape == (len(te), model.n_characteristics_)
    assert R.dtype == bool
    assert np.all((model.p1_ > 0.0) & (model.p1_ < 1.0))
    assert np.all((model.p_rest_ > 0.0) & (model.p_rest_ < 1.0))
    assert np.all(model.uncertainty_ >= 0.0)
    assert np.all(model.stability_std_ >= 0.0)
    assert np.isfinite(model.p1_).all()

    K = model.n_classes_
    assert set(model.pair_sets_) == {
        (a, b) for a in range(K) for b in range(a + 1, K)
    }
    assert set(model.class_sets_) == set(range(K))
    assert len(model.global_set_) >= 1
    summary = model.selection_summary()
    assert summary["n_pair_descriptions"] == K * (K - 1) // 2
    assert summary["pair_set_size_min"] >= 1
    assert summary["class_set_size_min"] >= 1
    assert len(model.characteristic_names()) == model.n_characteristics_
    assert all(isinstance(name, str) and len(name) > 0
               for name in model.characteristic_names())
    card = model.explain_characteristic(0, True)
    assert card["literals"] and card["fires"] is True
    assert card["cost"] >= 1.0


def test_audit_modes_and_exact_llr():
    X, y, tr, te, names = _toy()
    model = _model().fit(X[tr], y[tr], feature_names=names)
    base = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
    proba = base.predict_proba(X[te])
    modes = [
        ("static_pairwise", "llr"), ("static_pairwise", "logistic"),
        ("adaptive_pairwise", "llr"), ("global", "llr"),
        ("class_specific", "llr"),
    ]
    for mode, aggregation in modes:
        out = model.audit(
            X[te], base_proba=proba, mode=mode, aggregation=aggregation,
            return_explanations=True,
        )
        n = len(te)
        assert out["risk"].shape == (n,)
        assert np.isfinite(out["risk"]).all()
        assert np.all(out["checks"] >= 0)
        assert np.all(out["weighted_checks"] >= 0)
        assert out["mean_checks"] == pytest.approx(float(out["checks"].mean()))
        assert all(cat in {
            "consistent", "ambiguous", "potential_error", "insufficient_knowledge"
        } for cat in out["categories"])
        assert len(out["explanations"]) == n
        if mode == "adaptive_pairwise":
            assert np.all(out["checks"] <= 3)
        if mode != "adaptive_pairwise":
            assert np.allclose(
                out["risk"],
                out["support_alternative"] - out["support_predicted"],
                atol=1e-8,
            )

    # Manual check of static pairwise LLR on first object.
    out = model.audit(X[te], base_proba=proba, mode="static_pairwise",
                      return_explanations=True)
    rec = out["explanations"][0]
    pred0 = int(rec["predicted_index"])
    comp0 = int(rec["competitor_index"])
    a, b = (pred0, comp0) if pred0 < comp0 else (comp0, pred0)
    chars = model.pair_sets_[(a, b)]
    R = model.transform(X[te][:1])[0]
    expected_llrs = []
    for m in chars:
        qi = float(model.p1_[pred0, m])
        qj = float(model.p1_[comp0, m])
        expected_llrs.append(
            np.log(qi / qj) if bool(R[m]) else np.log((1 - qi) / (1 - qj))
        )
    exp_sp = sum(max(v, 0.0) for v in expected_llrs)
    exp_sa = sum(max(-v, 0.0) for v in expected_llrs)
    assert rec["support_predicted"] == pytest.approx(exp_sp)
    assert rec["support_alternative"] == pytest.approx(exp_sa)
    assert rec["risk"] == pytest.approx(exp_sa - exp_sp)
    assert len(rec["chosen"]) == len(chars)

    out_b = model.audit(X[te], base_proba=proba, mode="static_pairwise",
                        budget=1)
    assert np.all(out_b["checks"] <= 1)
    out_adapt_b = model.audit(X[te], base_proba=proba,
                              mode="adaptive_pairwise", budget=2)
    assert np.all(out_adapt_b["checks"] <= 2)
    assert out_adapt_b["mean_checks"] <= 2.0


def test_determinism_and_base_prediction_mode():
    X, y, tr, te, names = _toy()
    m1 = _model().fit(X[tr], y[tr], feature_names=names)
    m2 = _model().fit(X[tr], y[tr], feature_names=names)
    base = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
    proba = base.predict_proba(X[te])
    o1 = m1.audit(X[te], base_proba=proba, mode="static_pairwise")
    o2 = m2.audit(X[te], base_proba=proba, mode="static_pairwise")
    assert np.allclose(o1["risk"], o2["risk"])
    assert np.array_equal(o1["checks"], o2["checks"])
    o3 = m1.audit(X[te], base_pred=base.predict(X[te]), mode="static_pairwise")
    assert np.isfinite(o3["risk"]).all()
    assert np.all(o3["competitor_index"] != o3["predicted_index"])
