import numpy as np
import pytest
from sklearn.datasets import make_blobs

from beaconxai.rule_evidence import (
    Literal,
    Rule,
    RuleEvidenceArchitecture,
    _rule_mask,
)


def _toy_split(seed=3):
    X, y = make_blobs(
        n_samples=180, n_features=6, centers=3, cluster_std=0.45,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    train, test = order[:120], order[120:]
    names = [f"x{j}" for j in range(X.shape[1])]
    return X.astype(float), y.astype(int), train, test, names


def _small_model(**overrides):
    params = dict(
        max_depth=3, min_samples_leaf=4, max_rules_per_class=6,
        min_precision=0.5, min_class_support=0.0, C=1.0, seed=7,
    )
    params.update(overrides)
    return RuleEvidenceArchitecture(**params)


def test_model_validation_and_fit_errors():
    X, y, _, _, names = _toy_split()
    for kwargs in (
        {"max_depth": 0}, {"min_samples_leaf": 0}, {"max_rules_per_class": 0},
        {"min_precision": -0.1}, {"min_precision": 1.1},
        {"min_class_support": -0.1}, {"min_class_support": 1.1},
        {"C": 0.0}, {"C": np.inf},
    ):
        with pytest.raises(ValueError):
            _small_model(**kwargs)
    with pytest.raises(ValueError):
        _small_model(seed=1.5)
    for bad in (np.zeros((1, 3)), np.zeros((4, 0)), np.full((4, 3), np.nan)):
        with pytest.raises(ValueError):
            _small_model().fit(bad, np.array([0, 1, 0, 1])[: len(bad)])
    with pytest.raises(ValueError):
        _small_model().fit(X, np.array([0] * len(X)))
    with pytest.raises(ValueError):
        _small_model().fit(X, y[:, None])
    model = _small_model()
    with pytest.raises(RuntimeError):
        model.predict(X[:2])
    model.fit(X, y, feature_names=names)
    with pytest.raises(ValueError):
        model.fit(X, y, feature_names=names[:-1])
    with pytest.raises(ValueError):
        model.predict(X[:, :3])
    bad_q = X[:2].copy()
    bad_q[0, 0] = np.nan
    with pytest.raises(ValueError):
        model.explain(bad_q)
    with pytest.raises(ValueError):
        model.explain(X[:2], top_k=0)
    with pytest.raises(ValueError):
        model.explain_one(X[:1, :3])


def test_fit_predict_cards_and_exact_additive_explanation():
    X, y, train, test, names = _toy_split()
    Xtr, ytr = X[train], y[train]
    model = _small_model().fit(Xtr, ytr, feature_names=names)
    Xte, yte = X[test], y[test]

    assert model.n_rules_ > 0
    assert len(model.rules_) == model.n_rules_
    assert model.feature_names_ == names
    cards = model.rule_cards()
    class_cards = model.class_cards()
    assert len(cards) == model.n_rules_
    assert set(class_cards) == set(map(int, np.unique(ytr)))
    assert all(card["rule_count"] >= 1 for card in class_cards.values())
    assert all(len(card["conditions"]) >= 1 for card in cards)
    for card in cards:
        assert 0.0 <= card["train_support"] <= 1.0
        assert 0.0 <= card["train_precision"] <= 1.0
        assert card["train_lift"] >= 0.0
        assert card["conditions"]
        for cond in card["conditions"]:
            assert cond["feature_name"] in names
            assert 0 <= cond["feature_index"] < X.shape[1]
            assert cond["op"] in {"<=", ">"}
            assert np.isfinite(cond["threshold"])
        lits = tuple(
            Literal(c["feature_index"], c["op"], c["threshold"])
            for c in card["conditions"]
        )
        mask = _rule_mask(Xtr, lits)
        rule = model.rules_[card["rule_id"]]
        assert int(np.sum(mask & (ytr == rule.class_label))) > 0

    out = model.explain(Xte, top_k=2)
    logits = np.asarray(out["class_evidence"])
    probs = np.asarray(out["probabilities"])
    pred = np.asarray(out["predicted_labels"])
    assert out["n_samples"] == len(test)
    assert np.array_equal(pred, model.predict(Xte))
    assert np.array_equal(pred, model.classes_[np.argmax(logits, axis=1)])
    assert np.allclose(logits, model.class_evidence(Xte))
    assert np.allclose(probs, model.predict_proba(Xte))
    assert np.allclose(probs.sum(axis=1), 1.0)
    indicators = model.rule_indicators(Xte).astype(float)
    manual = indicators @ model.rule_weights_ + model.intercept_
    assert np.allclose(logits, manual, atol=1e-8)

    for i, rec in enumerate(out["records"]):
        yhat = rec["predicted_class_index"]
        fired = np.flatnonzero(indicators[i]).astype(int).tolist()
        assert rec["fired_rule_ids"] == fired
        assert rec["exact_decomposition_error"] < 1e-10
        recon = rec["intercept_contribution"] + float(
            model.rule_weights_[fired, yhat].sum()
        )
        assert abs(recon - logits[i, yhat]) < 1e-10
        assert rec["class_evidence"] == pytest.approx(logits[i].tolist())
        assert rec["predicted_label"] == int(model.classes_[yhat])
        assert len(rec["top_rules"]) <= 2
        own_contribs = model.rule_weights_[fired, yhat] if fired else np.array([])
        assert sorted([abs(t["contribution"]) for t in rec["top_rules"]],
                      reverse=True) == pytest.approx(
            sorted(np.abs(own_contribs), reverse=True)[:2]
        )
        assert rec["counterfactual_rule_available"] in (True, False)
        if rec["counterfactual_rule_available"]:
            cf_rule = model.rules_[rec["counterfactual_rule_id"]]
            assert cf_rule.class_label != rec["predicted_label"]
            assert not indicators[i, cf_rule.rule_id]
            edited = Xte[i].copy()
            for edit in rec["counterfactual_literal_edits"]:
                edited[edit["feature_index"]] = edit["target_value"]
            assert bool(_rule_mask(edited[None, :], cf_rule.literals)[0])
            assert rec["counterfactual_standardized_distance"] >= 0.0
        assert 0.0 <= rec["feature_support_fraction"] <= 1.0
        assert rec["support_exceedance_max"] >= 0.0
        assert rec["evidence_entropy"] >= 0.0

    one = model.explain_one(Xte[0], top_k=2)
    assert one["predicted_label"] == out["records"][0]["predicted_label"]
    assert one["class_evidence"] == pytest.approx(out["records"][0]["class_evidence"])
    assert model.predict(Xte[0]).shape == (1,)


def test_duplicate_feature_literals_are_grouped_in_counterfactual_edit():
    X, y, train, _, names = _toy_split()
    model = _small_model().fit(X[train], y[train], feature_names=names)
    rule = Rule(
        rule_id=999,
        class_label=0,
        class_index=0,
        literals=(
            Literal(0, ">", -0.5),
            Literal(0, "<=", 1.0),
        ),
        train_support=1.0,
        train_precision=1.0,
        train_lift=1.0,
    )
    # Too low: one upward edit must satisfy both lower and upper bounds.
    low = np.zeros(X.shape[1])
    low[0] = -2.0
    edits, distance = model._counterfactual_edit(low, rule)
    assert len(edits) == 1
    assert distance > 0.0
    edited = low.copy()
    edited[edits[0]["feature_index"]] = edits[0]["target_value"]
    assert bool(_rule_mask(edited[None, :], rule.literals)[0])
    # Too high: one downward edit must satisfy both bounds.
    high = np.zeros(X.shape[1])
    high[0] = 3.0
    edits2, distance2 = model._counterfactual_edit(high, rule)
    assert len(edits2) == 1
    assert distance2 > 0.0
    edited2 = high.copy()
    edited2[edits2[0]["feature_index"]] = edits2[0]["target_value"]
    assert bool(_rule_mask(edited2[None, :], rule.literals)[0])
    # Already inside interval: no edits.
    inside = np.zeros(X.shape[1])
    inside[0] = 0.0
    edits3, distance3 = model._counterfactual_edit(inside, rule)
    assert edits3 == [] and distance3 == 0.0


def test_determinism_shift_scores_and_data_dependence():
    X, y, train, test, names = _toy_split()
    m1 = _small_model().fit(X[train], y[train], feature_names=names)
    m2 = _small_model().fit(X[train], y[train], feature_names=names)
    assert np.array_equal(m1.predict(X[test]), m2.predict(X[test]))
    assert np.allclose(m1.class_evidence(X[test]), m2.class_evidence(X[test]))
    assert np.array_equal(m1.rule_indicators(X[test]),
                          m2.rule_indicators(X[test]))
    scores = m1.shift_scores(X[test])
    assert set(scores) == {
        "rule_firing_fraction", "any_rule_fired", "evidence_margin",
        "evidence_entropy", "max_probability", "feature_support_fraction",
        "support_exceedance_max", "support_exceedance_mean",
    }
    assert all(len(v) == len(test) for v in scores.values())
    assert np.all(scores["evidence_entropy"] >= 0.0)
    assert np.all(scores["support_exceedance_max"] >= 0.0)
    assert np.all((scores["max_probability"] > 0.0)
                  & (scores["max_probability"] <= 1.0))
    # A large constant offset must raise support exceedance.
    shifted = X[test] + 3.0 * m1.feature_scale_
    scores_shifted = m1.shift_scores(shifted)
    assert np.mean(scores_shifted["support_exceedance_max"]) > np.mean(
        scores["support_exceedance_max"]
    )
    assert np.mean(scores_shifted["feature_support_fraction"]) < np.mean(
        scores["feature_support_fraction"]
    )
    # Changing the training targets produces a different rule readout.
    perm = np.random.default_rng(11).permutation(len(train))
    half = train[perm[: len(train) // 2]]
    m3 = _small_model().fit(X[half], (y[half] + 1) % 3, feature_names=names)
    assert not np.array_equal(m3.predict(X[test]), m1.predict(X[test]))
