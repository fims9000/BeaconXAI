import numpy as np
import pytest
from sklearn import datasets
from sklearn.datasets import make_blobs

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.concept_architecture import (
    ConceptArchitecture,
    select_concept_references,
)
from scripts import run_concept_architecture_benchmark as bench


def _toy_split(seed=3):
    X, y = make_blobs(
        n_samples=120, n_features=6, centers=3, cluster_std=0.35,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    train, test = order[:90], order[90:]
    return X.astype(float), y.astype(int), train, test


def _small_model(**overrides):
    params = dict(
        k_per_class=3, hidden=16, embedding_dim=8, tau=1.0, lr=5e-3,
        epochs=120, batch_size=45, seed=7, counterfactual_margin=0.5,
        counterfactual_weight=0.5,
    )
    params.update(overrides)
    return ConceptArchitecture(**params)


def test_concept_references_are_unique_grounded_and_deterministic():
    X, y, _, _ = _toy_split()
    refs = select_concept_references(X, y, k_per_class=4, seed=7)
    refs2 = select_concept_references(X, y, k_per_class=4, seed=7)
    assert np.array_equal(refs, refs2)
    assert len(refs) == len(np.unique(y)) * 4
    assert len(np.unique(refs)) == len(refs)
    assert all(0 <= int(r) < len(X) for r in refs)
    for label in np.unique(y):
        chosen = refs[y[refs] == label]
        assert len(chosen) == 4
        assert len(np.unique(chosen)) == 4

    # Asking for more concepts than rows per class returns all rows.
    tiny_X = np.vstack([X[y == 0][:2], X[y == 1][:2]])
    tiny_y = np.array([0, 0, 1, 1])
    all_refs = select_concept_references(tiny_X, tiny_y, k_per_class=5, seed=7)
    assert sorted(all_refs.tolist()) == [0, 1, 2, 3]


def test_model_selection_validation_and_invalid_inputs():
    X, y, _, _ = _toy_split()
    with pytest.raises(ValueError):
        select_concept_references(X, y, k_per_class=0)
    with pytest.raises(ValueError):
        select_concept_references(np.zeros((1, 3)), [0], k_per_class=1)
    with pytest.raises(ValueError):
        select_concept_references(np.zeros((4, 3)), [0, 0, 0, 0], k_per_class=1)
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        select_concept_references(bad, y, k_per_class=1)

    for kwargs in (
        {"k_per_class": 0}, {"hidden": 0}, {"embedding_dim": 0},
        {"tau": 0.0}, {"tau": np.inf}, {"lr": 0.0}, {"epochs": 0},
        {"batch_size": 0}, {"counterfactual_margin": -1.0},
        {"counterfactual_weight": -1.0}, {"weight_decay": -1.0},
        {"residual": 1}, {"standardize": 0}, {"normalize": 1},
    ):
        with pytest.raises(ValueError):
            _small_model(**kwargs)

    model = _small_model(epochs=1)
    with pytest.raises(RuntimeError):
        model.predict(X[:2])
    with pytest.raises(ValueError):
        model.fit(X, y[:, None])
    model.fit(X, y)
    with pytest.raises(ValueError):
        model.predict(X[:, :3])
    bad_query = X[:2].copy()
    bad_query[0, 0] = np.nan
    with pytest.raises(ValueError):
        model.explain(bad_query)
    with pytest.raises(ValueError):
        model.explain(X[:2], top_k=0)
    with pytest.raises(ValueError):
        model.explain_one(X[0].reshape(1, -1)[:, :3])


def test_fit_predict_and_exact_native_explanation():
    X, y, train, test = _toy_split()
    Xtr, ytr = X[train], y[train]
    Xte, yte = X[test], y[test]
    model = _small_model()
    model.fit(Xtr, ytr)

    assert model.n_concepts_ == len(np.unique(ytr)) * 3
    assert np.array_equal(model.reference_inputs_, Xtr[model.reference_indices_])
    assert np.array_equal(model.concept_classes_, ytr[model.reference_indices_])
    assert model.reference_scaled_.shape == (model.n_concepts_, X.shape[1])
    assert len(model.loss_history_) == model.epochs
    assert model.train_loss_ == pytest.approx(model.loss_history_[-1])
    assert np.isfinite(model.train_loss_)
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert (model.predict(Xtr) == ytr).mean() > 0.90
    assert (model.predict(Xte) == yte).mean() > 0.85

    out = model.explain(Xte, top_k=2)
    logits = np.asarray(out["class_evidence"])
    probs = np.asarray(out["probabilities"])
    s = np.asarray(out["similarities"])
    assert out["n_samples"] == len(test)
    assert np.array_equal(out["predicted_labels"], model.classes_[np.argmax(logits, axis=1)])
    assert np.allclose(logits, model.class_evidence(Xte))
    assert np.allclose(probs, model.predict_proba(Xte))
    assert np.allclose(probs.sum(axis=1), 1.0)

    # Recompute class evidence directly from concept similarities.
    for c in model.classes_:
        mask = model.concept_classes_ == c
        sc = s[:, mask]
        m = sc.max(axis=1, keepdims=True)
        lse = (m + np.log(np.exp(sc - m).sum(axis=1, keepdims=True)))[:, 0]
        assert np.allclose(logits[:, model.class_index_[int(c)]], lse, atol=1e-10)

    cards = model.concept_cards()
    assert len(cards) == model.n_concepts_
    assert all(
        card["reference_index"] == int(model.reference_indices_[card["concept_id"]])
        and card["class_label"] != card["counterfactual_class_label"]
        for card in cards
    )

    ref_classes = model.concept_classes_
    own_resp_checked = set()
    for i, record in enumerate(out["records"]):
        assert record["sample_position"] == i
        yhat = record["predicted_class_index"]
        own = model.concept_class_indices_ == yhat
        assert record["exact_decomposition_error"] < 1e-10
        recon = (float(out["contributions"][i, own].sum())
                 + float(out["concept_entropies"][i, yhat]))
        assert abs(recon - logits[i, yhat]) < 1e-10
        assert record["class_evidence"] == pytest.approx(logits[i].tolist())
        assert record["matched_class_label"] == record["predicted_label"]
        assert int(ref_classes[record["matched_concept_id"]]) == int(record["predicted_label"])
        assert record["counterfactual_class_label"] != record["predicted_label"]
        assert int(ref_classes[record["counterfactual_concept_id"]]) != int(record["matched_class_label"])
        assert record["counterfactual_concept_id"] != record["matched_concept_id"]
        ref_idx = record["matched_reference_index"]
        assert np.array_equal(model.reference_inputs_[record["matched_concept_id"]],
                              Xtr[ref_idx])
        assert int(ytr[ref_idx]) == record["matched_class_label"]
        sims = [t["similarity"] for t in record["top_concepts"]]
        assert sims == sorted(sims, reverse=True)
        assert all(t["class_label"] == record["predicted_label"]
                   for t in record["top_concepts"])
        assert all(abs(t["contribution"] - t["responsibility"] * t["similarity"]) < 1e-12
                   for t in record["top_concepts"])
        if yhat not in own_resp_checked:
            mask = model.concept_class_indices_ == yhat
            assert np.allclose(out["responsibilities"][:, mask].sum(axis=1), 1.0)
            assert np.all(out["responsibilities"][:, mask] >= 0.0)
            own_resp_checked.add(yhat)

    one = model.explain_one(Xte[0], top_k=2)
    batch0 = out["records"][0]
    assert one["predicted_label"] == batch0["predicted_label"]
    assert one["matched_concept_id"] == batch0["matched_concept_id"]
    assert one["counterfactual_concept_id"] == batch0["counterfactual_concept_id"]
    assert one["class_evidence"] == pytest.approx(batch0["class_evidence"])
    assert one["exact_decomposition_error"] < 1e-10

    # One-dimensional single sample through prediction and encoding works.
    assert model.predict(Xte[0]).shape == (1,)
    assert model.encode(Xte[0]).shape == (1, model.embedding_dim)


def test_determinism_and_non_normalized_variant():
    X, y, train, test = _toy_split()
    m1 = _small_model(epochs=40)
    m2 = _small_model(epochs=40)
    m1.fit(X[train], y[train])
    m2.fit(X[train], y[train])
    assert np.array_equal(m1.predict(X[test]), m2.predict(X[test]))
    assert np.allclose(m1.prototype_similarities(X[test]),
                       m2.prototype_similarities(X[test]))
    for key in m1.encoder_params_:
        assert np.allclose(m1.encoder_params_[key], m2.encoder_params_[key])

    m3 = _small_model(epochs=40, normalize=False, counterfactual_margin=0.0)
    m3.fit(X[train], y[train])
    out = m3.explain(X[test])
    assert max(r["exact_decomposition_error"] for r in out["records"]) < 1e-10
    assert np.isfinite(m3.train_loss_)
    assert (m3.predict(X[test]) == y[test]).mean() > 0.8


def test_time_series_adapter_is_generic_and_validated():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(12, 32, 3))
    X = time_series_window_features(raw, n_fft_bands=4)
    assert X.shape == (12, 3 * 12)
    assert np.isfinite(X).all()
    X2 = time_series_window_features(raw, n_fft_bands=2)
    assert X2.shape == (12, 3 * 10)
    const = time_series_window_features(np.ones((5, 16, 2)), n_fft_bands=3)
    assert const.shape == (5, 2 * 11)
    assert np.isfinite(const).all()

    for bad, bands in (
        (np.zeros((2, 4)), 4),
        (np.zeros((2, 1, 3)), 4),
        (np.zeros((2, 4, 0)), 4),
        (np.full((2, 4, 2), np.nan), 4),
        (np.zeros((2, 4, 2)), 0),
    ):
        with pytest.raises(ValueError):
            time_series_window_features(bad, n_fft_bands=bands)

    y = np.array([0, 1, 0, 1, 2, 2, 1, 0, 2, 0, 1, 2])
    model = ConceptArchitecture(
        k_per_class=1, hidden=8, embedding_dim=4, epochs=15, batch_size=6,
        lr=5e-3, seed=1, counterfactual_margin=0.5, counterfactual_weight=0.5,
    ).fit(X, y)
    rec = model.explain_one(X[0])
    assert rec["exact_decomposition_error"] < 1e-10
    assert rec["matched_class_label"] == rec["predicted_label"]


def test_frozen_benchmark_splits_exclude_burned_and_stay_disjoint():
    specs = (
        ("digits", datasets.load_digits, 808, 269, 270, 450,
         "f5e88902235cff6cb2c4158bd0c146514e3cdb698b7bce6c45fbadaf70d54633"),
        ("breast_cancer", datasets.load_breast_cancer, 255, 85, 86, 143,
         "5ef7b6fb8f8475b8546a69a453eb629ba2e6a96448910d5206c1f9977026dc48"),
        ("wine", datasets.load_wine, 74, 25, 25, 54,
         "8214afd1c351d1b1552b49dc568609c473ffb7476170d51c03c625ae42ece39a"),
    )
    for name, loader, n_tr, n_va, n_te, n_burned, expected_test_hash in specs:
        data = loader()
        y = np.asarray(data.target, dtype=int)
        tr, va, te, burned, keep = bench._split_sklearn_complement(name, y, bench.SEED)
        assert (len(tr), len(va), len(te), len(burned), len(keep)) == (
            n_tr, n_va, n_te, n_burned, n_tr + n_va + n_te)
        assert bench._array_sha256(te) == expected_test_hash
        assert set(tr) | set(va) | set(te) | set(burned) == set(range(len(y)))
        assert set(keep).isdisjoint(set(burned))
        assert not (set(te) & set(burned)) and not (set(va) & set(burned))
        assert all(bench._array_sha256(a).__len__() == 64 for a in (tr, va, te))
    with pytest.raises(ValueError):
        bench._split_sklearn_complement("unknown", np.array([0, 1]), bench.SEED)

    train = set(bench.HAR_TRAIN_SUBJECTS)
    val = set(bench.HAR_VAL_SUBJECTS)
    test = set(bench.HAR_TEST_SUBJECTS)
    evaluated = set(bench.HAR_EXPLORATORY_EVAL_SUBJECTS)
    assert train == evaluated
    assert train | val | test == {
        1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30}
    assert not (val & test) and not (val & train) and not (test & train)
    assert not (val & evaluated) and not (test & evaluated)
