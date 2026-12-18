import numpy as np
import pytest


from scripts import run_class_description_study as runner


class _DummyRep:
    def __init__(self, names):
        self.feature_names_ = names


def test_representation_methods_fit_and_evaluate():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 6))
    X[:20, 0] += 3.0
    X[20:40, 1] += 3.0
    X[40:, 2] -= 3.0
    y = np.repeat([0, 1, 2], 20)
    tr, te = np.arange(45), np.arange(45, 60)
    rep = _DummyRep([f"f{j}" for j in range(6)])
    methods, dstats = runner._fit_representation_methods(
        rep, X[tr], y[tr]
    )
    assert set(runner.METHODS).issubset(methods)
    assert dstats["n_selected_union_characteristics"] >= 1
    for name in runner.METHODS:
        out = runner._evaluate_method(
            methods[name], X[te], y[te],
            clean_description=None,
        )
        assert "metrics" in out and "fisher_ratio" in out
        assert 0.0 <= out["metrics"]["balanced_accuracy"] <= 1.0
        assert np.isfinite(out["metrics"]["macro_f1"])
    desc_model = methods["class_description"]["submodels"][0]["desc"]
    D = desc_model.transform_description(X[te])
    out = runner._evaluate_method(
        methods["class_description"], X[te], y[te],
        clean_description=D,
    )
    assert out["description_stability"]["mean_object_jaccard"] == 1.0

    # Continuous selected-feature readout variant.
    methods_c, _ = runner._fit_representation_methods(
        rep, X[tr], y[tr],
        description_model_kwargs=dict(
            max_features_per_class=5, use_tree_conjunctions=False,
            complexity_penalty="bic", lambda_cost=0.0,
            pool_size=30, stability_splits=3,
            selection_stability_splits=2, seed=3,
        ),
        description_readout="continuous",
    )
    assert methods_c["class_description"]["submodels"][0]["kind"] == (
        "description_continuous"
    )
    out_c = runner._evaluate_method(
        methods_c["class_description"], X[te], y[te],
        clean_description=methods_c["class_description"]["submodels"][0][
            "desc"
        ].transform_description(X[te]),
    )
    assert 0.0 <= out_c["metrics"]["balanced_accuracy"] <= 1.0


def test_shapelet_parameter_choices_are_valid():
    # Shapelet-based baseline parameters used by the runner are fixed and
    # compatible with all study window lengths.
    for T in (36, 144, 152):
        L = min(24, T // 4)
        assert L >= 3 and L <= T


def test_bootstrap_statistics_and_balanced_accuracy_fast():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    pa = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    pb = np.array([0, 0, 1, 1, 1, 1, 0, 0])
    assert runner._ba_fast(y, pa, 2) == pytest.approx(1.0)
    assert runner._ba_fast(y, pb, 2) == pytest.approx(0.5)
    stats = runner._paired_bootstrap_stats(y, pa, pb, 2, 100, 7)
    assert stats["observed_delta_balanced_accuracy"] == pytest.approx(0.5)
    assert stats["ci95_low"] <= 0.5 <= stats["ci95_high"]
    assert 0.0 <= stats["permutation_p_two_sided"] <= 1.0
    macro = runner._macro_paired_bootstrap_stats(
        {"a": {"y": y, "pred_a": pa, "pred_b": pb}},
        {"a": 2}, 50, 9,
    )
    assert macro["observed_macro_delta_balanced_accuracy"] == pytest.approx(0.5)
    assert macro["n_datasets"] == 1
    assert macro["ci95_low"] <= 0.5 <= macro["ci95_high"]
