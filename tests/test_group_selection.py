import numpy as np
import pytest

from beaconxai.group_selection import (
    DEFAULT_LAMBDAS, GROUPS, N_COMPACT, balanced_weights,
    fit_sparse_group_logistic, nested_group_selection,
)
from beaconxai.transfer_candidate_policy import BASE_FEATURES
from beaconxai.transition_rules import FEATURE_COLUMNS


def _synthetic(groups=4, per_group=24, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(groups * per_group, N_COMPACT))
    logits = 2.2 * X[:, 1] - 1.8 * X[:, 11] + .04
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-logits))).astype(int)
    # Ensure every outer group has both classes.
    for g in range(groups):
        ix = slice(g * per_group, (g + 1) * per_group)
        y[ix] = np.arange(per_group) % 2
    return X, y, np.repeat(np.arange(groups), per_group)


def test_single_class_fold_uses_smoothed_intercept_only():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, N_COMPACT))
    model = fit_sparse_group_logistic(X, np.zeros(12), .01)
    weighted = fit_sparse_group_logistic(X, np.zeros(12), .01,
                                         weights=np.ones(12))
    assert model.converged and model.n_iter == 0
    assert model.selected() == () and np.all(model.coef == 0)
    assert weighted.selected() == () and weighted.intercept == model.intercept
    predictions = model.predict_logit(X)
    assert np.allclose(predictions, predictions[0])
    assert np.isfinite(predictions).all() and predictions[0] < 0
    with pytest.raises(ValueError):
        balanced_weights(np.zeros(12))


def test_sparse_group_logistic_is_finite_and_shrinks_with_lambda():
    X, y, _ = _synthetic()
    weak = fit_sparse_group_logistic(X, y, 1e-4, alpha=.5)
    strong = fit_sparse_group_logistic(X, y, .05, alpha=.5)
    assert weak.converged and strong.converged
    assert len(strong.selected()) <= len(weak.selected())
    assert np.isfinite(weak.predict_logit(X)).all()
    assert np.linalg.norm(strong.coef) <= np.linalg.norm(weak.coef) + 1e-12
    loss = lambda z, label: float(np.mean(np.logaddexp(0, z) - label * z))
    assert loss(weak.predict_logit(X), y) < loss(np.zeros(len(y)) + np.log(y.mean() / (1 - y.mean())), y)
    with pytest.raises(ValueError):
        fit_sparse_group_logistic(X, y, -1.)
    with pytest.raises(ValueError):
        fit_sparse_group_logistic(X[:, :-1], y, .01)
    with pytest.raises(ValueError):
        fit_sparse_group_logistic(X, y, .01, groups=(("bad", tuple(range(N_COMPACT - 1))),))
    with pytest.raises(ValueError):
        fit_sparse_group_logistic(X, y, .01, groups=(("a", (0, 0)), ("b", tuple(range(1, N_COMPACT)))))


def test_nested_group_selection_has_no_outer_label_leak():
    X, y, groups = _synthetic()
    names = tuple(f"f{i}" for i in range(N_COMPACT))
    lambdas = (1e-3, 1e-2)
    first = nested_group_selection(X, y, groups, column_names=names,
                                   lambdas=lambdas)
    changed = y.copy()
    held = int(np.unique(groups)[-1])
    changed[groups == held] = 1 - changed[groups == held]
    second = nested_group_selection(X, changed, groups, column_names=names,
                                    lambdas=lambdas)
    a = next(f for f in first["outer_folds"] if f["held_out_participant"] == held)
    b = next(f for f in second["outer_folds"] if f["held_out_participant"] == held)
    assert a["lambda_chosen"] == b["lambda_chosen"]
    assert a["selected_compact"] == b["selected_compact"]
    assert a["inner_cv_losses"] == b["inner_cv_losses"]
    assert a["heldout_log_loss"] != b["heldout_log_loss"]
    n_groups, n_lambdas = len(np.unique(groups)), len(lambdas)
    expected_fits = n_groups ** 2 * n_lambdas + n_groups + 1
    assert first["computation"]["logistic_fits"] == expected_fits
    assert first["computation"]["participants"] == n_groups
    assert first["computation"]["all_fits_converged"]
    assert first["final_model_converged"]
    assert all(f["converged"] and f["inner_cv_convergence"]["all_converged"]
               for f in first["outer_folds"])
    assert second["computation"]["all_fits_converged"]
    assert "model" in first and hasattr(first["model"], "predict_logit")
    assert set(first["feature_frequency_in_outer_folds"]).issubset(set(names))


def test_nested_selection_handles_single_class_training_folds():
    X, y, groups = _synthetic(groups=5, per_group=12)
    y[:] = 0
    y[groups == 0] = 1
    out = nested_group_selection(X, y, groups, lambdas=(1e-3, 1e-2),
                                 max_iter=100)
    assert out["computation"]["participants"] == 5
    held_positive = next(f for f in out["outer_folds"]
                         if f["held_out_participant"] == 0)
    assert held_positive["selected_compact"] == []
    assert held_positive["heldout_log_loss"] > 0
    assert all(np.isfinite(f["heldout_log_loss"])
               for f in out["outer_folds"])


def test_group_partition_matches_compact_feature_layout():
    names = tuple(BASE_FEATURES[i] for i in FEATURE_COLUMNS)
    assert len(names) == N_COMPACT
    grouped = {name: [names[i] for i in cols] for name, cols in GROUPS}
    assert grouped["size"] == ["n_selected_fraction"]
    assert grouped["membership"] == [f"component_{i}" for i in range(10)]
    assert grouped["support"] == ["support_mean_online",
                                  "support_max_online"]
    assert grouped["prior_gain"] == ["prior_gain_min", "prior_gain_mean",
                                     "prior_gain_spread"]
    assert grouped["component_gain"] == ["component_gain_min",
                                         "component_gain_max",
                                         "component_gain_mean"]
    assert grouped["geometry_summary"] == ["time_mask_center",
                                           "adjacent_selected_pair_fraction"]


def test_nested_group_selection_validation():
    X, y, groups = _synthetic()
    with pytest.raises(ValueError):
        nested_group_selection(X, y, groups, lambdas=(-1.,))
    with pytest.raises(ValueError):
        nested_group_selection(X, y, groups,
                               column_names=tuple("x" for _ in range(3)))
    with pytest.raises(ValueError):
        nested_group_selection(X, y, np.zeros(len(y), dtype=int),
                               lambdas=(1e-3,))
    assert all(cols for _, cols in GROUPS)
    assert sorted(i for _, cols in GROUPS for i in cols) == list(range(N_COMPACT))
    assert DEFAULT_LAMBDAS[-1] > DEFAULT_LAMBDAS[0]
