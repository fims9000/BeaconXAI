import numpy as np
import pytest

from beaconxai.power import sample_multiplier_for_power, two_sided_power
from beaconxai.class_descriptions_v4 import BinnedQuantileDescriptionModel
from scripts import run_class_descriptions_v4_study as runner


def test_power_helpers():
    p1 = two_sided_power(0.02, 0.01)
    p2 = two_sided_power(0.03, 0.01)
    assert 0.0 <= p1 <= 1.0
    assert p2 > p1
    mult = sample_multiplier_for_power(0.01, 0.02)
    assert mult > 1.0
    with pytest.raises(ValueError):
        two_sided_power(0.02, 0.0)
    with pytest.raises(ValueError):
        sample_multiplier_for_power(0.0, 0.02)
    with pytest.raises(ValueError):
        sample_multiplier_for_power(0.01, 0.0)


def test_loader_requests_only_official_train_split(monkeypatch, tmp_path):
    calls = []

    def fake_load_classification(name, split, extract_path):
        calls.append((name, split, extract_path))
        rng = np.random.default_rng(0)
        x = rng.normal(size=(30, 2, 12))
        y = np.array([0, 1, 2] * 10)
        return x, y

    monkeypatch.setattr(runner, "load_classification", fake_load_classification)
    d = runner._load_dataset("demo", "Demo", tmp_path)
    assert calls == [("Demo", "train", str(tmp_path))]
    assert len(d["train_idx"]) + len(d["val_idx"]) == 30
    assert not set(d["train_idx"]) & set(d["val_idx"])
    assert d["windows"].shape == (30, 12, 2)


def test_binned_v4_methods_evaluate_and_predict():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, size=(40, 4)),
                   rng.normal(0, 1, size=(40, 4))])
    X[:20, 0] += 2.0
    X[40:60, 1] -= 2.0
    y = np.array([0] * 20 + [1] * 20 + [0] * 20 + [1] * 20)
    tr, te = np.arange(60), np.arange(60, 80)
    names = [f"f{j}" for j in range(4)]
    model = BinnedQuantileDescriptionModel(
        n_bins=4, max_features_per_class=4, pool_size=10,
        min_bin_count=2, stability_splits=2,
        selection_stability_splits=1, seed=1,
    ).fit(X[tr], y[tr], feature_names=names)
    for readout in ("onehot", "continuous"):
        sub = runner._fit_binned_description(
            model, X[tr], y[tr], readout
        )
        pred = runner._predict_v4_method(sub, X[te])
        assert pred.shape == (20,)
        res = runner._evaluate_v4_method(sub, X[te], y[te])
        assert 0.0 <= res["metrics"]["balanced_accuracy"] <= 1.0
        assert res["predictions"].shape == (20,)
    with pytest.raises(ValueError):
        runner._fit_binned_description(model, X[tr], y[tr], "bogus")
