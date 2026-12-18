import numpy as np
import pytest

from scripts import run_rule_evidence_v3_exploratory as runner
from scripts import run_rule_evidence_v2_exploratory as v2_runner


def test_v3_loader_requests_only_train_and_adds_local_features(
    monkeypatch, tmp_path
):
    calls = []

    def fake_load_classification(name, split, extract_path):
        calls.append((name, split, extract_path))
        rng = np.random.default_rng(0)
        x = rng.normal(size=(30, 2, 20))
        x[:15, 0, :] += 2.0
        y = np.array([0, 1, 2] * 10)
        return x, y

    monkeypatch.setattr(
        v2_runner, "load_classification", fake_load_classification
    )
    d = runner._load_dataset("demo", "Demo", tmp_path)
    assert calls == [("Demo", "train", str(tmp_path))]
    assert set(d["features"]) == set(runner.REPRESENTATIONS)
    for rep in runner.REPRESENTATIONS:
        X, names = d["features"][rep]
        assert X.shape[0] == 30
        assert X.shape[1] == len(names)
        assert np.isfinite(X).all()
    assert d["features"]["local_catch24"][0].shape[1] == (
        d["features"]["local_segment"][0].shape[1]
        + d["features"]["catch24"][0].shape[1]
    )


def test_v3_metrics_worst_recall():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 0, 0, 0])
    m = runner._classification_metrics(y, pred)
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert m["worst_class_recall"] == pytest.approx(0.0)
