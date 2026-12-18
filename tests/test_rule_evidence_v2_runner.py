import numpy as np
import pytest

from scripts import run_rule_evidence_v2_exploratory as runner


def test_loader_requests_only_official_train_split(monkeypatch, tmp_path):
    calls = []

    def fake_load_classification(name, split, extract_path):
        calls.append((name, split, extract_path))
        rng = np.random.default_rng(0)
        x = rng.normal(size=(30, 2, 20))
        # Make class structure somewhat learnable.
        x[:15, 0, :] += 2.0
        y = np.array([0, 1, 2] * 10)
        return x, y

    monkeypatch.setattr(
        runner, "load_classification", fake_load_classification
    )
    d = runner._load_dataset("demo", "Demo", tmp_path)
    assert calls == [("Demo", "train", str(tmp_path))]
    assert len(d["train_idx"]) + len(d["val_idx"]) == 30
    assert not set(d["train_idx"]) & set(d["val_idx"])
    assert d["features"]["current12"][0].shape == (30, 24)
    assert d["features"]["catch22"][0].shape == (30, 44)
    assert d["features"]["catch24"][0].shape == (30, 48)
    for rep in runner.REPRESENTATIONS:
        X, names = d["features"][rep]
        assert len(names) == X.shape[1]
        assert np.isfinite(X).all()


def test_classification_metrics_worst_recall():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 0, 0, 0])
    m = runner._classification_metrics(y, pred)
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert m["worst_class_recall"] == pytest.approx(0.0)
