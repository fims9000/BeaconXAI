import numpy as np
import pytest

from scripts import run_rule_evidence_v4_exploratory as runner


def test_v4_loader_requests_only_train_and_builds_features(
    monkeypatch, tmp_path
):
    calls = []

    def fake_load_classification(name, split, extract_path):
        calls.append((name, split, extract_path))
        rng = np.random.default_rng(0)
        x = rng.normal(size=(30, 2, 64))
        x[:15, 0, :] += 2.0
        y = np.array([0, 1, 2] * 10)
        return x, y

    monkeypatch.setattr(runner.bench, "load_classification", fake_load_classification)
    d = runner._load_raw("demo", "Demo", tmp_path)
    assert calls == [("Demo", "train", str(tmp_path))]
    assert set(d["features"]) == {
        "current12", "catch24", "local_segment", "local_multiscale"
    }
    for rep, (X, names) in d["features"].items():
        assert X.shape[0] == 30
        assert X.shape[1] == len(names)
        assert np.isfinite(X).all()
    assert d["features"]["local_multiscale"][0].shape[1] >= (
        d["features"]["local_segment"][0].shape[1]
    )


def test_v4_hybrid_configs_are_valid():
    m = runner._make_hybrid("compact_hybrid", 7)
    assert m.readout_l1_ratio == 0.0
    assert m.base_top_k == 12
    s = runner._make_hybrid("sparse_hybrid", 7)
    assert s.readout_l1_ratio == pytest.approx(0.5)
    v = runner._make_hybrid("hybrid_v3_stable", 7)
    assert v.readout_l1_ratio == 0.0
    assert v.base_top_k == 32
    with pytest.raises(ValueError):
        runner._make_hybrid("bad", 7)
