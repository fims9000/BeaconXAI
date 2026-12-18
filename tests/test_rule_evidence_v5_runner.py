import numpy as np

from scripts import run_rule_evidence_v5_external_exploratory as runner


def test_v5_loader_requests_only_official_train(monkeypatch, tmp_path):
    calls = []

    def fake_load_classification(**kwargs):
        calls.append(dict(kwargs))
        rng = np.random.default_rng(0)
        x = rng.normal(size=(30, 2, 64))
        x[:15, 0, :] += 2.0
        y = np.array([0, 1, 2] * 10)
        return x, y

    monkeypatch.setattr(runner, "load_classification", fake_load_classification)
    d = runner._load_raw("demo", "Demo", "cache", tmp_path)
    assert len(calls) == 1
    assert calls[0]["split"] == "train"
    assert calls[0]["extract_path"] == str(tmp_path)
    assert set(d["features"]) == {
        "current12", "catch24", "local_segment", "local_multiscale"
    }
    for rep, (X, names) in d["features"].items():
        assert X.shape[0] == 30
        assert X.shape[1] == len(names)
        assert np.isfinite(X).all()
