import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.explainer import BeaconConfig, BeaconExplainer

ROOT = Path(__file__).resolve().parents[1]


def _load(rel):
    return json.loads((ROOT / rel).read_text())


def test_sklearn_window_adapter_with_explainer():
    rng = np.random.default_rng(0)
    n, t = 80, 12
    X = rng.normal(0, 0.5, (n, t, 1))
    y = np.array([0] * 40 + [1] * 40)
    X[:40, 3:7, 0] = 0.0
    X[40:, 3:7, 0] = 3.0
    model = SklearnWindowAdapter(
        LogisticRegression(max_iter=200, random_state=0), scale=True
    ).fit(X, y)
    assert model.classes_.tolist() == [0, 1]
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(
            lengths=(4,), budget=5, n_random=10,
            specificity_threshold=0.2, seed=1,
        ),
    )
    card = ex.explain_best_target(X[0], source_id=0)
    assert card.issued or card.failure_reason
    attr = ex.explain_segments(X[0], n_segments=3, method="shapley", budget=20)
    assert attr.method == "beacon_interval_shapley"
    assert attr.n_segments == 3
    assert len(model.predict(X[:2])) == 2


def test_donor_isolated_report_checks():
    r = _load("artifacts/donor_isolated_benchmark_2026_12_19/report.json")
    assert r["status"] == "complete_exploratory"
    assert r["official_test_arrays_read"] is False
    assert r["checks"]["donor_model_disjoint"] is True
    p = r["primary_7_lengths"]
    assert p["n_pairs"] == 60
    # Disjointness is enforced in split construction; sizes are reported.
    for s in p["split_info"]:
        assert s["n_fit"] > 0 and s["n_donor"] > 0
        assert s["n_fit"] + s["n_donor"] == s["n_train_internal"]
    assert Path(ROOT / r["protocol"]).exists()


def test_donor_isolated_multiclass_reports():
    for ds in ("large_kitchen_appliances", "refrigeration_devices", "screen_type"):
        r = _load(f"artifacts/donor_isolated_benchmark_2026_12_19/{ds}/report.json")
        assert r["status"] == "complete_exploratory"
        assert r["official_test_arrays_read"] is False
        assert r["checks"]["donor_model_disjoint"] is True
        assert r["primary_7_lengths"]["n_pairs"] == 60
    lk = _load(
        "artifacts/donor_isolated_benchmark_2026_12_19/large_kitchen_appliances/report.json"
    )
    assert lk["primary_7_lengths"]["summary"]["strong_except_delay_count"] >= 19


def test_model_agnostic_report_checks():
    r = _load("artifacts/model_agnostic_benchmark_2026_12_19/report.json")
    assert r["status"] == "complete_exploratory"
    assert r["official_test_arrays_read"] is False
    assert r["n_pairs_per_model"] == 60
    assert Path(ROOT / r["protocol"]).exists()
    models = r["models"]
    assert set(models) == {
        "extra_trees_current12", "logreg_flat", "mlp_flat"
    }
    for name, m in models.items():
        s = m["summary"]
        assert s["n_pairs"] == 60
        assert s["issued_count"] >= 0
        assert "selective_L3plus" in s and "selective_L4plus" in s
        assert "top25_coverage" in s["selective_L3plus"]
    # Model-agnostic condition: LogReg and MLP reach strong/selective bars on ED.
    lr = models["logreg_flat"]["summary"]
    mlp = models["mlp_flat"]["summary"]
    assert lr["strong_except_delay_count"] >= 30
    assert lr["selective_L4plus"]["thresholds"]["1.0"]["precision"] >= 0.8
    assert mlp["strong_except_delay_count"] >= 30
    assert mlp["selective_L4plus"]["thresholds"]["1.0"]["precision"] >= 0.8
    assert mlp["strong_with_delay_count"] > 0
    md = (ROOT / "artifacts/model_agnostic_benchmark_2026_12_19/report.md").read_text()
    assert "Model-agnostic" in md


def test_ppag_and_wafer_development_reports():
    ppag = _load("artifacts/model_agnostic_ppag_2026_12_19/report.json")
    wafer = _load("artifacts/model_agnostic_wafer_2026_12_19/report.json")
    for r in (ppag, wafer):
        assert r["status"] == "complete_exploratory"
        assert r["official_test_arrays_read"] is False
        assert r["n_pairs_per_model"] == 60
        assert Path(ROOT / r["protocol"]).exists()
        assert set(r["models"]) == {
            "extra_trees_current12", "logreg_flat", "mlp_flat"
        }
    assert ppag["models"]["extra_trees_current12"]["summary"][
        "valid_portable_L3plus_count"
    ] == 37
    assert ppag["models"]["extra_trees_current12"]["summary"][
        "strong_except_delay_count"
    ] == 35
    assert wafer["models"]["logreg_flat"]["summary"][
        "valid_portable_L3plus_count"
    ] == 35
    assert wafer["models"]["logreg_flat"]["summary"][
        "strong_with_delay_count"
    ] == 20


def test_large_kitchen_model_agnostic_report():
    r = _load("artifacts/model_agnostic_large_kitchen_2026_12_19/report.json")
    assert r["status"] == "complete_exploratory"
    assert r["official_test_arrays_read"] is False
    assert r["n_pairs_per_model"] == 60
    assert r["checks"]["donor_model_disjoint"] is True
    assert Path(ROOT / r["protocol"]).exists()
    prim = r["primary"]["models"]
    prim = {k: v["summary"] for k, v in prim.items()}
    assert set(prim) == {"extra_trees_current12", "logreg_flat", "mlp_flat"}
    assert prim["extra_trees_current12"]["valid_portable_L3plus_count"] == 34
    assert prim["extra_trees_current12"]["strong_except_delay_count"] == 19
    assert prim["logreg_flat"]["valid_portable_L3plus_count"] == 29
    assert prim["logreg_flat"]["strong_except_delay_count"] == 23
    assert prim["logreg_flat"]["strong_with_delay_count"] == 7
    assert prim["logreg_flat"]["selective_L3plus"]["thresholds"]["1.0"]["precision"] >= 0.8
    sec = {
        k: v["summary"]
        for k, v in r["secondary_scale_adaptive"]["models"].items()
    }
    assert sec["extra_trees_current12"]["strong_except_delay_count"] == 21
    assert sec["extra_trees_current12"]["selective_L4plus"]["thresholds"]["1.0"]["precision"] >= 0.8


def test_weak_t720_exploration_report():
    r = _load("artifacts/weak_t720_exploration_2026_12_19/report.json")
    assert r["status"] == "complete_exploratory"
    assert r["official_test_arrays_read"] is False
    assert set(r["datasets"]) == {
        "refrigeration_devices", "screen_type", "large_kitchen_appliances"
    }
    assert r["checks"]["donor_model_disjoint"] is True
    summary = (ROOT / "artifacts/weak_t720_exploration_2026_12_19/summary.md").read_text()
    assert "Selective >=80% at coverage >=25%" in summary
    assert "NO on RefrigerationDevices and" in summary
    assert "ScreenType after 5 seeds" in summary
    # The summary must preserve that adaptive ET LargeKitchen was later
    # rejected on frozen TEST in the confirmatory report.
    lk = _load("artifacts/confirmatory_large_kitchen_test_2026_12_19/report.json")
    assert lk["models"]["extra_trees_adaptive"]["summary"][
        "valid_portable_L3plus_count"
    ] == 15
