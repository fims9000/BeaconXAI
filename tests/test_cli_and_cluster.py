import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_cli_explain_and_replay_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    n, t = 80, 12
    X = rng.normal(0, 0.5, (n, t, 1))
    y = np.array([0] * 40 + [1] * 40)
    X[:40, 3:7, 0] = 0.0
    X[40:, 3:7, 0] = 3.0
    npz = tmp_path / "train.npz"
    win = tmp_path / "window.npy"
    np.savez(npz, X=X, y=y)
    np.save(win, X[0])
    out_dir = tmp_path / "out"
    cmd = [
        sys.executable, str(ROOT / "scripts/beacon_explain.py"), "explain",
        "--train-npz", str(npz), "--window-npy", str(win),
        "--model", "logreg_flat", "--lengths", "4", "--budget", "3",
        "--n-random", "5", "--specificity-threshold", "0.5",
        "--all-target", "--attribution", "--attribution-budget", "16",
        "--n-segments", "3", "--out-dir", str(out_dir),
    ]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    summary = json.loads(r.stdout)
    assert summary["ok"] is True
    for name in ("card.json", "card.md", "card.png", "attribution.json"):
        assert (out_dir / name).exists()
        assert (out_dir / name).stat().st_size > 0
    cmd2 = [
        sys.executable, str(ROOT / "scripts/beacon_explain.py"), "replay",
        "--card", str(out_dir / "card.json"),
        "--train-npz", str(npz), "--window-npy", str(win),
        "--model", "logreg_flat",
    ]
    r2 = subprocess.run(cmd2, cwd=ROOT, capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr
    rep = json.loads(r2.stdout)
    assert rep["ok"] is True and rep["mismatches"] == []


def test_cluster_level_reanalysis_report():
    r = json.loads(
        (ROOT / "artifacts/cluster_level_motif_2026_12_19/report.json").read_text()
    )
    assert r["status"] == "archived_data_reanalysis_exploratory"
    assert r["official_test_arrays_read"] is False
    assert r["n_datasets"] == 11 and r["n_pairs"] == 660
    assert r["naive_pooled"]["motif_strong"] == 40
    assert r["naive_pooled"]["baseline_strong"] == 22
    cb = r["cluster_bootstrap"]
    assert cb["unit"] == "dataset"
    assert cb["diff_rate_ci95"][0] > 0
    assert r["leave_one_dataset_out"]["min"]["left_out"] == "large_kitchen_appliances"
    assert r["leave_one_dataset_out"]["min"]["pooled_diff_rate"] > 0
