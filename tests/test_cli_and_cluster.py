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

def test_cli_audit_batch_report(tmp_path):
    rng = np.random.default_rng(0)
    n, t = 80, 12
    X = rng.normal(0, 0.5, (n, t, 1))
    y = np.array([0] * 40 + [1] * 40)
    X[:40, 3:7, 0] = 0.0
    X[40:, 3:7, 0] = 3.0
    npz = tmp_path / "train.npz"
    np.savez(npz, X=X, y=y)
    out_dir = tmp_path / "audit"
    cmd = [
        sys.executable, str(ROOT / "scripts/beacon_explain.py"), "audit",
        "--train-npz", str(npz), "--model", "logreg_flat",
        "--lengths", "4", "--budget", "3", "--n-random", "5",
        "--specificity-threshold", "0.5", "--limit", "2",
        "--out-dir", str(out_dir), "--save-cards", "--save-plots",
    ]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    summary = json.loads(r.stdout)
    assert summary["ok"] is True and summary["mode"] == "audit_only_batch"
    assert summary["n_requested"] == 2 and summary["n_evaluated"] == 2
    assert summary["n_errors"] == 0
    assert (out_dir / "audit_report.json").exists()
    assert (out_dir / "audit_report.md").exists()
    assert len(list((out_dir / "cards").glob("card_*.json"))) == 2
    assert len(list((out_dir / "cards").glob("card_*.png"))) == 2
    rep = json.loads((out_dir / "audit_report.json").read_text())
    assert len(rep["rows"]) == 2 and rep["rows"][0]["gates"] is not None
    assert rep["input"]["kind"] == "npz" and len(rep["input"]["sha256"]) == 64
    review = out_dir / "review_form_template.csv"
    assert review.exists()
    lines = review.read_text().strip().splitlines()
    assert len(lines) == 3 and lines[0].startswith("record_type,source_id")

