"""Guard tests for HARTH TRAIN-only preflight (no TEST access).

Uses synthetic fixtures plus only allowed cached fit/donor/val files.
TEST subjects S012,S024,S025,S026 and windows.npz are never read here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL_DIR = ROOT / "artifacts" / "external_harth_protocol_2026_12_26"
sys.path.insert(0, "/tmp/opencode/harth_pydeps")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import harth_io as hio  # noqa: E402
import harth_windows as hwin  # noqa: E402
import run_preflight as rp  # noqa: E402
from pool_transport_wrapper import select_pooled_heldout  # noqa: E402

CACHE = Path("/tmp/opencode/harth")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _synthetic_table() -> tuple[object, dict[str, int]]:
    rng = np.random.default_rng(0)
    rows = []
    t = 0.0

    def add(n, activity, recording, dt=0.02, value_scale=1.0):
        nonlocal t
        for i in range(n):
            if i > 0:
                t += dt
            x = value_scale * np.sin(
                2 * np.pi * np.arange(6) / 6 + t) + value_scale * 0.01
            rows.append({
                "time_s": t, "recording": recording,
                "back_acc_x": float(x[0]), "back_acc_y": float(x[1]),
                "back_acc_z": float(x[2]),
                "right_thigh_acc_x": float(x[3]),
                "right_thigh_acc_y": float(x[4]),
                "right_thigh_acc_z": float(x[5]),
                "activity": activity,
            })

    add(100, "walking", "R1")           # 1 window y=1
    t += 0.5                            # gap > 0.1 breaks
    add(150, "walking", "R1")           # 1 window y=1 + 50 remainder
    t += 0.5
    add(50, "walking", "R1")            # 0 windows (break)
    add(100, "sitting", "R1")           # 1 window y=0 (activity change)
    add(60, "sitting", "R1")            # activity change -> 60<100 -> 0
    add(60, "standing", "R1")           # 0 windows
    add(60, "walking", "R1")            # recording change -> 60<100 -> 0
    add(60, "walking", "R2")            # 0 windows
    # flatline 100 rows standing
    base = len(rows)
    add(100, "standing", "R2", value_scale=0.0)
    # non-finite 100 rows sitting
    add(100, "sitting", "R2")
    rows[-50]["back_acc_x"] = float("nan")
    add(100, "running", "R2")           # other activity excluded
    df = pd.DataFrame(rows)
    import pyarrow as pa
    table = pa.Table.from_pandas(df, preserve_index=False).select(
        hio.COLUMNS)
    return table, {
        "n_rows": len(rows),
        "nonfinite_window_index": base + 100,
    }


def test_split_manifest_frozen_and_rank_rule():
    man = hio.verify_split_manifest(PROTOCOL_DIR / "subject_split_manifest.json")
    assert sorted(hio.TEST_SUBJECTS) == ["S012", "S024", "S025", "S026"]
    assert sorted(man["arms"]["TEST"]["subjects"]) == sorted(hio.TEST_SUBJECTS)
    assert len(hio.ARMS["fit"]) == 12
    assert len(hio.ARMS["donor"]) == 4
    assert len(hio.ARMS["val"]) == 2
    # pairwise disjoint by construction
    seen = set()
    for arm in ("fit", "donor", "val", "TEST"):
        ids = set(hio.ARMS[arm])
        assert not (seen & ids)
        seen |= ids
    assert seen == set(hio.ALL_SUBJECTS)


def test_guard_rejects_test_subjects_and_windows_npz():
    for t in hio.TEST_SUBJECTS:
        with pytest.raises(hio.TestGuardError):
            hio.guard_subject(t)
        with pytest.raises(hio.TestGuardError):
            hio.file_url(t)
        with pytest.raises(hio.TestGuardError):
            hio.download_allowed_subject(t)
        with pytest.raises(hio.TestGuardError):
            hio.load_allowed_parquet(t)
        with pytest.raises(hio.TestGuardError):
            hio.guardian_check_string(
                f"/tmp/opencode/harth/continuous/sub-{t}__back_thigh.parquet")
    with pytest.raises(hio.TestGuardError):
        hio.guardian_check_string("windows/windows.npz")
    with pytest.raises(hio.TestGuardError):
        hio.fetch_json_metadata("windows/windows.npz")
    # not in allowed arm list
    with pytest.raises(hio.TestGuardError):
        hio.guard_subject("S006", allowed_ids=hio.ARMS["donor"])


def test_preflight_manifest_and_cache_have_no_test_access():
    man = json.loads((HERE / "preflight_manifest.json").read_text())
    assert man["test_subjects_accessed"] == []
    assert man["windows_npz_accessed"] is False
    subs = {f["subject"] for f in man["files"]}
    assert subs == set(rp.ALLOWED_SUBJECTS)
    assert not (subs & hio.TEST_SUBJECTS)
    if CACHE.exists():
        for p in CACHE.rglob("*"):
            name = p.name.lower()
            assert "windows.npz" not in name
            for t in hio.TEST_SUBJECTS:
                assert t not in p.name


def test_fixed_policy_inf_ordering_and_coverage_failure():
    def mk(ci, issued, margin, l3):
        return {"case_index": ci, "issued": issued,
                "margin_before": margin, "L3plus_pool": l3}

    # 8 cases, K=2. Unissued has the largest raw margin but score -inf.
    results = [
        mk(0, True, 0.90, True),
        mk(1, True, 0.80, False),
        mk(2, True, 0.70, True),
        mk(3, True, 0.60, True),
        mk(4, True, 0.50, False),
        mk(5, True, 0.40, False),
        mk(6, True, 0.30, False),
        mk(7, False, 0.99, False),
    ]
    out = rp.evaluate_fixed_policy(results)
    scores, order = rp.policy_scores(results)
    assert np.isneginf(scores[7])
    assert order[-1] == 7
    assert out["K"] == 2
    assert out["selected_case_indices"] == [0, 1]
    assert out["selected_issued"] == 2
    assert out["selected_hits_L3plus"] == 1
    assert out["all_K_issued"] is True
    assert out["precision_hits_over_K"] == 0.5
    assert out["coverage_issued_over_n"] == 0.25
    assert out["criterion2_descriptive_pass_ge0.80"] is False

    # Insufficient issued -> unissued enters Q via -inf; criterion 2 must fail.
    results2 = [mk(i, i == 0, 0.9 - 0.1 * i, i == 0) for i in range(8)]
    out2 = rp.evaluate_fixed_policy(results2)
    assert out2["selected_issued"] == 1
    assert out2["all_K_issued"] is False
    assert out2["coverage_issued_over_n"] < 0.25
    assert out2["criterion2_descriptive_pass_ge0.80"] is False


def test_pooled_heldout_requires_two_subjects():
    pool = list(range(11))
    work = [0, 1]
    # first 8 eligible (2..9) all from record 1; next eligible 10 is record 2
    recs = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2]
    sel = select_pooled_heldout(pool, work, recs, m=8)
    assert len(sel) == 8
    assert len({recs[i] for i in sel}) >= 2
    # no second record -> abort (never relax)
    recs_one = [1] * 11
    with pytest.raises(RuntimeError):
        select_pooled_heldout(pool, work, recs_one, m=8)
    # fewer than 8 eligible -> abort
    with pytest.raises(RuntimeError):
        select_pooled_heldout(list(range(9)), [0, 1], recs, m=8)


def test_synthetic_window_extraction_boundaries_and_exclusions():
    table, info = _synthetic_table()
    meta, X, st = hwin.build_subject_windows("S006", table)
    assert st["rows"] == info["n_rows"]
    assert st["windows_by_activity"] == {"walking": 2, "sitting": 1}
    assert st["windows_by_class"] == {"0": 1, "1": 2}
    assert st["windows_excluded_nonfinite"] == 1
    assert st["windows_excluded_flatline"] == 1
    assert st["other_activity_rows"] == 100
    assert st["remainder_rows_dropped"] == 340  # 50+50+60*4
    assert len(meta) == 3 and X.shape == (3, 100, 6)
    assert [m["y"] for m in meta] == [1, 1, 0]
    # per-window per-channel z-score
    assert np.allclose(X.mean(axis=1), 0.0, atol=1e-10)
    assert np.allclose(X.std(axis=1, ddof=0), 1.0, atol=1e-10)
    assert np.isfinite(X).all()
    # metadata records row starts
    assert [m["window_start"] for m in meta] == [0, 100, 300]


def test_schema_mismatch_and_nonmonotonic_time_abort():
    table, _ = _synthetic_table()
    df = table.to_pandas()
    df_bad = df.copy()
    df_bad["extra"] = 0.0
    import pyarrow as pa
    bad_tab = pa.Table.from_pandas(df_bad, preserve_index=False)
    with pytest.raises(RuntimeError):
        hwin.build_subject_windows("S006", bad_tab)
    df_time = df[hio.COLUMNS].copy()
    df_time.loc[5, "time_s"] = -1.0
    bad_time = pa.Table.from_pandas(df_time, preserve_index=False)
    with pytest.raises(RuntimeError):
        hwin.build_subject_windows("S006", bad_time)


def test_s006_row_count_windowing_if_cached():
    fp = CACHE / "continuous" / "sub-S006__back_thigh.parquet"
    if not fp.exists():
        pytest.skip("S006 cache not present")
    table = hio.load_allowed_parquet("S006")
    meta, X, st = hwin.build_subject_windows("S006", table)
    assert st["rows"] == 408709
    assert st["windows_by_activity"] == {
        "walking": 207, "standing": 559, "sitting": 2525}
    assert st["windows_by_class"] == {"0": 3084, "1": 207}
    assert st["windows_kept"] == 3291
    assert X.shape == (3291, 100, 6)
    assert 0.005 < st["time_s_median_diff"] < 0.015  # 10 ms anomaly
    assert st["windows_excluded_nonfinite"] == 0
    assert st["windows_excluded_flatline"] == 0


def test_report_gate_policy_and_lock_hashes_consistent():
    rep = json.loads((HERE / "report.json").read_text())
    assert rep["source"]["test_subjects_accessed"] == []
    assert rep["source"]["windows_npz_accessed"] is False
    vm = rep["val_metrics"]
    gc = rep["gate_conditions"]
    assert gc["G1_val_acc_ge_0.75"]["pass"] == (
        vm["accuracy"] >= 0.75)
    assert gc["G2_val_L3plus_ge_0.35"]["pass"] == (
        vm["L3plus_rate"] >= 0.35)
    assert gc["G3_transport_issued_ge_0.50"]["pass"] == (
        vm["transport_among_issued_rate"] >= 0.50)
    assert gc["G4_specificity_issued_ge_0.85"]["pass"] == (
        vm["specificity_among_issued_rate"] >= 0.85)
    assert gc["G5_issued_count_and_fraction"]["pass"] == (
        vm["issued_count"] >= 20 and vm["issued_fraction"] >= 0.50)
    assert rep["gate_pass"] == all(v["pass"] for v in gc.values())
    pol = rep["fixed_policy_descriptive_val"]
    assert pol["K"] == int(np.ceil(0.25 * vm["n_cases"]))
    assert pol["all_K_issued"] == (pol["selected_issued"] == pol["K"])
    assert pol["criterion2_descriptive_pass_ge0.80"] == (
        pol["all_K_issued"]
        and pol["precision_hits_over_K"] >= 0.80)
    lock = json.loads((HERE / "LOCK_MANIFEST_DRAFT.json").read_text())
    assert lock["test_subjects_accessed"] == []
    assert lock["windows_npz_accessed"] is False
    assert lock["gate_pass"] == rep["gate_pass"]
    assert lock["runner_sha256"] == _sha(HERE / "run_preflight.py")
    assert lock["wrapper_sha256"] == _sha(HERE / "pool_transport_wrapper.py")
    assert lock["model_pkl_sha256"] == _sha(Path(lock["model_pkl_path"]))
    assert lock["donor_npz_sha256"] == _sha(Path(lock["donor_npz_path"]))
    assert lock["explainer_sha256"] == _sha(
        ROOT / "beaconxai" / "explainer.py")
