"""Guard/unit tests for UCI 481 TRAIN-only preflight (protocol §7).

All tests are synthetic or inspect code/constants/central-directory names only;
no TEST signal is ever opened. Run with:
  PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python \
      artifacts/external_uci481_2026_12_26/test_uci481_guards.py
"""
from __future__ import annotations

import hashlib
import importlib.util as _ilu
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

_spec = _ilu.spec_from_file_location(
    "uci481_run_protocol_under_test", HERE / "run_protocol.py"
)
rp = _ilu.module_from_spec(_spec)
sys.modules["uci481_run_protocol_under_test"] = rp
_spec.loader.exec_module(rp)


def test_guard_rejects_test_member_before_any_read():
    allowed = {
        "EMG_data_for_gestures-master/README.txt",
        "EMG_data_for_gestures-master/02/1_raw_data_x.txt",
    }
    # Must fire before opening the zip (nonexistent path proves no read).
    try:
        rp.read_member_bytes(
            Path("/nonexistent/uci481.zip"),
            "EMG_data_for_gestures-master/04/1_raw_data_18-02_24.04.16.txt",
            allowed,
        )
        raise AssertionError("expected TestSubjectGuardError")
    except rp.TestSubjectGuardError:
        pass
    for bad in (
        "EMG_data_for_gestures-master/04/1_raw_data_x.txt",
        "EMG_data_for_gestures-master/10/2_raw_data_x.txt",
        "EMG_data_for_gestures-master/11/1_raw_data_x.txt",
        "EMG_data_for_gestures-master/26/1_raw_data_x.txt",
        "EMG_data_for_gestures-master/30/1_raw_data_x.txt",
        "EMG_data_for_gestures-master/33/2_raw_data_x.txt",
    ):
        try:
            rp.guard_member(bad, allowed)
            raise AssertionError("expected guard error")
        except rp.TestSubjectGuardError:
            pass
    # Unallowed fit member also rejected.
    try:
        rp.guard_member("EMG_data_for_gestures-master/02/2_raw_data_x.txt",
                        allowed)
        raise AssertionError("expected guard error")
    except rp.TestSubjectGuardError:
        pass
    # Allowed member passes guard.
    rp.guard_member(
        "EMG_data_for_gestures-master/02/1_raw_data_x.txt", allowed
    )


def test_split_hash_values_and_subject_disjointness():
    split = rp.verify_split()
    assert split["arms"]["TEST"] == sorted(rp.TEST_SUBJECTS)
    assert split["arms"]["fit"] == sorted(rp.EXPECTED_ARMS["fit"])
    assert split["arms"]["donor"] == sorted(rp.EXPECTED_ARMS["donor"])
    assert split["arms"]["val"] == sorted(rp.EXPECTED_ARMS["val"])
    assert len(split["arms"]["fit"]) == 18
    assert len(split["arms"]["donor"]) == 6
    assert len(split["arms"]["val"]) == 6
    assert len(split["arms"]["TEST"]) == 6
    sets = [set(split["arms"][a]) for a in ("fit", "donor", "val", "TEST")]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (sets[i] & sets[j])
    assert set().union(*sets) == set(rp.ALL_SUBJECTS)
    # Recompute one hash independently to check salt/format.
    h = hashlib.sha256(b"2026122602|04").hexdigest()
    assert split["hashes"]["04"] == h


def test_zip_central_directory_structure_names_only():
    zip_path = rp.CACHE / "uci481.zip"
    if not zip_path.exists():
        # Do not download in a unit test; skip structure if cache absent.
        return
    names = rp.list_zip_member_names(zip_path)  # names only, no reads
    st = rp.scan_zip_structure(names)
    assert st["ok"] is True
    assert st["n_file_members"] == 73  # 72 txt + README
    assert st["n_dir_entries"] == 37  # root + 36 subject dirs
    assert st["ignored_macos_or_ds_store"] == []
    assert len(st["subjects_present"]) == 36
    for s in rp.TEST_SUBJECTS:
        assert len(st["test_subject_files_listed_by_name_only"][s]) == 2
    # Exactly 2 series prefixes per subject, nothing else.
    for s in rp.ALL_SUBJECTS:
        assert st["files_per_subject"][s][0].startswith("1_")
        assert st["files_per_subject"][s][1].startswith("2_")


def test_strict_parser_flags_missing_column_and_fs():
    # Amendment 1/3: 1000 Hz synthetic (dt=1 ms) -> fs guard passes.
    t = 1.0 * np.arange(20)
    lines = ["time\tchannel1\tchannel2\tchannel3\tchannel4\tchannel5\t"
             "channel6\tchannel7\tchannel8\tclass"]
    for i in range(20):
        vals = [t[i]] + [0.1] * 8 + [1 if i < 10 else 2]
        lines.append("\t".join(str(v) for v in vals))
    raw = ("\n".join(lines) + "\n").encode()
    d = rp.parse_member_bytes(raw, "synthetic_ok.txt")
    assert d["header_present"] is True
    assert d["n_parse_violations"] == 0
    assert d["fs_guard_pass"] is True
    assert d["dt_median_ms"] == 1.0
    assert d["class_counts"] == {"1": 10, "2": 10}

    # Malformed one row with 9 columns -> dropped and counted (Amendment 3),
    # not a hard parse violation; fs guard still evaluated.
    bad_lines = list(lines)
    bad_lines[4] = "\t".join(["9"] + ["0.1"] * 7 + ["1"])  # 9 fields
    db = rp.parse_member_bytes(("\n".join(bad_lines) + "\n").encode(),
                               "synthetic_bad.txt")
    assert db["n_parse_violations"] == 0
    assert db["parse_guard_pass"] is True
    assert db["n_dropped_rows"] == 1
    assert db["dropped_rows"][0]["kind"] == "wrong_column_count"
    assert db["dropped_rows"][0]["n_cols"] == 9

    # 200 Hz synthetic (dt=5 ms) now fails the amended fs guard.
    lines200 = [lines[0]]
    for i in range(20):
        lines200.append("\t".join(
            str(v) for v in [5.0 * i] + [0.1] * 8 + [1 if i < 10 else 2]
        ))
    d200 = rp.parse_member_bytes(("\n".join(lines200) + "\n").encode(),
                                 "synthetic_200.txt")
    assert d200["dt_median_ms"] == 5.0
    assert d200["fs_guard_pass"] is False
    assert d200["observed_fs_hz_from_median_dt"] == 200.0


def test_parse_rejects_nonmonotonic_time_and_bad_class():
    lines = ["time\tc1\tc2\tc3\tc4\tc5\tc6\tc7\tc8\tclass"]
    times = [0, 5, 10, 10, 15]  # non-decreasing (equal allowed)
    for i, tt in enumerate(times):
        lines.append("\t".join(str(v) for v in
                               [tt] + [0.1] * 8 + [1 if i < 2 else 9]))
    d = rp.parse_member_bytes(("\n".join(lines) + "\n").encode(), "x.txt")
    assert d["time_monotonic"] is True
    assert d["class_bad_rows"] == 3
    kinds = [v["kind"] for v in d["parse_violations"]]
    assert "class_out_of_range" in kinds
    # Decreasing time flagged.
    lines2 = [lines[0]]
    for i, tt in enumerate([0, 5, 4, 10, 15]):
        lines2.append("\t".join(str(v) for v in
                                [tt] + [0.1] * 8 + [1] * 1))
    d2 = rp.parse_member_bytes(("\n".join(lines2) + "\n").encode(), "y.txt")
    assert d2["time_monotonic"] is False
    assert any(v["kind"] == "time_non_monotonic"
               for v in d2["parse_violations"])


def test_windows_inside_label_runs_and_no_cross_boundary():
    # 200 Hz raw (dt=5 ms), 1600 samples = 8 s -> 100 Hz grid length ~801.
    n = 1600
    t = 5.0 * np.arange(n)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 8))
    cls = np.zeros(n, dtype=int)
    # class1 run: raw 100..500 (span 2.0 s -> ~200 samples at 100 Hz)
    cls[100:500] = 1
    # class2 run: raw 700..1150 (span 2.25 s -> ~225 samples at 100 Hz)
    cls[700:1150] = 2
    cls[1200:1400] = 3  # excluded
    arr = np.column_stack([t, X, cls])
    rows, info = rp.build_file_windows("99", 1, arr, t)
    u, _ = rp.derive_univariate(arr)
    u100 = rp.resample_to_100hz(u, t)
    l100 = rp.labels_at_100hz(cls, t)
    assert len(rows) > 0
    assert info["exclusions"] == {"nonfinite": 0, "flatline": 0}
    # Each window lies fully inside a run of its label and is non-overlapping.
    for r in rows:
        s, L = r["window_start"], r["run_length"]
        a = r["run_start"]
        assert a <= s and s + rp.T <= a + L
        g = r["label_g"]
        assert np.all(l100[s:s + rp.T] == g)
        assert r["y"] == (0 if g == 1 else 1)
        assert r["x"].shape == (rp.T,)
        # z-scored: mean ~0, pop std ~1
        assert abs(float(np.mean(r["x"]))) < 1e-9
        assert abs(float(np.std(r["x"])) - 1.0) < 1e-9
    for g in (1, 2):
        rs = [r for r in rows if r["label_g"] == g]
        starts = sorted(r["window_start"] for r in rs)
        for s1, s2 in zip(starts, starts[1:]):
            assert s2 - s1 >= rp.T
        # count equals sum floor(L/80) over label-g runs
        exp = sum(L // rp.T for gg, a, b in rp._runs_of(l100)
                  if gg == g for L in [b - a])
        assert len(rs) == exp


def test_sampling_deterministic_caps_and_canonical_order():
    rows = []
    for si, s in enumerate(["02", "03", "07"]):
        for r in (1, 2):
            for run_start in (0, 200):
                for w in range(3):
                    for g in (1, 2):
                        rows.append({
                            "subject": s, "series": r,
                            "run_start": run_start,
                            "window_start": run_start + rp.T * w,
                            "run_length": 400, "label_g": g,
                            "y": 0 if g == 1 else 1,
                            "x": np.full(rp.T, float(si + w)),
                        })
    meta1, X1, y1, pc1 = rp.sample_arm([dict(r) for r in rows], "val")
    meta2, X2, y2, pc2 = rp.sample_arm([dict(r) for r in rows], "val")
    assert pc1 == pc2
    assert np.array_equal(y1, y2)
    assert np.array_equal(X1, X2)
    assert [m["case_index"] for m in meta1] == list(range(len(meta1)))
    assert [m["subject"] for m in meta1] == [m["subject"] for m in meta2]
    # cap per class = 36, available = 36 per class -> all taken (cap hit).
    assert pc1[1] == {"available": 36, "sampled": 36}
    assert pc1[2] == {"available": 36, "sampled": 36}
    # Canonical order: y ascending, then subject/series/run/window.
    keys = [(m["y"], m["subject"], m["series"], m["run_start"],
             m["window_start"]) for m in meta1]
    assert keys == sorted(keys)
    # Caps respected with tiny cap.
    old = rp.CAPS["val"]
    try:
        rp.CAPS["val"] = 2
        m3, _, _, pc3 = rp.sample_arm([dict(r) for r in rows], "val")
        assert pc3[1]["sampled"] == 2 and pc3[2]["sampled"] == 2
        assert len(m3) == 4
    finally:
        rp.CAPS["val"] = old


def _card(ci, margin, issued, l3=False):
    return {"case_index": ci, "margin_top1_top2_before": margin,
            "issued": issued, "L3plus_pool": l3}


def test_policy_unissued_always_last_and_uses_neg_inf():
    cards = [
        _card(0, 0.02, True, False),
        _card(1, 0.90, False, False),   # unissued high margin must be last
        _card(2, 0.10, True, True),
        _card(3, 0.01, True, False),
    ]
    scores = rp.policy_scores(cards)
    assert scores[1] == -math.inf
    assert scores[0] != -1.0 and scores[3] != -1.0
    sel = rp.select_top_k(cards, 2)
    assert sel == [2, 0]
    assert 1 not in sel
    res = rp.evaluate_policy(cards, k=2)
    assert res["coverage"] == 0.5
    assert res["precision"] == 0.5
    assert res["n_selected_issued"] == 2
    assert res["criterion2_pass"] is False


def test_all_unissued_coverage_zero_criterion2_false():
    cards = [_card(i, 0.5, False) for i in range(4)]
    res = rp.evaluate_policy(cards, k=1)
    assert res["coverage"] == 0.0
    assert res["precision"] == 0.0
    assert res["criterion2_pass"] is False
    assert all(math.isinf(s) and s < 0 for s in rp.policy_scores(cards))


def test_tie_handling_case_index_ascending():
    cards = [_card(5, 0.2, True), _card(2, 0.2, True), _card(9, 0.2, True)]
    sel = rp.select_top_k(cards, 2)
    assert sel == [1, 0]  # case_index 2 then 5


def test_config_t80_features_wrapper_and_gates():
    kw = rp.CONFIG_KW
    assert kw["lengths"] == (4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24)
    assert kw["budget"] == 25
    assert kw["n_random"] == 100
    assert kw["specificity_threshold"] == 0.10
    assert kw["taper"] == 2
    assert kw["noise_std_fraction"] == 0.10
    assert kw["noise_repeats"] == 5
    assert kw["delay_fraction"] == 0.10
    assert kw["max_changed_fraction"] == 0.35
    assert kw["max_intervals"] == 1
    assert kw["beam_width"] == 15
    assert kw["min_mask_fraction"] == 0.0
    assert kw["selector"] == "ranked_cal"
    assert kw["candidate_selection"] == "length_balanced"
    from beaconxai.explainer import BeaconConfig
    cfg = BeaconConfig(**kw, seed=2026122607)
    cfg.validate()
    assert rp.T == 80
    assert rp.FS_RAW == 1000 and rp.DOWN == 10
    assert rp.FS_GUARD_MEDIAN_RANGE == (0.9, 1.1)
    assert rp.CAPS == {"fit": 108, "donor": 36, "val": 36, "TEST": 36}
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, rp.T, 1))
    feats = rp.time_series_window_features(X, n_fft_bands=4)
    assert feats.shape == (5, 12)

    def z(u):
        return (u - u.mean()) / max(u.std(), 1e-8)
    Xz = np.stack([z(X[i, :, 0]) for i in range(len(X))])[:, :, None]
    Fz = rp.time_series_window_features(Xz, n_fft_bands=4)
    # mean/std/rms constant under per-window z-score (3 of 12).
    assert np.allclose(Fz[:, 0], 0.0, atol=1e-9)
    assert np.allclose(Fz[:, 1], 1.0, atol=1e-9)
    assert np.allclose(Fz[:, 4], 1.0, atol=1e-9)

    # Wrapper copy SHA and m=8/k=4 constants.
    ws = rp._sha256_file(HERE / "pool_transport_wrapper.py")
    assert ws == rp.WRAPPER_SHA_EXPECTED
    assert rp.M_DONORS == 8 and rp.K_THRESHOLD == 4
    assert rp.GATE_VERSION == "pooled_transport_m8_k4_v2"
    assert rp.GATE_BRIEF["G1_acc"] == 0.75
    assert rp.GATE_BRIEF["G2_l3"] == 0.35
    assert rp.GATE_BRIEF["G3_transport"] == 0.50
    assert rp.GATE_BRIEF["G4_spec"] == 0.85
    assert rp.GATE_BRIEF["G5_issued_frac"] == 0.50
    assert rp.GATE_PROTOCOL["G3_transport"] == 0.65
    assert rp.GATE_PROTOCOL["G4_spec"] == 0.80


def test_extra_trees_current12_fit_predict_interface():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, rp.T, 1))
    y = np.asarray([0, 1] * 20)
    # Make classes separable by variance/spectrum so ET can fit.
    X[y == 1, :, 0] = np.sin(np.linspace(0, 12 * np.pi, rp.T)) + 0.1 * X[
        y == 1, :, 0
    ]
    X[y == 0, :, 0] = 0.1 * rng.normal(size=(20, rp.T))
    m = rp.FeatureExtraTrees(n_estimators=30).fit(X, y)
    probs = m.predict_proba(X)
    assert probs.shape == (40, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    pred = m.predict(X)
    assert pred.shape == (40,) and set(np.unique(pred)) <= {0, 1}


def test_real_allowed_parser_amendments():
    if not (rp.CACHE / "uci481.zip").exists():
        return
    nm = "EMG_data_for_gestures-master/34/1_raw_data_10-51_07.04.16.txt"
    allowed = {nm}
    raw = rp.read_member_bytes(rp.CACHE / "uci481.zip", nm, allowed)
    d = rp.parse_member_bytes(raw, nm)
    assert d["fs_guard_pass"] is True
    assert d["dt_median_ms"] == 1.0
    assert d["n_parse_violations"] == 0
    assert d["parse_guard_pass"] is True
    assert d["n_dropped_rows"] == 1
    assert d["dropped_rows"][0]["kind"] == "wrong_column_count"
    assert d["dropped_rows"][0]["n_cols"] == 9
    # TEST member still refused before read even alongside allowed member.
    try:
        rp.read_member_bytes(
            rp.CACHE / "uci481.zip",
            "EMG_data_for_gestures-master/04/1_raw_data_x.txt", allowed,
        )
        raise AssertionError("expected TestSubjectGuardError")
    except rp.TestSubjectGuardError:
        pass


def _main() -> int:
    tests = [
        (name, fn) for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"TOTAL {len(tests)} FAILED {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
