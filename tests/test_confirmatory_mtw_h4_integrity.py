"""Independent integrity checks for frozen MiddlePhalanxTW H4 clean TEST artifacts.

Pure JSON/numpy/sklearn checks: no aeon dataset loading and no TEST arrays.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]

PROTOCOL = ROOT / "artifacts/confirmatory_mtw_h4_test_protocol_2026-12-22.md"
SCRIPT = ROOT / "scripts/run_confirmatory_mtw_h4_test.py"
MODEL = ROOT / "artifacts/confirmatory_mtw_h4_model_2026-12-22.json"
REPORT = ROOT / "artifacts/confirmatory_mtw_h4_test_2026_12_22/report.json"
FEATURES_DIR = ROOT / "artifacts/mtw_candidate_2026_12_22/features"
PRIMARY_FEATURE = (
    FEATURES_DIR
    / "middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120.json"
)
FEATURE_FILES = [
    PRIMARY_FEATURE,
    FEATURES_DIR
    / "middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120_s20262106.json",
    FEATURES_DIR
    / "middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120_s20262111.json",
]
CROSS_SEED = ROOT / "artifacts/mtw_h4_cross_seed_transfer_2026_12_22.json"
BURNED = ROOT / "artifacts/burned_tests.md"
DOC_RU = ROOT / "docs/beacon_2026/confirmatory_mtw_h4_test_ru.md"

# Hashes frozen from the current committed artifacts at time of verification.
PROTOCOL_SHA = "d3244ce79ba5ef56096fc1918b7a3cf1358fa5e9f2071b8ea56ccf80f339e213"
SCRIPT_SHA = "90c98002e4b3c990cdc2c588c171e4d0867b4c462b83328647de560cd61a1af8"
MODEL_SHA = "cc37a7d0b77b904f19e77e7ba822dbf831168183e055114adb34a27dec288a7c"
PRIMARY_FEATURE_SHA = "cadca0d01f30909860793c7d4400bdceea51cd4c6fb6b89a4c3c760c6611f843"
ADDITIONAL_FEATURE_SHAS = [
    "514e3f2408def42d60742dda311afee46534d95bee7b4468e9298a34e7b8c513",
    "c6978219a769d042f7ad8d72475499d9b9c472d7a82fc4a88d2dccc90d3d4458",
]
REPORT_SHA = "c4c099a101c836d1540ace1fe2192600530814633ab13b1054aebeb062a0b48d"

H4_FEATURES = [
    "selected_min_target_margin_working",
    "margin_top1_top2_after",
    "p_target_after",
    "cand_margin_std",
    "dist_work_ratio_target_pool",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(path: Path):
    with path.open() as fh:
        return json.load(fh)


def _load_feature_rows():
    rows = []
    for path in FEATURE_FILES:
        data = _json(path)
        assert data["official_test_arrays_read"] is False
        rows.extend(data["rows"])
    return rows


@pytest.fixture(scope="module")
def report():
    return _json(REPORT)


@pytest.fixture(scope="module")
def model():
    return _json(MODEL)


@pytest.fixture(scope="module")
def feature_rows():
    return _load_feature_rows()


# 1. Frozen artifact hashes and report/doc hash bindings
def test_frozen_file_hashes_match_constants_and_report(report):
    assert _sha256(PROTOCOL) == PROTOCOL_SHA
    assert _sha256(SCRIPT) == SCRIPT_SHA
    assert _sha256(MODEL) == MODEL_SHA
    assert _sha256(PRIMARY_FEATURE) == PRIMARY_FEATURE_SHA
    assert _sha256(FEATURE_FILES[1]) == ADDITIONAL_FEATURE_SHAS[0]
    assert _sha256(FEATURE_FILES[2]) == ADDITIONAL_FEATURE_SHAS[1]
    assert _sha256(REPORT) == REPORT_SHA

    assert report["protocol"] == "artifacts/confirmatory_mtw_h4_test_protocol_2026-12-22.md"
    assert report["protocol_sha256"] == PROTOCOL_SHA
    assert report["script"] == "scripts/run_confirmatory_mtw_h4_test.py"
    assert report["script_sha256"] == SCRIPT_SHA
    frozen = report["frozen_artifacts"]
    assert frozen["h4_model"]["sha256"] == MODEL_SHA
    assert frozen["source_feature_file"]["sha256"] == PRIMARY_FEATURE_SHA

    protocol_text = PROTOCOL.read_text()
    doc_text = DOC_RU.read_text()
    # The protocol cannot self-hash; it binds the script, model, and feature SHA.
    assert SCRIPT_SHA in protocol_text
    assert MODEL_SHA in protocol_text
    assert PRIMARY_FEATURE_SHA in protocol_text
    # The public report doc binds all four external hashes plus report itself.
    for expected in (PROTOCOL_SHA, SCRIPT_SHA, MODEL_SHA, REPORT_SHA):
        assert expected in doc_text


# 2. Frozen H4 model reproducibility from TRAIN-only dev feature files
def test_model_metadata_and_frozen_rows(model, feature_rows):
    assert model["official_test_arrays_read"] is False
    assert model["n_total_rows"] == 360
    assert model["n_issued_training_rows"] == 318
    assert model["features_order"] == H4_FEATURES
    assert model["C"] == 0.1
    assert model["max_iter"] == 2000
    assert model["solver"] == "lbfgs"
    assert model["random_state"] == 0
    assert model["keep"] == [True] * 5
    assert model["has_classifier"] is True
    assert len(feature_rows) == 360
    assert sum(bool(r["labels"]["issued"]) for r in feature_rows) == 318
    assert [s["sha256"] for s in model["sources"]] == [
        PRIMARY_FEATURE_SHA,
        *ADDITIONAL_FEATURE_SHAS,
    ]


def test_refit_reproduces_frozen_coefficients(model, feature_rows):
    X_raw, y = [], []
    for r in feature_rows:
        if not r["labels"]["issued"]:
            continue
        vec = []
        for name in H4_FEATURES:
            v = r["features"].get(name)
            try:
                fv = float(v)
            except (TypeError, ValueError):
                fv = np.nan
            vec.append(fv if np.isfinite(fv) else np.nan)
        X_raw.append(vec)
        y.append(bool(r["gates"].get("transport_pass", False)))
    X_raw = np.asarray(X_raw, dtype=float)
    y = np.asarray(y, dtype=int)
    assert X_raw.shape == (318, 5)
    assert int(y.sum()) == 241

    median = np.nanmedian(X_raw, axis=0)
    X_imputed = np.where(np.isfinite(X_raw), X_raw, median)
    mu = X_imputed.mean(axis=0)
    sd = X_imputed.std(axis=0)
    Z = (X_imputed - mu) / sd

    clf = LogisticRegression(
        C=0.1, max_iter=2000, solver="lbfgs", random_state=0
    )
    clf.fit(Z, y)

    assert np.allclose(median, model["median"], atol=1e-9, rtol=0)
    assert np.allclose(mu, model["mean"], atol=1e-9, rtol=0)
    assert np.allclose(sd, model["sd"], atol=1e-9, rtol=0)
    assert np.allclose(
        clf.coef_.ravel(), model["coef_standardized"], atol=1e-6, rtol=0
    )
    assert np.isclose(
        clf.intercept_[0], model["intercept_standardized"], atol=1e-6, rtol=0
    )
    # Direct frozen-formula scoring consistency on a deterministic subset.
    coef = np.asarray(model["coef_standardized"], float)
    z = (
        X_imputed[:10] - np.asarray(model["mean"], float)
    ) / np.asarray(model["sd"], float)
    logits = model["intercept_standardized"] + z @ coef
    probs = 1.0 / (1.0 + np.exp(-logits))
    assert probs.shape == (10,)
    assert np.all(np.isfinite(probs))
    assert np.all((probs > 0) & (probs < 1))


# 3. Report counts, criteria, per-class sums, and sampling metadata
def test_report_counts_and_primary_criteria(report):
    ev = report["primary_evaluation"]
    crit = report["primary_criteria"]
    rows = report["primary_rows"]

    assert report["official_test_burned"] is True
    assert report["official_test_arrays_read"] is True
    assert ev["n"] == len(rows) == 128
    assert [r["case_index"] for r in rows] == list(range(128))
    assert ev["issued_count"] == sum(r["issued"] for r in rows) == 115

    assert ev["L3plus_count"] == sum(r["L3plus"] for r in rows) == 83
    assert ev["L4plus_count"] == sum(r["L4plus"] for r in rows) == 56
    assert ev["L5plus_count"] == sum(r["L5plus"] for r in rows) == 20
    assert ev["L3plus_rate"] == pytest.approx(83 / 128)
    assert ev["L4plus_rate"] == pytest.approx(56 / 128)
    assert ev["L5plus_rate"] == pytest.approx(20 / 128)
    assert ev["L3plus_binom_p_gt_020"] < 0.05

    c1 = crit["criterion1_L3plus_rate_ge_030_binom_p_lt_005_vs_020"]
    c2 = crit["criterion2_H4_top25_L3plus_precision_ge_080_coverage_ge_025"]
    assert c1["passed"] is True
    assert c1["L3plus_count"] == 83
    assert c1["L3plus_rate"] == pytest.approx(83 / 128)
    assert c2["passed"] is True
    assert c2["n_required"] == 32
    assert c2["selected"] == 32
    assert c2["coverage"] == pytest.approx(0.25)
    assert c2["L3_hits"] == 32
    assert c2["L3_precision"] == pytest.approx(1.0)
    assert crit["both_passed"] is True

    top = ev["h4_transport_rank_top25"]
    assert top["n_required"] == top["selected"] == 32
    assert top["L3_hits"] == 32
    assert top["L4_hits"] == 32
    assert top["L5_hits"] == 14
    assert top["coverage"] == pytest.approx(0.25)
    assert len(top["selected_case_indices"]) == 32
    assert len(set(top["selected_case_indices"])) == 32
    top_rows = [rows[i] for i in top["selected_case_indices"]]
    assert sum(r["L3plus"] for r in top_rows) == 32
    assert sum(r["L4plus"] for r in top_rows) == 32
    assert sum(r["L5plus"] for r in top_rows) == 14

    assert sum(ev["level_counts"].values()) == 128
    assert sum(ev["failure_reason_counts"].values()) == 128
    assert ev["level_counts"]["5"] == 20
    assert ev["level_counts"]["4"] == 36
    assert ev["gate_pass_counts_issued"]["transport_pass"] == 88


def test_report_per_class_sums_match_rows(report):
    ev = report["primary_evaluation"]
    rows = report["primary_rows"]
    per_class = ev["per_true_class"]
    selected_per_class = report["split"]["selected_per_class"]

    assert set(per_class) == {"0", "1", "2", "3", "4", "5"}
    assert set(selected_per_class) == set(per_class)
    for cls, stats in per_class.items():
        cls_rows = [r for r in rows if str(r["true_class"]) == cls]
        assert stats["n"] == len(cls_rows) == selected_per_class[cls]
        assert stats["issued"] == sum(r["issued"] for r in cls_rows)
        assert stats["L3plus"] == sum(r["L3plus"] for r in cls_rows)
        assert stats["L4plus"] == sum(r["L4plus"] for r in cls_rows)
        assert stats["L5plus"] == sum(r["L5plus"] for r in cls_rows)

    assert sum(v["n"] for v in per_class.values()) == 128
    assert sum(v["issued"] for v in per_class.values()) == 115
    assert sum(v["L3plus"] for v in per_class.values()) == 83
    assert sum(v["L4plus"] for v in per_class.values()) == 56
    assert sum(v["L5plus"] for v in per_class.values()) == 20
    assert [per_class[str(c)]["L3plus"] for c in range(6)] == [22, 22, 19, 8, 5, 7]


def test_report_sampling_metadata_and_indices(report):
    split = report["split"]
    test_counts = split["test_class_counts"]
    selected = split["selected_per_class"]

    assert split["test_sample_seed"] == 20261222
    assert split["cap_per_class"] == 30
    assert split["min_total_abort"] == 40
    assert split["min_classes_present_abort"] == 4
    assert split["n_official_test"] == 154
    assert set(test_counts) == set(selected) == {"0", "1", "2", "3", "4", "5"}
    assert sum(test_counts.values()) == 154
    assert sum(1 for v in test_counts.values() if v > 0) >= 4

    # Deterministic cap rule min(cap, class count), with abort threshold met.
    for cls, count in test_counts.items():
        assert selected[cls] == min(split["cap_per_class"], count)
    assert split["n_selected_test_cases"] == sum(selected.values()) == 128
    assert split["n_selected_test_cases"] >= split["min_total_abort"]

    # Without TEST arrays, verify saved indices are well-formed and grouped in
    # class order exactly as the guarded selector emits them.
    indices = report["selected_test_indices"]
    assert len(indices) == 128
    assert len(set(indices)) == 128
    assert all(isinstance(i, int) and 0 <= i < 154 for i in indices)
    offset = 0
    for cls in ["0", "1", "2", "3", "4", "5"]:
        n = selected[cls]
        group = indices[offset : offset + n]
        assert group == sorted(group)
        assert len(group) == n
        offset += n
    assert offset == 128
    assert [r["official_test_index"] for r in report["primary_rows"]] == indices

    digest = report["selected_test_windows_sha256"]
    assert isinstance(digest, str)
    assert re.fullmatch(r"[0-9a-f]{64}", digest)


# 4. Cross-seed transfer artifact
def test_cross_seed_transfer_pairs():
    data = _json(CROSS_SEED)
    assert data["official_test_arrays_read"] is False
    pairs = data["pairs"]
    fit_apply = {k: v for k, v in pairs.items() if k.startswith("fit_")}
    frozen = {k: v for k, v in pairs.items() if k.startswith("frozen_model_apply_")}
    assert len(fit_apply) == 6
    assert len(frozen) == 3
    assert len(pairs) == 9
    for name, res in pairs.items():
        assert res["selected"] == 30, name
        assert res["L3_hits"] >= 29, name
        assert res["L4_hits"] >= 29, name
        assert res["L3_precision"] == pytest.approx(res["L3_hits"] / 30)
        assert res["L4_precision"] == pytest.approx(res["L4_hits"] / 30)
    assert sorted(frozen) == [
        "frozen_model_apply_A_seed20262101",
        "frozen_model_apply_B_seed20262106",
        "frozen_model_apply_C_seed20262111",
    ]
    assert [pairs[k]["L3_hits"] for k in sorted(frozen)] == [30, 29, 30]


# 5. Burned log, Russian doc, and static TRAIN-only guard checks
def test_burned_tests_row_for_middle_phalanx():
    text = BURNED.read_text()
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| MiddlePhalanxTW |")
    ]
    assert len(rows) == 1
    row = rows[0]
    assert PROTOCOL_SHA in row
    assert "artifacts/confirmatory_mtw_h4_test_2026_12_22/report.json" in row
    assert "confirmatory_mtw_h4_test_protocol_2026-12-22.md" in row
    assert "BURNED" in row
    assert "32/32" in row


def test_russian_doc_states_both_pass_criteria_and_top25():
    text = DOC_RU.read_text()
    assert "Criterion 1 PASS" in text
    assert "Criterion 2 PASS" in text
    assert "32/32" in text
    assert "83/128" in text
    assert "32/128" in text
    assert "co-primary" in text


def test_script_has_static_train_only_guards():
    text = SCRIPT.read_text()
    assert 'if split != "train":' in text
    assert "BLOCKED non-TRAIN aeon split request" in text
    assert re.search(r'if split != "train":\s+raise RuntimeError\(', text)
    assert "forbidden split" in text
    assert re.search(r'if split != "train":\s+raise ValueError\(', text)
    assert "REFERENCE_SHA_EXPECTED" in text
    assert "SOURCE_FEATURE_SHA_EXPECTED" in text
    assert MODEL_SHA in text
    assert PRIMARY_FEATURE_SHA in text
    # Guard is installed before helper imports and before TEST loader call.
    assert text.index("aeon_datasets.load_classification = _guard_train_only") < text.index(
        "def run_test("
    )
    assert 'name=AEON_NAME, split="test"' in text
    assert "official_test_burned" in text
