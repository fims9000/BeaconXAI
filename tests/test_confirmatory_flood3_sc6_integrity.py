"""Independent integrity checks for frozen FloodModeling3_disc SC6 clean TEST.

Pure JSON/numpy/stdlib checks: no aeon loading and no TEST arrays.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

PROTOCOL = ROOT / "artifacts/confirmatory_flood3_sc6_test_protocol_2026-12-22.md"
SCRIPT = ROOT / "scripts/run_confirmatory_flood3_sc6_test.py"
REFERENCE = ROOT / "artifacts/confirmatory_flood3_sc6_reference_2026-12-22.json"
REPORT = ROOT / "artifacts/confirmatory_flood3_sc6_test_2026_12_22/report.json"
BURNED = ROOT / "artifacts/burned_tests.md"

SOURCE_FEATURES = [
    (
        ROOT
        / "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/"
        "flood_modeling3_disc__extra_trees_current12__mixed_b25__"
        "length_balanced_120.json",
        "7fcedb1605054b779045f595a6085b8b1583d2cea013aa3a9f0942df1e394de9",
    ),
    (
        ROOT
        / "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/"
        "flood_modeling3_disc__extra_trees_current12__mixed_b25__"
        "length_balanced_120_s20262106.json",
        "45afcd23174ee648c0235b81fd5b17fdbc4b8380b7f59eb28bb26a70a8baed34",
    ),
    (
        ROOT
        / "artifacts/tsc_missing_metadata_screen2_2026_12_22/dev/features/"
        "flood_modeling3_disc__extra_trees_current12__mixed_b25__"
        "length_balanced_120_s20262111.json",
        "181c1e326314985774bb5668c428d89cc1aa560e82a99b95f4b5b4debdc185c3",
    ),
]

PROTOCOL_SHA = "f142d04bfc356aee894842447a8b268f46a7897f9c11e71715653b590887b4f0"
SCRIPT_SHA = "b6d8a4fcefa40d34d29b4327d7ca9bf718d1d41cb97f2867a1adae9096b8db8b"
REFERENCE_SHA = "b96f2253402a326cc80e6b4140a3fa0ee3b8dc3e7d31487a42d5e9dd683913ca"
REPORT_SHA = "d42e9c49524ed8f76c576f52cdcddf37d0bbcd8e06b01a3ccde80cf50a05f3b5"

SC6_FEATURES = [
    "p_target_after",
    "margin_top1_top2_after",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
]
SC6_SIGNS = [1.0, 1.0, -1.0, 1.0, 1.0, 1.0]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(path: Path):
    with path.open() as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def report():
    return _json(REPORT)


@pytest.fixture(scope="module")
def reference():
    return _json(REFERENCE)


def test_frozen_file_hashes_match_constants_and_report(report, reference):
    assert _sha256(PROTOCOL) == PROTOCOL_SHA
    assert _sha256(SCRIPT) == SCRIPT_SHA
    assert _sha256(REFERENCE) == REFERENCE_SHA
    assert _sha256(REPORT) == REPORT_SHA
    for path, expected in SOURCE_FEATURES:
        assert _sha256(path) == expected

    assert report["protocol"] == (
        "artifacts/confirmatory_flood3_sc6_test_protocol_2026-12-22.md"
    )
    assert report["protocol_sha256"] == PROTOCOL_SHA
    assert report["script"] == "scripts/run_confirmatory_flood3_sc6_test.py"
    assert report["script_sha256"] == SCRIPT_SHA

    frozen = report["frozen_artifacts"]
    assert frozen["sc6_reference"]["path"] == (
        "artifacts/confirmatory_flood3_sc6_reference_2026-12-22.json"
    )
    assert frozen["sc6_reference"]["sha256"] == REFERENCE_SHA
    assert [s["path"] for s in frozen["source_feature_files"]] == [
        str(p.relative_to(ROOT)) for p, _ in SOURCE_FEATURES
    ]
    assert [s["sha256"] for s in frozen["source_feature_files"]] == [
        sha for _, sha in SOURCE_FEATURES
    ]

    policy = report["sc6_selective_policy"]
    assert policy["features_order"] == SC6_FEATURES
    assert policy["signs"] == SC6_SIGNS
    assert policy["reference_artifact"] == (
        "artifacts/confirmatory_flood3_sc6_reference_2026-12-22.json"
    )
    assert policy["reference_sha256"] == REFERENCE_SHA

    assert reference["official_test_arrays_read"] is False
    assert reference["n_issued_training_rows"] == 168
    assert reference["features_order"] == SC6_FEATURES
    assert reference["signs"] == SC6_SIGNS
    assert [s["sha256"] for s in reference["sources"]] == [
        sha for _, sha in SOURCE_FEATURES
    ]
    assert [s["n_rows"] for s in reference["sources"]] == [60, 60, 60]
    assert [s["n_issued"] for s in reference["sources"]] == [56, 56, 56]

    protocol_text = PROTOCOL.read_text()
    assert "Status: **FROZEN" in protocol_text
    assert SCRIPT_SHA in protocol_text
    assert REFERENCE_SHA in protocol_text
    for _, sha in SOURCE_FEATURES:
        assert sha in protocol_text


def test_reference_sorted_values_reproduce_from_source_rows(reference):
    issued_rows = []
    for path, _ in SOURCE_FEATURES:
        data = _json(path)
        assert data["official_test_arrays_read"] is False
        issued_rows.extend(
            r for r in data["rows"] if bool(r["labels"]["issued"])
        )
    assert len(issued_rows) == 168

    for name in SC6_FEATURES:
        values = sorted(float(r["features"][name]) for r in issued_rows)
        stored = reference["reference_sorted_values"][name]
        assert len(values) == len(stored) == 168, name
        assert np.allclose(values, stored, rtol=0, atol=0), name


def test_report_scores_and_top25_reproduce_from_reference(report, reference):
    rows = report["primary_rows"]
    assert len(rows) == 80

    for row in rows:
        feat = row["features"]
        if not row["issued"]:
            assert row["sc6_score"] == -1.0
            assert row["sc6_percentiles"] is None
            continue
        pcts = []
        for name, sign in zip(SC6_FEATURES, SC6_SIGNS):
            ref = np.asarray(reference["reference_sorted_values"][name], float)
            p = float(np.searchsorted(ref, float(feat[name]), side="right") / len(ref))
            pcts.append(p if sign > 0 else 1.0 - p)
        assert np.allclose(row["sc6_percentiles"], pcts, rtol=0, atol=1e-12)
        assert row["sc6_score"] == pytest.approx(float(np.mean(pcts)), abs=1e-12)

    k_req = math.ceil(0.25 * len(rows))
    cand = [i for i, r in enumerate(rows) if r["issued"]]
    expected = sorted(cand, key=lambda i: (-rows[i]["sc6_score"], i))[:k_req]
    top = report["primary_evaluation"]["sc6_top25"]
    assert sorted(expected) == top["selected_case_indices"]
    assert top["selected_official_test_indices"] == [
        rows[i]["official_test_index"] for i in top["selected_case_indices"]
    ]
    assert np.allclose(
        top["selected_scores"],
        [rows[i]["sc6_score"] for i in top["selected_case_indices"]],
        rtol=0,
        atol=1e-12,
    )
    sel_rows = [rows[i] for i in top["selected_case_indices"]]
    assert sum(bool(r["L3plus"]) for r in sel_rows) == top["L3_hits"] == 19
    assert sum(bool(r["L4plus"]) for r in sel_rows) == top["L4_hits"] == 16
    assert sum(bool(r["L5plus"]) for r in sel_rows) == top["L5_hits"] == 1


def test_report_numbers_and_criteria(report):
    ev = report["primary_evaluation"]
    crit = report["primary_criteria"]
    rows = report["primary_rows"]
    split = report["split"]

    assert report["official_test_arrays_read"] is True
    assert report["official_test_burned"] is True
    assert report["dataset"] == "flood_modeling3_disc"
    assert report["aeon_name"] == "FloodModeling3_disc"
    assert ev["n"] == len(rows) == 80
    assert [r["case_index"] for r in rows] == list(range(80))
    assert ev["issued_count"] == sum(bool(r["issued"]) for r in rows) == 72
    assert ev["L3plus_count"] == sum(bool(r["L3plus"]) for r in rows) == 38
    assert ev["L4plus_count"] == sum(bool(r["L4plus"]) for r in rows) == 34
    assert ev["L5plus_count"] == sum(bool(r["L5plus"]) for r in rows) == 2
    assert ev["L3plus_rate"] == pytest.approx(38 / 80) == pytest.approx(0.475)
    assert ev["L4plus_rate"] == pytest.approx(34 / 80) == pytest.approx(0.425)
    assert ev["L5plus_rate"] == pytest.approx(2 / 80) == pytest.approx(0.025)

    c1 = crit["criterion1_L3plus_rate_ge_030_binom_p_lt_005_vs_020"]
    c2 = crit[
        "criterion2_SC6_top25_L3plus_precision_ge_080_coverage_ge_025"
    ]
    assert c1["passed"] is True
    assert c1["L3plus_count"] == 38
    assert c1["L3plus_rate"] == pytest.approx(0.475)
    assert c1["L3plus_binom_p_gt_020"] < 0.05
    assert c2["passed"] is True
    assert c2["n_required"] == 20
    assert c2["selected"] == 20
    assert c2["coverage"] == pytest.approx(0.25)
    assert c2["L3_hits"] == 19
    assert c2["L3_precision"] == pytest.approx(19 / 20)
    assert crit["both_passed"] is True

    top = ev["sc6_top25"]
    assert top["n_required"] == top["selected"] == 20
    assert top["coverage"] == pytest.approx(0.25)
    assert top["L3_hits"] == 19
    assert top["L4_hits"] == 16
    assert top["L5_hits"] == 1
    assert top["L3_precision"] == pytest.approx(19 / 20)
    assert top["L4_precision"] == pytest.approx(16 / 20)
    assert top["L5_precision"] == pytest.approx(1 / 20)
    assert len(top["selected_case_indices"]) == 20
    assert len(set(top["selected_case_indices"])) == 20

    assert split["n_selected_test_cases"] == 80
    assert split["selected_per_class"] == {"0": 40, "1": 40}
    assert split["test_class_counts"] == {"0": 126, "1": 58}
    assert sum(split["test_class_counts"].values()) == 184
    assert split["n_official_test"] == 184
    assert split["cap_per_class"] == 40
    assert split["test_sample_seed"] == 20261222
    assert report["selected_test_indices"] == [
        r["official_test_index"] for r in rows
    ]
    # Per-class blocks sorted then concatenated.
    first = [r["official_test_index"] for r in rows[:40]]
    second = [r["official_test_index"] for r in rows[40:]]
    assert first == sorted(first)
    assert second == sorted(second)
    assert all(str(r["true_class"]) == "0" for r in rows[:40])
    assert all(str(r["true_class"]) == "1" for r in rows[40:])

    assert sum(ev["level_counts"].values()) == 80
    assert sum(ev["failure_reason_counts"].values()) == 80
    assert ev["level_counts"]["0"] == 8
    assert ev["level_counts"]["5"] == 2

    pre = report["train_preflight"]
    assert pre["status"] == "passed_official_TRAIN_only"
    assert pre["official_test_arrays_read"] is False
    assert pre["checked_rows"] == 12
    assert pre["mismatches"] == []
    assert pre["sc6_reference_matches_sources"] is True
    assert pre["guard_calls"] == [{"split": "'train'"}]


def test_report_per_class_sums_match_rows(report):
    ev = report["primary_evaluation"]
    rows = report["primary_rows"]
    per_class = ev["per_true_class"]
    selected = report["split"]["selected_per_class"]
    assert set(per_class) == {"0", "1"}
    assert set(selected) == {"0", "1"}
    for cls in ("0", "1"):
        cls_rows = [r for r in rows if str(r["true_class"]) == cls]
        stats = per_class[cls]
        assert stats["n"] == len(cls_rows) == selected[cls] == 40
        assert stats["issued"] == sum(bool(r["issued"]) for r in cls_rows)
        assert stats["L3plus"] == sum(bool(r["L3plus"]) for r in cls_rows)
        assert stats["L4plus"] == sum(bool(r["L4plus"]) for r in cls_rows)
        assert stats["L5plus"] == sum(bool(r["L5plus"]) for r in cls_rows)
    assert [per_class[c]["L3plus"] for c in ("0", "1")] == [8, 30]
    assert [per_class[c]["L4plus"] for c in ("0", "1")] == [7, 27]
    assert [per_class[c]["L5plus"] for c in ("0", "1")] == [0, 2]
    assert per_class["0"]["L3plus"] / per_class["0"]["n"] == pytest.approx(0.2)
    assert per_class["1"]["L3plus"] / per_class["1"]["n"] == pytest.approx(0.75)
    assert sum(v["n"] for v in per_class.values()) == 80
    assert sum(v["L3plus"] for v in per_class.values()) == 38
    assert sum(v["L4plus"] for v in per_class.values()) == 34
    assert sum(v["L5plus"] for v in per_class.values()) == 2


def test_burned_tests_row_for_flood_modeling3():
    text = BURNED.read_text()
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| FloodModeling3_disc |")
    ]
    assert len(rows) == 1
    row = rows[0]
    assert PROTOCOL_SHA in row
    assert "confirmatory_flood3_sc6_test_protocol_2026-12-22.md" in row
    assert "artifacts/confirmatory_flood3_sc6_test_2026_12_22/report.json" in row
    assert "BURNED" in row


def test_script_has_static_train_only_guard_and_sc6_definitions():
    text = SCRIPT.read_text()
    assert re.search(r'if split != "train":\s+raise RuntimeError\(', text)
    assert "BLOCKED non-TRAIN aeon split request" in text
    assert "aeon_datasets.load_classification = _guard_train_only" in text
    assert text.index(
        "aeon_datasets.load_classification = _guard_train_only"
    ) < text.index("def run_test(")
    assert "SC6_FEATURES = (" in text
    assert "SC6_SIGNS = (1.0, 1.0, -1.0, 1.0, 1.0, 1.0)" in text
    for name in SC6_FEATURES:
        assert f'"{name}"' in text
    assert REFERENCE_SHA in text
    for _, sha in SOURCE_FEATURES:
        assert sha in text
    assert 'if "| FloodModeling3_disc |" in burned_text:' in text
    assert 'selection="working"' in text
