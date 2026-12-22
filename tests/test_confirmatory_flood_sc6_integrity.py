"""Independent integrity checks for frozen FloodModeling1_disc SC6 clean TEST.

Pure JSON/numpy/stdlib checks: no aeon loading and no TEST arrays.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

PROTOCOL = ROOT / "artifacts/confirmatory_flood_sc6_test_protocol_2026-12-22.md"
SCRIPT = ROOT / "scripts/run_confirmatory_flood_sc6_test.py"
REFERENCE = ROOT / "artifacts/confirmatory_flood_sc6_reference_2026-12-22.json"
REPORT = ROOT / "artifacts/confirmatory_flood_sc6_test_2026_12_22/report.json"
BURNED = ROOT / "artifacts/burned_tests.md"

SOURCE_FEATURES = [
    (
        ROOT
        / "artifacts/tsc_missing_metadata_screen_2026_12_22/dev/features/"
        "flood_modeling1_disc__extra_trees_current12__mixed_b25__"
        "length_balanced.json",
        "50db519e6a1ec0c5ed78c58eeae3e44e8f3ab527c10d815c4c81cd60a32e21a1",
    ),
    (
        ROOT
        / "artifacts/tsc_missing_metadata_screen_2026_12_22/features/"
        "flood_modeling1_disc__extra_trees_current12__mixed_b25__"
        "length_balanced_120_s20262106.json",
        "0121dbb7c9ffca2741c5c3a84ec2b288041c47f7f51f7c32171f58552d4bb83a",
    ),
    (
        ROOT
        / "artifacts/tsc_missing_metadata_screen_2026_12_22/features/"
        "flood_modeling1_disc__extra_trees_current12__mixed_b25__"
        "length_balanced_120_s20262111.json",
        "23fcbdb2795110c6a2b3e36b872ab7cd98e2257b8bd2ebe7bfde3dec7705d7cc",
    ),
]

PROTOCOL_SHA = "930ad4abe5cd0320d416b4039183f4040c512e1587d0f889518d7d688c538b80"
SCRIPT_SHA = "e78aaf4fc54dabcb2aa05e58894b9717de4cf91fb03f664ab13e8f68e85b781a"
REFERENCE_SHA = "c85eb73c005bc85a1e637fc70a18c21983f100203facc4ecd6f44255f6a948e0"
REPORT_SHA = "6e3ec642fa75f8a3f944fd83cd1a68614428ac68056540467baf2c7cd7f45656"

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
        "artifacts/confirmatory_flood_sc6_test_protocol_2026-12-22.md"
    )
    assert report["protocol_sha256"] == PROTOCOL_SHA
    assert report["script"] == "scripts/run_confirmatory_flood_sc6_test.py"
    assert report["script_sha256"] == SCRIPT_SHA

    frozen = report["frozen_artifacts"]
    assert frozen["sc6_reference"]["path"] == (
        "artifacts/confirmatory_flood_sc6_reference_2026-12-22.json"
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
        "artifacts/confirmatory_flood_sc6_reference_2026-12-22.json"
    )
    assert policy["reference_sha256"] == REFERENCE_SHA

    assert reference["official_test_arrays_read"] is False
    assert reference["n_issued_training_rows"] == 162
    assert reference["features_order"] == SC6_FEATURES
    assert reference["signs"] == SC6_SIGNS
    assert [s["sha256"] for s in reference["sources"]] == [
        sha for _, sha in SOURCE_FEATURES
    ]
    assert [s["n_rows"] for s in reference["sources"]] == [60, 60, 60]
    assert [s["n_issued"] for s in reference["sources"]] == [53, 53, 56]

    protocol_text = PROTOCOL.read_text()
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
    assert len(issued_rows) == 162
    assert sum(bool(r["labels"]["issued"]) for path, _ in SOURCE_FEATURES
               for r in _json(path)["rows"]) == 162

    for name in SC6_FEATURES:
        values = sorted(float(r["features"][name]) for r in issued_rows)
        stored = reference["reference_sorted_values"][name]
        assert len(values) == len(stored) == 162, name
        assert np.allclose(values, stored, rtol=0, atol=0), name


def test_report_numbers_and_criteria(report):
    ev = report["primary_evaluation"]
    crit = report["primary_criteria"]
    rows = report["primary_rows"]
    split = report["split"]

    assert report["official_test_arrays_read"] is True
    assert report["official_test_burned"] is True
    assert ev["n"] == len(rows) == 80
    assert [r["case_index"] for r in rows] == list(range(80))
    assert ev["issued_count"] == sum(bool(r["issued"]) for r in rows)
    assert ev["L3plus_count"] == sum(bool(r["L3plus"]) for r in rows) == 48
    assert ev["L4plus_count"] == sum(bool(r["L4plus"]) for r in rows) == 46
    assert ev["L5plus_count"] == sum(bool(r["L5plus"]) for r in rows) == 13
    assert ev["L3plus_rate"] == pytest.approx(48 / 80) == pytest.approx(0.6)
    assert ev["L4plus_rate"] == pytest.approx(46 / 80) == pytest.approx(0.575)
    assert ev["L5plus_rate"] == pytest.approx(13 / 80) == pytest.approx(0.1625)

    c1 = crit["criterion1_L3plus_rate_ge_030_binom_p_lt_005_vs_020"]
    c2 = crit[
        "criterion2_SC6_top25_L3plus_precision_ge_080_coverage_ge_025"
    ]
    assert c1["passed"] is True
    assert c1["L3plus_count"] == 48
    assert c1["L3plus_rate"] == pytest.approx(0.6)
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
    assert top["L4_hits"] == 18
    assert top["L5_hits"] == 3
    assert top["L3_precision"] == pytest.approx(19 / 20)
    assert top["L4_precision"] == pytest.approx(18 / 20)
    assert top["L5_precision"] == pytest.approx(3 / 20)
    assert len(top["selected_case_indices"]) == 20
    assert len(set(top["selected_case_indices"])) == 20
    selected_rows = [rows[i] for i in top["selected_case_indices"]]
    assert sum(bool(r["L3plus"]) for r in selected_rows) == 19
    assert sum(bool(r["L4plus"]) for r in selected_rows) == 18
    assert sum(bool(r["L5plus"]) for r in selected_rows) == 3

    assert split["n_selected_test_cases"] == 80
    assert split["selected_per_class"] == {"0": 40, "1": 40}
    assert split["test_class_counts"] == {"0": 151, "1": 51}
    assert sum(split["test_class_counts"].values()) == 202
    assert split["cap_per_class"] == 40
    assert split["test_sample_seed"] == 20261222
    assert report["selected_test_indices"] == [
        r["official_test_index"] for r in rows
    ]

    assert sum(ev["level_counts"].values()) == 80
    assert sum(ev["failure_reason_counts"].values()) == 80
    assert ev["level_counts"]["4"] == 33
    assert ev["level_counts"]["5"] == 13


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
    assert [per_class[c]["L3plus"] for c in ("0", "1")] == [14, 34]
    assert [per_class[c]["L4plus"] for c in ("0", "1")] == [13, 33]
    assert [per_class[c]["L5plus"] for c in ("0", "1")] == [10, 3]
    assert sum(v["n"] for v in per_class.values()) == 80
    assert sum(v["L3plus"] for v in per_class.values()) == 48
    assert sum(v["L4plus"] for v in per_class.values()) == 46
    assert sum(v["L5plus"] for v in per_class.values()) == 13


def test_burned_tests_row_for_flood_modeling():
    text = BURNED.read_text()
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| FloodModeling1_disc |")
    ]
    assert len(rows) == 1
    row = rows[0]
    assert PROTOCOL_SHA in row
    assert "confirmatory_flood_sc6_test_protocol_2026-12-22.md" in row
    assert "artifacts/confirmatory_flood_sc6_test_2026_12_22/report.json" in row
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
