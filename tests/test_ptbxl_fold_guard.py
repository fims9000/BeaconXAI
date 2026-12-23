"""Loader/guard tests for the PTB-XL folds-1-9 preflight (no fold 10)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
ART = HERE / "artifacts" / "external_ptbxl_2026_12_26"
sys.path.insert(0, str(ART))
import ptbxl_io as pio  # noqa: E402

HEADER = ["ecg_id", "patient_id", "scp_codes", "strat_fold", "filename_lr"]


def _write_csv(path: Path, rows: list[list[str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)


def test_filter_strips_fold10_before_any_inspection(tmp_path):
    raw = tmp_path / "raw.csv"
    out = tmp_path / "stripped.csv"
    _write_csv(raw, [
        ["1", "10", "{'NORM': 100.0}", "1", "records100/00000/00001_lr"],
        ["2", "11", "{'MI': 100.0}", "9", "records100/00000/00002_lr"],
        ["3", "12", "{'NORM': 100.0}", "10", "records100/00000/00003_lr"],
        ["4", "13", "{'STTC': 50.0}", "5", "records100/00000/00004_lr"],
    ])
    stats = pio.filter_folds_csv(raw, out)
    assert stats == {"kept_rows": 3, "dropped_fold10_rows": 1}
    with open(out, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["ecg_id"] for r in rows} == {"1", "2", "4"}
    assert all(int(r["strat_fold"]) in pio.FOLDS_1_9 for r in rows)


def test_loader_rejects_fold10_row_and_unknown_ecg_id(tmp_path):
    csv_path = tmp_path / "with_fold10.csv"
    _write_csv(csv_path, [
        ["1", "10", "{'NORM': 100.0}", "1", "records100/00000/00001_lr"],
        ["3", "12", "{'NORM': 100.0}", "10", "records100/00000/00003_lr"],
    ])
    with pytest.raises(pio.Fold10GuardError):
        pio.load_folds1_9_rows(csv_path)

    good = tmp_path / "good.csv"
    _write_csv(good, [
        ["1", "10", "{'NORM': 100.0}", "1", "records100/00000/00001_lr"],
    ])
    rows = pio.load_folds1_9_rows(good, allowed_ecg_ids=[1])
    assert len(rows) == 1
    with pytest.raises(pio.Fold10GuardError):
        pio.load_folds1_9_rows(good, allowed_ecg_ids=[999])


def test_record_path_guard_rejects_records500_and_traversal():
    for bad in (
        "records500/00000/00001_hr",
        "records100/../records500/00000/00001_hr",
        "/records100/00000/00001_lr",
        "other/00000/00001_lr",
    ):
        with pytest.raises(pio.Fold10GuardError):
            pio.check_record_path(bad)
    pio.check_record_path("records100/00000/00001_lr")


def test_signal_guard_rejects_fold10_test_mode_and_unfrozen_before_io(tmp_path):
    rec = {"ecg_id": 1, "strat_fold": 1,
           "filename_lr": "records100/00000/00001_lr"}
    frozen = {1}
    pio.guard_signal_request(rec, frozen, mode="TRAIN_VALIDATION")
    with pytest.raises(pio.Fold10GuardError):
        pio.guard_signal_request(
            {"ecg_id": 2, "strat_fold": 10,
             "filename_lr": "records100/00000/00002_lr"}, frozen)
    with pytest.raises(pio.Fold10GuardError):
        pio.guard_signal_request(
            {"ecg_id": 2, "strat_fold": 1,
             "filename_lr": "records100/00000/00002_lr"}, frozen)
    with pytest.raises(pio.Fold10GuardError):
        pio.guard_signal_request(rec, frozen, mode="TEST")
    with pytest.raises(pio.Fold10GuardError):
        pio.guard_signal_request(
            {"ecg_id": 1, "strat_fold": 1,
             "filename_lr": "records500/00000/00001_hr"}, frozen)
    with pytest.raises(pio.Fold10GuardError):
        pio.download_one(
            "https://example.invalid", "records100/00000/00001_lr",
            tmp_path, {999}, ecg_id=1,
        )


def test_label_rule_norm_vs_abnormal_and_exclusions():
    scp = {
        "NORM": "NORM", "MI": "MI", "STTC": "STTC",
        "CD": "CD", "HYP": "HYP", "SR": None,
    }
    scp = {k: v for k, v in scp.items() if v}
    assert pio.label_from_scp_codes("{'NORM': 100.0, 'SR': 100.0}", scp) == (0, "NORM")
    assert pio.label_from_scp_codes("{'MI': 100.0, 'STTC': 50.0}", scp) == (1, "ABNORMAL")
    assert pio.label_from_scp_codes("{'SR': 100.0}", scp) == (None, "E1")
    assert pio.label_from_scp_codes("{'NORM': 100.0, 'MI': 50.0}", scp) == (None, "E2")
    assert pio.label_from_scp_codes("{'NORM': 10.0}", scp, min_likelihood=50) == (None, "E1")


def test_patient_split_is_label_blind_deterministic():
    a = pio.deterministic_patient_split(12345)
    assert a == pio.deterministic_patient_split("12345")
    vals = [pio.deterministic_patient_split(i) for i in range(1, 200)]
    assert any(vals) and not all(vals)
