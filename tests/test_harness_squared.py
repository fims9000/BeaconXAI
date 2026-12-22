import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "harness_squared", ROOT / "scripts/harness_squared.py"
)
hs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hs)


def _base(tmp_path, claims, burn_rows="| DatasetA | burned |\n"):
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "artifacts/burned_tests.md").write_text(burn_rows)
    return {
        "protocol": "harness_squared_v1",
        "goal": "test goal",
        "requirements": ["req"],
        "claims": claims,
        "next_steps": [],
    }


def test_repo_ledger_is_valid():
    ledger = json.loads(
        (ROOT / "artifacts/harness_squared_2026_12_22/ledger.json").read_text()
    )
    assert hs.validate_ledger(ledger, ROOT) == []
    s = hs.summarise(ledger)
    assert s["claims_by_status"]["verified_confirmatory"] == 4
    assert s["claims_by_status"]["negative"] == 3
    assert s["claims_by_status"]["aborted"] == 1


def test_status_rules_and_missing_files(tmp_path):
    (tmp_path / "evidence.json").write_text("{}")
    (tmp_path / "proto.md").write_text("frozen")
    (tmp_path / "report.json").write_text("{}")
    good = _base(
        tmp_path,
        [
            {"id": "A", "statement": "assume", "status": "assumption"},
            {
                "id": "E", "statement": "explor", "status": "exploratory",
                "evidence": ["evidence.json"],
            },
        ],
    )
    assert hs.validate_ledger(good, tmp_path) == []
    bad = _base(
        tmp_path,
        [
            {"id": "E2", "statement": "explor", "status": "exploratory"},
            {"id": "N", "statement": "neg", "status": "negative",
             "evidence": ["missing.json"]},
            {"id": "V", "statement": "pos", "status": "verified_confirmatory",
             "dataset_aeon": "X", "evidence": ["evidence.json"],
             "protocol": {"path": "proto.md", "sha256": "0" * 64},
             "report": "report.json", "burned_row_contains": "| X |"},
        ],
    )
    issues = hs.validate_ledger(bad, tmp_path)
    joined = " | ".join(issues)
    assert "exploratory requires evidence" in joined
    assert "file not found: missing.json" in joined
    assert "sha256 mismatch" in joined
    assert "requires burned_row_contains" in joined


def test_verified_and_aborted_require_burn_row(tmp_path):
    (tmp_path / "report.json").write_text("{}")
    (tmp_path / "proto.md").write_text("p")
    l = _base(
        tmp_path,
        [
            {
                "id": "V", "statement": "pos",
                "status": "verified_confirmatory",
                "dataset_aeon": "DatasetA", "report": "report.json",
                "protocol": "proto.md", "evidence": ["report.json"],
                "burned_row_contains": "| DatasetA |",
            },
            {
                "id": "Ab", "statement": "aborted", "status": "aborted",
                "evidence": ["report.json"],
                "burned_row_contains": "| Missing |",
            },
        ],
    )
    issues = hs.validate_ledger(l, tmp_path)
    assert all("claim V" not in x for x in issues)
    assert any("claim Ab" in x and "burned_row_contains" in x for x in issues)


def test_template_creation_and_no_overwrite(tmp_path):
    import argparse
    args = argparse.Namespace(dir=str(tmp_path / "cyc"), goal="goal", force=False)
    assert hs.cmd_template(args) == 0
    for name in hs.TEMPLATES:
        assert (tmp_path / "cyc" / name).is_file()
    assert hs.cmd_template(args) == 1
