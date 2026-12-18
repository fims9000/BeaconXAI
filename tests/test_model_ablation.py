import copy
import json
from pathlib import Path

from scripts.run_model_ablation_electric import (
    Catch24ExtraTrees,
    _make_model,
)
from scripts.validate_model_ablation_report import (
    validate_model_ablation_report,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "artifacts/card_audit_model_ablation_2026_12_18/report.json"


def test_catch24_models_match_declared_class_weight():
    primary = _make_model("catch24_extra_trees")
    unweighted = _make_model("catch24_extra_trees_unweighted")
    assert isinstance(primary, Catch24ExtraTrees)
    assert primary.clf.class_weight == "balanced"
    assert unweighted.clf.class_weight is None


def test_artifact_report_passes_invariants():
    report = json.loads(REPORT.read_text())
    assert validate_model_ablation_report(report) == []


def test_validator_detects_tampered_summary():
    report = json.loads(REPORT.read_text())
    bad = copy.deepcopy(report)
    model = bad["models"][0]
    bad["models_summary"][model]["n_issued"] += 1
    errors = validate_model_ablation_report(bad)
    assert errors
