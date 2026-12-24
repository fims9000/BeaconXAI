"""Static guard / policy tests for the UCI 287 T=80 one-shot TEST protocol.

These tests never open TEST subject CSVs and never touch the real burn log.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent.parent
ART = HERE / "artifacts" / "external_uci287_2026_12_26"
sys.path.insert(0, str(ART))
sys.path.insert(0, str(HERE))


def _load_local(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, ART / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


rp = _load_local("uci287_run_protocol_under_test", "run_protocol.py")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_guard_fixture(tmp_path: Path, *, frozen: bool = True,
                        authorized: bool = True,
                        lock_sha_ok: bool = True,
                        burn_row_present: bool = False,
                        explainer_sha_ok: bool = True):
    proto = tmp_path / "protocol.md"
    proto.write_text(
        ("Status: **FROZEN candidate**\n" if frozen else "Status: draft\n"),
        encoding="utf-8",
    )
    expl = HERE / "beaconxai" / "explainer.py"
    expl_sha = _sha(expl)
    lock = {
        "test_subjects": ["11", "14", "15"],
        "loaded_subjects": sorted(
            ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "13"]
        ),
        "hashes": {
            "protocol_md": {
                "path": str(proto),
                "sha256": _sha(proto) if lock_sha_ok else "0" * 64,
            },
            "explainer_py": {
                "path": str(expl),
                "sha256": expl_sha if explainer_sha_ok else "0" * 64,
            },
        },
    }
    lock_path = tmp_path / "LOCK_MANIFEST.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    burn_log = tmp_path / "burned_tests.md"
    burn_log.write_text(
        ("existing\n" + (rp.BURN_ROW + "\n" if burn_row_present else "")),
        encoding="utf-8",
    )
    burn = {
        "authorized": bool(authorized),
        "protocol_sha": _sha(proto),
        "burn_row": rp.BURN_ROW,
    }
    burn_path = tmp_path / "BURN_MANIFEST.json"
    burn_path.write_text(json.dumps(burn), encoding="utf-8")
    return proto, lock_path, burn_path, burn_log


def test_policy_artifact_is_logistic_with_saved_coefficients():
    pol = json.loads((ART / "policy_t80_val.json").read_text(encoding="utf-8"))
    assert pol["kind"] == "logistic_regression"
    assert pol["n_rows"] == 148
    assert pol["n_positive"] == 64
    assert pol["n_negative"] == 84
    assert len(pol["coef"]) == 7
    assert len(pol["scaler_mean"]) == 7
    assert len(pol["scaler_scale"]) == 7
    feats = {k: 1.0 for k in pol["features"]}
    score = rp.policy_score(pol, feats)
    assert 0.0 <= score <= 1.0
    assert rp.policy_score(pol, None) == -1.0


def test_fallback_policy_score_rank_average():
    pol = {
        "kind": "rank_average_fallback",
        "features": ["a", "b", "c"],
        "signs": [1, 1, 1],
        "references": {"a": [0.0, 1.0], "b": [0.0, 1.0], "c": [0.0, 1.0]},
    }
    assert rp.policy_score(pol, {"a": 0.0, "b": 0.0, "c": 0.0}) == 0.5
    assert rp.policy_score(pol, {"a": 1.0, "b": 1.0, "c": 1.0}) == 1.0
    assert rp.policy_score(pol, {"a": None, "b": 0.0, "c": 0.0}) == -1.0


def test_guards_pass_except_git_clean_for_fixture(tmp_path):
    proto, lock, burn, log = _make_guard_fixture(tmp_path)
    ev = rp.verify_test_guards(proto, lock, burn, log)
    assert ev["checks"]["protocol_exists"]
    assert ev["checks"]["protocol_frozen_marker"]
    assert ev["checks"]["lock_manifest_shas_match"]
    assert ev["checks"]["protocol_sha_matches_lock"]
    assert ev["checks"]["burn_manifest_authorized"]
    assert ev["checks"]["burn_protocol_sha_matches"]
    assert ev["checks"]["burn_log_lacks_uci287_row"]
    assert ev["checks"]["explainer_unchanged_locked"]
    assert ev["checks"]["lock_test_subjects_expected"]
    # git_clean depends on the current repo state (clean after commits).
    assert "git_clean" in ev["checks"]
    assert ev["all_ok"] == bool(ev["checks"]["git_clean"])


def test_guards_fail_on_unauthorized_or_mismatched_state(tmp_path):
    proto, lock, burn, log = _make_guard_fixture(tmp_path, authorized=False)
    ev = rp.verify_test_guards(proto, lock, burn, log)
    assert ev["checks"]["burn_manifest_authorized"] is False
    assert "burn_manifest_authorized" in ev["errors"]

    proto, lock, burn, log = _make_guard_fixture(tmp_path, lock_sha_ok=False)
    ev = rp.verify_test_guards(proto, lock, burn, log)
    assert ev["checks"]["lock_manifest_shas_match"] is False
    assert ev["checks"]["protocol_sha_matches_lock"] is False

    proto, lock, burn, log = _make_guard_fixture(tmp_path, burn_row_present=True)
    ev = rp.verify_test_guards(proto, lock, burn, log)
    assert ev["checks"]["burn_log_lacks_uci287_row"] is False

    proto, lock, burn, log = _make_guard_fixture(tmp_path, frozen=False)
    ev = rp.verify_test_guards(proto, lock, burn, log)
    assert ev["checks"]["protocol_frozen_marker"] is False

    proto, lock, burn, log = _make_guard_fixture(tmp_path, explainer_sha_ok=False)
    ev = rp.verify_test_guards(proto, lock, burn, log)
    assert ev["checks"]["explainer_unchanged_locked"] is False


def test_append_burn_row_once_and_duplicate_refused(tmp_path):
    log = tmp_path / "burned_tests.md"
    log.write_text("existing row", encoding="utf-8")  # no trailing newline
    rp._append_burn_row(log, rp.BURN_ROW)
    text = log.read_text(encoding="utf-8")
    assert text.count(rp.BURN_TOKEN) == 1
    assert text.endswith(rp.BURN_ROW + "\n")
    with pytest.raises(rp.ProtocolGuardError):
        rp._append_burn_row(log, rp.BURN_ROW)


def test_test_mode_refuses_when_guards_fail_and_does_not_read_or_burn(
        tmp_path, monkeypatch):
    proto, lock, burn, log = _make_guard_fixture(tmp_path, authorized=False)
    before = log.read_text(encoding="utf-8")
    called = {"load": False}

    def _forbidden(*a, **k):
        called["load"] = True
        raise AssertionError("TEST loader must not be called when guards fail")

    monkeypatch.setattr(rp, "_load_test_subjects_once", _forbidden)
    args = types.SimpleNamespace(
        zip=str(tmp_path / "nonexistent.zip"),
        cache=str(tmp_path / "cache"),
        out_dir=str(tmp_path),
        workers=1,
        protocol=str(proto),
        lock_manifest=str(lock),
        burn_manifest=str(burn),
        burn_log=str(log),
    )
    with pytest.raises(rp.ProtocolGuardError):
        rp.run_test(args)
    assert called["load"] is False
    assert log.read_text(encoding="utf-8") == before
    assert not (tmp_path / "test_report.json").exists()


def test_test_loader_rejects_unexpected_stems_before_zip(tmp_path):
    with pytest.raises(rp.ProtocolGuardError):
        rp._load_test_subjects_once(
            tmp_path / "nonexistent.zip", {"1", "2", "3"}
        )


def test_real_protocol_contains_frozen_marker_and_no_uci287_burn_row():
    proto = ART / "protocol.md"
    assert proto.exists()
    assert "FROZEN" in proto.read_text(encoding="utf-8").upper()
    real_log = HERE / "artifacts" / "burned_tests.md"
    assert real_log.exists()
    burn_text = real_log.read_text(encoding="utf-8")
    report = ART / "test_report.json"
    if report.exists():
        # Post-TEST state: exactly one UCI 287 burn row and a burned report.
        assert burn_text.count(rp.BURN_TOKEN) == 1
    else:
        assert rp.BURN_TOKEN not in burn_text
