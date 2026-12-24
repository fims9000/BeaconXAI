"""Guard tests for CinC 2017 FROZEN-candidate protocol / TEST lock (pre-TEST).

No TEST signal is read and test mode is never executed here.
"""
from pathlib import Path
import hashlib
import json
import sys

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import cinc_io as cio  # noqa: E402
import run_protocol as rpro  # noqa: E402


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_frozen_protocol_and_manifests_hashes():
    text = (HERE / "protocol.md").read_text(encoding="utf-8")
    assert "FROZEN" in text.upper()
    assert "amendment a1" in text.lower()
    lock = json.loads((HERE / "LOCK_MANIFEST.json").read_text())
    assert lock["status"] == "FROZEN_LOCKED_PENDING_COMMIT_AND_BURN"
    assert lock["protocol_sha256"] == _sha(HERE / "protocol.md")
    assert lock["runner_sha256"] == _sha(HERE / "run_protocol.py")
    assert lock["wrapper_sha256"] == _sha(HERE / "pool_transport_wrapper.py")
    assert lock["explainer_sha256"] == _sha(ROOT / "beaconxai" / "explainer.py")
    assert lock["policy_sha256"] == _sha(HERE / "policy_cinc2017_val.json")
    assert lock["gate_thresholds"] == rpro.GATE_THRESHOLDS
    assert lock["gate_thresholds_sha256"] == rpro.thresholds_sha256()
    assert lock["model_pkl_sha256"] == _sha(lock["model_pkl_path"])
    assert lock["donor_npz_sha256"] == _sha(lock["donor_npz_path"])
    assert lock["model"] == "extra_trees_current12"
    assert lock["gate_version"] == "pooled_transport_m8_k4_v2"
    assert lock["test_cap_per_class"] == 100
    assert lock["test_seed_base"] == 2026122604


def test_burn_manifest_authorized_and_protocol_sha_matches():
    burn = json.loads((HERE / "BURN_MANIFEST.json").read_text())
    assert burn["test_burn_authorized"] is True
    assert burn["single_shot"] is True
    assert burn["not_executed"] is True
    assert burn["official_test_arrays_read"] is False
    assert burn["dataset"] == "CinC 2017"
    assert burn["protocol_sha256"] == _sha(HERE / "protocol.md")
    assert burn["burn_log_dataset_marker"] == "| CinC 2017 |"


def test_policy_artifact_fixed_rule_and_val_numbers():
    pol = json.loads((HERE / "policy_cinc2017_val.json").read_text())
    r = pol["policy"]
    assert r["type"] == "fixed_margin_top1_top2_before_desc_among_issued"
    assert r["score_unissued"] == "-inf"
    assert r["k_fraction"] == 0.25
    assert r["top_up"] is False
    assert r["fitted_parameters"] is False
    assert r["coefficients"] is None
    v = pol["val_descriptive"]
    assert v["n"] == 200
    assert v["issued"] == 160
    assert v["L3plus_pool"] == 96
    assert v["transport_among_issued"] == 117
    assert v["specificity_among_issued"] == 136
    assert v["val_accuracy_descriptive_only"] == pytest.approx(0.595)
    assert (v["K"], v["selected_issued"], v["selected_hits_L3plus"]) == (
        50, 50, 35)
    assert v["precision_hits_over_K"] == pytest.approx(0.70)
    assert v["coverage_issued_over_n"] == pytest.approx(0.25)
    assert pol["source_preflight_report_sha256"] == _sha(
        HERE / "report.json")


def test_test_split_still_unread_and_unburned():
    burn_log = (ROOT / "artifacts" / "burned_tests.md").read_text()
    report = HERE / "test_report.json"
    if report.exists():
        # Post-TEST state: one-shot burned exactly once.
        assert burn_log.count("| CinC 2017 |") == 1
        return
    assert "| CinC 2017 |" not in burn_log
    assert not (HERE / "aborted_report.json").exists()
    cache = Path("/tmp/opencode/cinc2017")
    assert not (cache / "records_test").exists()
    assert not (cache / "test_manifest.json").exists()
    man = json.loads((HERE / "preflight_manifest.json").read_text())
    for f in man["files"]:
        assert cio.arm_of(f["record_id"]) in ("fit", "donor", "val")
    assert man["n_records"] == 3430 + 724 + 573


def test_pre_test_state_validation_passes_with_fixture(tmp_path):
    proto = tmp_path / "protocol.md"
    proto.write_text("# FROZEN candidate\n", encoding="utf-8")
    runner = tmp_path / "runner.py"; runner.write_text("x=1\n")
    wrapper = tmp_path / "wrapper.py"; wrapper.write_text("x=2\n")
    explainer = tmp_path / "explainer.py"; explainer.write_text("x=3\n")
    cinc_io = tmp_path / "cinc_io.py"; cinc_io.write_text("x=4\n")
    pre_runner = tmp_path / "pre_runner.py"; pre_runner.write_text("x=5\n")
    model = tmp_path / "m.pkl"; model.write_bytes(b"model")
    donor = tmp_path / "d.npz"; donor.write_bytes(b"donor")
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"policy": {
        "type": "fixed_margin_top1_top2_before_desc_among_issued",
        "score_unissued": "-inf", "k_fraction": 0.25,
        "top_up": False, "fitted_parameters": False,
    }}), encoding="utf-8")
    lock = tmp_path / "LOCK.json"
    lock.write_text(json.dumps({
        "protocol_sha256": _sha(proto), "runner_sha256": _sha(runner),
        "wrapper_sha256": _sha(wrapper),
        "explainer_sha256": _sha(explainer), "policy_sha256": _sha(policy),
        "cinc_io_sha256": _sha(HERE / "cinc_io.py"),
        "preflight_runner_sha256": _sha(HERE / "run_preflight.py"),
        "gate_thresholds_sha256": rpro.thresholds_sha256(),
        "gate_thresholds": rpro.GATE_THRESHOLDS,
        "model_pkl_sha256": _sha(model), "model_pkl_path": str(model),
        "donor_npz_sha256": _sha(donor), "donor_npz_path": str(donor),
    }), encoding="utf-8")
    burn = tmp_path / "BURN.json"
    burn.write_text(json.dumps({
        "dataset": "CinC 2017", "test_burn_authorized": True,
        "protocol_sha256": _sha(proto),
    }), encoding="utf-8")
    blog = tmp_path / "burned_tests.md"
    blog.write_text("| Other | 2026-12-25 | row |\n", encoding="utf-8")
    rep = tmp_path / "test_report.json"
    kw = dict(
        protocol_path=proto, lock_path=lock, burn_manifest_path=burn,
        burn_log_path=blog, runner_path=runner, wrapper_path=wrapper,
        explainer_path=explainer, policy_path=policy, model_pkl=model,
        donor_npz=donor, test_report_path=rep, check_git=False,
    )
    out = rpro.validate_pre_test_state(**kw)
    assert out["protocol_sha256"] == _sha(proto)
    # test_report exists -> no retry
    rep.write_text("{}")
    with pytest.raises(RuntimeError, match="no retry"):
        rpro.validate_pre_test_state(**kw)
    rep.unlink()
    # FROZEN missing -> abort
    proto.write_text("# draft only\n")
    with pytest.raises(RuntimeError, match="not FROZEN"):
        rpro.validate_pre_test_state(**kw)
    proto.write_text("# FROZEN candidate\n")
    # burn log token present -> abort
    blog.write_text("| CinC 2017 | old row |\n")
    with pytest.raises(RuntimeError, match="already burned"):
        rpro.validate_pre_test_state(**kw)
    blog.write_text("| Other | row |\n")
    # unauthorized burn -> abort
    burn.write_text(json.dumps({
        "dataset": "CinC 2017", "test_burn_authorized": False,
        "protocol_sha256": _sha(proto),
    }))
    with pytest.raises(RuntimeError, match="not authorized"):
        rpro.validate_pre_test_state(**kw)


def test_burn_row_exact_and_append(tmp_path):
    expected = (
        "| CinC 2017 | 2026-12-25 | One-shot external TEST opened under "
        "frozen protocol + authorized BURN_MANIFEST (run in progress; do not "
        "reuse for tuning) | protocol.md | test_report.json | **BURNED** — "
        "TEST opened |\n"
    )
    assert rpro.BURN_ROW == expected
    p = tmp_path / "burned_tests.md"
    p.write_text("header\n")
    rpro.append_burn(p)
    assert p.read_text().endswith(expected)
    with pytest.raises(RuntimeError, match="already burned"):
        rpro.check_burn_log_lacks_token(p)


def test_record_cluster_bootstrap_is_deterministic():
    results = []
    for i in range(20):
        results.append({
            "case_index": i, "record_id": f"R{i // 5:02d}",
            "issued": i % 3 != 0, "margin_before": 0.1 * i,
            "L3plus_pool": i % 2 == 0,
        })
    a = rpro.record_cluster_bootstrap(results, B=50)
    b = rpro.record_cluster_bootstrap(results, B=50)
    assert a == b
    assert a["clusters_distinct_records"] == 4
    assert len(a["L3plus_rate_ci95"]) == 2
    assert 0.0 <= a["bootstrap_prob_criterion1_rate_ge_0.30"] <= 1.0
