"""Guard tests for CinC 2017 TRAIN-only preflight (no TEST signal access)."""
from pathlib import Path
import hashlib
import json
import sys

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] if False else HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import cinc_io as cio  # noqa: E402
import run_preflight as rp  # noqa: E402


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_split_matches_protocol_counts_and_fingerprints():
    ref = Path("/tmp/opencode/cinc2017/REFERENCE-v3.csv")
    if not ref.exists():
        pytest.skip("cache REFERENCE-v3.csv absent")
    rows = cio.verify_reference(ref)
    arms, counts = cio.split_targets(rows)
    assert counts["fit"]["eligible"] == 3430
    assert counts["donor"]["eligible"] == 724
    assert counts["val"]["eligible"] == 573
    assert counts["TEST"]["eligible"] == 1107
    # eligible N/A fingerprints (protocol section 2.2 prefixes)
    fps = cio.split_fingerprints(arms)
    assert fps["fit"].startswith("d269e7ce") and fps["fit"].endswith("9456")
    assert fps["donor"].startswith("4ea74833") and fps["donor"].endswith("36b8")
    assert fps["val"].startswith("823f5fac") and fps["val"].endswith("d45")
    assert fps["TEST"].startswith("24495f17") and fps["TEST"].endswith("c309")
    # full-record-id fingerprints (all labels)
    by_arm = {k: [] for k in ("fit", "donor", "val", "TEST")}
    for rec, _ in rows:
        by_arm[cio.arm_of(rec)].append(rec)
    full = {k: hashlib.sha256("\n".join(sorted(v)).encode()).hexdigest()
            for k, v in by_arm.items()}
    assert full["fit"].startswith("d13a5cc1") and full["fit"].endswith("48b2")
    assert full["donor"].startswith("4e9211f5") and full["donor"].endswith("f945")
    assert full["val"].startswith("176fdbf6") and full["val"].endswith("b3c8")
    assert full["TEST"].startswith("d09b7f66") and full["TEST"].endswith("0f62")
    # record-disjoint
    sets = {k: set(v) for k, v in by_arm.items()}
    for a in sets:
        for b in sets:
            if a < b:
                assert not (sets[a] & sets[b])


def test_guard_rejects_test_records():
    # A00004 hashes into TEST (split 80-99); A00001 is fit.
    assert cio.record_hash("A00004") >= 80
    assert cio.arm_of("A00004") == "TEST"
    with pytest.raises(cio.TestGuardError):
        cio.guard_not_test("A00004", {"A00001"}, mode="TRAIN_VALIDATION")
    with pytest.raises(cio.TestGuardError):
        cio.guard_not_test("A00004", mode="TRAIN_VALIDATION")
    assert cio.guard_not_test("A00001", {"A00001"}) == "fit"


def test_manifest_contains_no_test_records():
    mp = HERE / "preflight_manifest.json"
    if not mp.exists():
        pytest.skip("preflight manifest not generated yet")
    man = json.loads(mp.read_text())
    assert man["n_files"] == 2 * man["n_records"]
    for f in man["files"]:
        assert cio.record_hash(f["record_id"]) < 80
        assert cio.arm_of(f["record_id"]) in ("fit", "donor", "val")
    assert man["arms"]["fit"]["records"] == 3430
    assert man["arms"]["donor"]["records"] == 724
    assert man["arms"]["val"]["records"] == 573


def test_policy_unissued_is_neg_inf_and_ranks_below_issued_zero():
    res = [
        {"case_index": 0, "issued": True, "margin_before": 0.0,
         "L3plus_pool": False},
        {"case_index": 1, "issued": False, "margin_before": 0.99,
         "L3plus_pool": False},
    ]
    scores, order = rp.policy_scores(res)
    assert scores[1] == float("-inf")
    assert order[0] == 0  # issued 0.0 ranks above unissued 0.99
    assert order[1] == 1


def test_policy_ties_by_case_index_and_desc_margin():
    res = [
        {"case_index": 2, "issued": True, "margin_before": 0.5,
         "L3plus_pool": False},
        {"case_index": 0, "issued": True, "margin_before": 0.5,
         "L3plus_pool": False},
        {"case_index": 1, "issued": True, "margin_before": 0.9,
         "L3plus_pool": False},
    ]
    _, order = rp.policy_scores(res)
    assert order == [2, 1, 0]  # case_index 1 (0.9), then 0, 2 (tie 0.5)


def test_less_than_K_issued_forces_criterion2_fail_even_at_0p8_precision():
    # n=20, K=5; 4 issued L3 + 16 unissued with high margin.
    res = []
    for i in range(20):
        issued = i < 4
        res.append({
            "case_index": i,
            "issued": issued,
            "margin_before": 0.2 if issued else 0.99,
            "L3plus_pool": issued,
        })
    pol = rp.evaluate_fixed_policy(res)
    assert pol["K"] == 5
    assert pol["selected_issued"] == 4
    assert pol["all_K_issued"] is False
    assert pol["selected_hits_L3plus"] == 4
    assert pol["precision_hits_over_K"] == pytest.approx(0.8)
    assert pol["criterion2_descriptive_pass_ge0.80"] is False


def test_wrapper_sha_matches_protocol():
    expected = ("adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb"
                "6633e321f61")
    assert _sha(HERE / "pool_transport_wrapper.py") == expected
