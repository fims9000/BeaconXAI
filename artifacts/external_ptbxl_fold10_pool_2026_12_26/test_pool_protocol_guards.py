from pathlib import Path
import json, hashlib
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
def _sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def test_protocol_and_manifests():
    p=HERE/"protocol.md"; t=p.read_text()
    assert "FROZEN" in t.upper()
    lock=json.loads((HERE/"LOCK_MANIFEST.json").read_text())
    assert lock["protocol_sha256"] == _sha(p)
    assert lock["runner_sha256"] == _sha(HERE/"run_protocol.py")
    assert lock["wrapper_sha256"] == _sha(HERE/"pool_transport_wrapper.py")
    assert lock["policy_sha256"] == _sha(HERE/"policy_fold9.json")
    burn=json.loads((HERE/"BURN_MANIFEST.json").read_text())
    assert burn["protocol_sha256"] == _sha(p)
    assert burn["test_burn_authorized"] is True
    assert Path(lock["model_pkl_path"]).is_file()
    assert _sha(lock["model_pkl_path"]) == lock["model_pkl_sha256"]
def test_fold10_not_yet_burned_or_report_absent_before_test():
    # This test documents pre-TEST state only while test_report is absent.
    rep = HERE/"test_report.json"
    burn = (ROOT/"artifacts"/"burned_tests.md").read_text()
    if not rep.exists():
        assert "| PTB-XL |" not in burn
    else:
        assert burn.count("| PTB-XL |") == 1
