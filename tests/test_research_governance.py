import hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def test_research_roles_state_files_and_config_lock():
    for rel in [
        ".research/ROLES.md", ".research/STATE.md", ".research/CLAIMS.md",
        ".research/SOURCES.md", ".research/reviews/README.md",
    ]:
        assert (ROOT / rel).is_file(), rel
    lock = json.loads((ROOT / ".research/config_locked.json").read_text())
    assert lock["protocol"] == "research_config_lock_v1"
    assert len(lock["files"]) >= 25
    for entry in lock["files"]:
        p = ROOT / entry["path"]
        assert p.is_file(), entry["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == entry["sha256"]
    sha_line = (ROOT / ".research/config_locked.sha256").read_text().strip().split()
    assert sha_line[1] == ".research/config_locked.json"
    assert hashlib.sha256((ROOT / ".research/config_locked.json").read_bytes()).hexdigest() == sha_line[0]
    # reviews mirrored in .research/reviews
    assert (ROOT / ".research/reviews/review_flood3_positive_2026_12_22.md").is_file()
    assert (ROOT / ".research/reviews/review_mtw_positive_2026_12_22.md").is_file()
