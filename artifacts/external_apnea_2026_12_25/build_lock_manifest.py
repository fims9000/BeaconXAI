#!/usr/bin/env python3
"""Build the TRAIN-only LOCK_MANIFEST.json draft for the Apnea-ECG protocol.

Hashes code, protocol draft, TRAIN dataset/split/meta, policy artifact,
preflight result/report, reference model/adapter sources, and the 60 raw TRAIN
files.  Does not read or reference TEST/hidden data files.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from apnea_common import (  # noqa: E402
    CACHE_DIR,
    FIT_RECORDS,
    DONOR_RECORDS,
    HIDDEN_RECORDS,
    POLICY_VA_CAP_PER_CLASS,
    POLICY_VA_SAMPLE_SEED_BASE,
    PROTOCOL_PATH,
    TEST_RECORDS,
    TRAIN_RECORDS,
    VAL_RECORDS,
    sha256_file,
    split_config_dict,
    split_config_hash,
)


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def main() -> None:
    protocol = PROTOCOL_PATH
    explainer = ROOT / "beaconxai" / "explainer.py"
    runner = HERE / "run_apnea_protocol.py"
    code_files = {
        "artifacts/external_apnea_2026_12_25/apnea_common.py":
            HERE / "apnea_common.py",
        "artifacts/external_apnea_2026_12_25/download_apnea.py":
            HERE / "download_apnea.py",
        "artifacts/external_apnea_2026_12_25/extract_apnea.py":
            HERE / "extract_apnea.py",
        "artifacts/external_apnea_2026_12_25/run_apnea_protocol.py": runner,
        "artifacts/external_apnea_2026_12_25/test_apnea_guard_extract.py":
            HERE / "test_apnea_guard_extract.py",
        "artifacts/external_apnea_2026_12_25/build_lock_manifest.py":
            HERE / "build_lock_manifest.py",
        "tests/test_beacon_pre_edit_saliency.py":
            ROOT / "tests" / "test_beacon_pre_edit_saliency.py",
    }
    cache_manifest_path = CACHE_DIR / "apnea_train_files_manifest.json"
    cache_manifest = json.loads(cache_manifest_path.read_text())
    raw_files = cache_manifest["files"]
    if len(raw_files) != 60:
        raise RuntimeError(f"expected 60 raw TRAIN files, got {len(raw_files)}")
    raw_rids = {e["record"] for e in raw_files}
    if raw_rids != set(TRAIN_RECORDS):
        raise RuntimeError("raw file manifest record list mismatch")
    policy_path = HERE / "policy_artifact.json"
    policy = json.loads(policy_path.read_text())
    preflight_path = HERE / "train_preflight_result.json"
    preflight = json.loads(preflight_path.read_text())
    report_path = HERE / "TRAIN_PREFLIGHT_REPORT.md"
    import wfdb
    import numpy
    import scipy
    import sklearn

    manifest = {
        "status": "TRAIN_ONLY_LOCK_DRAFT_PENDING_PROTOCOL_FREEZE_AND_COMMIT",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": _rel(protocol),
        "protocol_status": "DRAFT",
        "protocol_sha256": sha256_file(protocol),
        "official_test_arrays_read": False,
        "hidden_records_read": False,
        "explainer_path": _rel(explainer),
        "explainer_sha256": sha256_file(explainer),
        "runner_path": _rel(runner),
        "runner_sha256": sha256_file(runner),
        "code_sha256": {
            rel: sha256_file(path) for rel, path in code_files.items()
        },
        "protocol_test_sha256": sha256_file(
            ROOT / "tests" / "test_beacon_pre_edit_saliency.py"
        ),
        "wfdb_version": getattr(wfdb, "__version__", None),
        "python_version": platform.python_version(),
        "package_versions": {
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "dataset_npz_path": _rel(HERE / "apnea_train_dataset.npz"),
        "dataset_npz_sha256": sha256_file(
            HERE / "apnea_train_dataset.npz"
        ),
        "split_json_path": _rel(HERE / "apnea_train_split.json"),
        "split_json_sha256": sha256_file(HERE / "apnea_train_split.json"),
        "dataset_meta_path": _rel(HERE / "apnea_train_dataset_meta.json"),
        "dataset_meta_sha256": sha256_file(
            HERE / "apnea_train_dataset_meta.json"
        ),
        "split_config_hash": split_config_hash(),
        "config": split_config_dict(),
        "train_records": list(TRAIN_RECORDS),
        "test_records_blocked": list(TEST_RECORDS),
        "hidden_records_blocked": list(HIDDEN_RECORDS),
        "record_roles": {
            "fit_records": list(FIT_RECORDS),
            "donor_records": list(DONOR_RECORDS),
            "val_records": list(VAL_RECORDS),
        },
        "policy_va_cap_per_class": POLICY_VA_CAP_PER_CLASS,
        "policy_va_sample_seed_base": POLICY_VA_SAMPLE_SEED_BASE,
        "train_files_manifest_path": str(cache_manifest_path),
        "train_files_manifest_sha256": sha256_file(cache_manifest_path),
        "train_files": raw_files,
        "test_raw_file_sha256_status": (
            "NOT_READ_TRAIN_ONLY: TEST raw files cannot be hashed before TEST "
            "open under R2/R3; fixed TEST list and guards are locked; hash at "
            "TEST open before scoring"
        ),
        "policy_artifact_path": _rel(policy_path),
        "policy_artifact_sha256": sha256_file(policy_path),
        "policy_mode": policy.get("mode"),
        "policy_n_finite_rows": policy.get("n_finite_rows"),
        "policy_n_positives": policy.get("n_positives"),
        "policy_n_negatives": policy.get("n_negatives"),
        "policy_fit_result_path": _rel(HERE / "policy_fit_result.json"),
        "policy_fit_result_sha256": sha256_file(
            HERE / "policy_fit_result.json"
        ),
        "preflight_result_path": _rel(preflight_path),
        "preflight_result_sha256": sha256_file(preflight_path),
        "preflight_summary": {
            "status": preflight.get("status"),
            "fit_accuracy": preflight.get("fit_accuracy"),
            "donor_accuracy": preflight.get("donor_accuracy"),
            "val_accuracy": preflight.get("val_accuracy"),
            "issued": preflight.get("issued"),
            "L3plus": preflight.get("L3plus"),
            "L4plus": preflight.get("L4plus"),
            "L5plus": preflight.get("L5plus"),
            "seconds": preflight.get("seconds"),
        },
        "train_preflight_report_path": _rel(report_path),
        "train_preflight_report_sha256": sha256_file(report_path),
        "reference_model_source_path":
            "artifacts/next_clean_candidate_2026_12_19/run_dev.py",
        "reference_model_source_sha256": sha256_file(
            ROOT / "artifacts" / "next_clean_candidate_2026_12_19" /
            "run_dev.py"
        ),
        "adapter_source_path": "beaconxai/adapters.py",
        "adapter_source_sha256": sha256_file(
            ROOT / "beaconxai" / "adapters.py"
        ),
        "burn_log_row_precommitted": (
            "| Apnea-ECG | 2026-12-25 | One-shot external TEST opened under "
            "frozen protocol + authorized BURN_MANIFEST (run in progress; do "
            "not reuse for tuning) | PROTOCOL_DRAFT.md | test_report.json | "
            "**BURNED** — TEST opened |"
        ),
        "burn_log_modified": False,
        "test_mode_guarded": True,
        "test_files_note": (
            "TEST files were never downloaded; test mode is guarded by "
            "protocol-frozen status, lock manifest SHAs, authorized burn "
            "manifest, clean git tree, burn-log precondition, policy SHA."
        ),
    }
    out = HERE / "LOCK_MANIFEST.json"
    out.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({
        "written": str(out),
        "sha256": sha256_file(out),
        "protocol_sha256": manifest["protocol_sha256"],
        "explainer_sha256": manifest["explainer_sha256"],
        "policy_artifact_sha256": manifest["policy_artifact_sha256"],
        "n_train_files_locked": len(raw_files),
    }, indent=2))


if __name__ == "__main__":
    main()
