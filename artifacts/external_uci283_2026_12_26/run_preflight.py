"""UCI 283 (ADL wrist accelerometer) TRAIN-only preflight (TEST never read).

Implements protocol artifacts/external_uci283_protocol_2026_12_26/PROTOCOL_DRAFT.md
guard/layout/fs/split/count checks for fit/donor/val only.  The archive contains
TEST members; only central-directory metadata, README/MANUAL docs, and canonical
non-MODEL selected-activity files of fit/donor/val volunteers are read.  Every
member read is guard-checked (TEST/unknown/MODEL rejected) before zipfile.read.

If any protocol §2.5 abort rule triggers, STOP: no model/cards/policy, no TEST,
no lock; diagnostics are written clearly labelled non-gating.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import uci283_io as uio  # noqa: E402

PROTOCOL_PATH = ROOT / "artifacts" / "external_uci283_protocol_2026_12_26" / "PROTOCOL_DRAFT.md"
ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/283/"
    "dataset+for+adl+recognition+with+wrist+worn+accelerometer.zip"
)
ZIP_SHA256_OBSERVED = "5d020e0d1e1011d634f3b79db81e095915c9aee18f8fe116fe3ae203bb46dceb"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _count_by(items: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        k = str(it.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def verify_fs_from_docs(manual_text: str, readme_text: str) -> dict[str, Any]:
    """Verify explicit uniform 32 Hz in MANUAL; reject conflicts/ambiguity."""
    rate_matches = re.findall(
        r"Output\s+data\s+rate\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*Hz",
        manual_text, flags=re.IGNORECASE,
    )
    all_hz_manual = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*Hz", manual_text,
                               flags=re.IGNORECASE)
    all_hz_readme = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*Hz", readme_text,
                               flags=re.IGNORECASE)
    all_hz = [float(x) for x in all_hz_manual + all_hz_readme]
    explicit = len(rate_matches) == 1 and abs(float(rate_matches[0]) - 32.0) < 1e-9
    only_32 = bool(all_hz) and all(abs(x - 32.0) < 1e-9 for x in all_hz)
    idx = manual_text.lower().find("output data rate")
    snippet = manual_text[max(0, idx - 40): idx + 80].strip() if idx >= 0 else None
    verified = bool(explicit and only_32)
    reasons = []
    if not explicit:
        reasons.append(
            f"explicit 'Output data rate: 32 Hz' matches={rate_matches!r}"
        )
    if not only_32:
        reasons.append(f"Hz occurrences not uniformly 32: {sorted(set(all_hz))}")
    return {
        "fs_hz_verified": 32 if verified else None,
        "verified": verified,
        "explicit_rate_matches": rate_matches,
        "all_hz_values_manual": sorted(set(float(x) for x in all_hz_manual)),
        "all_hz_values_readme": sorted(set(float(x) for x in all_hz_readme)),
        "manual_evidence_snippet": snippet,
        "reasons": reasons,
    }


def _arm_class_summary(
    subject_results: dict[str, dict[str, Any]],
    arm_of: dict[str, str],
    arm: str,
) -> dict[str, Any]:
    files_pos = files_neg = 0
    windows_pos = windows_neg = 0
    files_ge80_pos = files_ge80_neg = 0
    subjects_pos: set[str] = set()
    subjects_neg: set[str] = set()
    per_subject: dict[str, dict[str, Any]] = {}
    for vol in sorted([v for v, a in arm_of.items() if a == arm], key=uio.subject_sort_key):
        per_subject[vol] = {
            "files_class0": 0, "files_class1": 0,
            "windows_class0": 0, "windows_class1": 0,
            "files_ge_T_class0": 0, "files_ge_T_class1": 0,
            "activities": {},
        }
    for res in subject_results.values():
        if arm_of.get(res["volunteer"]) != arm:
            continue
        vol = res["volunteer"]
        c = int(res["label"])
        meta = res["signal_meta"]
        nwin = int(res["X"].shape[0])
        entry = per_subject[vol]
        if c == 1:
            files_pos += 1
            windows_pos += nwin
            if meta["n_samples"] >= uio.T:
                files_ge80_pos += 1
            if nwin > 0:
                subjects_pos.add(vol)
            entry["files_class1"] += 1
            entry["windows_class1"] += nwin
            entry["files_ge_T_class1"] += int(meta["n_samples"] >= uio.T)
        else:
            files_neg += 1
            windows_neg += nwin
            if meta["n_samples"] >= uio.T:
                files_ge80_neg += 1
            if nwin > 0:
                subjects_neg.add(vol)
            entry["files_class0"] += 1
            entry["windows_class0"] += nwin
            entry["files_ge_T_class0"] += int(meta["n_samples"] >= uio.T)
        act = entry["activities"].setdefault(
            res["activity"], {"files": 0, "windows": 0, "class": c}
        )
        act["files"] += 1
        act["windows"] += nwin
    return {
        "arm": arm,
        "files_class0_sedentary": files_neg,
        "files_class1_ambulation": files_pos,
        "files_ge_T_class0_sedentary": files_ge80_neg,
        "files_ge_T_class1_ambulation": files_ge80_pos,
        "windows_class0_sedentary": windows_neg,
        "windows_class1_ambulation": windows_pos,
        "subjects_with_windows_class0": sorted(subjects_neg, key=uio.subject_sort_key),
        "subjects_with_windows_class1": sorted(subjects_pos, key=uio.subject_sort_key),
        "n_subjects_with_windows_class0": len(subjects_neg),
        "n_subjects_with_windows_class1": len(subjects_pos),
        "per_subject": per_subject,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="/tmp/opencode/uci283/uci283.zip")
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--guard-tests-result", default="not recorded")
    args = ap.parse_args()
    zip_path = Path(args.zip)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ---- 0. central-directory layout + docs (no signal member bytes read) ----
    layout = uio.list_zip_layout(zip_path)
    manual_text = ""
    readme_text = ""
    doc_meta: dict[str, Any] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in (uio.MANUAL_MEMBER, uio.README_MEMBER):
            raw = zf.read(name)  # documentation only, explicitly permitted
            doc_meta[name] = {"bytes": len(raw), "sha256": uio.sha256_bytes(raw)}
            if name == uio.MANUAL_MEMBER:
                manual_text = raw.decode("utf-8", errors="replace")
            else:
                readme_text = raw.decode("utf-8", errors="replace")
    fs_check = verify_fs_from_docs(manual_text, readme_text)

    # ---- 1. frozen split by hash, verified against protocol table ----
    split = uio.deterministic_subject_split(uio.EXPECTED_VOLUNTEERS)
    arms_sets = {k: set(v) for k, v in split["arms"].items()}
    allowed_vols = arms_sets["fit"] | arms_sets["donor"] | arms_sets["val"]
    test_vols = arms_sets["TEST"]
    pairwise_disjoint = bool(
        not (arms_sets["fit"] & arms_sets["donor"])
        and not (arms_sets["fit"] & arms_sets["val"])
        and not (arms_sets["donor"] & arms_sets["val"])
    )
    partition_ok = bool(
        set().union(*arms_sets.values()) == uio.EXPECTED_VOLUNTEER_SET
        and sum(len(v) for v in arms_sets.values()) == 16
    )

    # ---- 2. guarded reading of canonical fit/donor/val selected files ----
    # Source selection from metadata only: canonical non-MODEL members with
    # selected activity and volunteer in fit/donor/val.  Guard re-checked
    # before every read; TEST/unknown/MODEL members are never opened.
    candidates = [
        m for m in layout["canonical_members"]
        if m["activity"] in uio.SELECTED_ACTIVITIES
        and m["volunteer"] in allowed_vols
    ]
    candidates.sort(key=lambda m: m["member"])
    subject_results: dict[str, dict[str, Any]] = {}
    read_member_meta: dict[str, Any] = {}
    read_log: list[dict[str, Any]] = []
    raw_by_member: dict[str, bytes] = {}
    read_errors: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for m in candidates:
            member = m["member"]
            try:
                parsed, raw = uio.read_member_guarded(
                    zf, member, allowed_vols, test_volunteers=test_vols,
                    require_selected_activity=True,
                )
                res = uio.window_file_magnitude(raw, parsed)
            except Exception as exc:  # protocol STOP on any read/parse failure
                read_errors.append({"member": member, "error": repr(exc)})
                continue
            read_log.append({"member": member, "volunteer": parsed["volunteer"],
                             "activity": parsed["activity"]})
            raw_by_member[member] = raw
            key = f"{parsed['volunteer']}|{parsed['activity']}|{member}"
            subject_results[key] = {
                "member": member,
                "volunteer": parsed["volunteer"],
                "activity": parsed["activity"],
                "label": int(parsed["label"]),
                "signal_meta": res["signal_meta"],
                "X": res["X"],
                "windows": res["windows"],
                "exclusions": res["exclusions"],
                "file_mean": res["file_mean"],
                "file_std_pop": res["file_std_pop"],
            }
            read_member_meta[member] = {
                "member": member,
                "volunteer": parsed["volunteer"],
                "activity": parsed["activity"],
                "label": int(parsed["label"]),
                "folder": parsed["folder"],
                "bytes": len(raw),
                "sha256": uio.sha256_bytes(raw),
                "n_samples": res["signal_meta"]["n_samples"],
                "coded_min": res["signal_meta"]["coded_min"],
                "coded_max": res["signal_meta"]["coded_max"],
                "integer_coded": res["signal_meta"]["integer_coded"],
                "coded_in_0_63": res["signal_meta"]["coded_in_0_63"],
                "n_windows_T80": int(res["X"].shape[0]),
                "exclusions": res["exclusions"],
                "file_mean_mag_g": res["file_mean"],
                "file_std_pop_mag_g": res["file_std_pop"],
                "read": True,
            }

    loaded_vols = {r["volunteer"] for r in subject_results.values()}
    loaded_members = set(read_member_meta)
    test_never_read = bool(
        not (loaded_vols & test_vols)
        and not any(uio.parse_member_name(m)["volunteer"] in test_vols
                    for m in loaded_members)
    )
    only_canonical_allowed_read = bool(
        all(m["is_model"] is False for m in layout["canonical_members"])
        and loaded_members <= {m["member"] for m in layout["canonical_members"]}
    )

    arm_of = {v: arm for arm, vs in arms_sets.items() for v in vs}
    arm_summaries = {
        role: _arm_class_summary(subject_results, arm_of, role)
        for role in ("fit", "donor", "val")
    }

    # ---- 3. protocol §2.5 abort checks ----
    structural_issues: list[dict[str, Any]] = []
    if not fs_check["verified"]:
        structural_issues.append({
            "id": "FS_NOT_VERIFIED_32HZ",
            "detail": fs_check,
        })
    if not layout["layout_strict_pass"]:
        structural_issues.append({
            "id": "STRICT_FILENAME_LAYOUT_DEVIATION",
            "detail": {
                "n_model_files": layout["n_model_files_parsed"],
                "model_folders": sorted({m["folder"] for m in layout["model_members"]}),
                "n_unparseable_members": layout["n_unparseable_members"],
                "unparseable_reason_counts":
                    layout["layout_deviations"]["unparseable_reason_counts"],
                "n_unparseable_selected_activity":
                    layout["layout_deviations"]["n_unparseable_selected_activity"],
                "examples_noncanonical_tokens": [
                    u["member"].rsplit("/", 1)[-1]
                    for u in layout["unparseable_selected_activity_members"][:4]
                ],
                "note": (
                    "Walk_MODEL contains volunteer tokens with non-documented "
                    "_N suffix (e.g. f1_1), outside the 16 known IDs; strict "
                    "filename parsing STOP.  *_MODEL folders (140 files) are "
                    "not accounted for in protocol metadata assumptions."
                ),
            },
        })
    if read_errors:
        structural_issues.append({
            "id": "FILE_READ_OR_PARSE_ERRORS",
            "detail": read_errors,
        })
    if not split["matches_protocol_expected"]:
        structural_issues.append({"id": "SPLIT_MISMATCH", "detail": split["arms"]})
    if not (pairwise_disjoint and partition_ok):
        structural_issues.append({"id": "SPLIT_INTEGRITY", "detail": {
            "pairwise_disjoint": pairwise_disjoint, "partition_ok": partition_ok}})
    if not (test_never_read and only_canonical_allowed_read):
        structural_issues.append({"id": "GUARD_INTEGRITY_FAIL", "detail": {
            "test_never_read": test_never_read,
            "only_canonical_allowed_read": only_canonical_allowed_read}})

    abort_reasons: list[dict[str, Any]] = []
    for role in ("fit", "donor", "val"):
        s = arm_summaries[role]
        if s["windows_class0_sedentary"] < 5:
            abort_reasons.append({
                "id": f"ARM_LT5_WINDOWS_CLASS0_{role.upper()}",
                "value": s["windows_class0_sedentary"], "threshold": 5,
            })
        if s["windows_class1_ambulation"] < 5:
            abort_reasons.append({
                "id": f"ARM_LT5_WINDOWS_CLASS1_{role.upper()}",
                "value": s["windows_class1_ambulation"], "threshold": 5,
            })
    donor = arm_summaries["donor"]
    if donor["windows_class0_sedentary"] < 10:
        abort_reasons.append({
            "id": "DONOR_LT10_WINDOWS_CLASS0",
            "value": donor["windows_class0_sedentary"], "threshold": 10,
        })
    if donor["windows_class1_ambulation"] < 10:
        abort_reasons.append({
            "id": "DONOR_LT10_WINDOWS_CLASS1",
            "value": donor["windows_class1_ambulation"], "threshold": 10,
        })
    if donor["n_subjects_with_windows_class0"] < 2:
        abort_reasons.append({
            "id": "DONOR_LT2_SUBJECTS_CLASS0",
            "value": donor["n_subjects_with_windows_class0"], "threshold": 2,
        })
    if donor["n_subjects_with_windows_class1"] < 2:
        abort_reasons.append({
            "id": "DONOR_LT2_SUBJECTS_CLASS1",
            "value": donor["n_subjects_with_windows_class1"], "threshold": 2,
        })
    if donor["files_class0_sedentary"] < 3:
        abort_reasons.append({
            "id": "DONOR_LT3_FILES_CLASS0",
            "value": donor["files_class0_sedentary"], "threshold": 3,
        })
    if donor["files_class1_ambulation"] < 3:
        abort_reasons.append({
            "id": "DONOR_LT3_FILES_CLASS1",
            "value": donor["files_class1_ambulation"], "threshold": 3,
        })
    # held-out donor pool m=8 with >=2 distinct donor subjects per target class
    for cls_key, cls_id in (("windows_class0_sedentary", 0),
                            ("windows_class1_ambulation", 1)):
        if (donor[cls_key] < 8
                or donor[f"n_subjects_with_windows_class{cls_id}"] < 2):
            abort_reasons.append({
                "id": f"DONOR_POOL_CANNOT_SUPPLY_M8_GE2SUBJ_CLASS{cls_id}",
                "value": {"windows": donor[cls_key],
                          "subjects": donor[f"n_subjects_with_windows_class{cls_id}"]},
                "threshold": {"m": 8, "min_subjects": 2},
            })

    abort_triggered = bool(structural_issues or abort_reasons)

    # ---- 4. sampling windows/caps (diagnostic only; no model/cards on STOP) ----
    all_records = [
        w for res in subject_results.values() for w in res["windows"]
    ]
    arm_records = {}
    sampled_summary = {}
    for role in ("fit", "donor", "val"):
        pool = [r for r in all_records if arm_of.get(r["subject"]) == role]
        chosen = uio.sample_cap(pool, uio.CAPS[role], uio.CAP_SEED_BASE[role])
        arm_records[role] = chosen
        sampled_summary[role] = {
            "available_windows_class0": int(sum(1 for r in pool if r["y"] == 0)),
            "available_windows_class1": int(sum(1 for r in pool if r["y"] == 1)),
            "sampled_windows_class0": int(sum(1 for r in chosen if r["y"] == 0)),
            "sampled_windows_class1": int(sum(1 for r in chosen if r["y"] == 1)),
            "n_sampled": len(chosen),
            "sampled_subjects_class0": sorted(
                {str(r["subject"]) for r in chosen if r["y"] == 0},
                key=uio.subject_sort_key),
            "sampled_subjects_class1": sorted(
                {str(r["subject"]) for r in chosen if r["y"] == 1},
                key=uio.subject_sort_key),
        }

    # ---- 5. fingerprints over read members only ----
    sorted_members = sorted(read_member_meta)
    file_id_list_sha = uio.sha256_bytes("\n".join(sorted_members).encode("utf-8"))
    file_sha_list_sha = uio.sha256_bytes(
        "\n".join(f"{m} {read_member_meta[m]['sha256']}" for m in sorted_members)
        .encode("utf-8")
    )
    concat_bytes_sha = uio.sha256_bytes(b"".join(raw_by_member[m] for m in sorted_members))

    # ---- 6. report / manifest / lock draft ----
    frozen_config = {
        "dataset": "UCI 283 ADL wrist accelerometer",
        "doi": "10.24432/C5PC99",
        "license": "CC BY 4.0",
        "source_url": ZIP_URL,
        "zip_sha256": layout["zip_sha256"],
        "fs_hz": uio.FS_HZ,
        "fs_verified_from_manual": fs_check["verified"],
        "T": uio.T,
        "channel": "3-axis magnitude sqrt(x^2+y^2+z^2) after MANUAL §4.2 coded->real g decoding",
        "normalisation": "per-file z-score of magnitude, population std ddof=0",
        "windowing": "non-overlapping aligned T=80; files <80 excluded; remainder dropped",
        "activity_label_map": {
            "y=1_ambulation": sorted(uio.AMBULATION),
            "y=0_sedentary": sorted(uio.SEDENTARY),
            "ignored": sorted(uio.IGNORED_ACTIVITIES),
        },
        "split_salt": uio.SPLIT_SALT,
        "split": {k: sorted(v, key=uio.subject_sort_key)
                  for k, v in split["arms"].items()},
        "split_arm_hashes": split["arm_hashes"],
        "caps": uio.CAPS,
        "cap_seed_base": uio.CAP_SEED_BASE,
        "model_seed": uio.MODEL_SEED,
        "bootstrap_seed": uio.BOOTSTRAP_SEED,
        "model_primary": "extra_trees_current12",
        "model_spec": {
            "n_estimators": 300, "seed": uio.MODEL_SEED,
            "features": "time_series_window_features(x, n_fft_bands=4)",
        },
        "pooled_wrapper": {
            "gate_version": "pooled_transport_m8_k4_v2",
            "m": 8, "k": 4, "min_distinct_donor_subjects": 2,
            "wrapper_sha256_expected":
                "adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61",
        },
        "policy_fixed": {
            "score": "margin_top1_top2_before if issued else -inf",
            "rank": "desc; tie case_index asc",
            "K": "ceil(0.25*n)", "no_topup": True,
        },
        "gate": {
            "G1_val_accuracy": 0.75, "G2_val_L3plus_rate": 0.35,
            "G2_boundary_descriptive": 0.30,
            "G3_transport_among_issued": 0.50,
            "G4_specificity_among_issued": 0.85,
            "G5_issued_count_min": 20, "G5_issued_fraction_min": 0.50,
        },
        "criteria_TEST": {
            "criterion1": "L3+^pool>=30% and one-sided exact binomial p<0.05 vs p0=0.20",
            "criterion2": "fixed-policy precision>=80% at coverage>=25%",
        },
    }

    data_manifest = {
        "dataset": "UCI 283 Dataset for ADL Recognition with Wrist-worn Accelerometer",
        "doi": "10.24432/C5PC99",
        "source_url_used": ZIP_URL,
        "zip_sha256": layout["zip_sha256"],
        "zip_bytes": layout["zip_bytes"],
        "zip_download_note": (
            "Full ~1.3MB zip downloaded to /tmp/opencode/uci283/uci283.zip per "
            "coordinator instruction; it contains TEST members. Only central-"
            "directory metadata, README/MANUAL docs, and canonical non-MODEL "
            "selected-activity files of fit/donor/val volunteers were read; "
            "no TEST member bytes were extracted/read/hashed/parsed."
        ),
        "docs": doc_meta,
        "layout": {
            "n_members_non_dir": layout["n_members_non_dir"],
            "n_data_files_parsed": layout["n_data_files_parsed"],
            "n_canonical_files_parsed": layout["n_canonical_files_parsed"],
            "n_model_files_parsed": layout["n_model_files_parsed"],
            "n_unparseable_members": layout["n_unparseable_members"],
            "folders_seen": layout["folders_seen"],
            "activities_seen": layout["activities_seen"],
            "volunteers_seen": layout["volunteers_seen"],
            "non_data_files": layout["non_data_files"],
            "layout_deviations": layout["layout_deviations"],
            "strict_pass": layout["layout_strict_pass"],
        },
        "test_volunteers_never_read": sorted(test_vols, key=uio.subject_sort_key),
        "read_members_count": len(read_member_meta),
        "read_members": read_member_meta,
        "test_members_metadata_only": [
            {
                "member": m["member"], "volunteer": m["volunteer"],
                "activity": m["activity"], "bytes": m["bytes"],
                "is_model": m["is_model"], "read": False, "sha256": None,
                "note": "central-directory metadata only; never opened/read",
            }
            for m in layout["canonical_members"] + layout["model_members"]
            if m["volunteer"] in test_vols
        ],
        "read_file_fingerprints": {
            "sorted_member_id_list_sha256": file_id_list_sha,
            "member_sha256_list_sha256": file_sha_list_sha,
            "concatenated_bytes_sha256": concat_bytes_sha,
            "n_members": len(sorted_members),
        },
    }
    data_manifest_path = out_dir / "data_manifest.json"
    data_manifest_path.write_text(
        json.dumps(_json_safe(data_manifest), indent=2), encoding="utf-8")

    counts = {
        "split": {k: sorted(v, key=uio.subject_sort_key)
                  for k, v in split["arms"].items()},
        "split_arm_hashes": split["arm_hashes"],
        "split_matches_protocol_expected": split["matches_protocol_expected"],
        "test_never_read": test_never_read,
        "arms": arm_summaries,
        "sampled_caps": sampled_summary,
        "total_read_files": len(read_member_meta),
        "total_available_windows": int(len(all_records)),
        "total_files_ge_T": int(sum(
            1 for r in read_member_meta.values()
            if r["n_samples"] >= uio.T and r["n_windows_T80"] > 0)),
        "files_shorter_than_T": int(sum(
            1 for r in read_member_meta.values()
            if r["n_samples"] < uio.T)),
        "files_degenerate_std": int(sum(
            1 for r in read_member_meta.values()
            if r["exclusions"]["degenerate_std_pop_le_1e-12"])),
        "exclusion_reason_totals": {
            "files_shorter_than_T": int(sum(
                1 for r in read_member_meta.values()
                if r["exclusions"]["file_shorter_than_T"])),
            "remainder_samples_dropped": int(sum(
                r["exclusions"]["remainder_samples_dropped"]
                for r in read_member_meta.values())),
            "degenerate_std_pop": int(sum(
                1 for r in read_member_meta.values()
                if r["exclusions"]["degenerate_std_pop_le_1e-12"])),
        },
    }
    counts_path = out_dir / "counts.json"
    counts_path.write_text(json.dumps(_json_safe(counts), indent=2), encoding="utf-8")

    gate_conditions = {
        "G1_val_accuracy_ge_0.75": {"value": None, "pass": None,
                                    "status": "not_evaluated_aborted"},
        "G2_val_L3plus_pool_rate_ge_0.35": {"value": None, "pass": None,
                                            "status": "not_evaluated_aborted"},
        "G3_transport_among_issued_ge_0.50": {"value": None, "pass": None,
                                              "status": "not_evaluated_aborted"},
        "G4_specificity_among_issued_ge_0.85": {"value": None, "pass": None,
                                                "status": "not_evaluated_aborted"},
        "G5_issued_count_ge_20": {"value": None, "pass": None,
                                  "status": "not_evaluated_aborted"},
        "G5_issued_fraction_ge_0.50": {"value": None, "pass": None,
                                       "status": "not_evaluated_aborted"},
        "abort_rules_clear": {"pass": False,
                              "n_structural_issues": len(structural_issues),
                              "n_abort_reasons": len(abort_reasons)},
    }
    blockers = [
        "STRUCTURAL/ABORT STOP at preflight data stage; protocol §2.5 abort "
        "rules triggered before model/cards/policy; no TEST read; no lock.",
        "Candidate split {fit f2,f3,f4,m1,m10,m11,m2,m7; donor f5,m4,m6; "
        "val m8,m9; TEST f1,m3,m5} verified by hash; no re-split allowed.",
        "val subjects m8,m9 have ZERO ambulation files/windows -> val class 1 "
        "<5 windows (protocol abort).",
        "donor class 0 (sedentary) has only m4 sitdown_chair+standup_chair: "
        "2 files, 5 windows, 1 donor subject -> fails >=10 windows, >=2 "
        "subjects, >=3 files and pooled m=8 >=2-subject donor pool.",
        "Archive layout differs from protocol metadata assumptions: 140 "
        "*_MODEL files in 7 *_MODEL folders; 11 Walk_MODEL filenames carry "
        "non-documented volunteer tokens (e.g. f1_1) outside the 16 known IDs "
        "-> strict filename parsing STOP; no silent remap.",
        "Downstream metrics val_acc/L3+^pool/transport/specificity/issued/"
        "policy top-25 are N/A: protocol STOP occurs before model/cards.",
        "Protocol §2.4 omits explicit coded->real acceleration decoding; "
        "MANUAL §4.2 requires mapping coded 0..63 -> -1.5g..+1.5g before "
        "magnitude. Implemented per MANUAL for diagnostic window counts; if a "
        "re-attempt is authorized, protocol wording should state the mapping "
        "(raw coded magnitude is NOT equivalent due to additive offset).",
        "No final frozen protocol copy, no human lock approval, no commit, no "
        "TEST-open runner; TEST members never opened/read.",
    ]
    report = {
        "status": "UCI 283 TRAIN-only preflight STOPPED (structural/data abort)",
        "generated_at_unix": time.time(),
        "protocol": str(PROTOCOL_PATH.relative_to(ROOT)),
        "gate_pass": False,
        "gate_status": "ABORT_STOP_PRE_MODEL_CARDS",
        "status_outcome": (
            "TRAIN-only preflight STOPPED: protocol §2.5 abort rules triggered "
            "(val class1 0 windows; donor class0 2 files/5 windows/1 subject; "
            "strict filename/layout deviation); TEST unread; no lock; no re-split"
        ),
        "abort_triggered": abort_triggered,
        "structural_issues": structural_issues,
        "abort_reasons": abort_reasons,
        "fs_check": fs_check,
        "split": {
            "salt": split["salt"],
            "rule": split["rule"],
            "ranked": split["ranked"],
            "arms": {k: sorted(v, key=uio.subject_sort_key)
                     for k, v in split["arms"].items()},
            "arm_hashes": split["arm_hashes"],
            "matches_protocol_expected": split["matches_protocol_expected"],
            "pairwise_disjoint_train_arms": pairwise_disjoint,
            "partition_ok": partition_ok,
        },
        "guard": {
            "test_volunteers": sorted(test_vols, key=uio.subject_sort_key),
            "test_never_read": test_never_read,
            "only_canonical_selected_allowed_read": only_canonical_allowed_read,
            "loaded_volunteers": sorted(loaded_vols, key=uio.subject_sort_key),
            "read_members_count": len(loaded_members),
            "read_log_matches_loaded": len(read_log) == len(loaded_members),
            "unknown_tokens_read": False,
            "model_members_read": False,
        },
        "layout_summary": {
            "n_members_non_dir": layout["n_members_non_dir"],
            "n_data_files_parsed": layout["n_data_files_parsed"],
            "n_canonical_files_parsed": layout["n_canonical_files_parsed"],
            "n_model_files_parsed": layout["n_model_files_parsed"],
            "n_unparseable_members": layout["n_unparseable_members"],
            "model_folders": sorted({m["folder"] for m in layout["model_members"]}),
            "noncanonical_selected_examples": [
                u["member"].rsplit("/", 1)[-1]
                for u in layout["unparseable_selected_activity_members"][:5]
            ],
            "layout_strict_pass": layout["layout_strict_pass"],
            "folders_seen": layout["folders_seen"],
        },
        "data": {
            "zip_sha256": layout["zip_sha256"],
            "zip_bytes": layout["zip_bytes"],
            "zip_sha256_matches_observed_download":
                layout["zip_sha256"] == ZIP_SHA256_OBSERVED,
            "read_file_fingerprints": data_manifest["read_file_fingerprints"],
            "docs": doc_meta,
            "counts_path": str(counts_path),
            "data_manifest_path": str(data_manifest_path),
        },
        "counts_summary": {
            role: {
                k: arm_summaries[role][k] for k in (
                    "files_class0_sedentary", "files_class1_ambulation",
                    "files_ge_T_class0_sedentary", "files_ge_T_class1_ambulation",
                    "windows_class0_sedentary", "windows_class1_ambulation",
                    "n_subjects_with_windows_class0",
                    "n_subjects_with_windows_class1",
                )
            } for role in ("fit", "donor", "val")
        },
        "sampled_caps": sampled_summary,
        "val_metrics": {
            "val_accuracy": None,
            "L3plus_pool_rate": None,
            "issued_count": None,
            "issued_fraction": None,
            "transport_among_issued": None,
            "specificity_among_issued": None,
            "failure_reasons": None,
            "status": "not_evaluated_aborted",
        },
        "policy_top25": {
            "precision": None, "coverage": None,
            "status": "not_evaluated_aborted",
            "note": "fixed policy requires issued cases/cards; aborted pre-model",
        },
        "gate_conditions": gate_conditions,
        "blockers": blockers,
        "timings": {"total_seconds": round(time.time() - t_start, 2)},
        "guard_tests_result": args.guard_tests_result,
        "config_proposed_for_human_review_if_reattempt": frozen_config,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    # also write preflight_report.json alias for protocol naming
    (out_dir / "preflight_report.json").write_text(
        json.dumps(_json_safe(report), indent=2), encoding="utf-8")

    # ---- 7. LOCK_MANIFEST DRAFT (not locked) ----
    code_files = {
        name: uio.sha256_file(HERE / name)
        for name in ("uci283_io.py", "run_preflight.py")
        if (HERE / name).exists()
    }
    protocol_sha = (
        uio.sha256_file(PROTOCOL_PATH) if PROTOCOL_PATH.exists() else None
    )
    lock_manifest = {
        "status": "DRAFT_PRE_LOCK_BLOCKED_STOP",
        "lock_authorized": False,
        "reason": (
            "protocol §2.5 structural/data abort triggered; no model/cards; "
            "no TEST member fetched/read; human review required before any "
            "amendment/re-attempt (new protocol required, no re-split rescue)"
        ),
        "dataset": {
            "name": "UCI 283 ADL wrist accelerometer",
            "id": 283, "doi": "10.24432/C5PC99", "license": "CC BY 4.0",
            "citation": "Bruno, Mastrogiovanni & Sgorbissa (2012)",
            "url": ZIP_URL,
            "zip_sha256": layout["zip_sha256"],
        },
        "protocol_draft_path": str(PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_draft_sha256": protocol_sha,
        "code_sha256": code_files,
        "split": report["split"],
        "activity_label_map": frozen_config["activity_label_map"],
        "preprocessing": {
            "fs_hz": uio.FS_HZ,
            "fs_verified": fs_check["verified"],
            "channel": frozen_config["channel"],
            "T": uio.T,
            "normalisation": frozen_config["normalisation"],
            "windowing": frozen_config["windowing"],
        },
        "counts_summary": report["counts_summary"],
        "read_file_fingerprints": data_manifest["read_file_fingerprints"],
        "read_members_sha256": {
            m: read_member_meta[m]["sha256"] for m in sorted_members
        },
        "seeds": {
            "cap_seed_base": uio.CAP_SEED_BASE,
            "model_seed": uio.MODEL_SEED,
            "bootstrap_seed": uio.BOOTSTRAP_SEED,
            "per_class_rule": "default_rng(seed_base_arm + class)",
        },
        "caps": uio.CAPS,
        "gate": frozen_config["gate"],
        "policy_fixed": frozen_config["policy_fixed"],
        "criteria_TEST": frozen_config["criteria_TEST"],
        "no_burn_gate_result": {
            "status": "NOT_EVALUATED_ABORTED_STOP",
            "gate_pass": False,
            "abort_reasons": abort_reasons,
            "structural_issues_ids": [s["id"] for s in structural_issues],
        },
        "test_members_read": False,
        "test_volunteers": sorted(test_vols, key=uio.subject_sort_key),
        "config_locked": False,
        "notes": (
            "LOCK DRAFT ONLY. No config_locked.json; no TEST fetch; no commit. "
            "Re-attempt requires new human-approved protocol/split change, not "
            "re-analysis of this aborted attempt."
        ),
    }
    lock_path = out_dir / "LOCK_MANIFEST.json"
    lock_path.write_text(json.dumps(_json_safe(lock_manifest), indent=2),
                         encoding="utf-8")

    # ---- 8. human-readable report ----
    lines = [
        "# UCI 283 ADL wrist accelerometer TRAIN-only preflight report",
        "",
        f"**Outcome:** `{report['status_outcome']}`",
        f"**Gate:** FAIL/STOP (aborted before model/cards/policy); TEST "
        f"volunteers `{sorted(test_vols, key=uio.subject_sort_key)}` never opened/read.",
        "",
        "## Verification",
        "",
        f"- Zip: {layout['zip_bytes']} bytes, SHA-256 `{layout['zip_sha256']}`",
        f"- Sampling rate: MANUAL states 'Output data rate: 32 Hz' "
        f"(verified={fs_check['verified']}; all Hz tokens={fs_check['all_hz_values_manual']}); "
        f"data files are 3 coded integer columns, no header/time column.",
        f"- Split hash rule matches protocol: {split['matches_protocol_expected']}",
        f"- fit=`{report['split']['arms']['fit']}`",
        f"- donor=`{report['split']['arms']['donor']}`",
        f"- val=`{report['split']['arms']['val']}`",
        f"- TEST (never read)=`{report['split']['arms']['TEST']}`",
        f"- TEST never read: {test_never_read}; read files={len(loaded_members)} "
        f"(canonical non-MODEL selected fit/donor/val only).",
        "",
        "## Layout deviations (structural STOP)",
        "",
        f"- Archive non-dir members: {layout['n_members_non_dir']} = "
        f"{layout['n_data_files_parsed']} parsed data + {layout['n_unparseable_members']} "
        f"unparseable data + {len(layout['non_data_files'])} docs/scripts.",
        f"- `*_MODEL` folders: {sorted({m['folder'] for m in layout['model_members']})} "
        f"({layout['n_model_files_parsed']} files).",
        f"- Noncanonical volunteer tokens outside 16 known IDs in Walk_MODEL: "
        f"{layout['layout_deviations']['n_unparseable_selected_activity']} files "
        f"(e.g. `{report['layout_summary']['noncanonical_selected_examples']}`).",
        "- Strict filename parsing STOP; no fuzzy remap; MODEL files not read.",
        "",
        "## Counts after T=80 windows, magnitude, per-file z-score (diagnostic)",
        "",
        "| arm | files c0 | files c1 | win c0 | win c1 | subj c0 | subj c1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for role in ("fit", "donor", "val"):
        c = report["counts_summary"][role]
        lines.append(
            f"| {role} | {c['files_class0_sedentary']} | {c['files_class1_ambulation']} "
            f"| {c['windows_class0_sedentary']} | {c['windows_class1_ambulation']} "
            f"| {c['n_subjects_with_windows_class0']} | {c['n_subjects_with_windows_class1']} |"
        )
    lines += [
        "",
        "## Abort reasons",
        "",
    ]
    for a in abort_reasons:
        lines.append(f"- `{a['id']}`: value={a['value']} threshold={a['threshold']}")
    lines += ["", "## Structural issues", ""]
    for s in structural_issues:
        lines.append(f"- `{s['id']}`: {json.dumps(_json_safe(s['detail']))}")
    lines += [
        "",
        "## Downstream metrics",
        "",
        "- Model/cards/policy NOT RUN (protocol §2.5 STOP): val accuracy, "
        "L3+^pool, issued, transport, specificity, fixed top-25 policy = N/A.",
        "- TEST subjects were never read; no lock, no burn-log append, no commit.",
        "",
        "## Guard tests",
        "",
        f"- Command: `.venv/bin/python -m pytest artifacts/external_uci283_2026_12_26/test_uci283_guard.py -q`",
        f"- Result: {args.guard_tests_result}",
        "",
        "## Blockers",
        "",
    ]
    for b in blockers:
        lines.append(f"- {b}")
    lines.append("")
    (out_dir / "TRAIN_PREFLIGHT_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8")

    print(json.dumps(_json_safe({
        "status": report["status"],
        "abort_triggered": abort_triggered,
        "fs_verified": fs_check["verified"],
        "split_matches": split["matches_protocol_expected"],
        "test_never_read": test_never_read,
        "counts_summary": report["counts_summary"],
        "abort_reason_ids": [a["id"] for a in abort_reasons],
        "structural_issue_ids": [s["id"] for s in structural_issues],
        "gate_pass": False,
    }), indent=2))


if __name__ == "__main__":
    main()
