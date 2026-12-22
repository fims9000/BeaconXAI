#!/usr/bin/env python3
"""Metadata filter + whole-repository unburned check for 22 Dec 2026 search.

Reads only the public aeon metadata table and pre-existing repository files.
Does not load any aeon dataset arrays, and never requests split="test".
Excludes .venv/.git and this new directory from the repository mention scan
so the check matches the pre-existing repository baseline.
"""
from __future__ import annotations

import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any

from aeon.datasets import get_dataset_meta_data

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "metadata_unburned.json"

FILTER = {
    "train_min_primary": 200,
    "train_min_relaxed": 150,
    "test_per_class_min": 20,
    "classes_min": 2,
    "classes_max": 6,
    "channels_max": 4,
    "length_min": 40,
    "length_max": 1200,
}


def _scan_repo() -> dict[str, Any]:
    texts: dict[str, bytes] = {}
    docx_texts: dict[str, bytes] = {}
    docx_errors = []
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d not in (".venv", ".git")]
        dp_path = Path(dp).resolve()
        if dp_path == HERE or HERE in dp_path.parents:
            dns[:] = []
            continue
        for fn in fns:
            p = Path(dp) / fn
            try:
                rel = str(p.relative_to(ROOT))
                b = p.read_bytes().lower()
            except Exception:
                continue
            texts[rel] = b
            if fn.lower().endswith(".docx"):
                try:
                    with zipfile.ZipFile(p) as z:
                        parts = []
                        for nm in z.namelist():
                            if nm.startswith("word/") and nm.endswith(".xml"):
                                parts.append(
                                    z.read(nm).decode("utf-8", "ignore").lower().encode()
                                )
                        docx_texts[rel] = b"\n".join(parts)
                except Exception as exc:
                    docx_errors.append({"file": rel, "error": str(exc)})
    return {"texts": texts, "docx_texts": docx_texts, "docx_errors": docx_errors}


def _mentions(name: str, repo: dict[str, Any]) -> dict[str, Any]:
    pat = name.lower().encode()
    files = []
    for rel, b in repo["texts"].items():
        if pat in b or pat in rel.lower().encode():
            files.append(rel)
    docx = []
    for rel, b in repo["docx_texts"].items():
        if pat in b:
            docx.append(rel)
    all_files = sorted(set(files) | set(docx))
    return {
        "mention_file_count": len(all_files),
        "mention_files_first10": all_files[:10],
        "docx_xml_mention_files": docx,
    }


def _official_test_reports() -> list[str]:
    hits = []
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d not in (".venv", ".git")]
        dp_path = Path(dp).resolve()
        if dp_path == HERE or HERE in dp_path.parents:
            dns[:] = []
            continue
        for fn in fns:
            if not fn.endswith(".json"):
                continue
            p = Path(dp) / fn
            try:
                obj = json.loads(p.read_text())
            except Exception:
                continue

            def walk(o):
                if isinstance(o, dict):
                    if o.get("official_test_arrays_read") is True:
                        yield True
                    for v in o.values():
                        yield from walk(v)
                elif isinstance(o, list):
                    for v in o:
                        yield from walk(v)

            if any(walk(obj)):
                hits.append(str(p.relative_to(ROOT)))
    return sorted(set(hits))


def _burned_rows() -> list[str]:
    path = ROOT / "artifacts/burned_tests.md"
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("|") and "---" not in line:
            parts = [x.strip() for x in line.strip("|\n").split("|")]
            if parts and parts[0] not in ("Dataset", ""):
                rows.append(parts[0])
    return rows


def main() -> None:
    md = get_dataset_meta_data()
    md = md.copy()
    md["TestPerClass"] = md["TestSize"] / md["NumberClasses"]

    base_mask = (
        (md["TestPerClass"] >= FILTER["test_per_class_min"])
        & (md["NumberClasses"].between(FILTER["classes_min"], FILTER["classes_max"]))
        & (md["Channels"] <= FILTER["channels_max"])
        & (md["Length"] >= FILTER["length_min"])
        & (md["Length"] <= FILTER["length_max"])
    )
    filtered_200 = md[base_mask & (md["TrainSize"] >= FILTER["train_min_primary"])]
    filtered_150 = md[base_mask & (md["TrainSize"] >= FILTER["train_min_relaxed"])]

    repo = _scan_repo()
    burned_rows = _burned_rows()
    test_reports = _official_test_reports()

    rows_out = []
    candidates = []
    for _, r in filtered_150.sort_values(["TrainSize", "Dataset"]).iterrows():
        m = _mentions(str(r.Dataset), repo)
        rec = {
            "dataset": str(r.Dataset),
            "TrainSize": int(r.TrainSize),
            "TestSize": int(r.TestSize),
            "TestPerClass": float(r.TestPerClass),
            "Length": int(r.Length),
            "NumberClasses": int(r.NumberClasses),
            "Channels": int(r.Channels),
            "Type": str(r.Type),
            "train_ge_200": bool(int(r.TrainSize) >= 200),
            "in_burned_tests_md": str(r.Dataset) in burned_rows,
            **m,
            "unburned_zero_mention": bool(
                m["mention_file_count"] == 0 and str(r.Dataset) not in burned_rows
            ),
        }
        rows_out.append(rec)
        if rec["unburned_zero_mention"]:
            candidates.append(rec)

    # Verify candidates are absent from every report that read official TEST.
    report_mentions = {}
    for rel in test_reports:
        b = (ROOT / rel).read_bytes().lower()
        report_mentions[rel] = [
            c["dataset"] for c in candidates if c["dataset"].lower().encode() in b
        ]

    out = {
        "protocol": "artifacts/expanded_fresh_search_2026_12_22/protocol.md",
        "official_test_arrays_read": False,
        "metadata_source": "aeon.datasets.get_dataset_meta_data() (aeon 1.5.0)",
        "filter": FILTER,
        "funnel": {
            "metadata_rows_total": int(len(md)),
            "pass_metadata_filter_train_ge_200": int(len(filtered_200)),
            "pass_metadata_filter_train_ge_150": int(len(filtered_150)),
            "zero_mention_pre_existing_repo": int(len(candidates)),
        },
        "candidate_selection_note": (
            "Only five datasets pass the exact requested metadata filter with "
            "TrainSize>=150 AND have zero mentions anywhere in the pre-existing "
            "repository/burned_tests; all five are screened."
        ),
        "repo_scan": {
            "excluded": [".venv", ".git", "artifacts/expanded_fresh_search_2026_12_22/"],
            "files_scanned": len(repo["texts"]),
            "docx_archives_extracted": len(repo["docx_texts"]),
            "docx_errors": repo["docx_errors"],
            "method": (
                "case-insensitive substring byte scan of every pre-existing repo "
                "file + extracted docx word XML; filename check included"
            ),
        },
        "burned_tests_md_rows": burned_rows,
        "reports_with_official_test_arrays_read_true": test_reports,
        "candidate_mentions_in_official_test_reports": report_mentions,
        "candidates": candidates,
        "filtered_rows": rows_out,
    }
    OUT.write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(json.dumps({
        "funnel": out["funnel"],
        "candidates": [
            {k: c[k] for k in (
                "dataset", "TrainSize", "TestSize", "TestPerClass", "Length",
                "NumberClasses", "Channels", "Type", "mention_file_count"
            )}
            for c in candidates
        ],
        "wrote": str(OUT.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
