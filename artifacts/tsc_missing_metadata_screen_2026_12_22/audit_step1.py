#!/usr/bin/env python3
"""Step 1 audit: 108 tsc_zenodo keys missing from get_dataset_meta_data().

Read-only metadata + pre-existing repository text grep (no aeon array loads,
no TEST access). Excludes new 22 Dec 2026 artifact directories, .venv, .git.
Writes only under this directory.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from aeon.datasets import get_dataset_meta_data
from aeon.datasets.tsc_datasets import tsc_zenodo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def main() -> None:
    md = get_dataset_meta_data()
    meta_names = set(map(str, md["Dataset"].tolist()))
    missing = sorted(k for k in tsc_zenodo if k not in meta_names)
    assert len(missing) == 108, len(missing)
    tua = (ROOT / "artifacts/test_usage_audit_2026_12_22.md").read_text()
    burn = (ROOT / "artifacts/burned_tests.md").read_text()
    rows = []
    for name in missing:
        # Word-boundary exact-name grep; hyphen/underscore part of token.
        pat = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
        in_tua = bool(re.search(pat, tua, flags=re.I))
        in_burn = bool(re.search(pat, burn, flags=re.I))
        cmd = [
            "rg", "-n", "-i", "-F", "-w", "--hidden",
            "--glob", "!.venv/**", "--glob", "!.git/**",
            "--glob", "!artifacts/tsc_missing_metadata_screen_2026_12_22/**",
            "--glob", "!artifacts/*_2026_12_22/**",
            "--glob", "!artifacts/**/*_2026_12_22/**",
            "--glob", "!**/__pycache__/**",
            name, ".",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        # Known false positives / context handled explicitly.
        excluded = False
        reason = ""
        if name in ("PAMAP2", "WISDM"):
            excluded = True
            reason = (
                "pre-existing used/evaluated dataset in repository "
                "(fresh_dataset_search_2026_12_19/protocol.md burned/used list; "
                "supplementary/v11_cross_dataset, preprocessing scripts); "
                "not an official aeon TSC TEST use, but not never-used"
            )
        elif in_tua or in_burn:
            excluded = True
            reason = "exact name in prior TEST audit/burned registry"
        rows.append({
            "dataset": name,
            "tsc_zenodo_record": int(tsc_zenodo[name]),
            "in_test_usage_audit": in_tua,
            "in_burned_tests_md": in_burn,
            "pre_existing_hit_lines": len(lines),
            "hit_examples": lines[:8],
            "excluded": excluded,
            "exclusion_reason": reason,
        })
    out = {
        "n_missing_metadata_keys": len(missing),
        "audit_sources": [
            "artifacts/test_usage_audit_2026_12_22.md",
            "artifacts/burned_tests.md",
            "pre-existing repository text/code/JSON excluding .venv, .git, and new 22 Dec 2026 artifact directories",
        ],
        "excluded_count": sum(1 for r in rows if r["excluded"]),
        "remaining_count": sum(1 for r in rows if not r["excluded"]),
        "rows": rows,
    }
    (HERE / "audit_108.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    (HERE / "remaining_unburned.json").write_text(json.dumps(
        [r["dataset"] for r in rows if not r["excluded"]], indent=1) + "\n")
    print(json.dumps({
        "n": len(missing),
        "excluded": out["excluded_count"],
        "remaining": out["remaining_count"],
        "hits": [(r["dataset"], r["pre_existing_hit_lines"]) for r in rows if r["pre_existing_hit_lines"]],
    }, indent=1))

if __name__ == "__main__":
    main()
