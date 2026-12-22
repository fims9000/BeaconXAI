#!/usr/bin/env python3
"""Harness squared: durable ledger and gate checks for open-ended research.

The routine of a "software factory" cycle lives in scripts and files; agents
only make bounded judgments. Commands:

  harness_squared.py validate --ledger PATH [--root ROOT]
  harness_squared.py status   --ledger PATH
  harness_squared.py template --dir DIR --goal TEXT [--force]

Rules enforced by validate:
  * assumption: needs no evidence (evidence optional, but if given must exist)
  * exploratory / negative: must reference existing evidence files
  * aborted: evidence + burned_row_contains present in artifacts/burned_tests.md
  * verified_confirmatory: needs dataset_aeon, protocol, report, evidence,
    and a matching burn row; optional protocol_sha256/report_sha256 are checked
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROTOCOL = "harness_squared_v1"
STATUSES = {
    "assumption", "exploratory", "negative", "aborted", "verified_confirmatory",
}
BURN_LOG = "artifacts/burned_tests.md"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(root: Path, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else root / p


def _check_file(root: Path, entry: Any, issues: list[str], where: str,
                expect_sha: str | None = None) -> bool:
    if isinstance(entry, str):
        meta: dict[str, Any] = {"path": entry}
    elif isinstance(entry, dict):
        meta = entry
    else:
        issues.append(f"{where}: expected path string or object")
        return False
    rel = meta.get("path")
    if not isinstance(rel, str) or not rel.strip():
        issues.append(f"{where}: missing path")
        return False
    path = _resolve(root, rel)
    if not path.is_file():
        issues.append(f"{where}: file not found: {rel}")
        return False
    sha = meta.get("sha256") or expect_sha
    if sha is not None:
        actual = _sha256(path)
        if actual != sha:
            issues.append(f"{where}: sha256 mismatch for {rel}")
            return False
    return True


def validate_ledger(ledger: dict[str, Any], root: Path) -> list[str]:
    issues: list[str] = []
    if ledger.get("protocol") != PROTOCOL:
        issues.append(f"protocol must be {PROTOCOL!r}")
    if not isinstance(ledger.get("goal"), str) or not ledger["goal"].strip():
        issues.append("goal must be a non-empty string")
    reqs = ledger.get("requirements")
    if not isinstance(reqs, list) or not reqs or not all(
        isinstance(x, str) and x.strip() for x in reqs
    ):
        issues.append("requirements must be a non-empty list of strings")

    burn_path = _resolve(root, BURN_LOG)
    burn_text = burn_path.read_text() if burn_path.is_file() else ""
    if not burn_text:
        issues.append(f"burn registry missing or empty: {BURN_LOG}")

    claims = ledger.get("claims")
    if not isinstance(claims, list):
        issues.append("claims must be a list")
        return issues
    seen: set[str] = set()
    for i, c in enumerate(claims):
        where = f"claims[{i}]"
        if not isinstance(c, dict):
            issues.append(f"{where}: not an object")
            continue
        cid = c.get("id")
        if not isinstance(cid, str) or not cid.strip():
            issues.append(f"{where}: missing id")
        elif cid in seen:
            issues.append(f"{where}: duplicate id {cid}")
        else:
            seen.add(cid)
            where = f"claim {cid}"
        if not isinstance(c.get("statement"), str) or not c["statement"].strip():
            issues.append(f"{where}: missing statement")
        status = c.get("status")
        if status not in STATUSES:
            issues.append(f"{where}: invalid status {status!r}")
            continue
        evidence = c.get("evidence", [])
        if not isinstance(evidence, list):
            issues.append(f"{where}: evidence must be a list")
            evidence = []
        for j, e in enumerate(evidence):
            _check_file(root, e, issues, f"{where}.evidence[{j}]")
        if c.get("review") is not None:
            _check_file(root, c["review"], issues, f"{where}.review")
        if status in {"exploratory", "negative"} and not evidence:
            issues.append(f"{where}: {status} requires evidence")
        if status == "aborted":
            if not evidence:
                issues.append(f"{where}: aborted requires evidence")
            marker = c.get("burned_row_contains")
            if not isinstance(marker, str) or marker not in burn_text:
                issues.append(f"{where}: aborted requires burned_row_contains in {BURN_LOG}")
        if status == "verified_confirmatory":
            if not isinstance(c.get("dataset_aeon"), str) or not c["dataset_aeon"].strip():
                issues.append(f"{where}: verified_confirmatory requires dataset_aeon")
            if not evidence:
                issues.append(f"{where}: verified_confirmatory requires evidence")
            if "protocol" not in c:
                issues.append(f"{where}: verified_confirmatory requires protocol")
            else:
                _check_file(root, c["protocol"], issues, f"{where}.protocol")
            if "report" not in c:
                issues.append(f"{where}: verified_confirmatory requires report")
            else:
                _check_file(root, c["report"], issues, f"{where}.report")
            marker = c.get("burned_row_contains")
            if not isinstance(marker, str) or marker not in burn_text:
                issues.append(
                    f"{where}: verified_confirmatory requires burned_row_contains in {BURN_LOG}"
                )
    if not isinstance(ledger.get("next_steps", []), list):
        issues.append("next_steps must be a list")
    return issues


def load_ledger(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def cmd_validate(args: argparse.Namespace) -> int:
    ledger = load_ledger(Path(args.ledger))
    issues = validate_ledger(ledger, Path(args.root).resolve())
    if issues:
        print(json.dumps({"ok": False, "issues": issues}, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps({"ok": True, "issues": []}, ensure_ascii=False))
    return 0


def summarise(ledger: dict[str, Any]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for c in ledger.get("claims", []):
        st = str(c.get("status", "unknown"))
        counts[st] = counts.get(st, 0) + 1
    return {
        "goal": ledger.get("goal"),
        "requirements": len(ledger.get("requirements", [])),
        "claims_by_status": counts,
        "exploratory_or_better": sum(
            counts.get(s, 0)
            for s in ("exploratory", "negative", "aborted", "verified_confirmatory")
        ),
        "next_steps": ledger.get("next_steps", []),
    }


def cmd_status(args: argparse.Namespace) -> int:
    print(json.dumps(summarise(load_ledger(Path(args.ledger))), ensure_ascii=False, indent=2))
    return 0


TEMPLATES = {
    "PLAN.md": "# PLAN\n\nGoal:\n- {goal}\n\nDefinition of done:\n- [ ] ...\n\nNext action:\n- [ ] ...\n",
    "CLAIMS.md": "# CLAIMS\n\n| id | statement | status | evidence |\n|---|---|---|---|\n| C1 | ... | assumption | - |\n",
    "SOURCES.md": "# SOURCES\n\n- path — sha256 — why\n",
    "RUN_LOG.md": "# RUN_LOG\n\n- timestamp — stage — command — outcome — artifact\n",
}


def cmd_template(args: argparse.Namespace) -> int:
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in TEMPLATES.items():
        path = out / name
        if path.exists() and not args.force:
            print(f"exists (use --force to overwrite): {path}", file=sys.stderr)
            return 1
        path.write_text(text.format(goal=args.goal))
    print(json.dumps({"created": [str(out / n) for n in TEMPLATES]}))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--ledger", required=True)
    v.add_argument("--root", default=".")
    v.set_defaults(func=cmd_validate)
    s = sub.add_parser("status")
    s.add_argument("--ledger", required=True)
    s.set_defaults(func=cmd_status)
    t = sub.add_parser("template")
    t.add_argument("--dir", required=True)
    t.add_argument("--goal", required=True)
    t.add_argument("--force", action="store_true")
    t.set_defaults(func=cmd_template)
    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
