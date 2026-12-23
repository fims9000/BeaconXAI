#!/usr/bin/env python3
"""Pre-scoring audit of the gate-blind selector and call log (PROTOCOL.md §5).

Items:
 1. static AST check that blind_select reads only total_samples and intervals;
 2. 30-window equivalence (first 10 query slots x 3 families):
    fresh selector="first_fit" call vs post-hoc blind_select from ranked_cal;
 3. call-log/static check: explain_best_target never called; explain called with
    explicit target=0; no gate/W field passed into any selector;
 4. audit.json with pass:true (runner refuses to start scoring otherwise).

No IoU/recovery is computed here (no card is scored). No aeon import.
"""
from __future__ import annotations

import ast
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import generator as gen  # noqa: E402
import run_gt_bench as runner  # noqa: E402
from beaconxai.explainer import BeaconExplainer  # noqa: E402

ALLOWED_BLIND_KEYS = {"total_samples", "intervals"}
ALLOWED_BLIND_CALLS = {"min", "int", "tuple"}
AUDIT_WINDOWS_PER_FAMILY = 10


def _func_def(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise RuntimeError(f"function {name} not found")


def static_blind_select_audit(source: str) -> dict[str, Any]:
    tree = ast.parse(source)
    fn = _func_def(tree, "blind_select")
    sub_keys: list[str] = []
    bad_subscripts: list[str] = []
    bad_calls: list[str] = []
    attributes: list[str] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript):
            sl = node.slice
            is_cand = isinstance(node.value, ast.Name) and node.value.id == "c"
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                sub_keys.append(sl.value)
                if sl.value not in ALLOWED_BLIND_KEYS:
                    bad_subscripts.append(sl.value)
            elif is_cand:
                bad_subscripts.append(ast.dump(sl))
        if isinstance(node, ast.Attribute):
            attributes.append(node.attr)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in ALLOWED_BLIND_CALLS:
                    bad_calls.append(node.func.id)
            else:
                bad_calls.append(ast.dump(node.func))
    keys = set(sub_keys)
    ok = (
        keys == ALLOWED_BLIND_KEYS
        and not bad_subscripts
        and not bad_calls
        and not attributes
    )
    return {
        "ok": bool(ok),
        "read_candidate_keys": sorted(keys),
        "bad_subscripts": bad_subscripts,
        "other_calls": bad_calls,
        "attribute_accesses": attributes,
        "allowed_keys": sorted(ALLOWED_BLIND_KEYS),
    }


def static_call_audit(source: str) -> dict[str, Any]:
    tree = ast.parse(source)
    explain_calls: list[dict[str, Any]] = []
    best_target_calls = 0
    forbidden_attrs_in_calls = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr == "explain_best_target":
                best_target_calls += 1
                forbidden_attrs_in_calls += 1
            if func.attr == "explain":
                target_kw = None
                source_kw = None
                for kw in node.keywords:
                    if kw.arg == "target":
                        target_kw = kw.value
                    if kw.arg == "source_id":
                        source_kw = kw.value
                target_is_zero = (
                    isinstance(target_kw, ast.Constant)
                    and isinstance(target_kw.value, int)
                    and not isinstance(target_kw.value, bool)
                    and target_kw.value == 0
                )
                explain_calls.append({
                    "target_is_literal_0": bool(target_is_zero),
                    "has_source_id_kw": source_kw is not None,
                    "n_positional": len(node.args),
                })
    ok = (
        best_target_calls == 0
        and len(explain_calls) >= 1
        and all(c["target_is_literal_0"] for c in explain_calls)
        and all(c["n_positional"] == 1 for c in explain_calls)
    )
    return {
        "ok": bool(ok),
        "explain_best_target_calls": int(best_target_calls),
        "explain_call_sites": explain_calls,
    }


def static_no_aeon_audit() -> dict[str, Any]:
    banned_modules = ("aeon", "scripts.build_counterfactual_card",
                      "beaconxai.datasets")
    banned_calls = ("load_classification", "load_from_tsfile")
    per_file: dict[str, Any] = {}
    ok = True
    for name in runner.CODE_FILES:
        src = (HERE / name).read_text()
        tree = ast.parse(src)
        imports: list[str] = []
        bad_calls: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imports.append(a.name)
            elif isinstance(node, ast.ImportFrom):
                imports.append((node.module or "") + ":" + ",".join(
                    a.name for a in node.names
                ))
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in banned_calls:
                    bad_calls.append(func.id)
                elif isinstance(func, ast.Attribute) and func.attr in banned_calls:
                    bad_calls.append(func.attr)
        bad_imports = [
            imp for imp in imports
            for b in banned_modules
            if b in imp
        ]
        per_file[name] = {
            "bad_imports": bad_imports,
            "bad_calls": bad_calls,
        }
        if bad_imports or bad_calls:
            ok = False
    return {"ok": bool(ok), "files": per_file}


def equivalence_check() -> dict[str, Any]:
    fams, _ = gen.generate_all(write=False)
    records: list[dict[str, Any]] = []
    n_match = 0
    total = 0
    call_log: list[dict[str, Any]] = []
    for f in range(3):
        fam = gen.FAMILIES[f]
        d = fams[f]
        model = runner.make_model(runner.MODEL_BY_FAMILY[fam], d["fit_X"], d["fit_y"])
        q = gen.select_queries(model, d)
        assert q["min_per_stratum_ok"]
        # First 10 query slots of the family = stratum 0 slots 0..9.
        # (stratum 0 is queried first, slots 0..79 within stratum)
        sel = np.flatnonzero((q["query_stratum"] == 0) & (q["query_slot"] < AUDIT_WINDOWS_PER_FAMILY))
        assert len(sel) == AUDIT_WINDOWS_PER_FAMILY

        ex_off = BeaconExplainer(
            model, d["donor_X"], d["donor_y"], classes=[0, 1],
            config=runner.config_of_record("ranked_cal"),
        )
        ex_ff = BeaconExplainer(
            model, d["donor_X"], d["donor_y"], classes=[0, 1],
            config=runner.config_of_record("first_fit"),
        )

        def _forbidden(*a: Any, **k: Any) -> None:
            raise RuntimeError("explain_best_target must never be called")

        ex_off.explain_best_target = _forbidden  # type: ignore[method-assign]
        ex_ff.explain_best_target = _forbidden  # type: ignore[method-assign]

        for qi in sel.tolist():
            k = int(q["query_stratum"][qi])
            slot = int(q["query_slot"][qi])
            seed = gen.BASE + 100000 * f + 1000 * k + slot
            x = q["query_X"][qi]
            ex_off.config.seed = int(seed)
            ex_ff.config.seed = int(seed)
            card_off = ex_off.explain(x, target=0, source_id=slot)
            post = runner.blind_select(card_off.candidates)
            card_ff = ex_ff.explain(x, target=0, source_id=slot)
            fresh = [[int(a), int(b)] for a, b in card_ff.intervals]
            equal = bool(post == fresh)
            total += 1
            n_match += int(equal)
            records.append({
                "family": fam,
                "stratum": k,
                "slot": slot,
                "seed": int(seed),
                "posthoc_blind_intervals": post,
                "fresh_first_fit_intervals": fresh,
                "equal": equal,
                "n_candidates": int(len(card_off.candidates)),
            })
            call_log.append({
                "family": fam,
                "slot": slot,
                "seed": int(seed),
                "a_call": {
                    "target": 0, "source_id": slot,
                    "selector": card_off.selector,
                },
                "b_call": {
                    "target": 0, "source_id": slot,
                    "selector": card_ff.selector,
                },
                "explain_best_target_called": False,
                "meta": {
                    "official_meta": {
                        "issued": card_off.issued,
                        "level": int(card_off.verification_level),
                        "W": card_off.working_confidence,
                        "gates": card_off.gates,
                        "failure_reason": card_off.failure_reason,
                    },
                    "fresh_meta": {
                        "issued": card_ff.issued,
                        "level": int(card_ff.verification_level),
                        "W": card_ff.working_confidence,
                        "gates": card_ff.gates,
                        "failure_reason": card_ff.failure_reason,
                    },
                },
            })
    return {
        "n_windows": int(total),
        "n_equal": int(n_match),
        "all_equal_30_30": bool(total == 30 and n_match == 30),
        "records": records,
        "call_log": call_log,
    }


def run_audit(write: bool = True) -> dict[str, Any]:
    freeze = runner.check_freeze(require_audit=False)
    src = (HERE / "run_gt_bench.py").read_text()
    item1 = static_blind_select_audit(src)
    item3_static = static_call_audit(src)
    no_aeon = static_no_aeon_audit()
    item2 = equivalence_check()
    passed = bool(
        item1["ok"]
        and item3_static["ok"]
        and no_aeon["ok"]
        and item2["all_equal_30_30"]
    )
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "scope": "pre-scoring audit of gate-blind selector and call log",
        "protocol_sha256": freeze["protocol_sha256"],
        "code_sha256": freeze["code_sha256"],
        "items": {
            "1_static_blind_select_reads_only_total_samples_and_intervals": item1,
            "2_equivalence_30_windows_first_fit_vs_posthoc": {
                "n_windows": item2["n_windows"],
                "n_equal": item2["n_equal"],
                "all_equal_30_30": item2["all_equal_30_30"],
                "records": item2["records"],
            },
            "3_call_log_static_checks": {
                "ok": item3_static["ok"],
                "explain_best_target_calls": item3_static["explain_best_target_calls"],
                "explain_call_sites": item3_static["explain_call_sites"],
                "call_log": item2["call_log"],
            },
            "3b_no_aeon_or_dataset_loader_import": no_aeon,
        },
        "pass": passed,
    }
    if write:
        (HERE / "audit.json").write_text(
            json.dumps(runner.json_safe(audit), ensure_ascii=False, indent=2) + "\n"
        )
    return audit


def main() -> None:
    audit = run_audit(write=True)
    print(f"audit pass={audit['pass']}")
    print(json.dumps({
        "item1_ok": audit["items"]["1_static_blind_select_reads_only_total_samples_and_intervals"]["ok"],
        "item2_equal": f"{audit['items']['2_equivalence_30_windows_first_fit_vs_posthoc']['n_equal']}/"
                       f"{audit['items']['2_equivalence_30_windows_first_fit_vs_posthoc']['n_windows']}",
        "item3_ok": audit["items"]["3_call_log_static_checks"]["ok"],
        "no_aeon_ok": audit["items"]["3b_no_aeon_or_dataset_loader_import"]["ok"],
    }, indent=2))
    if not audit["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
