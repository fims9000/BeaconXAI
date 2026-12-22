#!/usr/bin/env python3
"""Policy evaluation over the three 5-seed sets (original dev + two extra 120 sets)
for ET blocks, using analyze_v3 helpers via analyze_dev_policies.build_specs.

Uses top-k pooled selection with k = ceil(0.25 * n_issued-eligible rows) so that
n=60 -> 15, n=90 -> 23, n=180/240 -> 45/60 (analyze_v3.eval_score_mode hardcodes 15).
"""
from __future__ import annotations
import importlib.util, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import analyze_dev_policies as adp  # noqa: E402

specs = adp.build_specs()
v3 = adp.v3


def outer_raw_scores(rows, spec, mode):
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    splits = v3.outer_splits(rows, mode)
    outer = np.full(n, -np.inf, dtype=float)
    for tr, te in splits:
        fs = v3.score_block(rows, tr, spec)
        outer[te] = np.where(issued[te] & np.isfinite(fs[te]), fs[te], -np.inf)
    return outer


def eval_policy(rows, spec, mode, k=None):
    n = len(rows)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], bool)
    if k is None:
        k = int(math.ceil(0.25 * n))
    raw = outer_raw_scores(rows, spec, mode)
    sel = v3.select_top_k(raw, issued, k)
    m = v3.selection_metrics(sel, rows)
    return {key: m[key] for key in ("selected", "coverage", "L3_hits", "L3_precision",
                                    "L4_hits", "L4_precision", "pass_L3", "pass_L4",
                                    "n_seeds_prec_ge_0.80")}


files = sorted((HERE / "dev" / "features").glob("*.json")) + sorted(
    (HERE / "dev_extra" / "features").glob("*.json")
)
groups = defaultdict(list)
for fp in files:
    payload = json.loads(fp.read_text())
    if payload.get("official_test_arrays_read") is not False:
        raise ValueError(f"bad official_test_arrays_read in {fp}")
    if payload.get("target_selection") != "working":
        raise ValueError(f"bad target_selection in {fp}")
    groups[(payload["dataset"], payload["model"])].append((fp, payload))

report = {"protocol": "artifacts/tsc_missing_metadata_screen3_2026_12_22/protocol.md",
          "official_test_arrays_read": False,
          "selection_rule": "top-k pooled with k=ceil(0.25*n_rows)", "groups": {}}
for (dataset, model), items in sorted(groups.items()):
    if len(items) < 3:
        continue
    rows_all = []
    per_set = []
    for fp, payload in items:
        rows = payload["rows"]
        rows_all.extend(rows)
        ps = {"file": fp.name, "n_cards": len(rows),
              "issued": sum(r["labels"]["issued"] for r in rows),
              "L3": sum(r["labels"]["L3"] for r in rows),
              "L4": sum(r["labels"]["L4"] for r in rows),
              "L5": sum(r["labels"]["L5"] for r in rows), "policies": {}}
        for name, sp in specs.items():
            ps["policies"][name] = {mode: eval_policy(rows, sp, mode)
                                    for mode in ("loso", "wg")}
        per_set.append(ps)
    g = {"per_set": per_set, "n_cards_pooled": len(rows_all), "policies": {}}
    for name, sp in specs.items():
        g["policies"][name] = {mode: eval_policy(rows_all, sp, mode)
                               for mode in ("loso", "wg")}
    report["groups"][f"{dataset}__{model}"] = g
    print(json.dumps({"group": f"{dataset}__{model}",
                      "per_set_base": [{k: s[k] for k in ("file", "n_cards", "issued", "L3", "L4", "L5")} for s in per_set],
                      "pooled": g["policies"]}), flush=True)
(HERE / "extra_policy_report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n")
print("wrote", HERE / "extra_policy_report.json")
