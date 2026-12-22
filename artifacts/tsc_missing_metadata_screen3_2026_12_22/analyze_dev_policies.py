#!/usr/bin/env python3
"""Evaluate fixed selective policies on TRAIN-only dev blocks for
AsphaltRegularityUni / AsphaltPavementTypeUni using `analyze_v3.py` helpers.

Never imports aeon; reads only saved TRAIN-only dev feature JSONs whose
`official_test_arrays_read` is false and `target_selection` is working.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V3_PATH = ROOT / "artifacts/selective_v3_2026_12_22/analyze_v3.py"

spec = importlib.util.spec_from_file_location("tsc_missing2_frozen_analyze_v3", V3_PATH)
v3 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v3
spec.loader.exec_module(v3)

WANTED = {
    "H1": "H1_rankavg_W_disttp",
    "H4": "H4_decomp_T_W",
    "H5": "H5_rankavg_W_disttp_gapmax",
    "SC6": "SC6_rankavg",
    "W": "W_single",
    "shortest_interval": "shortest_interval",
    "PV4": "PV4_rankavg_disttp_candstd_donor",
}


def build_specs():
    by_name = {s["name"]: s for s in v3.SCORE_SPECS}
    out = {}
    for short, full in WANTED.items():
        if short == "shortest_interval":
            out[short] = {
                "name": "shortest_interval",
                "family": "comparator",
                "kind": "formula",
                "feature": "total_samples",
                "sign": -1,
                "note": "fixed shortest-interval policy: -total_samples (frozen definition)",
            }
        elif short == "PV4":
            out[short] = {
                "name": "PV4_rankavg_disttp_candstd_donor",
                "family": "comparator",
                "kind": "rankavg",
                "features": [
                    "dist_work_ratio_target_pool",
                    "cand_margin_std",
                    "donor_p_target_work_mean",
                ],
                "signs": [1, 1, 1],
                "note": "PV4 pre-verification score (run_preverification.py): distance + candidate-margin std + donor probability",
            }
        else:
            out[short] = by_name[full]
    assert set(out) == set(WANTED)
    return out


def main() -> None:
    files = sorted((HERE / "dev" / "features").glob("*.json"))
    if not files:
        raise SystemExit("no dev feature files")
    specs = build_specs()
    report = {
        "protocol": "artifacts/tsc_missing_metadata_screen3_2026_12_22/protocol.md",
        "official_test_arrays_read": False,
        "helpers_imported_from": "artifacts/selective_v3_2026_12_22/analyze_v3.py",
        "policy_metric_primary": "top25_pooled (ceil(0.25*n) issued selected; n=60 per set -> 15)",
        "policy_labels": WANTED,
        "blocks": {},
        "summary": [],
        "pooled": {},
    }
    grouped = defaultdict(list)
    for fp in files:
        payload = json.loads(fp.read_text())
        if payload.get("official_test_arrays_read") is not False:
            raise ValueError(f"bad official_test_arrays_read in {fp}")
        if payload.get("target_selection") != "working":
            raise ValueError(f"bad target_selection in {fp}")
        rows = payload["rows"]
        n = len(rows)
        issued = sum(1 for r in rows if r["labels"]["issued"])
        l3 = sum(1 for r in rows if r["labels"]["L3"])
        l4 = sum(1 for r in rows if r["labels"]["L4"])
        l5 = sum(1 for r in rows if r["labels"]["L5"])
        mi = payload.get("model_info", [])
        block_res = {
            "dataset": payload["dataset"],
            "aeon_name": payload["aeon_name"],
            "model": payload["model"],
            "n_cards": n,
            "issued": issued,
            "L3": l3,
            "L4": l4,
            "L5": l5,
            "L3_rate": l3 / n,
            "L4_rate": l4 / n,
            "L5_rate": l5 / n,
            "val_accuracy_mean": sum(m["val_accuracy"] for m in mi) / len(mi) if mi else None,
            "donor_accuracy_mean": sum(m["donor_accuracy"] for m in mi) / len(mi) if mi else None,
            "wall_seconds": payload.get("wall_seconds"),
            "seeds": payload.get("seeds"),
            "class_counts_train": payload.get("class_counts_train"),
            "policies": {},
        }
        for name, sp in specs.items():
            entry = {}
            for mode in ("loso", "wg"):
                res = v3.eval_score_mode(rows, sp, mode)
                pm = res["policy_metrics"]
                entry[mode] = {
                    p: {
                        k: pm[p][k]
                        for k in (
                            "selected", "coverage", "L3_hits", "L3_precision",
                            "L4_hits", "L4_precision", "pass_L3", "pass_L4",
                            "n_seeds_prec_ge_0.80",
                        )
                    }
                    for p in ("top25_pooled", "top25_seed")
                }
                entry[mode]["ranking_oof"] = res["ranking_oof"]
            block_res["policies"][name] = entry
            for mode in ("loso", "wg"):
                m = entry[mode]["top25_pooled"]
                report["summary"].append({
                    "block": f"{payload['dataset']}__{payload['model']}__{fp.stem}",
                    "policy": name,
                    "mode": mode,
                    "selected": m["selected"],
                    "L3_hits": m["L3_hits"],
                    "L3_precision": m["L3_precision"],
                    "L4_hits": m["L4_hits"],
                    "L4_precision": m["L4_precision"],
                    "pass_L3": m["pass_L3"],
                    "pass_L4": m["pass_L4"],
                })
        report["blocks"][fp.stem] = block_res
        grouped[(payload["dataset"], payload["model"])].append(block_res)
        print(json.dumps({
            "block": fp.stem, "n": n, "issued": issued, "L3": l3, "L4": l4, "L5": l5,
            "val_acc": block_res["val_accuracy_mean"],
            "donor_acc": block_res["donor_accuracy_mean"],
        }), flush=True)

    # Pooled totals across the three independent 5-seed sets per dataset/model.
    for (dataset, model), blocks in sorted(grouped.items()):
        pooled = {
            "n_cards": sum(b["n_cards"] for b in blocks),
            "issued": sum(b["issued"] for b in blocks),
            "L3": sum(b["L3"] for b in blocks),
            "L4": sum(b["L4"] for b in blocks),
            "L5": sum(b["L5"] for b in blocks),
            "policies": {},
        }
        pooled["L3_rate"] = pooled["L3"] / pooled["n_cards"]
        pooled["L4_rate"] = pooled["L4"] / pooled["n_cards"]
        pooled["L5_rate"] = pooled["L5"] / pooled["n_cards"]
        for name in specs:
            pooled["policies"][name] = {}
            for mode in ("loso", "wg"):
                sel = sum(b["policies"][name][mode]["top25_pooled"]["selected"] for b in blocks)
                l3h = sum(b["policies"][name][mode]["top25_pooled"]["L3_hits"] for b in blocks)
                l4h = sum(b["policies"][name][mode]["top25_pooled"]["L4_hits"] for b in blocks)
                pooled["policies"][name][mode] = {
                    "selected": sel,
                    "L3_hits": l3h,
                    "L3_precision": l3h / sel if sel else None,
                    "L4_hits": l4h,
                    "L4_precision": l4h / sel if sel else None,
                }
        report["pooled"][f"{dataset}__{model}"] = pooled

    out = HERE / "dev_policy_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    for row in report["summary"]:
        print(json.dumps(row), flush=True)
    print(json.dumps({"pooled": {k: {kk: vv for kk, vv in v.items() if kk != "policies"} | {"policies": v["policies"]} for k, v in report["pooled"].items()}}, indent=1), flush=True)
    print(json.dumps({"wrote": str(out.relative_to(ROOT))}), flush=True)


if __name__ == "__main__":
    main()
