#!/usr/bin/env python3
"""Summarize local-substrate exploratory report into summary.md and tables."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
REPORT = OUT / "report.json"
REPLICATION = ROOT / "artifacts/replication_candidate_2026_12_19/report.json"


def _valid(c: dict[str, Any]) -> bool:
    return bool(
        c["issued"]
        and c["gates"].get("transport_pass", False)
        and c["gates"].get("specificity_calibrated", False)
    )


def _seeded_w_top25(rows: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    seeds = sorted({int(r["seed"]) for r in rows})
    hits = 0
    selected = 0
    for s in seeds:
        sub = [r for r in rows if int(r["seed"]) == s]
        k = max(1, int(__import__("math").ceil(0.25 * len(sub))))
        def w(r):
            c = r["card"]
            return float(c["working_confidence"]) if (
                c["issued"] and c["working_confidence"] is not None
            ) else -1.0
        order = sorted(range(len(sub)), key=lambda i: (-w(sub[i]), i))[:k]
        for i in order:
            c = sub[i]["card"]
            if kind == "L3":
                hits += int(_valid(c))
            else:
                hits += int(bool(c["strong_except_delay"]))
            selected += 1
    return {"hits": hits, "selected": selected,
            "precision": hits / selected if selected else None}


def ours(block: dict[str, Any]) -> dict[str, Any]:
    s = block["summary"]
    rows = block["rows"]
    sel3 = s["selective_L3plus"]["thresholds"]["1.0"]
    sel4 = s["selective_L4plus"]["thresholds"]["1.0"]
    t3 = _seeded_w_top25(rows, "L3")
    t4 = _seeded_w_top25(rows, "L4")
    cf = s.get("crossfit_selective", {})
    def cf_hit(key, kind="L3", part="seed_stratified"):
        return cf.get(f"L3_or_L4_{kind}_{key}", {}).get(part, {})
    return {
        "model": block["model"],
        "config": block["config_name"],
        "seeds": len(block["seeds"]),
        "n": block["n_pairs"],
        "val_acc": s["model_accuracy"]["val_accuracy_mean"],
        "donor_acc": s["model_accuracy"]["donor_accuracy_mean"],
        "issued": s["issued_count"],
        "L3": s["valid_portable_L3plus_count"],
        "L4": s["strong_except_delay_count"],
        "L5": s["strong_with_delay_count"],
        "W1_L3_prec": sel3["precision"],
        "W1_L3_cov": sel3["coverage"],
        "W1_L4_prec": sel4["precision"],
        "W1_L4_cov": sel4["coverage"],
        "top25_seed_L3_hits": t3["hits"],
        "top25_seed_L3_sel": t3["selected"],
        "top25_seed_L4_hits": t4["hits"],
        "top25_seed_L4_sel": t4["selected"],
        "top25_pool_L3_hits": s["selective_L3plus"]["top25_coverage"]["hits"],
        "AP_L4": s.get("average_precision_strong"),
        "calls": s["mean_model_calls"],
        "sec": s["mean_seconds_per_card"],
        "fit_sec": s["model_accuracy"]["fit_seconds_mean"],
        "loso3": cf_hit("LOSO", "L3")["hits"],
        "loso4": cf_hit("LOSO", "L4")["hits"],
        "wg3": cf_hit("WG", "L3", "pooled_top25")["hits"],
        "wg4": cf_hit("WG", "L4", "pooled_top25")["hits"],
        "gf3": cf.get("L3_or_L4_L3_simple_gf_min_margin", {}).get(
            "seeded_top25", {}).get("hits"),
        "gf4": cf.get("L3_or_L4_L4_simple_gf_min_margin", {}).get(
            "seeded_top25", {}).get("hits"),
        "fail": s["failure_reason_counts"],
        "nwi": s["no_working_interval"],
    }


def reference_computers() -> dict[str, dict[str, Any]]:
    r = json.loads(REPLICATION.read_text())
    out = {}
    for blk in r["blocks"]:
        if blk["dataset"] == "computers" and blk["config_name"] == "mixed_b25":
            w3 = blk["w_thresholds"]["L3"]["1.00"]
            w4 = blk["w_thresholds"]["L4"]["1.00"]
            ss = blk["simple_scores"]["W"]
            out[blk["model"]] = {
                "model": blk["model"],
                "config": "mixed_b25 (reference)",
                "seeds": 5,
                "n": blk["n_pairs"],
                "val_acc": blk["model_accuracy"]["val_accuracy_mean"],
                "donor_acc": blk["model_accuracy"]["donor_accuracy_mean"],
                "issued": blk["issued_count"],
                "L3": blk["L3_count"],
                "L4": blk["L4_count"],
                "L5": blk["L5_count"],
                "W1_L3_prec": w3["precision"],
                "W1_L3_cov": w3["coverage"],
                "W1_L4_prec": w4["precision"],
                "W1_L4_cov": w4["coverage"],
                "top25_seed_L3_hits": ss["L3_top25_seed_stratified"]["hits"],
                "top25_seed_L3_sel": ss["L3_top25_seed_stratified"]["k"],
                "top25_seed_L4_hits": ss["L4_top25_seed_stratified"]["hits"],
                "top25_seed_L4_sel": ss["L4_top25_seed_stratified"]["k"],
                "top25_pool_L3_hits": ss["L3_top25_pooled"]["hits"],
                "AP_L4": None,
                "calls": blk["mean_model_calls"],
                "sec": blk["mean_seconds_per_card"],
                "fit_sec": blk["model_accuracy"]["fit_seconds_mean"],
                "loso3": None, "loso4": None, "wg3": None, "wg4": None,
                "gf3": None, "gf4": None,
                "fail": blk["failure_reason_counts"],
                "nwi": blk["failure_reason_counts"].get(
                    "no_working_interval", 0),
            }
    return out


def fmt_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Model | Seeds | Val acc | Donor acc | Issued | L3+ | L4+ | L5+ | W1 L3+ prec@cov | Top25 W L3+ | W1 L4+ prec@cov | Top25 W L4+ | calls/card | s/card |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|",
    ]
    for x in rows:
        def sel(p, c):
            return f"{p:.3f}@ {c:.3f}" if p is not None else "n/a"
        lines.append(
            f"| {x['model']} | {x['seeds']} | {x['val_acc']:.3f} | "
            f"{x['donor_acc']:.3f} | {x['issued']}/{x['n']} | "
            f"{x['L3']}/{x['n']} ({x['L3']/x['n']:.1%}) | "
            f"{x['L4']}/{x['n']} ({x['L4']/x['n']:.1%}) | "
            f"{x['L5']}/{x['n']} ({x['L5']/x['n']:.1%}) | "
            f"{sel(x['W1_L3_prec'], x['W1_L3_cov'])} | "
            f"{x['top25_seed_L3_hits']}/{x['top25_seed_L3_sel']} | "
            f"{sel(x['W1_L4_prec'], x['W1_L4_cov'])} | "
            f"{x['top25_seed_L4_hits']}/{x['top25_seed_L4_sel']} | "
            f"{x['calls']:.0f} | {x['sec']:.2f} |"
        )
    return lines


def main() -> None:
    report = json.loads(REPORT.read_text())
    ref_comp = reference_computers()
    all_rows: dict[str, list[dict[str, Any]]] = {"computers": [], "refrigeration_devices": [], "screen_type": []}
    for ds, entry in report["datasets"].items():
        for key, blk in entry["runs"].items():
            all_rows[ds].append(ours(blk))
    for ds in all_rows:
        all_rows[ds].sort(key=lambda x: (-x["seeds"], -x["val_acc"], x["model"]))

    lines: list[str] = []
    lines += [
        "# Local time-series substrate exploratory study — summary (20-21 Dec 2026)",
        "",
        "Protocol: `artifacts/local_substrate_2026_12_20/protocol.md`. "
        "Script: `artifacts/local_substrate_2026_12_20/run_local_substrate_benchmark.py`; "
        "full raw report: `report.json`. Official **TRAIN only**; official TEST never "
        "loaded or requested (`official_test_arrays_read: false`, strict loader). "
        "Existing files were not modified; no commit/push.",
        "",
        "## Key finding (honest negative combined result)",
        "",
        "**No tested locally-sensitive substrate simultaneously improves both "
        "classification accuracy and BEACON verified-card validity/selectivity "
        "relative to both current12 global ExtraTrees and flat LogReg/MLP.** "
        "The substrates move along the accuracy/validity trade-off:",
        "",
        "- **Local-segment ExtraTrees** (per-bin summaries incl. local FFT bands) "
        "can match or slightly improve global ET verified/strong cards on "
        "RefrigerationDevices (`et_mix_k4_f4`: L3+ 6 vs 5, L4+ 5 vs 2, L5+ 2 vs 0; "
        "val acc 0.694 vs 0.703) and improve ET selective precision on Computers "
        "(`et_local_k12_f4`: W1 L3+ 0.59@37% vs 0.34@63%, seeded top-25% W "
        "7/15 vs 4/15 (pooled 8/15), L5+ 5 vs 2) — but their accuracy stays below global ET on Computers "
        "(0.688 vs 0.771) and their raw L3+/L4+ counts remain far below flat "
        "logreg/MLP.",
        "- **Local-segment linear/MLP models** raise validation accuracy strongly "
        "over flat models on Computers (0.563-0.693 vs 0.461-0.485) and "
        "Refrigeration (0.565-0.619 vs 0.352-0.386), and are locally sensitive, "
        "but lose flat-model raw L3+/L4+ validity (e.g., Computers "
        "`logreg_local_k12_f4`: L3+ 21 vs 32 flat logreg, L4+ 13 vs 31) and do "
        "not reach the flat selective gate.",
        "- **MiniRocket/MultiRocket + linear** are the most accurate models "
        "(pre-screen 5-seed val accuracy up to 0.819 Computers / 0.720 "
        "Refrigeration / 0.559 ScreenType vs ET 0.771/0.703/0.547) but are "
        "**not locally sensitive enough**: on 1-seed BEACON screens they issue "
        "only 4-8/12 cards and almost no L4+ verified cards (e.g., Computers "
        "MultiRocket-1000: issued 4, L3+ 1, L4+ 0, L5+ 0; Refrigeration "
        "MiniRocket-2000: issued 8, L3+ 4, L4+ 1, L5+ 0).",
        "- **Adding coarse local bin features to global ET can even degrade "
        "verified validity**: Computers `et_mix_k4_f4` reproduces global ET "
        "validation accuracy (0.771) but drops to L3+ 5, L4+ 4, L5+ 1 vs ET "
        "15/13/2.",
        "",
        "No substrate passed a selective >=80% precision at >=25% coverage "
        "cross-fit gate on any 5-seed block; a clean unburned TEST is **not** "
        "warranted from this line. Reusable adapter code remains in the script.",
        "",
        "## 1. Computers (official TRAIN n=250, T=720, K=2; 5 seeds, 60 cards/block)",
        "",
        "Reference baselines are the exact same-protocol Computers 5-seed blocks "
        "from `artifacts/replication_candidate_2026_12_19/report.json` (same "
        "seeds 20262101..05, `short7/mixed`, `selection=\"working\"`, "
        "`candidate_selection=\"length_balanced\"`). Local-substrate rows are "
        "from this report (`mixed_b25`). Top25 W is seed-stratified "
        "(k=3/seed=15/60); W1 = W>=1.0.",
        "",
    ]
    comp_rows = [
        ref_comp["extra_trees_current12"], ref_comp["logreg_flat"],
        ref_comp["mlp_flat"],
    ] + [x for x in all_rows["computers"] if x["seeds"] == 5 and x["config"] == "mixed_b25"]
    lines += fmt_table(comp_rows)
    lines += [
        "",
        "1-seed Computers screens (`mixed_b25`, seed 20262101) also include: "
        "`mlp_mix_k4_f4` (val 0.653, issued 12, L3+ 1, L4+ 1, L5+ 1) and "
        "MiniRocket-2000 / MultiRocket-500 / MultiRocket-1000 (val 0.72 / 0.76 / "
        "0.773; issued 5 / 5 / 4; L3+ 1 / 1 / 1; L4+ 1 / 1 / 0; L5+ 0) — "
        "high accuracy, poor local counterfactual validity. `short7_b25` "
        "1-seed screens for local models were much weaker than mixed "
        "(`et_local_k12_f4`: issued 1, L3+ 0; `et_mix_k4_f4`: issued 4, L3+ 0; "
        "`logreg_mix_k4_f4`: issued 11, L3+ 4, L4+ 4, L5+ 2; "
        "`logreg_local_k12_f4`: issued 6, L3+ 5, L4+ 2, L5+ 1).",
        "",
        "## 2. RefrigerationDevices (official TRAIN n=375, T=720, K=3; 5 seeds, 60 cards/block)",
        "",
        "All rows below were rerun in this study on identical seeds "
        "20262101..05 with explicit leak-free `selection=\"working\"` and "
        "`candidate_selection=\"length_balanced\"` (`mixed_b25`), including the "
        "three baselines for apples-to-apples pairing. The existing weak-T=720 "
        "report used different seeds/flags and is only contextual.",
        "",
    ]
    refr_rows = all_rows["refrigeration_devices"]
    refr_rows = [x for x in refr_rows if x["seeds"] == 5 and x["config"] == "mixed_b25"]
    lines += fmt_table(refr_rows)
    lines += [
        "",
        "1-seed Refrigeration `mixed_b25` screen additions: MultiRocket-500 "
        "(val 0.699, issued 8, L3+ 2, L4+ 0, L5+ 0), MiniRocket-2000 (val 0.752, "
        "issued 8, L3+ 4, L4+ 1, L5+ 0), `mlp_mix_k4_f4` (val 0.531, issued 12, "
        "L3+ 1, L4+ 0, L5+ 0), `logreg_mix_k8_f4` (val 0.558, issued 12, L3+ 1, "
        "L4+ 1, L5+ 0), `et_mix_k8_f4` / `et_mix_k12_f4` (L3+ 0, L4+ 0). "
        "`short7_b25` 1-seed screens collapsed (`et_local_k12`: issued 1, L3+ 1; "
        "`et_mix_k4`: issued 1, L3+ 0; `logreg_local_k12`: issued 5, L3+ 0; "
        "`logreg_mix_k4`: issued 12, L3+ 0, L4+ 0).",
        "",
        "## 3. ScreenType (official TRAIN n=375, T=720, K=3; 1-seed exploratory screen only)",
        "",
        "The initial `mixed_b25` screen was run for baselines and four local "
        "candidates; because it showed the same accuracy/validity trade-off "
        "rather than a simultaneous gain over both baselines, 5-seed blocks "
        "were not run. Numbers are 12 cards at seed 20262101 and are not "
        "confirmatory. On this single seed `et_mix_k4_f4` has a small "
        "non-confirmatory edge over ET (val 0.513 vs 0.487; L3+ 4 vs 3; "
        "L4+ 4 vs 3) but remains far below flat MLP/logreg raw validity "
        "(L3+/L4+/L5+ 6/6/4 and 6/5/0).",
        "",
    ]
    st_rows = [x for x in all_rows["screen_type"] if x["seeds"] == 1 and x["config"] == "mixed_b25"]
    lines += fmt_table(st_rows)
    lines += [
        "",
        "## 4. Cross-fitted working-only selective policy (secondary)",
        "",
        "For 5-seed blocks, working-only pre-verification features "
        "(probabilities/margins before/after, target margins, working min "
        "margin, interval geometry, working candidate counts; W and all "
        "held-out gate indicators excluded) were fit with in-fold median+z-score "
        "and L2 LogisticRegression(C=0.1) on issued training rows. LOSO = "
        "leave-one-seed-out with seed-stratified top-25% (3/seed, 15 total); "
        "WG = window-grouped GroupKFold by original TRAIN window index with "
        "pooled top-15; gf_min = gate-free simple `min(working min margin, "
        "target margin after)` seed-stratified top-25%. All entries are hits/15 "
        "for L3+/L4+; none approaches the >=80% (12/15) selective gate.",
        "",
        "| Dataset | Model | Val acc | L3+ | L4+ | W1 L3+ | Top25 W L3+ | LOSO L3+ | WG L3+ | gf_min L3+ | LOSO L4+ | WG L4+ | gf_min L4+ |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in ("computers", "refrigeration_devices"):
        for x in all_rows[ds]:
            if x["seeds"] != 5 or x["config"] != "mixed_b25":
                continue
            lines.append(
                f"| {ds} | {x['model']} | {x['val_acc']:.3f} | {x['L3']} | "
                f"{x['L4']} | {x['W1_L3_prec']:.3f}@{x['W1_L3_cov']:.2f} | "
                f"{x['top25_seed_L3_hits']}/15 | {x['loso3']}/15 | "
                f"{x['wg3']}/15 | {x['gf3']}/15 | {x['loso4']}/15 | "
                f"{x['wg4']}/15 | {x['gf4']}/15 |"
            )
    lines += [
        "",
        "For reference, the existing Computers fixed SC-core cross-fit recipe "
        "also failed the same >=80% selective gate in both schemes: logreg_flat "
        "mixed 32/48 = 66.7% @ 80.0% coverage (LOSO), 32/49 = 65.3% @ 81.7% "
        "(WG); mlp_flat 55.1%/53.1%; extra_trees_current12 33.3%/33.3% @ 25% "
        "coverage. Our local-substrate cross-fit numbers are lower still, "
        "except that `et_local_k12_f4` on Computers reaches 9/15 LOSO and "
        "8/15 WG (60%/53%, below 80%).",
    ]
    # Failure-reason highlights for key blocks.
    lines += [
        "",
        "## 5. Failure reasons and runtime notes (5-seed blocks)",
        "",
    ]
    def find_row(ds, model, seeds=5, config="mixed_b25"):
        for x in all_rows[ds]:
            if x["model"] == model and x["seeds"] == seeds and x["config"] == config:
                return x
        return None
    bullets = [
        ("computers", "extra_trees_current12", "5"),
    ]
    for ds, model in [
        ("computers", "et_local_k12_f4"), ("computers", "logreg_local_k12_f4"),
        ("computers", "logreg_mix_k4_f4"), ("computers", "et_mix_k4_f4"),
        ("refrigeration_devices", "extra_trees_current12"),
        ("refrigeration_devices", "logreg_flat"),
        ("refrigeration_devices", "mlp_flat"),
        ("refrigeration_devices", "logreg_local_k12_f4"),
        ("refrigeration_devices", "et_mix_k4_f4"),
    ]:
        x = find_row(ds, model)
        if x:
            lines.append(
                f"- {ds} / {model}: val {x['val_acc']:.3f}, "
                f"issued {x['issued']}/60, L3+ {x['L3']}, L4+ {x['L4']}, "
                f"L5+ {x['L5']}, fail={x['fail']}, "
                f"mean calls {x['calls']:.0f}, {x['sec']:.2f} s/card."
            )
    lines += [
        "",
        "Wall time for this study was dominated by 5-seed ET/local-ET blocks "
        "(~0.7-1.7 s/card) and 1-seed Rocket screens (1.2-3.4 s/card for "
        "MultiRocket; local LogReg ~0.4-0.9 s/card). All single-thread BLAS/"
        "OMP/MKL environment variables were set; MultiRocket/MiniRocket used "
        "aeon `n_jobs=-1` (about 10x faster than `n_jobs=1` on 5000-window "
        "batches), and ET used sklearn `n_jobs=-1`.",
        "",
        "## 6. Answers to the research question",
        "",
        "1. **Accuracy gain?** Local LogReg/MLP clearly raises validation "
        "accuracy over flat models on T=720 (e.g., Computers 0.563-0.693 vs "
        "0.461-0.485; Refrigeration 0.565-0.619 vs 0.352-0.386). Local ET "
        "nearly matches global ET validation accuracy on Refrigeration (0.694 vs "
        "0.703) and equals it on Computers for `et_mix_k4_f4` (0.771 vs 0.771), "
        "but does not exceed global ET on Computers; Rocket+linear exceeds ET "
        "accuracy in pre-screen (up to 0.819 Computers) but not in BEACON "
        "card validity.",
        "2. **Validity/selectivity gain?** Local ET improves selectivity over "
        "global ET on Computers (`et_local_k12_f4`: W1 L3+ 0.59@37%, seeded "
        "top-25% 7/15 (pooled 8/15), L5+ 5/60 vs ET 2/60) and modestly improves L3+/L4+/L5+ over ET "
        "on Refrigeration (`et_mix_k4_f4`: 6/5/2 vs 5/2/0) — but none reaches "
        "the flat LogReg/MLP raw validity counts (Computers logreg flat "
        "32 L3+/31 L4+/11 L5+, Refrigeration logreg flat 19/19/3 and MLP "
        "15/15/8). Cross-fit selective top-25% precision never reaches 80%.",
        "3. **Both simultaneously?** **No.** No substrate improves both "
        "accuracy and verified-card validity/selectivity against both "
        "baseline families; improvements are trade-off/one-axis only. The "
        "closest balanced substrates are `et_local_k12_f4` on Computers "
        "(high selective precision + L5+, accuracy between ET and flat, but "
        "raw L3+/L4+ below flat) and `et_mix_k4_f4` on Refrigeration "
        "(~ET accuracy and slightly better ET validity, but far below flat "
        "validity).",
        "4. **Recommendation:** record a negative result for the combined "
        "claim; do not freeze/open a clean TEST protocol from this substrate "
        "line. If revisited, test a substrate that preserves high-frequency "
        "local detail while gaining global-ET accuracy (e.g., multi-scale "
        "local bins with learned attention or supervised local-segment "
        "selection), and pre-specify an independent selective gate before "
        "any new TEST.",
        "",
        "## Caveats",
        "",
        "- Exploratory TRAIN-only study; seeds reuse overlapping official "
        "TRAIN windows; Wilson/marginal CIs in report.json treat cards as "
        "independent. Screening selected configs/model families post-hoc "
        "from TRAIN accuracy probes; 5-seed blocks are not confirmatory.",
        "- Computers baselines are reused from the exact same-protocol "
        "replication report; Refrigeration baselines were rerun here with "
        "paired seeds. Refrigeration existing weak-T=720 report used different "
        "seeds and is only context. ScreenType is 1-seed exploratory only.",
        "- Rocket pre-screen accuracy numbers (5-seed) are model-accuracy "
        "probes without full BEACON cards; only 1-seed BEACON screens were "
        "run for Rocket wrappers due to ~1-3 s/card runtime.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    # Save normalized machine-readable comparison analysis alongside raw report.
    analysis = {
        "computers_5seed_reference_plus_local": comp_rows,
        "refrigeration_5seed": refr_rows,
        "screen_type_1seed": st_rows,
    }
    (OUT / "comparison.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(json.dumps({"written": [str(OUT / "summary.md"), str(OUT / "comparison.json")]}))


if __name__ == "__main__":
    main()
