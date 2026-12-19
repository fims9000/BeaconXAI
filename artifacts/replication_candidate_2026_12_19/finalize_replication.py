#!/usr/bin/env python3
"""Fit/freeze the fixed SC-core logistic+isotonic selective policy for a
gate-passing replication candidate block (official TRAIN only).

Same recipe only: 12 SC-core features -> median impute + z-score ->
L2 LogisticRegression(C=0.03, max_iter=2000, solver="lbfgs", random_state=0)
-> isotonic calibration on 5-fold leave-one-seed-out OOF issued probabilities
-> threshold 0.50 plus top-up to ceil(0.25*n). No C/feature/threshold tuning.
Writes selective_model_<dataset>_<model>_<config>.json,
final_policy_report.json, and frozen_protocol_draft_<dataset>.md.
Official TEST is never loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import analyze_replication as A  # noqa: E402

DEFAULT_OUT = HERE
C_FIXED = 0.03
THRESHOLD = 0.5
MIN_COVERAGE = 0.25

PUBLIC = {
    "proximal_phalanx_tw": {
        "aeon_name": "ProximalPhalanxTW", "train": 400, "test": 205,
        "T": 80, "K": 6, "C": 1, "test_per_class": 205 / 6,
        "family": "bone-age phalanx image family (related to MPAG/PPAG/PPOC/PhalangesOutlinesCorrect; own TEST unburned)",
        "mentions": "requested start candidate; prior TRAIN-only fresh-search/next-clean development; own TEST unburned",
    },
    "computers": {
        "aeon_name": "Computers", "train": 250, "test": 250,
        "T": 720, "K": 2, "C": 1, "test_per_class": 125.0,
        "family": "UCR DEVICE family (related to burned ScreenType/LargeKitchenAppliances/ElectricDevices; own TEST unburned)",
        "mentions": "requested start candidate; prior TRAIN-only fresh-search/next-clean development; own TEST unburned",
    },
    "distal_phalanx_outline_age_group": {
        "aeon_name": "DistalPhalanxOutlineAgeGroup", "train": 400, "test": 139,
        "T": 80, "K": 3, "C": 1, "test_per_class": 139 / 3,
        "family": "bone-age phalanx image family (related to MPAG/PPAG/PPOC/PhalangesOutlinesCorrect; own TEST unburned)",
        "mentions": "fresh unmentioned dataset (zero whole-name repo mentions before this directory); own TEST unburned",
    },
    "semg_hand_subject_ch2": {
        "aeon_name": "SemgHandSubjectCh2", "train": 450, "test": 450,
        "T": 1500, "K": 5, "C": 1, "test_per_class": 90.0,
        "family": "SemgHand EMG spectrogram family (related to SemgHandMovementCh2 used TRAIN-only in earlier card line; own TEST unburned)",
        "mentions": "fresh unmentioned dataset (zero whole-name repo mentions before this directory); own TEST unburned",
    },
}


def _binom_power(n: int, p0: float = 0.20, alpha: float = 0.05,
                 p_alt=(0.30, 0.40, 0.50, 0.55)) -> dict[str, Any]:
    k_crit = None
    for k in range(n + 1):
        if float(binom.sf(k - 1, n, p0)) <= alpha:
            k_crit = k
            break
    return {
        "n": int(n), "H0_p": float(p0), "alpha_one_sided": float(alpha),
        "critical_k_exact": k_crit,
        "critical_rate": (k_crit / n) if k_crit is not None else None,
        "power": {
            f"true_p_{p:.2f}": float(binom.sf(k_crit - 1, n, p)) if k_crit is not None else None
            for p in p_alt
        },
    }


def _fit_final_model(rows: list[dict[str, Any]], names: list[str], label: str, C: float) -> dict[str, Any]:
    """Exact frozen final fit from next_clean_candidate/finalize_policy.py."""
    X = A._build_matrix(rows, names)
    y = np.asarray([int(r["labels"][label]) for r in rows], dtype=int)
    issued = np.asarray([bool(r["labels"]["issued"]) for r in rows], dtype=bool)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_iss = X[issued]
    Xf = np.where(np.isfinite(X_iss), X_iss, med[None, :])
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    keep = sd > 1e-8
    Xs = (Xf[:, keep] - mu[keep]) / sd[keep]
    clf = LogisticRegression(C=float(C), max_iter=2000, solver="lbfgs", random_state=0)
    clf.fit(Xs, y[issued])
    # Cross-fitted OOF raw probabilities for isotonic calibration.
    seeds = [int(r["seed"]) for r in rows]
    oof = np.full(len(rows), -1.0, dtype=float)
    for s in sorted(set(seeds)):
        te = np.asarray([i for i, v in enumerate(seeds) if v == s], dtype=int)
        tr = np.asarray([i for i, v in enumerate(seeds) if v != s], dtype=int)
        iss = tr[issued[tr]]
        m = A._prep_fit(X[iss], y[iss], C)
        pr = A._predict(m, X[te])
        oof[te] = np.where(issued[te], pr, -1.0)
    iss_idx = np.flatnonzero(issued)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(oof[iss_idx], y[iss_idx])
    # Apparent TRAIN diagnostic of the frozen model (optimistic; model fitted
    # on the same rows).
    pred_issued = clf.predict_proba(Xs)[:, 1]
    pred_all = np.full(len(rows), -1.0, dtype=float)
    pred_all[iss_idx] = pred_issued
    cal_all = np.full(len(rows), -1.0, dtype=float)
    iso_pred = np.asarray(iso.predict(np.clip(pred_issued, 0.0, 1.0)), dtype=float)
    cal_all[iss_idx] = np.clip(iso_pred, 1e-6, 1 - 1e-6)
    sel = issued & (cal_all >= THRESHOLD - 1e-12)
    labels_all = {
        "L3": np.asarray([int(r["labels"]["L3"]) for r in rows], dtype=int),
        "L4": np.asarray([int(r["labels"]["L4"]) for r in rows], dtype=int),
        "L5": np.asarray([int(r["labels"]["L5"]) for r in rows], dtype=int),
    }
    seeds_list = [int(r["seed"]) for r in rows]
    true_classes = np.asarray([int(r["true_class"]) for r in rows], dtype=int)
    topup_diag = A._select_threshold_topup(
        cal_all, issued, labels_all, seeds_list, true_classes,
        tau=THRESHOLD, min_coverage=MIN_COVERAGE,
    )
    return {
        "feature_names": list(names),
        "label": label,
        "C": float(C),
        "median": [float(v) for v in med],
        "mean": [float(v) for v in mu],
        "sd": [float(v) for v in sd],
        "keep": [bool(v) for v in keep],
        "coef_standardized": [float(v) for v in clf.coef_[0]],
        "intercept_standardized": float(clf.intercept_[0]),
        "isotonic_X": [float(v) for v in np.asarray(iso.X_thresholds_, dtype=float)],
        "isotonic_y": [float(v) for v in np.asarray(iso.y_thresholds_, dtype=float)],
        "isotonic_OOF_fit_scores_note": "fit on 5-fold leave-one-seed-out OOF logistic probabilities of issued TRAIN cards",
        "threshold": float(THRESHOLD),
        "topup_rule": {
            "min_coverage": float(MIN_COVERAGE),
            "rule": "if fewer than ceil(0.25*n) cards have calibrated probability >= 0.50, add highest-calibrated-probability unselected cards until exactly ceil(0.25*n) are selected; unissued cards score -1; ties broken stably by case_index",
        },
        "apparent_train_diagnostic_only": {
            "n": len(rows), "issued": int(issued.sum()),
            "selected_calibrated_ge_0.5": int(sel.sum()),
            "coverage": float(sel.sum() / len(rows)),
            "hits": int(y[sel].sum()),
            "precision": float(y[sel].sum() / sel.sum()) if sel.sum() else None,
            "wilson": A._wilson(int(y[sel].sum()), int(sel.sum())),
            "hits_by_true_class": {
                str(c): int(y[sel & (true_classes == c)].sum())
                for c in sorted(set(int(v) for v in true_classes))
            },
            "with_topup": {
                "selected": topup_diag["selected"],
                "hits": topup_diag["L3_hits"],
                "coverage": topup_diag["coverage"],
                "precision": topup_diag["L3_precision"],
                "wilson": topup_diag["L3_precision_wilson_95"],
                "topup_used": topup_diag["topup_used"],
                "topup_added": topup_diag["topup_added"],
                "hits_by_true_class": topup_diag["hits_by_true_class"],
            },
            "note": "in-sample logistic predictions; optimistic, not the dev estimate",
        },
    }


def _write_draft(path: Path, *, payload: dict[str, Any], block_path: Path,
                 block_sha: str, artifact: dict[str, Any], artifact_sha: str,
                 analysis: dict[str, Any], public: dict[str, Any],
                 model_artifact_name: str) -> None:
    ds = payload["dataset"]
    aeon = payload["aeon_name"]
    model = payload["model"]
    cfg = payload["config_name"]
    lengths = payload["config"]["lengths"]
    K = public["K"]
    test_size = public["test"]
    tpc = public["test_per_class"]
    expected_n = 20 * K
    n_min = int(math.ceil(0.8 * expected_n))
    loso = analysis["fixed_recipe"]["loso"]
    wg = analysis["fixed_recipe"]["window_grouped"]
    loso_raw = loso["isotonic_threshold_0.5_raw"]
    loso_tp = loso["isotonic_threshold_0.5_topup"]
    wg_raw = wg["isotonic_threshold_0.5_raw"]
    wg_tp = wg["isotonic_threshold_0.5_topup"]
    w1 = analysis["w_thresholds"]["L3"]["1.00"]
    w25 = analysis["simple_scores"]["W"]["L3_top25_seed_stratified"]
    raw_t25 = loso["top25_seed_stratified"]
    iso_t25 = loso["isotonic_top25_seed_stratified"]

    def fmt_p(p):
        return "n/a" if p is None else f"{100*p:.1f}%"

    def fmt_w(w):
        if not w:
            return "n/a"
        return f"{100*w['low']:.1f}–{100*w['high']:.1f}%"

    lines = []
    lines.append(f"# FROZEN PROTOCOL DRAFT (NOT EXECUTED): {aeon} official TEST\n")
    lines.append("Status: **draft only — NOT frozen, NOT executed, official TEST never loaded.**")
    lines.append("Prepared for later review and a single one-shot confirmatory run. It becomes")
    lines.append(f"frozen only at commit time before any call to `load_classification(name=\"{aeon}\", split=\"test\")`.")
    lines.append("After that single opening, this dataset's official TEST is burned for exploratory")
    lines.append("tuning. All development evidence below is official **TRAIN only**")
    lines.append("(`official_test_arrays_read: false`; loader rejects any split other than `\"train\"`).\n")
    lines.append("## 1. Dataset, public metadata, and unburned check\n")
    lines.append(f"- Dataset: official UCR/UEA `{aeon}` ({public['family']}).")
    lines.append(f"- Public metadata (metadata table only; TEST arrays not opened): TrainSize={public['train']}, "
                 f"TestSize={test_size}, Length={public['T']}, NumberClasses={K}, Channels={public['C']}; "
                 f"public average TEST {tpc:.1f} windows/class (>=20 requirement).")
    lines.append(f"- Unburned check (19 Dec 2026): {public['mentions']}; no entry in `artifacts/burned_tests.md`; "
                 "no report with `official_test_arrays_read: true` mentions it. Any `*_TEST.ts` file in the aeon cache "
                 "is an unread download side effect of TRAIN loading.\n")
    lines.append("## 2. Development disclosure (official TRAIN only)\n")
    lines.append(f"Development evaluated all four replication candidates x three models x two configs "
                 f"(24 blocks, 60 donor-isolated TRAIN cards/block, seeds 20262101..20262105) with explicit "
                 f"`selection=\"working\"` and `candidate_selection=\"length_balanced\"`. Full per-block results: "
                 f"`artifacts/replication_candidate_2026_12_19/report.json` and `summary.md`.\n")
    lines.append(f"Gate-passing primary block for this draft: **{aeon} / {model} / {cfg} / "
                 f"length_balanced / selection=\"working\"**.\n")
    lines.append(f"- L3+ valid portable: **{analysis['L3_count']}/{analysis['n_pairs']} = {100*analysis['L3_rate']:.1f}%** "
                 f"(Wilson 95% CI {fmt_w(analysis['L3_wilson_95'])}).")
    lines.append(f"- L4+ strong_except_delay: **{analysis['L4_count']}/{analysis['n_pairs']} = {100*analysis['L4_rate']:.1f}%** "
                 f"(Wilson {fmt_w(analysis['L4_wilson_95'])}); L5+ strong_with_delay: "
                 f"**{analysis['L5_count']}/{analysis['n_pairs']} = {100*analysis['L5_rate']:.1f}%** "
                 f"(Wilson {fmt_w(analysis['L5_wilson_95'])}); issued {analysis['issued_count']}/{analysis['n_pairs']} "
                 f"= {100*analysis['issued_rate']:.1f}%.")
    lines.append(f"- Model validation accuracy mean {analysis['model_accuracy']['val_accuracy_mean']:.3f}, "
                 f"donor accuracy {analysis['model_accuracy']['donor_accuracy_mean']:.3f}; "
                 f"mean {analysis['mean_model_calls']:.0f} model calls/card, "
                 f"{analysis['mean_seconds_per_card']:.2f} s/card; "
                 f"{analysis['n_unique_train_windows']} unique TRAIN windows across 60 cards.")
    lines.append(f"- Per-class (n, issued, L3+, L4+, L5+): " + "; ".join(
        f"class{k}: {v['n']}, {v['issued']}, {v['L3']}, {v['L4']}, {v['L5']}"
        for k, v in sorted(analysis["per_class"].items(), key=lambda kv: int(kv[0]))
    ) + ".")
    lines.append(f"- Simple selective policies (L3+): `W>=1` {w1['hits']}/{w1['selected']} = "
                 f"{fmt_p(w1['precision'])} at coverage {fmt_p(w1['coverage'])} (Wilson {fmt_w(w1['precision_wilson_95'])}); "
                 f"seed-stratified top-25% W {w25['hits']}/{w25['k']} = {fmt_p(w25['precision'])}; "
                 f"SC-core raw top-25% LOSO {raw_t25['hits']}/{raw_t25['k']}; "
                 f"SC-core isotonic top-25% LOSO {iso_t25['hits']}/{iso_t25['k']}.")
    lines.append(f"- **Fixed SC-core calibrated policy (C=0.03, isotonic, threshold 0.50 + top-up):**")
    lines.append(f"  - LOSO cross-fit: threshold-only {loso_raw['hits']}/{loso_raw['selected']} = "
                 f"{fmt_p(loso_raw['precision'])} at coverage {fmt_p(loso_raw['coverage'])}; "
                 f"with top-up {loso_tp['L3_hits']}/{loso_tp['selected']} = {fmt_p(loso_tp['L3_precision'])} "
                 f"at coverage {fmt_p(loso_tp['coverage'])} (Wilson {fmt_w(loso_tp['L3_precision_wilson_95'])}), "
                 f"per-seed {[ (v['selected'], v['hits_L3']) for v in loso_tp['per_seed'].values() ]}, "
                 f"hits by class {loso_tp['hits_by_true_class']}.")
    lines.append(f"  - Window-grouped cross-fit: threshold-only {wg_raw['hits']}/{wg_raw['selected']} = "
                 f"{fmt_p(wg_raw['precision'])} at coverage {fmt_p(wg_raw['coverage'])}; "
                 f"with top-up {wg_tp['L3_hits']}/{wg_tp['selected']} = {fmt_p(wg_tp['L3_precision'])} "
                 f"at coverage {fmt_p(wg_tp['coverage'])} (Wilson {fmt_w(wg_tp['L3_precision_wilson_95'])}), "
                 f"per-seed {[ (v['selected'], v['hits_L3']) for v in wg_tp['per_seed'].values() ]}, "
                 f"hits by class {wg_tp['hits_by_true_class']}.")
    lines.append(f"  - Gate flags: primary cross-fit both CV = {analysis['gate']['primary_crossfit_both_cv']}; "
                 f"robust seed/class both CV = {analysis['gate']['robust_seed_class_both_cv']} "
                 f"(requires L3+>=30%, both CV precision>=80% at coverage>=25%, >=3/5 seeds >=80%, "
                 f">=2 true classes with hits).\n")
    lines.append("## 3. Frozen TRAIN split and model for card generation (official TRAIN only)\n")
    lines.append(f"1. Load official TRAIN once via strict loader `aeon.datasets.load_classification(name=\"{aeon}\", "
                 f"split=\"train\")` ({public['train']} windows x {public['C']} channel x {public['T']}); map sorted "
                 f"unique TRAIN labels to 0..{K-1}. The loader must reject any split != \"train\" before calling aeon.")
    lines.append("2. Stratified 70/30 TRAIN split seed `20262101` -> `tr`, `va` (va only for model diagnostics; never used for card selection).")
    lines.append("3. Stratified 70/30 of `tr`, seed `20262102` -> disjoint `fit_idx` (model fitting only) and `donor_idx` (BeaconExplainer donor bank/calibration only).")
    if model == "extra_trees_current12":
        lines.append("4. **Primary model `extra_trees_current12`:** `FeatureExtraTrees(300, seed=20261219)` fitted on `fit_idx` only (12 current-window features; frozen factory from `scripts/build_counterfactual_card.py`).")
    elif model == "logreg_flat":
        lines.append("4. **Primary model `logreg_flat`:** `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500, random_state=0), scale=True)` fitted on `fit_idx` only.")
    elif model == "mlp_flat":
        lines.append("4. **Primary model `mlp_flat`:** `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,), max_iter=80, early_stopping=True, random_state=0), scale=True)` fitted on `fit_idx` only.")
    lines.append(f"5. **BeaconExplainer config (primary):** `lengths={tuple(int(v) for v in lengths)}`, "
                 f"`budget=25`, `n_random=100`, `specificity_threshold=0.10`, `selector=\"ranked_cal\"`, "
                 f"`max_intervals=1`, `beam_width=15`, `max_changed_fraction=0.35`, `noise_repeats=5`, "
                 f"`delay_fraction=0.10`, `candidate_selection=\"length_balanced\"`, per-case "
                 f"`config.seed = 20262101 + case_index` (case_index 0..n-1 in frozen TEST sample order).")
    lines.append("6. For each TEST case call explicitly `explain_best_target(window, source_id=case_index, "
                 "selection=\"working\")`. The returned card's gates/levels are evaluation outcomes only, never inputs to the selective policy.")
    other_cfg = "mixed_b25" if cfg == "short7_b25" else "short7_b25"
    # compute other config lengths using run_dev helper if known T
    lengths_other = None
    if payload["T"] == 720:
        lengths_other = (5, 7, 9, 12, 16, 20, 24, 36, 58, 79, 115, 158, 216) if other_cfg == "mixed_b25" else (5, 7, 9, 12, 16, 20, 24)
    elif other_cfg == "short7_b25":
        lengths_other = (5, 7, 9, 12, 16, 20, 24)
    else:
        cap = max(2, int(0.35 * int(payload["T"])))
        vals = list((5, 7, 9, 12, 16, 20, 24))
        for f in (0.05, 0.08, 0.11, 0.16, 0.22, 0.30):
            vals.append(max(2, min(cap, int(round(float(f) * int(payload["T"]))))))
        lengths_other = tuple(sorted(set(int(v) for v in vals)))
    lines.append(f"7. Secondary exploratory config `{other_cfg}` (lengths `{tuple(int(v) for v in lengths_other)}`; "
                 f"same model/donor/splits/TEST cases); descriptive only, no primary claim.\n")
    lines.append("## 4. Frozen selective policy (SC-core logistic + isotonic, threshold 0.50 + top-up)\n")
    lines.append(f"Training source: official-TRAIN donor-isolated feature file `{block_path.relative_to(ROOT)}` "
                 f"(SHA-256 `{block_sha}`; {payload['n_pairs']} pairs, 5 seeds, "
                 f"{sum(1 for r in payload['rows'] if r['labels']['issued'])} issued; official TRAIN only).\n")
    lines.append(f"Frozen model artifact: `{model_artifact_name}` (SHA-256 `{artifact_sha}`). It was fitted as follows "
                 "and must not be refitted/tuned after TEST:")
    lines.append(f"- Features (12, ordered): " + ", ".join(f"`{n}`" for n in artifact["feature_names"]) + ". "
                 "All are working-card observables; no gate indicator, W component, randomness/flip rate, "
                 "seam/noise/minimal/transport/delay gate, or heldout donor feature enters the vector. Unissued cards "
                 "are not used for fitting and receive score -1.")
    lines.append(f"- Preprocessing: per-feature median imputation and z-scoring fitted in-fold for cross-fit; "
                 f"for the frozen model, median imputed from TRAIN development matrix (exact median/mean/sd in JSON) "
                 f"and mean/sd on the issued TRAIN cards (all {sum(artifact['keep'])}/12 kept in JSON).")
    lines.append(f"- Classifier: L2 `LogisticRegression(C=0.03, max_iter=2000, solver=\"lbfgs\", random_state=0)` on "
                 f"standardized features; standardized coefficients `{[round(v, 5) for v in artifact['coef_standardized']]}`, "
                 f"intercept `{artifact['intercept_standardized']:.5f}`.")
    lines.append(f"- Calibration: `IsotonicRegression(out_of_bounds=\"clip\", y_min=0, y_max=1)` fitted on 5-fold "
                 f"leave-one-seed-out out-of-fold logistic probabilities of the issued TRAIN cards; knots X "
                 f"`{[round(v, 5) for v in artifact['isotonic_X']]}`, Y `{[round(v, 5) for v in artifact['isotonic_y']]}` "
                 f"(full precision and exact arrays in JSON).")
    lines.append("- Selection rule on TEST: compute calibrated probability for each sampled card (unissued = -1); "
                 "select all cards with calibrated probability >= 0.50. **Pre-specified top-up safeguard:** if fewer "
                 f"than `ceil(0.25*n)` cards are selected, add highest-calibrated-probability unselected cards (ties "
                 f"broken by case_index) until exactly `ceil(0.25*n)` are selected. Report final selected set, coverage, "
                 "precision, Wilson CI; no post-TEST threshold change.\n")
    lines.append("Development estimates for the frozen procedure (optimistic; see risks):")
    lines.append(f"LOSO {loso_tp['L3_hits']}/{loso_tp['selected']} = {fmt_p(loso_tp['L3_precision'])} at coverage "
                 f"{fmt_p(loso_tp['coverage'])}; window-grouped {wg_tp['L3_hits']}/{wg_tp['selected']} = "
                 f"{fmt_p(wg_tp['L3_precision'])} at coverage {fmt_p(wg_tp['coverage'])}. "
                 f"Top-25% by raw SC-core score: LOSO {raw_t25['hits']}/{raw_t25['k']}, WG "
                 f"{wg['top25_seed_stratified']['hits']}/{wg['top25_seed_stratified']['k']}.\n")
    lines.append("## 5. Frozen TEST sample rule and abort/power rule (single opening)\n")
    lines.append(f"1. Pre-opening public-metadata check: expected TestSize={test_size}, NumberClasses={K} -> average "
                 f"{tpc:.1f}/class >=20, so eligible. Do not inspect TEST class counts before the one-shot opening.")
    lines.append(f"2. Open official TEST exactly once after protocol commit; map labels with the frozen TRAIN mapping; "
                 f"if any unseen label occurs, abort and record an aborted report (no card evaluated) and mark TEST burned.")
    lines.append(f"3. For each true class c in 0..{K-1}, let `avail_c` be its TEST indices; draw "
                 f"`n_c = min(20, len(avail_c))` indices without replacement using "
                 f"`np.random.default_rng(20262101 + c).choice(avail_c, size=n_c, replace=False)`; sort indices "
                 f"within class; concatenate classes 0..{K-1} in order (expected n={expected_n} if each class has >=20).")
    lines.append(f"4. **Abort rule (no substitution):** before evaluating any card/model, abort and record an aborted "
                 f"burned report if any class has zero TEST windows, any `n_c < 8`, or total sampled `n < {n_min}` "
                 f"(80% of expected n={expected_n}; pre-specified power floor). No substituting extra cards from other classes.")
    lines.append("5. True labels are used only for stratified sampling and diagnostic metrics; cards receive only windows.\n")
    lines.append("### Power table (public metadata / exact one-sided binomial H0 p=0.20, alpha=0.05)\n")
    lines.append("| n | critical k | critical rate | power p=0.30 | power p=0.50 | power p=0.55 |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for n in sorted(set([n_min, expected_n])):
        pw = _binom_power(n)
        lines.append(f"| {n} | {pw['critical_k_exact']} | {pw['critical_rate']:.3f} | "
                     f"{pw['power']['true_p_0.30']:.3f} | {pw['power']['true_p_0.50']:.3f} | "
                     f"{pw['power']['true_p_0.55']:.3f} |")
    lines.append("")
    lines.append("## 6. Co-primary endpoints (primary model/config; both must succeed)\n")
    lines.append(f"1. **L3+ valid portable rate >= 30%:** L3+ = issued & `transport_pass` & `specificity_calibrated` "
                 f"(working-selected target, {model}, {cfg}, length_balanced). Require observed rate >= 0.30 and "
                 f"one-sided exact binomial test vs H0 p=0.20 at alpha=0.05 "
                 f"(`scipy.stats.binomtest(k, n, 0.20, alternative=\"greater\")`, p<0.05); at n={expected_n} "
                 f"critical k={_binom_power(expected_n)['critical_k_exact']}. Report Wilson 95% CI.")
    lines.append(f"2. **Selective L3+ precision >= 80% at coverage >= 25%:** selected set from the frozen SC-core logistic "
                 f"+ isotonic policy (threshold 0.50 plus pre-specified top-up). Require `selected/n >= 0.25` and "
                 f"`L3+ among selected / selected >= 0.80`. Report Wilson 95% CI and per-class composition.")
    lines.append("Both co-primary endpoints must succeed for a positive confirmatory claim; all outcomes and refusals "
                 "reported without suppression. If criterion 1 passes but criterion 2 fails, claim no positive result.\n")
    lines.append("## 7. Secondary endpoints (exploratory, no multiplicity-adjusted claims)\n")
    lines.append("- L4+ `strong_except_delay` and L5+ `strong_with_delay` rates (Wilson 95% CIs, exact p vs H0 0.20); "
                 "L0–L5 distribution; issued rate; failure reasons; per-class L3+/L4+/L5+ counts; TEST accuracy; "
                 "model calls/time; card counts.")
    lines.append("- Secondary selective policies on the same TEST cards: raw SC-core score top-25%, SC-core raw "
                 "threshold 0.6, `W>=1`, seed-stratified top-25% W; L4+/L5+ selective metrics; Brier/log-loss of "
                 "isotonic probabilities.")
    lines.append(f"- Secondary config `{other_cfg}` (same model/donor/splits/TEST cases): descriptive L3+/L4+/L5+, "
                 "issued, `W>=1`/top-25% W only; no model-based selective claim and no influence on primary decision.\n")
    lines.append("## 8. Risks and honesty constraints\n")
    lines.append("- Cross-fitted development estimates are optimistic: 60 cards come from overlapping TRAIN windows "
                 "across split seeds; window-grouped CV still reuses cards/models differently from a fresh TEST; "
                 "model/config/C/feature/policy were selected on the same official TRAIN development data; isotonic "
                 "calibration uses only the issued TRAIN cards; per-class heterogeneity and limited class counts are "
                 "real transport risks.")
    lines.append("- The frozen policy uses a single isotropic L2 logistic on 12 working-only features and fixed C=0.03/"
                 "threshold 0.50; no changes to features, C, calibration, threshold, or top-up rule are permitted after "
                 "opening TEST.")
    lines.append(f"- Expected n={expected_n} (cap 20/class); threshold 0.50 + top-up selects at least ceil(0.25*n); "
                 "Wilson intervals remain wide and will be reported. If TEST distribution shifts lower coverage, the "
                 "top-up guarantees coverage only at the cost of including lower-scoring cards.\n")
    lines.append("## 9. Output and governance\n")
    lines.append(f"- New output directory only (e.g. `artifacts/confirmatory_{ds}_test_<date>/report.json`), recording "
                 "protocol SHA-256, `official_test_arrays_read: true`, exact TEST sample indices/class counts, all card "
                 "outcomes, frozen model file SHA-256, and both co-primary results.")
    lines.append(f"- After the single opening, add {aeon} to `artifacts/burned_tests.md` before any further use. This "
                 "draft is not to be executed until separately reviewed and frozen.\n")
    path.write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--block", type=Path, required=True)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--artifact-name", type=str, default=None)
    p.add_argument("--draft-name", type=str, default=None)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    block_path = Path(args.block)
    raw = block_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw)
    if payload.get("official_test_arrays_read") is not False:
        raise ValueError("block not TRAIN-only")
    rows = payload["rows"]
    ds = payload["dataset"]
    if ds not in PUBLIC:
        raise ValueError(f"no public metadata entry for {ds}")
    public = PUBLIC[ds]
    names = payload["feature_groups"]["SC_core"]
    if names != A.SC_CORE:
        raise ValueError("SC_core feature order differs from frozen recipe")
    analysis = A.analyze_block(payload)
    if not analysis["gate"]["primary_crossfit_both_cv"]:
        print(json.dumps({"WARNING": "block does not pass primary cross-fit gate", "gate": analysis["gate"]}))
    model = _fit_final_model(rows, names, "L3", C_FIXED)
    model["training_source"] = {
        "block_path": str(block_path.relative_to(ROOT)),
        "block_sha256": sha,
        "n_pairs": len(rows),
        "n_issued_used_for_fit": int(sum(bool(r["labels"]["issued"]) for r in rows)),
        "n_L3_positive_among_issued": int(sum(int(r["labels"]["L3"]) for r in rows if r["labels"]["issued"])),
        "dataset": payload["dataset"],
        "aeon_name": payload["aeon_name"],
        "model": payload["model"],
        "config_name": payload["config_name"],
        "candidate_selection": payload["candidate_selection"],
        "target_selection": payload["target_selection"],
        "T": payload["T"],
        "C": payload["C"],
        "config": payload["config"],
        "seeds": payload["seeds"],
        "official_test_arrays_read": False,
    }
    artifact_name = args.artifact_name or f"selective_model_{ds}_{payload['model']}_{payload['config_name']}.json"
    artifact_path = out / artifact_name
    artifact_bytes = (json.dumps(model, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode()
    artifact_path.write_bytes(artifact_bytes)
    artifact_sha = hashlib.sha256(artifact_bytes).hexdigest()
    K = public["K"]
    expected_n = 20 * K
    n_min = int(math.ceil(0.8 * expected_n))
    loso_tp = analysis["fixed_recipe"]["loso"]["isotonic_threshold_0.5_topup"]
    wg_tp = analysis["fixed_recipe"]["window_grouped"]["isotonic_threshold_0.5_topup"]
    power = {
        "primary_L3_criterion": {
            "expected_n": expected_n,
            "abort_n_min": n_min,
            "table": {
                str(n): _binom_power(n)
                for n in sorted(set([n_min, expected_n, int(math.ceil(0.9 * expected_n))]))
            },
        },
        "selective_policy_power_note": {
            "dev_crossfit_coverage_loso": loso_tp["coverage"],
            "dev_crossfit_coverage_wg": wg_tp["coverage"],
            "dev_precision_loso": loso_tp["L3_precision"],
            "dev_precision_wg": wg_tp["L3_precision"],
        },
    }
    report = {
        "protocol": "artifacts/replication_candidate_2026_12_19/protocol.md",
        "official_test_arrays_read": False,
        "loader_rejects_non_train": True,
        "block": {
            "block_key": payload["block_key"],
            "file": str(block_path),
            "sha256": sha,
            "dataset": payload["dataset"],
            "aeon_name": payload["aeon_name"],
            "model": payload["model"],
            "config_name": payload["config_name"],
            "candidate_selection": payload["candidate_selection"],
            "target_selection": payload["target_selection"],
            "n_pairs": len(rows),
            "n_unique_train_windows": int(len(set(int(r["va_index"]) for r in rows))),
        },
        "analysis": analysis,
        "fixed_C_0.03_crossfit": {
            "loso": {
                "top25_L3": analysis["fixed_recipe"]["loso"]["top25_seed_stratified"],
                "iso05_raw": analysis["fixed_recipe"]["loso"]["isotonic_threshold_0.5_raw"],
                "iso05_topup": loso_tp,
            },
            "window_grouped": {
                "top25_L3": analysis["fixed_recipe"]["window_grouped"]["top25_seed_stratified"],
                "iso05_raw": analysis["fixed_recipe"]["window_grouped"]["isotonic_threshold_0.5_raw"],
                "iso05_topup": wg_tp,
            },
        },
        "final_frozen_model": model,
        "artifact_file": artifact_name,
        "artifact_sha256": artifact_sha,
        "power": power,
    }
    (out / "final_policy_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    )
    draft_name = args.draft_name or f"frozen_protocol_draft_{ds}.md"
    draft_path = out / draft_name
    _write_draft(
        draft_path, payload=payload, block_path=block_path, block_sha=sha,
        artifact=model, artifact_sha=artifact_sha, analysis=analysis,
        public=public, model_artifact_name=artifact_name,
    )
    print(json.dumps({
        "artifact": str(artifact_path), "artifact_sha256": artifact_sha,
        "draft": str(draft_path), "report": str(out / "final_policy_report.json"),
        "loso_topup": {
            "sel": loso_tp["selected"], "hits": loso_tp["L3_hits"],
            "prec": loso_tp["L3_precision"], "cov": loso_tp["coverage"],
        },
        "wg_topup": {
            "sel": wg_tp["selected"], "hits": wg_tp["L3_hits"],
            "prec": wg_tp["L3_precision"], "cov": wg_tp["coverage"],
        },
        "gate_primary": analysis["gate"]["primary_crossfit_both_cv"],
        "gate_robust": analysis["gate"]["robust_seed_class_both_cv"],
    }, indent=1))


if __name__ == "__main__":
    main()
