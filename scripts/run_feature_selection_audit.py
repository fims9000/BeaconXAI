"""TRAIN-only feature-count stability and nested grouped-feature audit.

Protocol: artifacts/feature_selection_protocol_2026-12-17.md. TEST inputs are
never evaluated here. The script reproduces the TRAIN part of the transition
rules pipeline, reports leave-one-development-group-out selection stability,
and runs nested sparse-group logistic feature selection with whole participants
or deterministic development blocks held out.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beaconxai.contrastive import make_components
from beaconxai.datasets import apply_standardizer
from beaconxai.group_selection import (
    DEFAULT_LAMBDAS, GROUPS, nested_group_selection,
)
from beaconxai.real_donor import fit_real_donor_bank
from beaconxai.transfer_candidate_policy import (
    BASE_FEATURES, fit_candidate_transfer_prior,
)
from beaconxai.transition_rules import (
    FAMILIES, FEATURE_COLUMNS, MASKS, fit_orders, fit_rules, guard, one_se,
    panel,
)
from scripts.run_clean_calibrated_staged_budget import fit_predictor
from scripts.run_transition_rules import (
    DATASETS, compare, data, evaluate, examples, training_hits,
)

FAMILY_ORDER = tuple(FAMILIES)
WIDTH_BY_FAMILY = {k: len(v) for k, v in FAMILIES.items()}
FULL_FEATURES = BASE_FEATURES
COMPACT_FEATURE_NAMES = tuple(FULL_FEATURES[i] for i in FEATURE_COLUMNS)
PROFILE_COLUMN = FULL_FEATURES.index("prior_gain_min")


def _counts(values, keys):
    return {str(k): int(sum(v == k for v in values)) for k in keys}


def selection_records_summary(records, full_selection, full_deployed):
    return dict(
        folds=records,
        family_frequency=_counts([r["selected"] for r in records], FAMILY_ORDER),
        best_frequency=_counts([r["best"] for r in records], FAMILY_ORDER),
        width_frequency=_counts([r["width"] for r in records],
                                (0, 8, 13, 21)),
        deployed_frequency=_counts([r["deployed"] for r in records],
                                   ("pair",) + FAMILY_ORDER),
        guard_enabled=int(sum(bool(r["guard"]["enable"]) for r in records)),
        agreement_with_full_family=float(
            sum(r["selected"] == full_selection["selected"] for r in records)
            / len(records)),
        agreement_with_full_width=float(
            sum(r["width"] == full_selection["width"] for r in records)
            / len(records)),
        agreement_with_full_deployed=float(
            sum(r["deployed"] == full_deployed for r in records) / len(records)),
    )


def _outcome_summary(outcome):
    return {k: v for k, v in outcome.items() if k not in ("chosen", "hit")}


def validation_group_jackknife(dev, groups):
    """Recompute one_se and guard excluding each whole validation group."""
    g = np.asarray(groups)
    records = []
    for held in sorted(map(int, np.unique(g))):
        keep = g != held
        outcomes = {k: np.asarray(dev[k]["hit"], dtype=int)[keep]
                    for k in FAMILIES}
        sel = one_se(outcomes, g[keep])
        chosen = sel["selected"]
        gd = guard(np.asarray(dev["pair"]["hit"], dtype=int)[keep],
                   outcomes[chosen], g[keep])
        deployed = "pair" if gd["enable"] else chosen
        records.append(dict(
            held_group=held, selected=sel["selected"], width=sel["width"],
            best=sel["best"], cutoff=sel["cutoff"], means=sel["means"],
            group_rates=sel["group_rates"], guard=gd, deployed=deployed,
        ))
    return records


def selected_blocks(selected_compact):
    chosen = set(map(int, selected_compact))
    return [name for name, cols in GROUPS if any(int(c) in chosen for c in cols)]


def block_frequency(folds):
    return {name: int(sum(name in selected_blocks(f["selected_compact"])
                          for f in folds))
            for name, _ in GROUPS}


def _family_log_loss(prior, X_test, y_test):
    """Unweighted mean logistic loss from the fitted current-family model."""
    if prior.model is None:
        logit = math.log(prior.constant / (1.0 - prior.constant))
        z = np.full(len(y_test), logit, dtype=float)
    else:
        z = prior.model.decision_function(prior.scaler.transform(X_test))
    return float(np.mean(np.logaddexp(0.0, z) - y_test * z))


def fixed_family_nested_cv(feats_full, hits, row_groups):
    """Evaluate current 0/8/13/21 families under identical outer LOO groups."""
    n_windows, n_masks, n_features = feats_full.shape
    X_full = feats_full.reshape(-1, n_features)
    y = hits.reshape(-1).astype(int)
    folds = []
    logistic_fits = 0
    intercept_only_fits = 0
    for held in sorted(map(int, np.unique(row_groups))):
        test = row_groups == held
        train = ~test
        losses = {}
        for family in FAMILY_ORDER:
            width = WIDTH_BY_FAMILY[family]
            if width == 0:
                p = (float(y[train].sum()) + 1.0) / (len(y[train]) + 2.0)
                logit = math.log(p / (1.0 - p))
                z = np.full(int(test.sum()), logit, dtype=float)
                losses[family] = float(np.mean(np.logaddexp(0.0, z)
                                               - y[test] * z))
                intercept_only_fits += 1
                continue
            cols = list(FAMILIES[family])
            Z = np.zeros_like(X_full)
            Z[:, cols] = X_full[:, cols]
            prior = fit_candidate_transfer_prior(Z[train], y[train])
            if prior.model is None:
                intercept_only_fits += 1
            else:
                logistic_fits += 1
            losses[family] = _family_log_loss(prior, Z[test], y[test])
        folds.append(dict(held_group=int(held), losses=losses))
    means = {family: float(np.mean([f["losses"][family] for f in folds]))
             for family in FAMILY_ORDER}
    return dict(folds=folds, means=means,
                computation=dict(logistic_fits=logistic_fits,
                                 intercept_only_fits=intercept_only_fits))


def nested_cv_with_blocks(feats, hits, labels_rg, ledger, model,
                            rules, val_rows, vg, groups_geometry):
    """Nested feature selection plus comparison, without touching TEST."""
    n_windows, n_masks, n_wide = feats.shape
    X_compact = feats[..., list(FEATURE_COLUMNS)].reshape(
        -1, len(FEATURE_COLUMNS))
    y = hits.reshape(-1).astype(int)
    row_groups = np.repeat(np.asarray(labels_rg), n_masks)
    before = ledger["examples"]
    t0 = time.perf_counter()
    nested = nested_group_selection(
        X_compact, y, row_groups, column_names=COMPACT_FEATURE_NAMES,
        lambdas=DEFAULT_LAMBDAS, alpha=.5)
    nested_wall = time.perf_counter() - t0
    nested_model = nested.pop("model")
    nested["wall_seconds"] = float(nested_wall)
    nested["selected_compact"] = list(nested["selected_final"])
    nested["block_frequency_outer"] = block_frequency(nested["outer_folds"])
    nested["selected_blocks_final"] = selected_blocks(nested["selected_final"])
    nested["selected_blocks_outer"] = [
        dict(held_group=f["held_out_participant"],
             blocks=selected_blocks(f["selected_compact"]),
             features=f["selected_features"],
             compact=list(f["selected_compact"]))
        for f in nested["outer_folds"]
    ]
    nested["converged_outer_folds"] = int(sum(f["converged"]
                                              for f in nested["outer_folds"]))
    nested["inner_cv_converged_folds"] = int(sum(
        f["inner_cv_convergence"]["all_converged"]
        for f in nested["outer_folds"]))
    nested["all_outer_converged"] = bool(
        nested["converged_outer_folds"] == len(nested["outer_folds"])
        and nested["inner_cv_converged_folds"] == len(nested["outer_folds"])
        and nested["final_cv_convergence"]["all_converged"]
        and nested["final_model_converged"])
    nested["all_fits_converged"] = bool(
        nested["computation"]["all_fits_converged"])

    fixed = fixed_family_nested_cv(feats, hits, row_groups)
    nested_by_group = {f["held_out_participant"]: f["heldout_log_loss"]
                       for f in nested["outer_folds"]}
    group_list = sorted(nested_by_group)
    paired = {}
    for family in FAMILY_ORDER:
        fixed_by_group = {f["held_group"]: f["losses"][family]
                          for f in fixed["folds"]}
        differences = [nested_by_group[g] - fixed_by_group[g]
                       for g in group_list]
        paired[family] = dict(
            mean_difference=float(np.mean(differences)),
            standard_error=float(np.std(differences, ddof=1)
                                 / np.sqrt(len(differences))),
            per_group_differences=[float(v) for v in differences],
        )
    best_family = min(FAMILY_ORDER, key=lambda k: (fixed["means"][k],
                                                   FAMILY_ORDER.index(k)))
    best_diff = paired[best_family]
    selected_sets = [tuple(f["selected_compact"])
                     for f in nested["outer_folds"]]
    nonempty = [s for s in selected_sets if s]
    modal_subset, modal_count = (), 0
    if nonempty:
        unique = sorted(set(nonempty), key=lambda s: (-nonempty.count(s), s))
        modal_subset = unique[0]
        modal_count = nonempty.count(modal_subset)
    improvement = bool(best_diff["mean_difference"]
                       < -best_diff["standard_error"])
    adopted = bool(nonempty and modal_count >= 4 and improvement)
    adoption_rule = dict(
        modal_nonempty_subset=list(modal_subset),
        modal_subset_count=int(modal_count),
        modal_subset_features=[COMPACT_FEATURE_NAMES[i] for i in modal_subset],
        best_fixed_family=best_family,
        paired_difference_vs_best_fixed=best_diff,
        improvement_rule=improvement,
        same_subset_in_at_least_4_of_5=bool(nonempty and modal_count >= 4),
        adopted=adopted,
    )

    # Evaluate the final nested ranking on TRAIN validation rows with the
    # existing Q16 procedure. This is TRAIN-only; ledger calls are reconciled.
    orders = []
    for row in val_rows:
        if row[3] is None:
            orders.append(None)
            continue
        full = row[3]
        profile = np.lexsort((np.arange(len(MASKS)),
                              [-len(m) for m in MASKS],
                              -full[:, PROFILE_COLUMN]))
        scores = nested_model.predict_logit(
            full[:, list(FEATURE_COLUMNS)])
        orders.append(profile[np.argsort(-scores[profile], kind="stable")])
    queue_runs = {}
    for scope in (None, "all", "pair"):
        queues = []
        for i, row in enumerate(val_rows):
            if orders[i] is None:
                queues.append([])
            else:
                prefix = ()
                if scope is not None:
                    key = row[1] if scope == "pair" else "all"
                    prefix = rules.get(key, ())
                queues.append(panel(orders[i], prefix))
        call_before = ledger["examples"]
        outcome = evaluate(val_rows, queues, groups_geometry, model, ledger)
        calls = int(ledger["examples"] - call_before)
        name = "base" if scope is None else scope
        queue_runs[name] = dict(
            summary=_outcome_summary(outcome),
            model_calls=calls,
        )
    nested["validation_transfer"] = queue_runs
    nested["comparison"] = dict(
        fixed_family_cv=fixed,
        paired_nested_minus_fixed=paired,
        adoption=adoption_rule,
    )
    nested["model_calls_during_selection"] = int(ledger["examples"] - before
                                                 - sum(r["model_calls"]
                                                       for r in queue_runs.values()))
    if nested["model_calls_during_selection"] != 0:
        raise AssertionError("nested selection unexpectedly called the model")
    return nested


def run(name, kind, root, out, source=None):
    raw, y, test, yt, f, r, v, t, rg, vg, tg, meta = data(
        name, root, source=source)
    # Deliberately do not reference `test`, `yt`, `t` or `tg` below.
    mu, sd, profiles, model, ledger = fit_predictor(raw[f], y[f], kind, 57, 120)
    xf, xr, xv = (apply_standardizer(raw[ix], mu, sd) for ix in (f, r, v))
    groups = make_components(xf.shape[1:], 10, "all_channels")
    bank = fit_real_donor_bank(xf, y[f], groups, max_donors=16, seed=67)
    screen = {k: model(z).argmax(axis=1) for k, z in bank.donors.items()}

    def build(x, scores):
        return examples(x, scores, groups, profiles, bank, screen)

    train_rows = build(xr, model(xr))
    idx, hits, fit_cost, positives = training_hits(train_rows, groups, model)
    train_features = np.stack([train_rows[i][3] for i in idx])
    models = fit_orders(train_features, hits)
    rules = fit_rules([train_rows[i][1] for i in idx], hits, rg[idx])
    val_rows = build(xv, model(xv))
    base_before = ledger["examples"]
    dev, selection = compare(val_rows, groups, model, ledger, models, rules, vg)
    dev_calls = int(ledger["examples"] - base_before)

    full_selected = selection["selected"]
    full_deployed = ("pair" if selection["guard"]["enable"]
                     else full_selected)

    vg_records = validation_group_jackknife(dev, vg)
    vg_summary = selection_records_summary(vg_records, selection,
                                           full_deployed)

    audit_before = ledger["examples"]
    rule_records = []
    for held in sorted(map(int, np.unique(rg[idx]))):
        keep = rg[idx] != held
        if not keep.any():
            raise AssertionError("empty rule-group exclusion")
        idx_keep = np.asarray(idx)[keep]
        models_fold = fit_orders(train_features[keep], hits[keep])
        rules_fold = fit_rules([train_rows[i][1] for i in idx_keep],
                               hits[keep], rg[idx_keep])
        fold_before = ledger["examples"]
        fold_dev, fold_sel = compare(
            val_rows, groups, model, ledger, models_fold, rules_fold, vg)
        calls = int(ledger["examples"] - fold_before)
        rule_records.append(dict(
            held_group=int(held),
            model_calls=calls,
            selected=fold_sel["selected"],
            width=fold_sel["width"],
            best=fold_sel["best"],
            cutoff=fold_sel["cutoff"],
            means=fold_sel["means"],
            group_rates=fold_sel["group_rates"],
            guard=fold_sel["guard"],
            selection=fold_sel,
            deployed=("pair" if fold_sel["guard"]["enable"]
                      else fold_sel["selected"]),
            development={k: {a: b for a, b in val.items()
                             if a not in ("chosen", "hit")}
                         for k, val in fold_dev.items()},
        ))
    rule_summary = selection_records_summary(rule_records, selection,
                                             full_deployed)
    rule_summary["total_model_calls"] = int(sum(r["model_calls"]
                                                for r in rule_records))

    nested = nested_cv_with_blocks(
        train_features, hits, rg[idx], ledger, model, rules,
        val_rows, vg, groups)
    nested_validation_calls = int(
        sum(v["model_calls"] for v in nested["validation_transfer"].values()))
    expected_audit_calls = (rule_summary["total_model_calls"]
                            + nested_validation_calls)
    actual_audit_calls = int(ledger["examples"] - audit_before)
    if actual_audit_calls != expected_audit_calls:
        raise AssertionError("feature audit model calls unreconciled")

    baseline_summaries = {k: _outcome_summary(dev[k]) for k in dev}
    nested_summaries = {k: v["summary"]
                        for k, v in nested["validation_transfer"].items()}
    validation_transfer_comparison = dict(
        baseline_families={k: baseline_summaries[k] for k in FAMILY_ORDER},
        baseline_global=baseline_summaries["global"],
        baseline_pair=baseline_summaries["pair"],
        nested_base=nested_summaries["base"],
        nested_global=nested_summaries["all"],
        nested_pair=nested_summaries["pair"],
        nested_minus_baseline_families={
            k: int(nested_summaries["base"]["transfer"]
                   - baseline_summaries[k]["transfer"])
            for k in FAMILY_ORDER},
        nested_minus_baseline_global=int(
            nested_summaries["all"]["transfer"]
            - baseline_summaries["global"]["transfer"]),
        nested_minus_baseline_pair=int(
            nested_summaries["pair"]["transfer"]
            - baseline_summaries["pair"]["transfer"]),
    )

    # Selection stability across both exclusion mechanisms.
    all_selected = ([r["selected"] for r in vg_records]
                    + [r["selected"] for r in rule_records])
    all_widths = ([r["width"] for r in vg_records]
                  + [r["width"] for r in rule_records])
    all_deployed = ([r["deployed"] for r in vg_records]
                    + [r["deployed"] for r in rule_records])
    stability = dict(
        validation_holdout=vg_summary,
        rule_holdout=rule_summary,
        combined=dict(
            family_frequency=_counts(all_selected, FAMILY_ORDER),
            width_frequency=_counts(all_widths, (0, 8, 13, 21)),
            deployed_frequency=_counts(all_deployed,
                                       ("pair",) + FAMILY_ORDER),
            guard_enabled=int(sum(r["guard"]["enable"]
                                  for r in vg_records + rule_records)),
            agreement_with_full_family=float(
                sum(v == full_selected for v in all_selected)
                / len(all_selected)),
            agreement_with_full_width=float(
                sum(v == selection["width"] for v in all_widths)
                / len(all_widths)),
            agreement_with_full_deployed=float(
                sum(v == full_deployed for v in all_deployed)
                / len(all_deployed)),
        ),
    )
    adoption = nested["comparison"]["adoption"]
    adopted = bool(adoption["adopted"])
    modal_compact = (adoption["modal_nonempty_subset"] if adopted else [])
    frozen_columns = ([int(FEATURE_COLUMNS[i]) for i in modal_compact]
                      if adopted else list(FAMILIES[full_selected]))
    frozen_names = ([COMPACT_FEATURE_NAMES[i] for i in modal_compact]
                    if adopted else [FULL_FEATURES[i]
                                     for i in FAMILIES[full_selected]])
    frozen_choice = dict(
        selected=full_selected, width=selection["width"],
        best=selection["best"], cutoff=selection["cutoff"],
        means=selection["means"], guard=selection["guard"],
        deployed=full_deployed,
        nested_adoption=adopted,
        nested_adopted_compact=modal_compact,
        nested_adopted_features=[COMPACT_FEATURE_NAMES[i]
                                 for i in modal_compact],
        frozen_feature_family=(full_selected if not adopted
                               else "nested_sparse_group_subset"),
        frozen_feature_columns=frozen_columns,
        frozen_feature_names=frozen_names,
    )
    features_info = dict(
        layout_columns=list(FULL_FEATURES),
        total_layout_columns=len(FULL_FEATURES),
        computed_columns=list(FEATURE_COLUMNS),
        computed_count=len(FEATURE_COLUMNS),
        excluded_columns=[i for i in range(len(FULL_FEATURES))
                          if i not in FEATURE_COLUMNS],
        excluded_names=[FULL_FEATURES[i] for i in range(len(FULL_FEATURES))
                        if i not in FEATURE_COLUMNS],
        family_full_columns={k: list(v) for k, v in FAMILIES.items()},
        family_widths={k: len(v) for k, v in FAMILIES.items()},
        profile_tiebreak_column=PROFILE_COLUMN,
        profile_tiebreak_name=FULL_FEATURES[PROFILE_COLUMN],
        unused_columns_computed=False,
    )
    report = dict(
        dataset=name, model=kind, protocol="feature_selection_protocol_2026-12-17",
        test_used=False, data_sha=meta["npz"],
        model_sha=ledger["fitted_model_sha256"],
        n_rule_windows=len(idx), n_rule_masks=int(hits.size),
        positives=int(positives),
        positive_rate=float(positives / hits.size),
        rule_groups=sorted(map(int, np.unique(rg[idx]))),
        validation_groups=sorted(map(int, np.unique(vg))),
        full_selection=selection, frozen=frozen_choice,
        features=features_info,
        stability=stability,
        validation_transfer_comparison=validation_transfer_comparison,
        nested_feature_selection=nested,
        costs=dict(
            layout_feature_columns=len(FULL_FEATURES),
            computed_feature_columns=len(FEATURE_COLUMNS),
            excluded_feature_columns=len(FULL_FEATURES) - len(FEATURE_COLUMNS),
            train_label_checks=int(fit_cost),
            rule_training_model_inputs=int(fit_cost),
            original_development_model_calls=dev_calls,
            development_selection_model_calls=dev_calls,
            validation_jackknife_folds=len(vg_records),
            validation_jackknife_extra_model_calls=0,
            rule_group_refits=len(rule_records),
            rule_holdout_extra_model_calls=int(rule_summary[
                "total_model_calls"]),
            nested_selection_model_calls=int(
                nested["model_calls_during_selection"]),
            nested_validation_model_calls=nested_validation_calls,
            audit_extra_model_calls=actual_audit_calls,
            total_model_examples_after_audit=int(ledger["examples"]),
            model_calls_reconciled=True,
            fixed_family_logistic_fits=int(
                nested["comparison"]["fixed_family_cv"]["computation"]
                ["logistic_fits"]),
            fixed_family_intercept_only_fits=int(
                nested["comparison"]["fixed_family_cv"]["computation"]
                ["intercept_only_fits"]),
            nested_logistic_fits=int(nested["computation"]["logistic_fits"]),
            nested_converged_fits=int(
                nested["computation"]["converged_fits"]),
            nested_wall_seconds=float(nested["wall_seconds"]),
            nested_converged_outer_folds=int(
                nested["converged_outer_folds"]),
            nested_inner_cv_converged_folds=int(
                nested["inner_cv_converged_folds"]),
            nested_all_fits_converged=bool(nested["all_fits_converged"]),
            nested_all_outer_converged=bool(nested["all_outer_converged"]),
        ),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False))
    (out / "frozen.json").write_text(
        json.dumps(dict(dataset=name, model=kind, data_sha=meta["npz"],
                        model_sha=ledger["fitted_model_sha256"],
                        frozen=frozen_choice, test_used=False,
                        protocol=report["protocol"]), indent=2,
                   allow_nan=False))
    for key in ("dataset", "model", "full_selection", "frozen",
                "stability", "validation_transfer_comparison", "costs"):
        print("EVIDENCE", key, json.dumps(report[key], allow_nan=False),
              flush=True)
    print("EVIDENCE nested_adoption",
          json.dumps(nested["comparison"]["adoption"], allow_nan=False),
          flush=True)
    print("EVIDENCE nested_validation",
          json.dumps({k: v["summary"] for k, v in
                      nested["validation_transfer"].items()},
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("model", choices=("raw_mlp", "extratrees"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="optional directory with prepared <dataset>/source.npz")
    cli = parser.parse_args()
    source = None
    if cli.cache_dir is not None:
        candidate = cli.cache_dir / cli.dataset / "source.npz"
        if candidate.exists():
            source = candidate
    with tempfile.TemporaryDirectory() as tmp:
        run(cli.dataset, cli.model, Path(tmp), cli.out, source=source)
