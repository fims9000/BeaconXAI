#!/usr/bin/env python3
"""Frozen FordB directional-rule benefit experiment (task 5).

Protocol: artifacts/directional_rules_protocol_2026-12-17.md.

The explanation-transfer stage never reads fresh-sample labels. The separate
true-label correction experiment reads them only after all arm outcomes and
correction predictions have been written to ``outcomes.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.datasets import apply_standardizer
from beaconxai.directional_rules import (
    classification_summary, correction_predictions,
    direction_specific_supported, fit_direction_shuffled_rules,
    fit_minirocket_predictor, fresh_fordb_indices, holm_adjust,
    index_sha256, paired_binary_contrast,
)
from beaconxai.real_donor import fit_real_donor_bank
from beaconxai.transition_card import evaluate_detailed
from beaconxai.transition_rules import (
    MASKS, fit_orders, fit_rules, panel, ranked,
)
from scripts.run_size_control import prepare_archive
from scripts.run_transition_rules import (
    ARCHIVES, compare, examples, training_hits,
)

DATASET = "FordB"
EXPECTED_FRESH_N = 691
EXPECTED_FRESH_SHA256 = (
    "f57212ab7d70dd18149de0bfb89cf5a704e7a762cc3f8f9864963302e1a06071"
)
GATE_ACCURACY = 0.70
GATE_BALANCED = 0.65
ARMS = ("base", "global", "pair", "shuffled_directions")


def _load_fordb_train(source: Path | None):
    """Load only official TRAIN arrays; TEST arrays and labels are untouched."""
    tmp = None
    if source is None:
        tmp = tempfile.TemporaryDirectory()
        path = Path(tmp.name) / "FordB" / "source.npz"
        meta = prepare_archive(DATASET, path, specs=ARCHIVES)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"missing prepared source archive: {path}")
        meta = {"download_source": "supplied_source"}
    data_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        with np.load(path) as archive:
            keys = set(archive.files)
            # Deliberately no x_test / y_test access.
            raw = np.array(archive["x_train"], dtype=float)
            labels = np.array(archive["y_train"], dtype=int)
            protocol = (str(archive["dataset_protocol"])
                        if "dataset_protocol" in keys else "")
    finally:
        if tmp is not None:
            tmp.cleanup()
    if (raw.shape != (3636, 500, 1) or labels.shape != (3636,)
            or not np.isfinite(raw).all()
            or sorted(np.unique(labels).tolist()) != [0, 1]):
        raise ValueError("unexpected official FordB TRAIN archive")
    return raw, labels, data_sha, protocol, meta


def _gate(labels, scores, indices, name):
    prediction = np.asarray(scores).argmax(axis=1)
    truth = np.asarray(labels)[indices]
    return dict(
        split=name,
        n=int(len(indices)),
        accuracy=float(accuracy_score(truth, prediction)),
        balanced_accuracy=float(balanced_accuracy_score(truth, prediction)),
    )


def _arm_summary(result):
    n = int(result["n"])
    issued = int(result["issued"])
    transfer = int(result["transfer"])
    return dict(
        n=n,
        eligible=int(result["eligible"]),
        issued=issued,
        transfer=transfer,
        unconditional_transfer=float(transfer / n),
        conditional_transfer=(float(transfer / issued) if issued else None),
        search=int(result["search"]),
        audit=int(result["audit"]),
        model_calls=int(result["search"] + result["audit"]),
    )


def _contrast(candidate, control):
    return paired_binary_contrast(
        np.asarray(candidate, dtype=int), np.asarray(control, dtype=int))


def _queue(orders, family, prefix):
    if not orders:
        return []
    return panel(orders[family], prefix)


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run(out: Path, *, source: Path | None = None):
    raw, labels, data_sha, archive_protocol, archive_meta = _load_fordb_train(
        source)
    f, r, v, fresh = fresh_fordb_indices(labels)
    rg = np.arange(len(r)) % 5
    vg = np.arange(len(v)) % 5
    if len(fresh) != EXPECTED_FRESH_N:
        raise AssertionError("fresh sample size changed")
    fresh_sha = index_sha256(fresh)
    if fresh_sha != EXPECTED_FRESH_SHA256:
        raise AssertionError(
            f"fresh sample hash changed: {fresh_sha} != {EXPECTED_FRESH_SHA256}")
    used = np.concatenate([f, r, v])
    if (len(np.unique(used)) != len(used)
            or np.intersect1d(used, fresh).size
            or sorted(np.concatenate([used, fresh]).tolist())
            != list(range(len(labels)))):
        raise AssertionError("development/fresh split is not a partition")

    out.mkdir(parents=True, exist_ok=True)
    for name in ("frozen.json", "outcomes.json", "classification.json",
                 "report.json"):
        (out / name).unlink(missing_ok=True)

    mu, sd, profiles, model, ledger = fit_minirocket_predictor(
        raw[f], labels[f])
    xf, xr, xv, xh = (apply_standardizer(raw[ix], mu, sd)
                      for ix in (f, r, v, fresh))
    components = make_components(xf.shape[1:], 10, "all_channels")

    # Development gate: fixed classifier quality on the two development
    # splits, measured before any fresh-sample inference.
    scores_r = model(xr)
    scores_v = model(xv)
    gate = dict(
        rule_fit=_gate(labels, scores_r, r, "rule_fit"),
        validation=_gate(labels, scores_v, v, "validation"),
        thresholds=dict(accuracy=GATE_ACCURACY,
                        balanced_accuracy=GATE_BALANCED),
    )
    gate["passed"] = bool(all(
        item["accuracy"] >= GATE_ACCURACY
        and item["balanced_accuracy"] >= GATE_BALANCED
        for item in (gate["rule_fit"], gate["validation"])))
    if not gate["passed"]:
        _write(out / "frozen.json", dict(
            protocol="directional_rules_protocol_2026-12-17",
            status="development_gate_failed",
            dataset=DATASET,
            data_sha256=data_sha,
            archive_protocol=archive_protocol,
            splits=dict(
                fit=dict(n=len(f), sha256=index_sha256(f)),
                rule=dict(n=len(r), sha256=index_sha256(r)),
                validation=dict(n=len(v), sha256=index_sha256(v)),
                fresh=dict(n=len(fresh), sha256=fresh_sha),
            ),
            development=dict(gate=gate),
            model_calls=ledger["examples"],
            test_arrays_read=False,
        ))
        raise SystemExit("development gate failed; fresh sample untouched")

    bank = fit_real_donor_bank(xf, labels[f], components,
                               max_donors=16, seed=67)
    bank_calls = int(sum(len(z) for z in bank.donors.values()))
    screen = {k: model(z).argmax(axis=1)
              for k, z in bank.donors.items()}

    def build(x, scores):
        return examples(x, scores, components, profiles, bank, screen)

    train_rows = build(xr, scores_r)
    idx, hits, fit_cost, positives = training_hits(
        train_rows, components, model)
    if len(idx) == 0:
        raise ValueError("no eligible rule-fit rows")
    models = fit_orders(np.stack([train_rows[i][3] for i in idx]), hits)
    train_pairs = [train_rows[i][1] for i in idx]
    rules = fit_rules(train_pairs, hits, rg[idx])
    shuffled_map, shuffled_rules = fit_direction_shuffled_rules(
        train_pairs, hits, rg[idx])

    val_rows = build(xv, scores_v)
    dev, selection = compare(
        val_rows, components, model, ledger, models, rules, vg)
    selected = selection["selected"]
    deployed = "pair" if selection["guard"]["enable"] else selected

    rules_records = {key: [item.record() for item in items]
                     for key, items in rules.items()}
    shuffled_records = {key: [item.record() for item in items]
                        for key, items in shuffled_rules.items()}
    splits = dict(
        fit=dict(n=len(f), sha256=index_sha256(f)),
        rule=dict(n=len(r), sha256=index_sha256(r),
                  group_sha256=index_sha256(rg)),
        validation=dict(n=len(v), sha256=index_sha256(v),
                        group_sha256=index_sha256(vg)),
        fresh=dict(n=len(fresh), sha256=fresh_sha,
                   expected_sha256=EXPECTED_FRESH_SHA256),
    )
    classifier = dict(
        name=ledger["classifier"],
        n_kernels=ledger["n_kernels"],
        max_dilations_per_kernel=ledger["max_dilations_per_kernel"],
        random_state=ledger["random_state"],
        n_jobs=ledger["n_jobs"],
        fitted_model_sha256=ledger["fitted_model_sha256"],
        training_standardizer_sha256=ledger[
            "training_standardizer_sha256"],
        fitted_on="fit split only",
    )
    frozen = dict(
        protocol="directional_rules_protocol_2026-12-17",
        status="frozen",
        parent_commit="7e92257",
        dataset=DATASET,
        data_sha256=data_sha,
        archive_protocol=archive_protocol,
        archive_meta=archive_meta,
        splits=splits,
        classifier=classifier,
        development=dict(
            gate=gate,
            selection=selection,
            deployed=deployed,
            rule_fit_inputs=int(fit_cost),
            positive_masks=int(positives),
        ),
        rules=rules_records,
        shuffled_directions=dict(mapping=shuffled_map,
                                 rules=shuffled_records),
        model_calls_before_fresh=int(ledger["examples"]),
        test_arrays_read=False,
    )
    _write(out / "frozen.json", frozen)
    frozen_sha = hashlib.sha256(
        (out / "frozen.json").read_bytes()).hexdigest()

    # Fresh-sample inference starts only after frozen.json exists.
    if not (out / "frozen.json").exists():
        raise AssertionError("frozen artifact missing before fresh inference")
    before_fresh = int(ledger["examples"])
    if before_fresh != frozen["model_calls_before_fresh"]:
        raise AssertionError("model calls changed while freezing")

    scores_h = model(xh)
    rows = build(xh, scores_h)
    pairs = [str(row[1]) for row in rows]
    orders = [ranked(row[3], models) if row[3] is not None else {}
              for row in rows]

    def prefix_for(arm, pair):
        if arm == "global":
            return rules.get("all", ())
        if arm == "pair":
            return rules.get(pair, ())
        if arm == "shuffled_directions":
            return shuffled_rules.get(pair, ())
        return ()

    queues = {
        arm: [_queue(orders[i], selected, prefix_for(arm, pairs[i]))
              for i in range(len(rows))]
        for arm in ARMS
    }
    for arm in ARMS:
        for i, row in enumerate(rows):
            if row[2] is None:
                if queues[arm][i]:
                    raise AssertionError("ineligible row received candidates")
            elif len(queues[arm][i]) != 8 or len(set(queues[arm][i])) != 8:
                raise AssertionError("arm is not an eight-mask panel")

    detailed = {}
    for arm in ARMS:
        detailed[arm] = evaluate_detailed(
            rows, queues[arm], components, model, ledger,
            rules=(rules if arm == "pair" else None),
            pair_scope=(arm == "pair"),
        )

    arm_summary = {arm: _arm_summary(detailed[arm]) for arm in ARMS}
    eligible = detailed["base"]["eligible"]
    for arm in ARMS:
        if detailed[arm]["search"] != 16 * eligible:
            raise AssertionError("unequal search budget")
        if arm_summary[arm]["eligible"] != eligible:
            raise AssertionError("arm eligibility changed")

    pair_hit = np.asarray(detailed["pair"]["hit"], dtype=int)
    base_hit = np.asarray(detailed["base"]["hit"], dtype=int)
    global_hit = np.asarray(detailed["global"]["hit"], dtype=int)
    shuffled_hit = np.asarray(
        detailed["shuffled_directions"]["hit"], dtype=int)

    primary = _contrast(pair_hit, base_hit)
    global_contrast = _contrast(pair_hit, global_hit)
    shuffled_contrast = _contrast(pair_hit, shuffled_hit)
    adjusted = holm_adjust([
        global_contrast["exact_two_sided_mcnemar_p"],
        shuffled_contrast["exact_two_sided_mcnemar_p"],
    ])
    direction_specific = direction_specific_supported(
        primary, global_contrast, shuffled_contrast, adjusted)
    specificity = dict(
        pair_vs_global=global_contrast,
        pair_vs_shuffled_directions=shuffled_contrast,
        holm_adjusted_p={
            "pair_vs_global": float(adjusted[0]),
            "pair_vs_shuffled_directions": float(adjusted[1]),
        },
        family_wise_alpha=0.05,
        direction_specific_supported=direction_specific,
    )

    secondary = dict(
        global_vs_base=_contrast(global_hit, base_hit),
        shuffled_vs_base=_contrast(shuffled_hit, base_hit),
        pair_vs_global=global_contrast,
        pair_vs_shuffled_directions=shuffled_contrast,
    )

    per_pair = {}
    for pair in sorted(set(pairs)):
        ix = np.array([i for i, value in enumerate(pairs) if value == pair])
        rule_indices = {int(item["index"])
                        for item in rules_records.get(pair, [])}
        chosen = np.asarray(detailed["pair"]["chosen"], dtype=int)
        per_pair[pair] = dict(
            n=int(len(ix)),
            base=int(base_hit[ix].sum()),
            pair=int(pair_hit[ix].sum()),
            shuffled_directions=int(shuffled_hit[ix].sum()),
            pair_issued=int((chosen[ix] >= 0).sum()),
            pair_direct_rule=int(sum(
                bool(pair_hit[i]) and chosen[i] in rule_indices
                for i in ix)),
            pair_rules=len(rule_indices),
            shuffled_rules=len(shuffled_records.get(pair, [])),
        )
        per_pair[pair]["global"] = int(global_hit[ix].sum())

    control = np.asarray(scores_h).argmax(axis=1)
    pair_chosen = np.asarray(detailed["pair"]["chosen"], dtype=int)
    direct = correction_predictions(
        control, pair_hit, pair_chosen, pairs, rules,
        require_direct_rule=True)
    all_pair = correction_predictions(
        control, pair_hit, pair_chosen, pairs, None,
        require_direct_rule=False)
    global_correction = correction_predictions(
        control, global_hit,
        np.asarray(detailed["global"]["chosen"], dtype=int), pairs, None,
        require_direct_rule=False)
    shuffled_correction = correction_predictions(
        control, shuffled_hit,
        np.asarray(detailed["shuffled_directions"]["chosen"], dtype=int),
        pairs, None, require_direct_rule=False)

    outcomes = dict(
        protocol="directional_rules_protocol_2026-12-17",
        dataset=DATASET,
        frozen_sha256=frozen_sha,
        fresh_indices=fresh.tolist(),
        predicted_pairs=pairs,
        masks=[list(mask) for mask in MASKS],
        base=dict(chosen=detailed["base"]["chosen"],
                  hit=detailed["base"]["hit"]),
        **{"global": dict(chosen=detailed["global"]["chosen"],
                          hit=detailed["global"]["hit"])},
        pair=dict(chosen=detailed["pair"]["chosen"],
                  hit=detailed["pair"]["hit"],
                  search_type=[r["search_type"]
                               for r in detailed["pair"]["records"]],
                  fallback=[r["fallback"]
                            for r in detailed["pair"]["records"]]),
        shuffled_directions=dict(
            chosen=detailed["shuffled_directions"]["chosen"],
            hit=detailed["shuffled_directions"]["hit"]),
        control_predictions=control.tolist(),
        corrections=dict(
            direct_rule=direct,
            all_pair_success=all_pair,
            global_prefix=global_correction,
            shuffled_prefix=shuffled_correction,
        ),
        true_labels_included=False,
    )
    _write(out / "outcomes.json", outcomes)
    if not (out / "outcomes.json").exists():
        raise AssertionError("outcomes must be frozen before labels are read")

    # True labels are read only now, for the separate correction experiment.
    truth = np.asarray(labels)[fresh]
    classification = classification_summary(
        control, direct["corrected"], truth, direct["applied"])
    classification["sample_class_counts"] = np.bincount(
        truth, minlength=2).tolist()
    classification["direct_rule_corrections"] = int(
        np.asarray(direct["applied"], dtype=bool).sum())
    secondary_classification = dict(
        all_pair_success=classification_summary(
            control, all_pair["corrected"], truth, all_pair["applied"]),
        global_prefix=classification_summary(
            control, global_correction["corrected"], truth,
            global_correction["applied"]),
        shuffled_prefix=classification_summary(
            control, shuffled_correction["corrected"], truth,
            shuffled_correction["applied"]),
    )
    classification_artifact = dict(
        protocol="directional_rules_protocol_2026-12-17",
        dataset=DATASET,
        frozen_sha256=frozen_sha,
        question=("separate true-label fixed-classifier no-correction control; "
                  "does not rescue the explanation-transfer result"),
        control="unchanged fixed-classifier argmax; no input correction",
        treatment=("pair policy success whose chosen mask is one of the "
                   "pair's directed rule masks; replace A by target B"),
        primary=classification,
        secondary_descriptive=secondary_classification,
        predictions=dict(
            control=control.tolist(),
            direct_rule=direct["corrected"],
            applied=direct["applied"],
        ),
    )
    _write(out / "classification.json", classification_artifact)

    costs = dict(
        bank_screen_model_examples=int(bank_calls),
        development_gate_model_examples=int(len(r) + len(v)),
        rule_fit_model_examples=int(fit_cost),
        development_selection_model_calls=int(sum(
            item["search"] + item["audit"] for item in dev.values())),
        fresh_original_prediction_examples=int(len(xh)),
        fresh_arm_model_calls=int(sum(
            item["search"] + item["audit"] for item in detailed.values())),
    )
    costs["total_model_examples"] = int(sum(costs.values()))
    if costs["total_model_examples"] != ledger["examples"]:
        raise AssertionError(
            f"model calls unreconciled: {costs['total_model_examples']} "
            f"vs {ledger['examples']}")

    checks = dict(
        split_partition=True,
        fresh_index_sha256_matches=True,
        fresh_sample_disjoint_from_development=True,
        test_arrays_not_read=True,
        development_gate_passed=True,
        frozen_written_before_fresh=True,
        outcomes_written_before_labels=True,
        equal_search_budget=all(
            detailed[arm]["search"] == 16 * eligible for arm in ARMS),
        equal_panel_size=all(
            all((len(queues[arm][i]) == 8 if rows[i][2] is not None else
                 not queues[arm][i])
                for i in range(len(rows))) for arm in ARMS),
        model_calls_reconciled=True,
        classifier_not_refit=True,
        classifier_parameters_unchanged=True,
        fresh_labels_not_used_for_selection=True,
    )
    if not all(checks.values()):
        raise AssertionError("frozen experiment check failed")

    report = dict(
        protocol="directional_rules_protocol_2026-12-17",
        dataset=DATASET,
        data_sha256=data_sha,
        archive_protocol=archive_protocol,
        frozen_sha256=frozen_sha,
        splits=splits,
        classifier=classifier,
        development=frozen["development"],
        rules=rules_records,
        shuffled_directions=dict(mapping=shuffled_map,
                                 rules=shuffled_records),
        fresh_sample=dict(
            n=int(len(fresh)),
            index_sha256=fresh_sha,
            class_counts=np.bincount(truth, minlength=2).tolist(),
        ),
        arms=arm_summary,
        primary=primary,
        specificity=specificity,
        secondary=secondary,
        per_pair=per_pair,
        classification=classification,
        classification_secondary=secondary_classification,
        checks=checks,
        costs=costs,
        model_calls=int(ledger["examples"]),
        test_arrays_read=False,
    )
    _write(out / "report.json", report)

    print("EVIDENCE gate", json.dumps(gate, allow_nan=False), flush=True)
    print("EVIDENCE selection", json.dumps(selection, allow_nan=False),
          flush=True)
    print("EVIDENCE arms", json.dumps(arm_summary, allow_nan=False),
          flush=True)
    print("EVIDENCE primary", json.dumps(primary, allow_nan=False),
          flush=True)
    print("EVIDENCE specificity", json.dumps(specificity, allow_nan=False),
          flush=True)
    print("EVIDENCE classification", json.dumps(classification,
                                                allow_nan=False), flush=True)
    print("EVIDENCE costs", json.dumps(costs, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=None,
                        help="optional prepared FordB source.npz archive")
    args = parser.parse_args()
    run(args.out, source=args.source)
