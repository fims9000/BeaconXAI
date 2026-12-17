"""Build descriptive transition cards for frozen transition rules.

Protocol: artifacts/transition_card_protocol_2026-12-17.md.
Only TRAIN is used for thresholds, channel-combination admissibility and
rules. TEST labels are never read; cards do not change predictions or policy.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beaconxai.contrastive import make_components
from beaconxai.datasets import apply_standardizer
from beaconxai.real_donor import fit_real_donor_bank
from beaconxai.transition_card import (
    CAP, build_train_reference, check_channel_admissibility, classify_search,
    evaluate_detailed, intervals_in_samples, measure_edit,
    sign_label, support_for_pair_mask, train_adjacent_q99,
)
from beaconxai.transition_rules import (
    FAMILIES, MASKS, fit_orders, fit_rules, panel, ranked,
)
from scripts.run_clean_calibrated_staged_budget import fit_predictor
from scripts.run_transition_rules import (
    DATASETS, compare, data, examples, training_hits,
)

UCI_CHANNELS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)
FAILURE_REASONS = ("missing_four_donors", "no_working_mask",
                   "verification_failed")


def channel_names(dataset: str, n: int) -> list[str]:
    if dataset == "UCI":
        if n != len(UCI_CHANNELS):
            raise ValueError("UCI HAR must have nine channels")
        return list(UCI_CHANNELS)
    return [f"channel_{i}" for i in range(n)]


def _channel_dict(values, names) -> dict:
    return {name: float(v) for name, v in zip(names, values)}


def serialize_channel_summary(vectors, abs_vectors, names, basis: str) -> dict:
    arr = np.stack(vectors)
    abs_arr = np.stack(abs_vectors)
    mean_delta = arr.mean(axis=0)
    return dict(
        basis=basis,
        n_donor_edits=int(len(arr)),
        mean_delta_original_units=_channel_dict(mean_delta, names),
        direction={name: sign_label(v) for name, v in zip(names, mean_delta)},
        magnitude_original_units=_channel_dict(np.abs(mean_delta), names),
        mean_absolute_delta_original_units=_channel_dict(
            abs_arr.mean(axis=0), names),
        min_mean_delta_original_units=_channel_dict(arr.min(axis=0), names),
        max_mean_delta_original_units=_channel_dict(arr.max(axis=0), names),
    )


def aggregate_boundaries(boundaries, names, q99) -> dict:
    max_ratios = [b["max_ratio_to_train_q99"] for b in boundaries]
    return dict(
        n_donor_edits=len(boundaries),
        max_edited_jump_original_units=max(
            (b["edited_max_jump"] for b in boundaries), default=0.0),
        max_source_jump_original_units=max(
            (b["source_max_jump"] for b in boundaries), default=0.0),
        max_ratio_to_train_q99=max(max_ratios) if max_ratios else 0.0,
        exceeding_channel_seams=int(sum(
            b["exceeding_channel_seams"] for b in boundaries)),
        total_channel_seams=int(sum(
            b["total_channel_seams"] for b in boundaries)),
        edits_with_any_exceed=int(sum(
            bool(b["any_exceeds"]) for b in boundaries)),
        any_exceeds=any(bool(b["any_exceeds"]) for b in boundaries),
        train_q99_original_units=_channel_dict(q99, names),
    )


def aggregate_admissibility(checks, names) -> dict:
    reasons = {
        "no_train_hit_support": 0,
        "channel_out_of_train_range": 0,
        "sign_pattern_unseen": 0,
    }
    out_of_range = {name: 0 for name in names}
    for check in checks:
        for reason in check["reasons"]:
            reasons[reason] = reasons.get(reason, 0) + 1
        for c in check["out_of_range_channels"]:
            if 0 <= c < len(names):
                out_of_range[names[c]] += 1
    total = len(checks)
    admissible = sum(bool(c["admissible"]) for c in checks)
    return dict(
        total_donor_edits=total,
        admissible_donor_edits=admissible,
        admissible_rate=(float(admissible / total) if total else None),
        in_range_donor_edits=int(sum(bool(c["in_range"]) for c in checks)),
        sign_pattern_observed_donor_edits=int(sum(
            bool(c["sign_pattern_observed"]) for c in checks)),
        reason_counts=reasons,
        out_of_range_channel_counts=out_of_range,
    )


def donor_outcome_summary(records) -> dict:
    """Issued-window outcomes for chosen working donors and verification donors."""
    issued = [r for r in records if r.get("chosen_mask") is not None]
    working_success = {"0": 0, "1": 0}
    verification_success = {"2": 0, "3": 0}
    failed_verification = {"2": 0, "3": 0}
    failure_patterns = {"2": 0, "3": 0, "2+3": 0}
    both_working = 0
    both_verification = 0
    for r in issued:
        ws = r.get("working_donor_success") or [False, False]
        vs = r.get("verification_donor_success") or [False, False]
        for j, d in enumerate((0, 1)):
            if ws[j]:
                working_success[str(d)] += 1
        for j, d in enumerate((2, 3)):
            if vs[j]:
                verification_success[str(d)] += 1
        if all(ws):
            both_working += 1
        if all(vs):
            both_verification += 1
        failed = [d for j, d in enumerate((2, 3)) if not vs[j]]
        for d in failed:
            failed_verification[str(d)] += 1
        if failed:
            key = "+".join(str(d) for d in failed)
            failure_patterns[key] = failure_patterns.get(key, 0) + 1
    n = len(issued)
    return dict(
        evaluated_windows=n,
        working_chosen=dict(
            indices=[0, 1],
            evaluated_windows=n,
            donor_evaluations=2 * n,
            per_donor_success=working_success,
            per_donor_failure={
                str(d): n - working_success[str(d)] for d in (0, 1)},
            both_success=both_working,
            both_failure=n - both_working,
            all_issued_passed_both_working=bool(both_working == n),
        ),
        verification=dict(
            indices=[2, 3],
            evaluated_windows=n,
            donor_evaluations=2 * n,
            per_donor_success=verification_success,
            per_donor_failure={
                str(d): n - verification_success[str(d)] for d in (2, 3)},
            both_success=both_verification,
            failed_donor_counts=failed_verification,
            failure_patterns=failure_patterns,
        ),
    )


def working_panel_summary(records) -> dict:
    """Working-donor results across all 8 masks × 2 donors per eligible row."""
    eligible = [r for r in records if r.get("eligible")]
    windows = len(eligible)
    donor_success = {"0": 0, "1": 0}
    both_masks_total = 0
    windows_any_both = 0
    for r in eligible:
        preds = r.get("working_panel_predictions")
        if preds is None:
            continue
        target = int(r["target"])
        for j, d in enumerate((0, 1)):
            donor_success[str(d)] += sum(int(p[j] == target) for p in preds)
        both = sum(all(int(v) == target for v in p) for p in preds)
        both_masks_total += both
        windows_any_both += int(both > 0)
    mask_windows = 8 * windows
    return dict(
        eligible_windows=windows,
        masks_per_window=8,
        total_mask_windows=mask_windows,
        donor_evaluations=2 * mask_windows,
        per_donor_success=donor_success,
        per_donor_failure={
            str(d): mask_windows - donor_success[str(d)] for d in (0, 1)},
        both_success_masks_total=both_masks_total,
        windows_with_any_both_success=windows_any_both,
        windows_with_no_both_success=windows - windows_any_both,
        both_success_fraction_of_mask_windows=(
            float(both_masks_total / mask_windows) if mask_windows else None),
    )


def serialize_train_reference(reference, names) -> dict:
    out = {}
    for pair, ref in sorted(reference.items()):
        ranges = {
            name: [float(lo), float(hi)]
            for name, (lo, hi) in zip(names, ref["channel_ranges"])
        }
        out[pair] = dict(
            hit_windows=ref["hit_windows"],
            hit_groups=len(ref["hit_groups"]),
            groups=ref["hit_groups"],
            hit_masks=ref["hit_masks"],
            donor_edits=ref["donor_edits"],
            sign_pattern_count=len(ref["sign_patterns"]),
            channel_ranges=ranges,
            mask_support=ref["mask_support"],
        )
    return out


def classified_records(records, rules_records, *,
                       pair_policy: bool = True) -> list[dict]:
    rule_map = {
        str(pair): [int(item["index"]) for item in items]
        for pair, items in rules_records.items()
    }
    out = []
    for rec in records:
        item = dict(rec)
        if item.get("chosen_mask") is not None:
            if pair_policy:
                search_type, fallback = classify_search(
                    item["chosen_mask"], item["pair"], rule_map)
                item["search_type"] = search_type
                item["fallback"] = fallback
            else:
                item["search_type"] = None
                item["fallback"] = None
        out.append(item)
    return out


def build_cards(rows, detailed, deployed, rules_records, train_reference,
                q99, components, names, mu, sd) -> dict:
    pair_policy = deployed == "pair"
    dep_records = classified_records(
        detailed[deployed]["records"], rules_records,
        pair_policy=pair_policy)
    cache = {}

    def edit_metrics(i, mask, donor_index, pair):
        key = (int(i), int(mask), int(donor_index))
        if key not in cache:
            row = rows[int(i)]
            measured = measure_edit(
                row[0], row[2][int(donor_index)], components,
                MASKS[int(mask)], mu, sd,
                train_q99=q99)
            check = check_channel_admissibility(
                measured["mean_delta"], train_reference.get(pair))
            cache[key] = (measured, check)
        return cache[key]

    def collect_metrics(recs, pair, basis=None) -> dict:
        vectors, abs_vectors, boundaries, checks, supports = [], [], [], [], []
        for rec in recs:
            if rec.get("chosen_mask") is None:
                continue
            for d in range(4):
                measured, check = edit_metrics(
                    rec["index"], rec["chosen_mask"], d, pair)
                vectors.append(measured["mean_delta"])
                abs_vectors.append(measured["mean_absolute_delta"])
                boundaries.append(measured["boundary_jumps"])
                supports.append(measured["support_fraction"])
                checks.append(check)
        if not vectors:
            return dict(
                basis=basis,
                channel_edits=None, boundary_jumps=None,
                channel_combination_admissibility=None,
                max_changed_sample_fraction=None,
            )
        if basis is None:
            basis = ("verified_successes"
                     if any(r.get("outcome") == "success" for r in recs)
                     else "issued_no_verified")
        max_support = float(max(supports))
        if max_support > CAP + 1e-12:
            raise AssertionError("card edit exceeds 35% support cap")
        return dict(
            basis=basis,
            max_changed_sample_fraction=max_support,
            channel_edits=serialize_channel_summary(
                vectors, abs_vectors, names, basis),
            boundary_jumps=aggregate_boundaries(boundaries, names, q99),
            channel_combination_admissibility=aggregate_admissibility(
                checks, names),
        )

    pairs = {}
    for pair in sorted(set(str(row[1]) for row in rows)):
        pair_records = [r for r in dep_records if r["pair"] == pair]
        issued_recs = [r for r in pair_records
                       if r.get("chosen_mask") is not None]
        verified_recs = [r for r in pair_records
                         if r.get("outcome") == "success"]
        rule_items = rules_records.get(pair, [])
        rule_indices = [int(item["index"]) for item in rule_items]
        failure_reasons = {
            reason: sum(r.get("outcome") == reason for r in pair_records)
            for reason in FAILURE_REASONS
        }
        outcome_counts = dict(success=len(verified_recs), **failure_reasons)
        if sum(outcome_counts.values()) != len(pair_records):
            raise AssertionError("pair outcome categories do not reconcile")
        if pair_policy:
            search_counts = {
                "direct_rule": sum(r.get("search_type") == "direct_rule"
                                   for r in issued_recs),
                "fallback_after_rule_miss": sum(
                    r.get("search_type") == "fallback_after_rule_miss"
                    for r in issued_recs),
                "fallback_no_pair_rule": sum(
                    r.get("search_type") == "fallback_no_pair_rule"
                    for r in issued_recs),
            }
            if sum(search_counts.values()) != len(issued_recs):
                raise AssertionError("search categories do not reconcile")
        else:
            search_counts = {"not_applicable": len(issued_recs)}
        fallback_cases = []
        for rec in issued_recs:
            if not rec.get("fallback"):
                continue
            case_metrics = collect_metrics(
                [rec], pair,
                basis=("verified_successes"
                       if rec.get("outcome") == "success"
                       else "issued_no_verified"))
            fallback_cases.append(dict(
                index=rec["index"],
                group=rec["group"],
                pair=rec["pair"],
                target=rec["target"],
                mask=rec["chosen_mask"],
                mask_bins=rec["mask_bins"],
                intervals_samples=intervals_in_samples(
                    components, rec["mask_bins"]),
                search_type=rec["search_type"],
                fallback=True,
                working_donor_predictions=rec["working_donor_predictions"],
                working_donor_success=rec["working_donor_success"],
                verification_donor_predictions=rec[
                    "verification_donor_predictions"],
                verification_donor_success=rec["verification_donor_success"],
                outcome=rec["outcome"],
                failure_reason=rec["failure_reason"],
                failed_verification_donors=rec[
                    "failed_verification_donors"],
                **case_metrics,
            ))

        train_rules = []
        for item in rule_items:
            support = support_for_pair_mask(
                train_reference, pair, item["index"])
            train_rules.append(dict(
                **item,
                intervals_samples=intervals_in_samples(
                    components, item["bins_zero_based"]),
                train_hit_windows=support["hit_windows"],
                train_hit_groups=support["hit_groups"],
                train_donor_edits=support["donor_edits"],
            ))
        ref = train_reference.get(pair)
        pair_train_support = dict(
            hit_windows=int(ref["hit_windows"]) if ref else 0,
            hit_groups=len(ref["hit_groups"]) if ref else 0,
            groups=list(ref["hit_groups"]) if ref else [],
            hit_masks=list(ref["hit_masks"]) if ref else [],
            donor_edits=int(ref["donor_edits"]) if ref else 0,
            sign_pattern_count=(len(ref["sign_patterns"]) if ref else 0),
        )

        by_mask = defaultdict(list)
        for rec in issued_recs:
            by_mask[int(rec["chosen_mask"])].append(rec)
        all_masks = sorted(set(by_mask) | set(rule_indices))
        mask_cards = {}
        for mask in all_masks:
            m_recs = by_mask.get(mask, [])
            m_verified = [r for r in m_recs
                          if r.get("outcome") == "success"]
            intervals = intervals_in_samples(components, MASKS[mask])
            if m_recs:
                m_metrics = collect_metrics(
                    m_verified if m_verified else m_recs, pair)
            else:
                m_metrics = dict(
                    basis="not_issued",
                    channel_edits=None, boundary_jumps=None,
                    channel_combination_admissibility=None,
                    max_changed_sample_fraction=None,
                )
            mask_cards[str(mask)] = dict(
                mask=int(mask),
                mask_bins=list(MASKS[mask]),
                intervals_samples=intervals,
                train_support=support_for_pair_mask(
                    train_reference, pair, mask),
                train_rule_mask=bool(mask in rule_indices),
                pair_n_windows=len(pair_records),
                issued=len(m_recs),
                verified=len(m_verified),
                verification_failed=sum(
                    r.get("outcome") == "verification_failed"
                    for r in m_recs),
                success_fraction_all=(
                    float(len(m_verified) / len(pair_records))
                    if pair_records else None),
                success_fraction_issued=(
                    float(len(m_verified) / len(m_recs))
                    if m_recs else None),
                independent_test_groups=dict(
                    issued=len({r["group"] for r in m_recs}),
                    verified=len({r["group"] for r in m_verified}),
                ),
                failure_reasons=dict(
                    verification_failed=sum(
                        r.get("outcome") == "verification_failed"
                        for r in m_recs),
                    failed_verification_donor_counts=donor_outcome_summary(
                        m_recs)["verification"]["failed_donor_counts"],
                ),
                donor_outcomes=donor_outcome_summary(m_recs),
                **m_metrics,
            )

        basis_recs = verified_recs if verified_recs else issued_recs
        pair_metrics = collect_metrics(
            basis_recs, pair,
            basis=("verified_successes" if verified_recs
                   else ("issued_no_verified" if issued_recs else None)))
        groups_total = {r["group"] for r in pair_records}
        groups_issued = {r["group"] for r in issued_recs}
        groups_verified = {r["group"] for r in verified_recs}
        pair_cards = dict(
            n_windows=len(pair_records),
            eligible=sum(bool(r.get("eligible")) for r in pair_records),
            issued=len(issued_recs),
            verified=len(verified_recs),
            success_fraction_all=float(len(verified_recs) / len(pair_records)),
            success_fraction_issued=(
                float(len(verified_recs) / len(issued_recs))
                if issued_recs else None),
            outcome_counts=outcome_counts,
            failure_reasons=failure_reasons,
            independent_groups=dict(
                total=len(groups_total),
                issued=len(groups_issued),
                verified=len(groups_verified),
                groups_total=sorted(groups_total),
                groups_issued=sorted(groups_issued),
                groups_verified=sorted(groups_verified),
            ),
            working_and_verification_donors=dict(
                working_panel=working_panel_summary(pair_records),
                issued_chosen=donor_outcome_summary(pair_records),
            ),
            has_pair_rule=bool(rule_indices),
            rule_masks=rule_indices,
            search_type_counts=search_counts,
            all_issued_are_fallback=(
                all(bool(r.get("fallback")) for r in issued_recs)
                if pair_policy and issued_recs else None),
            fallback_cases=fallback_cases,
            train_support=pair_train_support,
            train_rules=train_rules,
            masks=mask_cards,
            **pair_metrics,
        )
        pairs[pair] = pair_cards
    return pairs


def compute_pair_test(rows, detailed, selected, rules_records) -> dict:
    rule_map = {
        str(pair): [int(item["index"]) for item in items]
        for pair, items in rules_records.items()
    }
    out = {}
    for pair in sorted(set(str(row[1]) for row in rows)):
        indices = [i for i, row in enumerate(rows) if row[1] == pair]
        rule_indices = rule_map.get(pair, [])
        out[pair] = dict(
            n=len(indices),
            has_rules=bool(rule_indices),
            selected=sum(detailed[selected]["hit"][i] for i in indices),
            pair=sum(detailed["pair"]["hit"][i] for i in indices),
            pooled=sum(detailed["global"]["hit"][i] for i in indices),
            direct=sum(
                detailed["pair"]["hit"][i] for i in indices
                if detailed["pair"]["chosen"][i] in rule_indices),
        )
    return out


def published_checks(cards, pair_test, rules_records, components) -> dict:
    expected_2_1 = dict(
        n=20, has_rules=True, rule_masks=[65], rule_bins=[0, 2, 5],
        rule_hits=8, rule_total=17, rule_new_groups=4,
        selected=1, pair=2, pooled=3, direct=2,
    )
    expected_3_4 = dict(
        n=44, has_rules=False, rule_masks=[],
        selected=12, pair=12, pooled=12, direct=0,
        all_issued_fallback=True, fallback_verified=12,
    )
    pt_21 = pair_test.get("2>1", {})
    rl_21 = rules_records.get("2>1", [])
    obs_2_1 = dict(
        n=pt_21.get("n"),
        has_rules=pt_21.get("has_rules"),
        rule_masks=[int(z["index"]) for z in rl_21],
        rule_bins=(rl_21[0]["bins_zero_based"]
                   if len(rl_21) == 1 else
                   [[int(z["index"]), z["bins_zero_based"]] for z in rl_21]),
        rule_hits=(rl_21[0]["hits"] if len(rl_21) == 1 else None),
        rule_total=(rl_21[0]["total"] if len(rl_21) == 1 else None),
        rule_new_groups=(rl_21[0]["new_groups"] if len(rl_21) == 1 else None),
        selected=pt_21.get("selected"),
        pair=pt_21.get("pair"),
        pooled=pt_21.get("pooled"),
        direct=pt_21.get("direct"),
    )
    card_21 = cards.get("2>1", {})
    mask65 = card_21.get("masks", {}).get("65")
    observed_mask65_intervals = (
        mask65["intervals_samples"] if mask65 is not None else None)
    expected_rule_intervals = intervals_in_samples(components, [0, 2, 5])
    train_rule_21 = card_21.get("train_rules", [])
    observed_train_rule_intervals = (
        train_rule_21[0]["intervals_samples"]
        if train_rule_21 else None)

    pt_34 = pair_test.get("3>4", {})
    card_34 = cards.get("3>4", {})
    fallback_34 = card_34.get("fallback_cases", [])
    issued_34 = int(card_34.get("issued", 0))
    observed_all_fallback = (
        issued_34 > 0 and len(fallback_34) == issued_34)
    obs_3_4 = dict(
        n=pt_34.get("n"),
        has_rules=pt_34.get("has_rules"),
        rule_masks=[int(z["index"])
                    for z in rules_records.get("3>4", [])],
        selected=pt_34.get("selected"),
        pair=pt_34.get("pair"),
        pooled=pt_34.get("pooled"),
        direct=pt_34.get("direct"),
        all_issued_fallback=observed_all_fallback,
        fallback_verified=sum(
            case.get("outcome") == "success" for case in fallback_34),
    )
    checks_2_1 = dict(
        expected=expected_2_1,
        observed=obs_2_1,
        matches=obs_2_1 == expected_2_1,
        expected_rule_intervals=expected_rule_intervals,
        observed_mask65_intervals=observed_mask65_intervals,
        mask65_card_present=mask65 is not None,
        mask65_intervals_match=(
            observed_mask65_intervals == expected_rule_intervals),
        train_rule_intervals_match=(
            observed_train_rule_intervals == expected_rule_intervals),
        fallback_cases=len(card_21.get("fallback_cases", [])),
        fallback_case_masks=sorted({
            int(case["mask"]) for case in card_21.get("fallback_cases", [])}),
    )
    checks_3_4 = dict(
        expected=expected_3_4,
        observed=obs_3_4,
        matches=obs_3_4 == expected_3_4,
        issued=issued_34,
        fallback_cases=len(fallback_34),
        fallback_masks=sorted({
            int(case["mask"]) for case in fallback_34}),
        all_fallback_cases_have_intervals=all(
            bool(case.get("intervals_samples")) for case in fallback_34),
        all_fallback_cases_have_channel_edits=all(
            case.get("channel_edits") is not None for case in fallback_34),
        all_fallback_cases_have_boundary_checks=all(
            case.get("boundary_jumps") is not None for case in fallback_34),
        all_fallback_cases_have_admissibility=all(
            case.get("channel_combination_admissibility") is not None
            for case in fallback_34),
        all_fallback_no_pair_rule=all(
            case.get("search_type") == "fallback_no_pair_rule"
            for case in fallback_34),
    )
    return dict(pair_2_1=checks_2_1, pair_3_4=checks_3_4)


def run(name, kind, root, out, *, source=None):
    raw, y, test, yt, f, r, v, t, rg, vg, tg, meta = data(
        name, root, source=source)
    del yt  # TEST labels are intentionally never referenced below.
    mu, sd, profiles, model, ledger = fit_predictor(
        raw[f], y[f], kind, 57, 120)
    xf, xr, xv = (apply_standardizer(raw[ix], mu, sd)
                  for ix in (f, r, v))
    components = make_components(xf.shape[1:], 10, "all_channels")
    names = channel_names(name, xf.shape[-1])
    bank = fit_real_donor_bank(xf, y[f], components, max_donors=16, seed=67)
    bank_calls = sum(len(z) for z in bank.donors.values())
    screen = {k: model(z).argmax(axis=1)
              for k, z in bank.donors.items()}
    if ledger["examples"] != bank_calls:
        raise AssertionError("donor screening accounting mismatch")

    def build(x, scores):
        return examples(x, scores, components, profiles, bank, screen)

    train_rows = build(xr, model(xr))
    idx, hits, fit_cost, positives = training_hits(
        train_rows, components, model)
    if len(idx) == 0:
        raise ValueError("no eligible TRAIN ranking examples")
    models = fit_orders(np.stack([train_rows[i][3] for i in idx]), hits)
    rules = fit_rules([train_rows[i][1] for i in idx], hits, rg[idx])
    rules_records = {
        key: [z.record() for z in items] for key, items in rules.items()
    }

    archived_path = (
        Path(__file__).resolve().parents[1] / "artifacts"
        / "transition_rules_2026_12_17" / f"{name}_{kind}.json")
    archived = json.loads(archived_path.read_text())
    archived_checks = dict(
        data_sha=meta["npz"] == archived["data_sha"],
        model_sha=ledger["fitted_model_sha256"] == archived["model_sha"],
        rule_fit_inputs=fit_cost == archived["rule_fit_inputs"],
        positive_masks=positives == archived["positive_masks"],
        rules=rules_records == archived["rules"],
    )
    if not all(archived_checks.values()):
        raise AssertionError("archived TRAIN report mismatch")

    val_rows = build(xv, model(xv))
    dev, selection = compare(
        val_rows, components, model, ledger, models, rules, vg)
    archived_checks["selection"] = selection == archived["selection"]
    deployed = "pair" if selection["guard"]["enable"] else selection["selected"]
    archived_checks["deployed"] = deployed == archived["deployed"]
    if not all(archived_checks.values()):
        raise AssertionError("validation selection or deployed policy changed")

    train_q99 = train_adjacent_q99(raw)
    train_reference = build_train_reference(
        train_rows, idx, hits, rg, components, mu, sd)

    xt = apply_standardizer(test, mu, sd)
    original = model(xt)
    rows = build(xt[t], original[t])
    orders = [ranked(row[3], models) if row[3] is not None else {}
              for row in rows]

    def queue_for(family, scope=None):
        def queue(i):
            key = rows[i][1] if scope == "pair" else "all"
            prefix = rules.get(key, ()) if scope else ()
            return panel(orders[i][family], prefix) if orders[i] else []
        return queue

    detailed = {}
    for family in FAMILIES:
        q = queue_for(family)
        detailed[family] = evaluate_detailed(
            rows, [q(i) for i in range(len(rows))], components, model,
            ledger, group_ids=tg)
    base = selection["selected"]
    q_all = queue_for(base, "all")
    detailed["global"] = evaluate_detailed(
        rows, [q_all(i) for i in range(len(rows))], components, model,
        ledger, group_ids=tg)
    q_pair = queue_for(base, "pair")
    detailed["pair"] = evaluate_detailed(
        rows, [q_pair(i) for i in range(len(rows))], components, model,
        ledger, group_ids=tg, rules=rules, pair_scope=True)

    clean_aggregates = {
        key: {k: value[k] for k in
              ("n", "eligible", "issued", "transfer", "search", "audit")}
        for key, value in detailed.items()
    }
    archived_checks["clean"] = clean_aggregates == archived["clean"]
    pair_test = compute_pair_test(rows, detailed, base, rules_records)
    archived_checks["pair_test"] = pair_test == archived["pair_test"]
    if not all(archived_checks.values()):
        raise AssertionError("archived TEST clean aggregates changed")

    cards = build_cards(
        rows, detailed, deployed, rules_records, train_reference,
        train_q99, components, names, mu, sd)
    expected_checks = published_checks(
        cards, pair_test, rules_records, components)
    if name == "UCI" and kind == "extratrees":
        checks_21 = expected_checks["pair_2_1"]
        checks_34 = expected_checks["pair_3_4"]
        published_ok = (
            checks_21["matches"]
            and checks_21["mask65_card_present"]
            and checks_21["mask65_intervals_match"]
            and checks_21["train_rule_intervals_match"]
            and checks_34["matches"]
            and checks_34["all_fallback_cases_have_intervals"]
            and checks_34["all_fallback_cases_have_channel_edits"]
            and checks_34["all_fallback_cases_have_boundary_checks"]
            and checks_34["all_fallback_cases_have_admissibility"]
            and checks_34["all_fallback_no_pair_rule"]
        )
        if not published_ok:
            raise AssertionError(
                "published 2>1 / 3>4 transition checks failed")

    test_clean_calls = sum(
        item["search"] + item["audit"] for item in detailed.values())
    dev_calls = sum(
        item["search"] + item["audit"] for item in dev.values())
    costs = dict(
        bank_screen_model_examples=bank_calls,
        development_rows_model_examples=len(r),
        rule_fit_model_examples=fit_cost,
        validation_rows_model_examples=len(v),
        development_selection_model_calls=dev_calls,
        test_original_prediction_examples=len(xt),
        test_clean_model_calls=test_clean_calls,
        train_reference_model_calls=0,
    )
    costs["total_model_examples"] = sum(costs.values())
    if costs["total_model_examples"] != ledger["examples"]:
        raise AssertionError(
            f"model calls unreconciled: {costs['total_model_examples']} "
            f"vs {ledger['examples']}")

    report = dict(
        dataset=name,
        model=kind,
        protocol="transition_card_protocol_2026-12-17",
        parent_commit="d2f0d9e",
        test_labels_used=False,
        test_used_for_configuration=False,
        prediction_changed=False,
        prediction_policy="cards are read-only audit artifacts; no prediction is replaced",
        data_sha=meta["npz"],
        model_sha=ledger["fitted_model_sha256"],
        selection=selection,
        deployed=deployed,
        channel_names=names,
        group_unit=("official TEST subject IDs (independent participants)"
                    if name == "UCI" else
                    "deterministic TEST blocks (not independent participants)"),
        rule_fit_inputs=fit_cost,
        positive_masks=positives,
        train_reference=serialize_train_reference(train_reference, names),
        checks=dict(
            archived_report_matches=archived_checks,
            **expected_checks,
            model_calls_reconciled=True,
            prediction_changed=False,
        ),
        costs=costs,
        clean_aggregates=clean_aggregates,
        pair_test=pair_test,
        pairs=cards,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")
    outcomes = []
    for rec in classified_records(
            detailed[deployed]["records"], rules_records,
            pair_policy=(deployed == "pair")):
        item = dict(rec)
        if item["mask_bins"] is not None:
            item["intervals_samples"] = intervals_in_samples(
                components, item["mask_bins"])
        outcomes.append(item)
    (out / "outcomes.json").write_text(json.dumps(dict(
        dataset=name, model=kind, policy=deployed,
        group_unit=report["group_unit"],
        records=outcomes), indent=2, allow_nan=False) + "\n")
    (out / "environment.txt").write_text(
        f"python={sys.version}\nnumpy={np.__version__}\n"
        f"scikit_learn={sklearn.__version__}\n", encoding="utf8")
    for key in ("dataset", "model", "deployed", "selection", "costs",
                "checks", "pair_test"):
        print("EVIDENCE", key, json.dumps(report[key], allow_nan=False),
              flush=True)
    print("PAIR_CHECKS", json.dumps(expected_checks, allow_nan=False),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("model", choices=("raw_mlp", "extratrees"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=None,
                        help="optional prepared source.npz archive")
    cli = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(cli.dataset, cli.model, Path(tmp), cli.out,
            source=cli.source)
