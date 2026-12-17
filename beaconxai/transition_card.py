"""Descriptive transition cards for frozen time-series transition rules.

Protocol: artifacts/transition_card_protocol_2026-12-17.md. Cards report
sample intervals, raw-unit channel changes, donor outcomes and TRAIN-only
boundary/channel consistency checks. They are audit artifacts only: no
classifier prediction or frozen policy is changed.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from .transition_rules import MASKS
from .verified_counterfactual import splice

TOL = 1e-12
CAP = .35
TAPER = 2


def sign_label(value: float, tol: float = TOL) -> str:
    value = float(value)
    if value > tol:
        return "+"
    if value < -tol:
        return "-"
    return "0"


def _normalizer_for_shape(values, shape, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    if arr.ndim > len(shape):
        lead = arr.shape[:arr.ndim - len(shape)]
        if all(d == 1 for d in lead):
            arr = arr.reshape(arr.shape[-len(shape):])
    try:
        out = np.broadcast_to(arr, shape)
    except ValueError as exc:
        raise ValueError(f"{name} cannot broadcast to {shape}") from exc
    return np.asarray(out, dtype=float)


def _standardizer(source_shape, mu, sd) -> tuple[np.ndarray, np.ndarray]:
    mu_b = _normalizer_for_shape(mu, source_shape, name="mu")
    sd_b = _normalizer_for_shape(sd, source_shape, name="sd")
    if np.any(sd_b <= 0):
        raise ValueError("sd must be positive")
    return mu_b, sd_b


def component_indices_for_bins(components, bins) -> list[int]:
    """Map zero-based time-bin indices to single-group component indices."""
    bins = [int(b) for b in bins]
    if not bins or len(set(bins)) != len(bins):
        raise ValueError("selected bins must be nonempty and distinct")
    groups = {int(c.group) for c in components}
    if len(groups) != 1:
        raise ValueError("transition cards require single-group all-channel components")
    group = next(iter(groups))
    lookup = {(int(c.group), int(c.time_bin)): i
              for i, c in enumerate(components)}
    result = []
    for b in bins:
        if (group, b) not in lookup:
            raise ValueError(f"unknown time bin {b}")
        result.append(lookup[(group, b)])
    return result


def intervals_in_samples(components, bins) -> list[dict]:
    """Half-open sample intervals [t0, t1) for selected time bins."""
    indices = component_indices_for_bins(components, bins)
    out = []
    for b, i in zip([int(b) for b in bins], indices):
        c = components[i]
        t0, t1 = int(c.t0), int(c.t1)
        if not (0 <= t0 < t1):
            raise ValueError("invalid component interval")
        out.append(dict(
            bin=b,
            start_sample=t0,
            end_sample_exclusive=t1,
            samples=t1 - t0,
            range=f"[{t0},{t1})",
            one_based_inclusive=[t0 + 1, t1],
        ))
    return out


def measure_edit(source_z, donor_z, components, bins, mu, sd, *,
                 train_q99=None, taper: int = TAPER) -> dict:
    """Splice one donor and measure raw-unit channel and seam changes.

    Inputs source_z/donor_z are standardized signals; mu/sd are the TRAIN
    standardizer. No input array is modified.
    """
    source_z = np.asarray(source_z, dtype=float)
    donor_z = np.asarray(donor_z, dtype=float)
    if (source_z.ndim != 2 or source_z.shape != donor_z.shape
            or not np.isfinite(source_z).all()
            or not np.isfinite(donor_z).all()):
        raise ValueError("finite same-shaped [T,C] standardized signals required")
    if not isinstance(taper, int) or isinstance(taper, bool) or taper < 0:
        raise ValueError("taper must be a nonnegative integer")
    mu_b, sd_b = _standardizer(source_z.shape, mu, sd)
    selected = component_indices_for_bins(components, bins)
    edited_z = splice(source_z, donor_z, components, selected, taper=taper)
    raw_source = source_z * sd_b + mu_b
    raw_edited = edited_z * sd_b + mu_b
    delta_raw = raw_edited - raw_source

    t_len, channels = source_z.shape
    selected_time = np.zeros(t_len, dtype=bool)
    for i in selected:
        c = components[i]
        selected_time[int(c.t0):int(c.t1)] = True
    if not selected_time.any():
        raise ValueError("empty selected support")

    mean_delta = delta_raw[selected_time].mean(axis=0)
    mean_abs_delta = np.abs(delta_raw[selected_time]).mean(axis=0)
    out = dict(
        mean_delta=mean_delta,
        mean_absolute_delta=mean_abs_delta,
        direction=[sign_label(v) for v in mean_delta],
        magnitude=np.abs(mean_delta),
        support_fraction=float(
            np.mean(np.abs(edited_z - source_z) > 1e-8)),
    )

    seams = sorted({
        int(c.t0) for c in (components[i] for i in selected)
        if 0 < int(c.t0) < t_len
    } | {
        int(c.t1) for c in (components[i] for i in selected)
        if 0 < int(c.t1) < t_len
    })
    if train_q99 is not None:
        q99 = np.asarray(train_q99, dtype=float).reshape(-1)
        if (q99.shape != (channels,)
                or not np.isfinite(q99).all() or np.any(q99 <= 0)):
            raise ValueError("positive finite per-channel train_q99 required")
        if seams:
            seam_array = np.asarray(seams, dtype=int)
            edited_jump = np.abs(
                raw_edited[seam_array] - raw_edited[seam_array - 1])
            source_jump = np.abs(
                raw_source[seam_array] - raw_source[seam_array - 1])
            ratios = edited_jump / q99[None, :]
            exceeds = edited_jump > q99[None, :]
            out["boundary_jumps"] = dict(
                seams=seams,
                edited_max_jump=float(edited_jump.max()),
                source_max_jump=float(source_jump.max()),
                max_ratio_to_train_q99=float(ratios.max()),
                exceeding_channel_seams=int(exceeds.sum()),
                total_channel_seams=int(exceeds.size),
                any_exceeds=bool(exceeds.any()),
            )
        else:
            out["boundary_jumps"] = dict(
                seams=[], edited_max_jump=0.0, source_max_jump=0.0,
                max_ratio_to_train_q99=0.0, exceeding_channel_seams=0,
                total_channel_seams=0, any_exceeds=False,
            )
    return out


def train_adjacent_q99(raw_train) -> np.ndarray:
    """Per-channel 99th percentile of |adjacent difference| on TRAIN rows."""
    raw = np.asarray(raw_train, dtype=float)
    if (raw.ndim != 3 or len(raw) < 1 or raw.shape[1] < 2
            or not np.isfinite(raw).all()):
        raise ValueError("finite [N,T,C] TRAIN windows with T>=2 required")
    diffs = np.abs(np.diff(raw, axis=1)).reshape(-1, raw.shape[-1])
    q99 = np.quantile(diffs, 0.99, axis=0)
    if not np.isfinite(q99).all() or np.any(q99 <= 0):
        raise ValueError("TRAIN adjacent-difference q99 must be positive and finite")
    return q99


def build_train_reference(rows, idx, hits, groups, components, mu, sd, *,
                          taper: int = TAPER) -> dict:
    """Empirical TRAIN hit channel ranges/sign patterns and pair-mask support."""
    hits = np.asarray(hits, dtype=bool)
    if hits.shape != (len(idx), len(MASKS)):
        raise ValueError("hits must align with idx and the 175 masks")
    groups = np.asarray(groups)
    if len(groups) != len(rows):
        raise ValueError("groups must align with rows")
    pair_vectors = defaultdict(list)
    pair_patterns = defaultdict(set)
    pair_windows = defaultdict(set)
    pair_hit_groups = defaultdict(set)
    pair_masks = defaultdict(set)
    mask_windows = defaultdict(set)
    mask_groups = defaultdict(set)
    mask_edits = defaultdict(int)
    for k, row_i in enumerate(idx):
        row_i = int(row_i)
        row = rows[row_i]
        pair = str(row[1])
        group = int(groups[row_i])
        donors = row[2]
        if donors is None or len(donors) != 4:
            raise ValueError("TRAIN hit row requires four donors")
        for mask in np.flatnonzero(hits[k]):
            mask = int(mask)
            bins = MASKS[mask]
            key = (pair, mask)
            pair_windows[pair].add(row_i)
            pair_hit_groups[pair].add(group)
            pair_masks[pair].add(mask)
            mask_windows[key].add(row_i)
            mask_groups[key].add(group)
            for donor in donors:
                metrics = measure_edit(row[0], donor, components, bins,
                                       mu, sd, taper=taper)
                vector = metrics["mean_delta"]
                pair_vectors[pair].append(vector)
                pair_patterns[pair].add(
                    tuple(sign_label(v) for v in vector))
                mask_edits[key] += 1
    reference = {}
    for pair, vectors in pair_vectors.items():
        arr = np.stack(vectors)
        ranges = [(float(arr[:, c].min()), float(arr[:, c].max()))
                  for c in range(arr.shape[1])]
        mask_support = {}
        for (p, mask), _ in sorted(mask_windows.items()):
            if p != pair:
                continue
            mask_support[str(mask)] = dict(
                hit_windows=len(mask_windows[(p, mask)]),
                hit_groups=len(mask_groups[(p, mask)]),
                sorted_hit_groups=sorted(mask_groups[(p, mask)]),
                donor_edits=int(mask_edits[(p, mask)]),
            )
        reference[pair] = dict(
            channel_ranges=ranges,
            sign_patterns=pair_patterns[pair],
            hit_windows=len(pair_windows[pair]),
            hit_groups=sorted(pair_hit_groups[pair]),
            hit_masks=sorted(pair_masks[pair]),
            donor_edits=len(vectors),
            mask_support=mask_support,
        )
    return reference


def check_channel_admissibility(vector, reference_pair) -> dict:
    """Check a raw-unit channel mean-delta vector against TRAIN hit support."""
    v = np.asarray(vector, dtype=float).reshape(-1)
    if not np.isfinite(v).all():
        raise ValueError("finite channel vector required")
    if reference_pair is None or reference_pair.get("hit_windows", 0) == 0:
        sign = [sign_label(x) for x in v]
        return dict(
            admissible=False, in_range=False, sign_pattern_observed=False,
            out_of_range_channels=[],
            sign_pattern=sign, reasons=["no_train_hit_support"],
        )
    ranges = reference_pair["channel_ranges"]
    if len(ranges) != len(v):
        raise ValueError("channel vector does not match TRAIN reference")
    out_of_range = []
    for c, (lo, hi) in enumerate(ranges):
        if v[c] < lo - TOL or v[c] > hi + TOL:
            out_of_range.append(c)
    signs = tuple(sign_label(x) for x in v)
    pattern_seen = signs in reference_pair["sign_patterns"]
    reasons = []
    if out_of_range:
        reasons.append("channel_out_of_train_range")
    if not pattern_seen:
        reasons.append("sign_pattern_unseen")
    return dict(
        admissible=not reasons,
        in_range=not out_of_range,
        sign_pattern_observed=pattern_seen,
        out_of_range_channels=out_of_range,
        sign_pattern=list(signs),
        reasons=reasons,
    )


def support_for_pair_mask(reference: dict, pair: str, mask: int) -> dict:
    ref = reference.get(pair)
    if ref is None:
        return dict(hit_windows=0, hit_groups=0, sorted_hit_groups=[],
                    donor_edits=0)
    return ref["mask_support"].get(
        str(int(mask)),
        dict(hit_windows=0, hit_groups=0, sorted_hit_groups=[], donor_edits=0),
    )


def _rule_index(item) -> int:
    if isinstance(item, dict):
        return int(item["index"])
    return int(getattr(item, "index", item))


def rule_indices_by_pair(rules) -> dict[str, list[int]]:
    if rules is None:
        return {}
    return {str(pair): [_rule_index(item) for item in items]
            for pair, items in rules.items()}


def classify_search(mask: int, pair: str,
                    rule_indices: dict[str, list[int]]
                    | list[int] | set[int] | tuple[int, ...]) -> tuple[str, bool]:
    """Classify an issued mask as direct rule or fallback search."""
    if isinstance(rule_indices, dict):
        indices = {int(v) for v in rule_indices.get(str(pair), [])}
    else:
        indices = {int(v) for v in rule_indices}
    mask = int(mask)
    if mask in indices:
        return "direct_rule", False
    if indices:
        return "fallback_after_rule_miss", True
    return "fallback_no_pair_rule", True


def predict_jobs(rows, jobs, components, model, *,
                 taper: int = TAPER) -> np.ndarray:
    """Run fixed-panel model checks and return predicted class indices."""
    predictions: list[int] = []
    for start in range(0, len(jobs), 512):
        batch = []
        for i, mask, d in jobs[start:start + 512]:
            x = rows[i][0]
            donors = rows[i][2]
            if donors is None:
                raise ValueError("model job requires four-donor row")
            z = splice(x, donors[int(d)], components, MASKS[int(mask)],
                       taper=taper)
            if np.mean(np.abs(z - x) > 1e-8) > CAP:
                raise AssertionError("ten-bin support invariant")
            batch.append(z)
        scores = np.asarray(model(np.stack(batch)), dtype=float)
        if (scores.ndim != 2 or scores.shape[0] != len(batch)
                or not np.isfinite(scores).all()):
            raise ValueError("invalid model output")
        predictions.extend(np.argmax(scores, axis=1).astype(int).tolist())
    return np.asarray(predictions, dtype=int)


def evaluate_detailed(rows, queues, components, model, ledger, *,
                      group_ids=None, rules: dict | None = None,
                      pair_scope: bool = False,
                      taper: int = TAPER) -> dict:
    """Q16 evaluation with per-window donor outcomes/failure reasons.

    Same model calls and panel invariant as scripts.run_transition_rules.evaluate.
    Only physical splicing and model predictions are used; labels are not read.
    """
    if ledger is None or "examples" not in ledger:
        raise ValueError("model ledger required")
    if len(rows) != len(queues):
        raise ValueError("queues must align with rows")
    valid = [i for i, row in enumerate(rows) if row[2] is not None]
    for i in valid:
        q = list(queues[i])
        if len(q) != 8 or len(set(q)) != 8:
            raise AssertionError("Q16 violation")
    jobs = [(i, m, d) for i in valid for m in queues[i] for d in (0, 1)]
    if len(jobs) != 16 * len(valid):
        raise AssertionError("Q16 violation")
    before = int(ledger["examples"])
    work_predictions = predict_jobs(rows, jobs, components, model,
                                    taper=taper)
    if len(work_predictions) != len(jobs):
        raise AssertionError("missing working-donor predictions")
    work = work_predictions.reshape(len(valid), 8, 2)

    chosen = np.full(len(rows), -1, dtype=int)
    accepted_rows = []
    for k, i in enumerate(valid):
        target = int(str(rows[i][1]).split(">")[1])
        mask_ok = (work[k] == target).all(axis=1)
        if mask_ok.any():
            pos = int(np.argmax(mask_ok))
            chosen[i] = int(queues[i][pos])
            accepted_rows.append((i, k, pos))
    issued = [i for i, _, _ in accepted_rows]
    external = [(i, int(chosen[i]), d) for i in issued for d in (2, 3)]
    audit_predictions = predict_jobs(rows, external, components, model,
                                     taper=taper)
    if len(audit_predictions) != len(external):
        raise AssertionError("missing verification-donor predictions")
    audit_by_row = {
        i: audit_predictions[2 * j:2 * j + 2]
        for j, (i, _, _) in enumerate(accepted_rows)
    }
    if int(ledger["examples"]) - before != len(jobs) + len(external):
        raise AssertionError("model accounting")

    accepted_position = {i: (k, pos) for i, k, pos in accepted_rows}
    valid_position = {i: k for k, i in enumerate(valid)}
    rule_indices = rule_indices_by_pair(rules) if rules is not None else {}
    records = []
    hit = np.zeros(len(rows), dtype=bool)
    for i, row in enumerate(rows):
        pair = str(row[1])
        eligible = row[2] is not None
        target = int(pair.split(">")[1])
        group = (int(group_ids[i]) if group_ids is not None
                 and i < len(group_ids) else None)
        record = dict(
            index=i, pair=pair, group=group, target=target,
            eligible=bool(eligible), chosen_mask=None, mask_bins=None,
            outcome="missing_four_donors", failure_reason="missing_four_donors",
            working_panel_masks=None, working_panel_predictions=None,
            working_panel_donor_success_counts=None,
            working_panel_both_success_masks=None,
            working_donor_predictions=None, working_donor_success=None,
            verification_donor_predictions=None,
            verification_donor_success=None,
            failed_verification_donors=[], search_type=None, fallback=None,
        )
        if eligible:
            k = valid_position[i]
            panel_preds = work[k].astype(int).tolist()
            panel_success = (work[k] == target)
            both_masks = (work[k] == target).all(axis=1)
            record.update(
                working_panel_masks=[int(v) for v in queues[i]],
                working_panel_predictions=panel_preds,
                working_panel_donor_success_counts=(
                    panel_success.sum(axis=0).astype(int).tolist()),
                working_panel_both_success_masks=int(both_masks.sum()),
            )
            if i not in accepted_position:
                record["outcome"] = "no_working_mask"
                record["failure_reason"] = "no_working_mask"
        if i in accepted_position:
            k, pos = accepted_position[i]
            mask = int(chosen[i])
            p_work = work[k, pos, :].astype(int).tolist()
            p_audit = audit_by_row[i].astype(int).tolist()
            working_ok = [p == target for p in p_work]
            audit_ok = [p == target for p in p_audit]
            success = all(working_ok) and all(audit_ok)
            failed_audit = [2 + j for j, p in enumerate(p_audit)
                            if p != target]
            outcome = "success" if success else "verification_failed"
            if success:
                hit[i] = True
            record.update(
                chosen_mask=mask,
                mask_bins=list(MASKS[mask]),
                outcome=outcome,
                failure_reason=None if success else outcome,
                working_donor_predictions=p_work,
                working_donor_success=working_ok,
                verification_donor_predictions=p_audit,
                verification_donor_success=audit_ok,
                failed_verification_donors=failed_audit,
            )
            if pair_scope and rules is not None:
                search_type, fallback = classify_search(
                    mask, pair, rule_indices)
                record["search_type"] = search_type
                record["fallback"] = fallback
        records.append(record)
    passed = hit.astype(int).tolist()
    return dict(
        n=len(rows), eligible=len(valid), issued=len(issued),
        transfer=int(hit.sum()), search=len(jobs), audit=len(external),
        chosen=chosen.tolist(), hit=passed, records=records,
    )
