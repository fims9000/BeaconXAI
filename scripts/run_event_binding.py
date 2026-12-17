"""Event-binding stress check for fixed transition masks.

Protocol: artifacts/event_binding_protocol_2026-12-17.md. The classifier,
donor bank, splits, selected policy and clean TEST successes reproduce the
transition-rules experiment. For each clean success we shift the source signal
by a known lag (edge-clipped, never circular) and compare:

* unchanged: original mask and original donor fragments at fixed coordinates;
* known_lag: mask intervals together with donor fragments moved by the known
  lag (oracle reference);
* estimated_lag: same transfer using a lag estimated from signal values only
  (no TEST labels and no model outputs).

Any shifted mask interval outside the window, or any splice exceeding the
35% changed-sample cap, is an abstention without model calls. Model evaluations
are charged separately for each method and lag.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beaconxai.contrastive import make_components
from beaconxai.datasets import apply_standardizer
from beaconxai.event_binding import (
    estimate_lag, mask_in_bounds, shift_series, shifted_components,
    support_fraction,
)
from beaconxai.real_donor import fit_real_donor_bank
from beaconxai.transition_rules import MASKS
from beaconxai.verified_counterfactual import splice
from scripts.run_clean_calibrated_staged_budget import fit_predictor
from scripts.run_transition_rules import (
    DATASETS, compare, data, examples, train,
)

CAP = .35
TAPER = 2
METHODS = ("unchanged", "known_lag", "estimated_lag")


def alignment_lags(length: int) -> tuple[int, ...]:
    base = max(1, int(round(length * .10)))
    edge = max(base, int(round(length * .25)))
    if edge >= length:
        edge = length - 1
    return tuple(sorted({-edge, -base, 0, base, edge}))


def evaluate_edit(x, donors, components, selected, model, target, *,
                  actual_lag, method, estimated=None):
    """Apply one fixed mask under one alignment method and charge calls."""
    if method not in METHODS:
        raise ValueError("unknown alignment method")
    xs = shift_series(x, actual_lag)
    if method == "unchanged":
        shift = 0
        edit_components = components
        edit_donors = list(donors)
    else:
        if estimated is None:
            raise ValueError("shifted methods require an applied lag")
        shift = actual_lag if method == "known_lag" else int(estimated)
        edit_components = shifted_components(components, shift)
        edit_donors = [shift_series(d, shift) for d in donors]
    base = dict(method=method, applied_shift=shift)
    if not mask_in_bounds(edit_components, selected, len(xs)):
        return dict(**base, status="abstain", reason="edge", calls=0,
                    support_max=None, predictions=None)
    edited = [splice(xs, d, edit_components, selected, taper=TAPER)
              for d in edit_donors]
    support = [support_fraction(xs, z) for z in edited]
    max_support = float(max(support))
    if max_support > CAP:
        return dict(**base, status="abstain", reason="support_cap", calls=0,
                    support_max=max_support, predictions=None)
    scores = np.asarray(model(np.stack(edited)), dtype=float)
    if scores.shape[0] != len(edited) or not np.isfinite(scores).all():
        raise ValueError("invalid model output")
    predictions = [int(v) for v in np.argmax(scores, axis=1)]
    success = all(p == int(target) for p in predictions)
    return dict(**base, status="success" if success else "failed", reason=None,
                calls=len(edited), support_max=max_support,
                predictions=predictions)


def aggregate(records, n):
    successes = sum(r["status"] == "success" for r in records)
    failed = sum(r["status"] == "failed" for r in records)
    abstained = sum(r["status"] == "abstain" for r in records)
    reasons = {k: sum(r["status"] == "abstain" and r["reason"] == k
                      for r in records)
               for k in ("edge", "support_cap")}
    supports = [r["support_max"] for r in records
                if r["support_max"] is not None]
    evaluated = n - abstained
    if len(records) != n or successes + failed + abstained != n:
        raise AssertionError("event-binding accounting mismatch")
    return dict(
        n=n, success=successes, failed=failed, abstained=abstained,
        abstain_rate=float(abstained / n),
        abstain_reasons=reasons,
        success_rate=float(successes / n),
        conditional_success_rate=(float(successes / evaluated)
                                  if evaluated else None),
        model_calls=int(sum(r["calls"] for r in records)),
        evaluated=evaluated,
        max_support=(float(max(supports)) if supports else None),
    )


def run(name, kind, root, out):
    raw, y, test, yt, f, r, v, t, rg, vg, tg, meta = data(name, root)
    mu, sd, profiles, model, ledger = fit_predictor(raw[f], y[f], kind, 57, 120)
    xf, xr, xv = (apply_standardizer(raw[ix], mu, sd) for ix in (f, r, v))
    components = make_components(xf.shape[1:], 10, "all_channels")
    bank = fit_real_donor_bank(xf, y[f], components, max_donors=16, seed=67)
    screen = {k: model(z).argmax(axis=1) for k, z in bank.donors.items()}

    def build(x, scores):
        return examples(x, scores, components, profiles, bank, screen)

    train_rows = build(xr, model(xr))
    models, rules, fit_cost, positives = train(train_rows, rg, components, model)
    val_rows = build(xv, model(xv))
    args = components, model, ledger, models, rules
    dev, selection = compare(val_rows, *args, vg)
    selected = selection["selected"]
    deployed = "pair" if selection["guard"]["enable"] else selected

    xt = apply_standardizer(test, mu, sd)
    original = model(xt)
    rows = build(xt[t], original[t])
    clean, _ = compare(rows, *args, tg, selection)
    result = clean[deployed]
    indices = [i for i in range(len(rows)) if result["hit"][i]]
    if not indices:
        raise ValueError("no clean successes for event-binding check")
    length = int(rows[0][0].shape[0])
    lags = alignment_lags(length)
    max_lag = max(abs(s) for s in lags)

    before = int(ledger["examples"])
    records, by_lag = [], {}
    for lag in lags:
        lag_records = {method: [] for method in METHODS}
        estimates = {}
        for i in indices:
            signal = rows[i][0]
            shifted = shift_series(signal, lag)
            estimates[i] = estimate_lag(signal, shifted, max_lag)
        for method in METHODS:
            for i in indices:
                x, pair, donors, _, donor_ids = rows[i]
                mask = int(result["chosen"][i])
                target = int(pair.split(">")[1])
                outcome = evaluate_edit(
                    x, donors, components, MASKS[mask], model, target,
                    actual_lag=lag, method=method,
                    estimated=estimates[i] if method != "unchanged" else None)
                outcome.update(
                    index=i, lag=lag, pair=pair, target=target, mask=mask,
                    mask_bins=list(MASKS[mask]), donors=list(donor_ids),
                    estimated_lag=estimates[i],
                    estimated_matches_known=bool(estimates[i] == lag))
                lag_records[method].append(outcome)
                records.append(outcome)
        summaries = {method: aggregate(lag_records[method], len(indices))
                     for method in METHODS}
        matches = sum(estimates[i] == lag for i in indices)
        errors = [abs(estimates[i] - lag) for i in indices]
        by_lag[str(lag)] = dict(
            known_lag=lag,
            estimation=dict(
                windows=len(indices), matches_known=int(matches),
                match_rate=float(matches / len(indices)),
                mean_abs_error=float(np.mean(errors))),
            methods=summaries,
            contrasts=dict(
                known_minus_unchanged=(
                    summaries["known_lag"]["success"]
                    - summaries["unchanged"]["success"]),
                estimated_minus_unchanged=(
                    summaries["estimated_lag"]["success"]
                    - summaries["unchanged"]["success"]),
                estimated_minus_known=(
                    summaries["estimated_lag"]["success"]
                    - summaries["known_lag"]["success"])),
        )
    called = int(ledger["examples"]) - before
    charged = int(sum(r["calls"] for r in records))
    if called != charged:
        raise AssertionError("event-binding model calls unreconciled")

    report = dict(
        dataset=name, model=kind, policy=deployed,
        selection=selection, deployed=deployed,
        model_sha=ledger["fitted_model_sha256"], data_sha=meta["npz"],
        test_rows=len(rows), clean_successes=len(indices),
        source_transform="known synthetic shift, edge-clipped, no wrap",
        cap=CAP, taper=TAPER, lags=list(lags), max_estimation_lag=max_lag,
        methods=list(METHODS),
        model_calls=dict(evaluation=called, charged=charged,
                         reconciled=True),
        by_lag=by_lag,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "outcomes.json").write_text(json.dumps(dict(
        meta=meta, policy=deployed, lags=list(lags),
        success_indices=indices, records=records), indent=2))
    (out / "environment.txt").write_text(
        f"python={sys.version}\nnumpy={np.__version__}\n", encoding="utf8")
    for k in ("dataset", "model", "policy", "test_rows", "clean_successes",
              "model_calls", "by_lag"):
        print("EVIDENCE", k, json.dumps(report[k], allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("model", choices=("raw_mlp", "extratrees"))
    parser.add_argument("--out", type=Path, required=True)
    cli = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(cli.dataset, cli.model, Path(tmp), cli.out)
