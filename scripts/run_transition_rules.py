"""Reproducible TRAIN-only policy selection and transition rule audit."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beaconxai.cf_donor_robustness import rank_confirmed_donors
from beaconxai.contrastive import make_components
from beaconxai.datasets import apply_standardizer, load_npz_dataset
from beaconxai.donor_robust_cf import train_profile_donor_gains
from beaconxai.real_donor import fit_real_donor_bank
from beaconxai.transfer_candidate_policy import candidate_feature_matrix
from beaconxai.transition_rules import (
    MASKS, FAMILIES, FEATURE_COLUMNS, delay, fit_orders, ranked, fit_rules,
    panel, one_se, guard, paired_people,
)
from beaconxai.verified_counterfactual import splice
from scripts.preprocess_uci_har_for_q36 import prepare_dataset
from scripts.run_clean_calibrated_staged_budget import fit_predictor
from scripts.run_size_control import prepare_archive, SPECS
from scripts.run_ucr_active_transfer import stratified_threeway

ARCHIVES = {**SPECS, "FordB": (3636, 810, 500, 2)}
DATASETS = ("UCI", "FordB", "FreezerRegularTrain", "Wafer")


def data(name, root, *, source=None):
    rng = np.random.default_rng(1217)
    path = root / "source.npz"
    if source is not None:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"missing prepared source archive: {path}")
    elif name == "UCI":
        prepare_dataset(root / "uci", path)
    else:
        print(prepare_archive(name, path, specs=ARCHIVES), flush=True)
    raw, y, test, yt = load_npz_dataset(path)
    if name == "UCI":
        with np.load(path) as z:
            a, b = z["subject_train"], z["subject_test"]
        people = rng.permutation(np.unique(a))
        if (len(people), len(np.unique(b))) != (21, 9) or set(a) & set(b):
            raise ValueError("official split required")
        def take(ids, subset, n):
            return np.concatenate([rng.choice(np.flatnonzero(ids == p), n,
                                              replace=False) for p in subset])
        f = np.flatnonzero(np.isin(a, people[:11]))
        r = take(a, people[11:16], 48)
        v = take(a, people[16:], 32)
        t = take(b, np.unique(b), 32)
        rg, vg, tg = a[r], a[v], b[t]
    else:
        f, r, v = stratified_threeway(y, 2, expected_train_size=len(y))
        r, v = rng.permutation(r)[:240], rng.permutation(v)[:160]
        t = rng.permutation(len(yt))[:320]
        rg, vg, tg = (np.arange(len(idx)) % 5 for idx in (r, v, t))
    if len(set(f) | set(r) | set(v)) != len(f) + len(r) + len(v):
        raise AssertionError("split overlap")
    manifest = dict(npz=hashlib.sha256(path.read_bytes()).hexdigest(),
                    fit=f.tolist(), rank=r.tolist(), validation=v.tolist(),
                    test=t.tolist(), rule_groups=rg.tolist(), validation_groups=vg.tolist(),
                    test_groups=tg.tolist())
    return raw, y, test, yt, f, r, v, t, rg, vg, tg, manifest


def pick_donors_with_ids(signal, target, bank, screen):
    """Same donor order as pick_donors, plus stable TRAIN-row identifiers."""
    indices = rank_confirmed_donors(signal, bank.donors[target], screen[target],
                                    target, bank.selected_train_indices[target])
    if len(indices) < 4:
        return None, None
    chosen = indices[:4]
    donors = tuple(bank.donors[target][j] for j in chosen)
    ids = tuple(int(bank.selected_train_indices[target][j]) for j in chosen)
    return donors, ids


def examples(x, scores, groups, profiles, bank, screen):
    rows = []
    for signal, score in zip(x, scores):
        a, b = map(int, np.argsort(-score, kind="stable")[:2])
        donors, donor_ids = pick_donors_with_ids(signal, b, bank, screen)
        feats = None
        if donors is not None:
            gains = train_profile_donor_gains(signal, donors[:2], groups,
                                               profiles, a, b, taper=2)
            feats = candidate_feature_matrix(signal, donors[:2], groups,
                                             gains, score, b, MASKS, taper=2,
                                             columns=FEATURE_COLUMNS)
        rows.append((signal, f"{a}>{b}", donors, feats, donor_ids))
    return rows


def check(rows, jobs, groups, model):
    """Fixed-panel checks. No unrequested model evaluations."""
    result = []
    for start in range(0, len(jobs), 512):
        batch, targets = [], []
        for i, mask, d in jobs[start:start+512]:
            x, pair, donors = rows[i][:3]
            z = splice(x, donors[d], groups, MASKS[mask], taper=2)
            if np.mean(np.abs(z-x) > 1e-8) > .35:
                raise AssertionError("ten-bin support invariant")
            batch.append(z)
            targets.append(int(pair.split(">")[1]))
        result.extend((np.argmax(model(np.stack(batch)), axis=1) == targets).tolist())
    return np.array(result, dtype=bool)


def training_hits(rows, groups, model):
    """Measure TRAIN four-donor joint mask labels once for reuse."""
    idx = [i for i, row in enumerate(rows) if row[2] is not None]
    if not idx:
        raise ValueError("no eligible ranking examples")
    jobs = [(i, m, d) for i in idx for m in range(len(MASKS)) for d in range(4)]
    hits = check(rows, jobs, groups, model).reshape(len(idx), len(MASKS), 4).all(axis=2)
    return idx, hits, len(jobs), int(hits.sum())


def train(rows, labels, groups, model):
    idx, hits, fit_cost, positives = training_hits(rows, groups, model)
    models = fit_orders(np.stack([rows[i][3] for i in idx]), hits)
    rules = fit_rules([rows[i][1] for i in idx], hits, labels[idx])
    return models, rules, fit_cost, positives


def evaluate(rows, queues, groups, model, ledger):
    """First K2 success in a fixed list. Only then consult the two audit donors."""
    valid = [i for i, row in enumerate(rows) if row[2] is not None]
    jobs = [(i, m, d) for i in valid for m in queues[i] for d in (0, 1)]
    if len(jobs) != 16 * len(valid) or any(len(set(queues[i])) != 8 for i in valid):
        raise AssertionError("Q16 violation")
    before = ledger["examples"]
    accepted = check(rows, jobs, groups, model).reshape(len(valid), 8, 2).all(axis=2)
    chosen = np.full(len(rows), -1, dtype=int)
    for i, flags in zip(valid, accepted):
        if flags.any():
            chosen[i] = queues[i][int(np.argmax(flags))]
    issued = np.flatnonzero(chosen >= 0)
    external = [(i, chosen[i], d) for i in issued for d in (2, 3)]
    passed = np.zeros(len(rows), dtype=bool)
    passed[issued] = check(rows, external, groups, model).reshape(-1, 2).all(axis=1)
    if ledger["examples"] - before != len(jobs) + len(external):
        raise AssertionError("model accounting")
    return dict(chosen=chosen.tolist(), hit=passed.astype(int).tolist(),
                n=len(rows), eligible=len(valid), issued=len(issued),
                transfer=int(passed.sum()), search=len(jobs), audit=len(external))


def compare(rows, groups, model, ledger, models, rules, labels, selection=None):
    orders = [ranked(r[3], models) if r[3] is not None else {} for r in rows]
    def run(family, scope=None):
        def queue(i):
            key = rows[i][1] if scope == "pair" else "all"
            prefix = rules.get(key, ()) if scope else ()
            return panel(orders[i][family], prefix) if orders[i] else []
        return evaluate(rows, [queue(i) for i in range(len(rows))], groups, model, ledger)
    out = {k: run(k) for k in FAMILIES}
    if selection is None:
        selection = one_se({k: v["hit"] for k, v in out.items()}, labels)
    base = selection["selected"]
    out["global"] = run(base, "all")
    out["pair"] = run(base, "pair")
    if "guard" not in selection:
        selection["guard"] = guard(out["pair"]["hit"], out[base]["hit"], labels)
    return out, selection


def compact(out):
    return {k: {a: b for a, b in r.items() if a not in ("hit", "chosen")}
            for k, r in out.items()}


def replay(clean, shifted, result, fresh, groups, model):
    """Per-index fate of clean successes on delayed input.

    Replay retests the original mask on the original four donors only when the
    predicted A>B pair is unchanged. Fresh search is the delayed result of the
    same fixed policy. Every index receives the original/new pair, clean mask,
    donor identifiers, replay outcome and fresh-search outcome.
    """
    if not (len(clean) == len(shifted) == len(result["hit"]) == len(fresh["hit"])):
        raise ValueError("inconsistent replay lengths")
    stable = [i for i, row in enumerate(clean) if row[1] == shifted[i][1]]
    ix = [i for i in stable if result["hit"][i]]
    rows = [(s[0], c[1], c[2], None, c[4] if len(c) > 4 else None)
            for c, s in zip(clean, shifted)]
    jobs = [(i, result["chosen"][i], d) for i in ix for d in range(4)]
    hit = (check(rows, jobs, groups, model).reshape(-1, 4).all(axis=1)
           if jobs else np.zeros(0, dtype=bool))
    replay_hit = {i: bool(v) for i, v in zip(ix, hit)}
    counts = dict(retained=0, recovered_fresh=0, lost=0, pair_changed=0)
    records = []
    for i, (c, s) in enumerate(zip(clean, shifted)):
        original_pair, new_pair = c[1], s[1]
        clean_hit = bool(result["hit"][i])
        pair_stable = original_pair == new_pair
        replayable = clean_hit and pair_stable
        replay_success = replay_hit.get(i)
        fresh_mask = int(fresh["chosen"][i])
        fresh_success = bool(fresh["hit"][i])
        if not clean_hit:
            outcome = "not_clean_transfer"
        elif not pair_stable:
            outcome = "pair_changed"
        elif replay_success:
            outcome = "retained"
        elif fresh_success:
            outcome = "recovered_fresh"
        else:
            outcome = "lost"
        if outcome in counts:
            counts[outcome] += 1
        mask = int(result["chosen"][i])
        records.append(dict(
            index=i,
            original_pair=original_pair,
            new_pair=new_pair,
            pair_stable=pair_stable,
            clean_transfer=clean_hit,
            mask=mask if mask >= 0 else None,
            mask_bins=list(MASKS[mask]) if mask >= 0 else None,
            donors=list(c[4]) if len(c) > 4 and c[4] is not None else None,
            replayable=replayable,
            replay_success=replay_success if replayable else None,
            fresh_mask=fresh_mask if fresh_mask >= 0 else None,
            fresh_mask_bins=list(MASKS[fresh_mask]) if fresh_mask >= 0 else None,
            fresh_donors=(list(s[4]) if len(s) > 4 and s[4] is not None else None),
            fresh_success=fresh_success,
            outcome=outcome,
        ))
    if sum(counts.values()) != result["transfer"]:
        raise AssertionError("replay categories do not reconcile with clean transfer")
    return dict(stable_pair=len(stable), clean_transfer=result["transfer"],
                replayable=len(ix), retained=counts["retained"], cost=len(jobs),
                recovered_fresh=counts["recovered_fresh"],
                lost=counts["lost"], pair_changed=counts["pair_changed"],
                reconciled=True, records=records)

def run(name, kind, root, out):
    raw, y, test, yt, f, r, v, t, rg, vg, tg, meta = data(name, root)
    mu, sd, profiles, model, ledger = fit_predictor(raw[f], y[f], kind, 57, 120)
    xf, xr, xv = (apply_standardizer(raw[ix], mu, sd) for ix in (f, r, v))
    groups = make_components(xf.shape[1:], 10, "all_channels")
    bank = fit_real_donor_bank(xf, y[f], groups, max_donors=16, seed=67)
    screen = {k: model(z).argmax(axis=1) for k, z in bank.donors.items()}
    def build(x, scores):
        return examples(x, scores, groups, profiles, bank, screen)
    train_rows = build(xr, model(xr))
    models, rules, fit_cost, positives = train(train_rows, rg, groups, model)
    val_rows = build(xv, model(xv))
    args = groups, model, ledger, models, rules
    dev, selection = compare(val_rows, *args, vg)
    selected = selection["selected"]
    deployed = "pair" if selection["guard"]["enable"] else selected
    report = dict(dataset=name, model=kind, selection=selection, deployed=deployed,
                  rule_fit_inputs=fit_cost, positive_masks=positives,
                  rules={k: [z.record() for z in items] for k, items in rules.items()},
                  model_sha=ledger["fitted_model_sha256"], data_sha=meta["npz"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "frozen.json").write_text(json.dumps(report, indent=2))
    print("FROZEN", selection, deployed, flush=True)
    # No test predictions until the family, rule set and guard are fixed.
    xt = apply_standardizer(test, mu, sd)
    original = model(xt)
    pred = original.argmax(axis=1)
    xs = delay(xt[t])
    delayed = model(xs)
    rows = build(xt[t], original[t])
    shifted = build(xs, delayed)
    clean, _ = compare(rows, *args, tg, selection)
    stress, _ = compare(shifted, *args, tg, selection)
    replay_full = {k: replay(rows, shifted, clean[k], stress[k], groups, model)
                   for k in (selected, "pair", "global")}
    checks = {k: {a: b for a, b in v.items() if a != "records"}
              for k, v in replay_full.items()}
    cost = sum(len(z) for z in bank.donors.values()) + len(r) + len(v) + len(xt) + len(t)
    cost += fit_cost + sum(s["cost"] for s in checks.values())
    cost += sum(a["search"] + a["audit"] for o in (dev, clean, stress) for a in o.values())
    if ledger["examples"] != cost:
        raise AssertionError("unreconciled inputs")
    acc = float(np.mean(pred == yt))
    bal = float(balanced_accuracy_score(yt, pred))
    report.update(accuracy=acc, balanced=bal, adequate=acc >= .70 and bal >= .65,
                  original_class_stable=int((pred[t] == delayed.argmax(axis=1)).sum()),
                  costs=cost, development=compact(dev), clean=compact(clean),
                  delayed=compact(stress), replay=checks)
    if name == "UCI":
        report["people"] = paired_people(clean["pair"]["hit"], clean[selected]["hit"], tg)
    by_pair = {}
    for pair in sorted(set(row[1] for row in rows)):
        indices = [i for i, row in enumerate(rows) if row[1] == pair]
        by_pair[pair] = dict(n=len(indices), has_rules=bool(rules.get(pair)),
                             selected=sum(clean[selected]["hit"][i] for i in indices),
                             pair=sum(clean["pair"]["hit"][i] for i in indices),
                             pooled=sum(clean["global"]["hit"][i] for i in indices),
                             direct=sum(clean["pair"]["hit"][i] for i in indices
                                        if clean["pair"]["chosen"][i] in
                                        [z.index for z in rules.get(pair, ())]))
    report["pair_test"] = by_pair
    (out / "outcomes.json").write_text(json.dumps(dict(
        meta=meta, masks=MASKS, development=dev, clean=clean, delayed=stress,
        clean_pairs=[x[1] for x in rows], delayed_pairs=[x[1] for x in shifted],
        replay=replay_full,
        clean_donors=[list(x[4]) if len(x) > 4 and x[4] is not None else None
                      for x in rows],
        delayed_donors=[list(x[4]) if len(x) > 4 and x[4] is not None else None
                        for x in shifted]), indent=2))
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    for k, value in report.items():
        print("EVIDENCE", k, json.dumps(value, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("model", choices=("raw_mlp", "extratrees"))
    parser.add_argument("--out", type=Path, required=True)
    cli = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(cli.dataset, cli.model, Path(tmp), cli.out)
