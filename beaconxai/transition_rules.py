"""Train-only mask families, transition sets and grouped parsimony selection."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
import numpy as np

from .transfer_candidate_policy import BASE_FEATURES, fit_candidate_transfer_prior

MASKS = tuple(mask for k in (1, 2, 3) for mask in combinations(range(10), k))
GEO = tuple(range(11)) + (23, 24)
SIGNAL = tuple(range(11, 19))
FAMILIES = {"profile": (), "signal": SIGNAL, "position": GEO, "joint": SIGNAL + GEO}
FEATURE_COLUMNS = tuple(sorted(set(SIGNAL) | set(GEO)))
if (len(BASE_FEATURES) != 25 or BASE_FEATURES[11] != "support_mean_online"
        or BASE_FEATURES[23] != "time_mask_center"
        or FEATURE_COLUMNS != tuple(i for i in range(25) if i not in (19, 20, 21, 22))):
    raise RuntimeError("feature layout changed")


def masked(x, columns):
    z = np.zeros_like(x)
    z[..., list(columns)] = x[..., list(columns)]
    return z


def fit_orders(features, hits):
    """Fit the same balanced logistic regression to each retained group."""
    if features.shape != (*hits.shape, 25) or hits.shape[1] != len(MASKS):
        raise ValueError("expected [samples, masks, 25]")
    return {key: fit_candidate_transfer_prior(
                masked(features.reshape(-1, 25), cols), hits.ravel().astype(int))
            for key, cols in FAMILIES.items() if cols}


def ranked(features, models):
    """No D3/D4 information. Profile order breaks ties deterministically."""
    profile = np.lexsort((np.arange(len(MASKS)), [-len(m) for m in MASKS],
                          -features[:, BASE_FEATURES.index("prior_gain_min")]))
    result = {"profile": profile}
    for key, model in models.items():
        scores = model.predict(masked(features, FAMILIES[key]))
        result[key] = profile[np.argsort(-scores[profile], kind="stable")]
    return result


@dataclass(frozen=True)
class Rule:
    index: int
    hits: int
    total: int
    new_hits: int
    new_groups: int

    def record(self):
        return {**vars(self), "bins_zero_based": list(MASKS[self.index])}


def cover(hits, groups):
    """Choose distinct complementary masks. Prefer smaller masks on ties."""
    hits = np.asarray(hits, dtype=bool)
    groups = np.asarray(groups)
    if hits.shape != (len(groups), len(MASKS)):
        raise ValueError("one outcome per object and mask required")
    uncovered = np.ones(len(hits), dtype=bool)
    rules = []
    for _ in range(3):
        fresh = hits & uncovered[:, None]
        count = fresh.sum(axis=0)
        breadth = np.zeros(len(MASKS), dtype=int)
        for group in np.unique(groups):
            breadth += fresh[groups == group].any(axis=0)
        eligible = np.flatnonzero(breadth >= 2)
        if not len(eligible):
            break
        j = int(max(eligible, key=lambda i: (count[i], breadth[i], -len(MASKS[i]), -i)))
        rules.append(Rule(j, int(hits[:, j].sum()), len(hits), int(count[j]), int(breadth[j])))
        uncovered &= ~hits[:, j]
    return tuple(rules)


def fit_rules(pairs, hits, groups):
    if len(pairs) != len(groups):
        raise ValueError("inconsistent labels")
    out = {"all": cover(hits, groups)}
    for pair in sorted(set(pairs)):
        ix = np.array([p == pair for p in pairs])
        out[pair] = cover(hits[ix], np.asarray(groups)[ix])
    return out


def panel(order, rules=()):
    """Eight candidates; every rule still requires actual verification."""
    queue = list(dict.fromkeys([r.index for r in rules] + list(map(int, order))))
    if len(queue) < 8 or min(queue) < 0 or max(queue) >= len(MASKS):
        raise ValueError("invalid candidate pool")
    return queue[:8]


def group_rates(y, groups):
    y = np.asarray(y, dtype=float)
    g = np.asarray(groups)
    if y.shape != g.shape or not len(g) or not np.isfinite(y).all():
        raise ValueError("invalid outcomes")
    return np.array([np.mean(y[g == i]) for i in np.unique(g)])


def one_se(outcomes, groups):
    rates = {k: group_rates(outcomes[k], groups) for k in FAMILIES}
    best = max(rates, key=lambda k: rates[k].mean())
    n = len(rates[best])
    if n < 2:
        raise ValueError("at least two development groups required")
    cutoff = float(rates[best].mean() - rates[best].std(ddof=1) / np.sqrt(n))
    selected = next(k for k in FAMILIES if rates[k].mean() >= cutoff - 1e-12)
    return dict(selected=selected, width=len(FAMILIES[selected]), best=best,
                cutoff=cutoff, means={k: float(v.mean()) for k, v in rates.items()},
                group_rates={k: v.tolist() for k, v in rates.items()})


def guard(candidate, control, groups):
    delta = group_rates(candidate, groups) - group_rates(control, groups)
    if len(delta) < 2:
        raise ValueError("at least two groups required")
    se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    return dict(enable=bool(delta.mean() > se), mean=float(delta.mean()), se=se)


def paired_people(candidate, control, groups):
    delta = group_rates(candidate, groups) - group_rates(control, groups)
    if not 2 <= len(delta) <= 16:
        raise ValueError("small subject-level paired analysis only")
    threshold = abs(delta.sum()) - 1e-12
    extreme = sum(abs(np.dot(signs, delta)) >= threshold
                  for signs in product((-1, 1), repeat=len(delta)))
    return dict(deltas=delta.tolist(), mean=float(delta.mean()),
                p=float(extreme / (2 ** len(delta))))


def delay(x):
    k = round(x.shape[1] * .10)
    if k < 1:
        raise ValueError("series too short")
    return np.concatenate([np.repeat(x[:, :1], k, axis=1), x[:, :-k]], axis=1)
