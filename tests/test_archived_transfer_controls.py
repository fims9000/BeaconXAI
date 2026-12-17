"""Cross-check the archived December aggregates without network or training."""
import csv
from pathlib import Path

import pytest

from beaconxai.cf_donor_robustness import exact_two_sided_mcnemar


ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "size_control_2026_12_17"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["dataset"], row["model"]


def test_all_paired_margins_and_totals():
    summary = read("summary")
    by_class = read("by_class")
    meta = read("provenance")
    pairs = read("contrasts")
    assert (len(summary), len(by_class), len(meta), len(pairs)) == (80, 48, 8, 56)
    assert {key(r) for r in meta} == {
        (d, m) for d in ("FordA", "FreezerRegularTrain", "Strawberry", "Wafer")
        for m in ("extratrees", "raw_mlp")
    }
    for source in meta:
        same = [r for r in summary if key(r) == key(source)]
        total = sum(int(source[k]) for k in (
            "screening", "train_original", "test_original", "fit_labels", "validation_labels"))
        for q, n in [(8, 64), (16, 320), (32, 64)]:
            arms = {r["policy"]: r for r in same if int(r["Q"]) == q}
            controls = {"size", "profile"} | ({"geometry"} if q == 16 else set())
            assert set(arms) == controls | {"learned"}
            groups = [r for r in by_class if key(r) == key(source) and int(r["Q"]) == q]
            assert {r["source"] for r in groups} == {"0", "1"}
            assert sum(int(r["n"]) for r in groups) == n
            for name, arm in arms.items():
                issued, transferred = int(arm["issued"]), int(arm["transferred"])
                assert 0 <= transferred <= issued <= int(arm["N"]) == n
                assert float(arm["unconditional_transfer"]) == pytest.approx(transferred/n)
                if issued:
                    assert float(arm["conditional_transfer"]) == pytest.approx(transferred/issued)
                assert 0 <= float(arm["mean_Q"]) <= int(arm["max_Q"]) <= q
                assert transferred == sum(int(r[name]) for r in groups)
                total += round(n * float(arm["mean_Q"])) + 2 * issued
            rows = [r for r in pairs if key(r) == key(source) and int(r["Q"]) == q]
            assert {r["control"] for r in rows} == controls
            for row in rows:
                a, b, c, d = (int(row[k]) for k in (
                    "both", "candidate_only", "control_only", "neither"))
                assert a + b + c + d == n and min(a, b, c, d) >= 0
                assert a + b == int(arms["learned"]["transferred"])
                assert a + c == int(arms[row["control"]]["transferred"])
                assert float(row["delta_pp"]) == pytest.approx(100 * (b-c)/n)
                assert float(row["exact_two_sided_mcnemar"]) == pytest.approx(
                    exact_two_sided_mcnemar(b, c), rel=1e-12, abs=0)
        assert total == int(source["all_evaluations"])
