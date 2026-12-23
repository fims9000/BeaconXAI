"""Unit/audit tests for GT-BEACON bench gate-blind mask selection.

Run: /home/lebedeffson/Code/venv/bin/python -m pytest \
        artifacts/gt_bench_2026_12_25/test_gt_bench.py -q

New file under artifacts/gt_bench_2026_12_25/ only; no existing tests changed.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit_selector  # noqa: E402
import run_gt_bench as runner  # noqa: E402


def _cand(total_samples, intervals, **extra):
    c = {
        "intervals": [list(iv) for iv in intervals],
        "total_samples": total_samples,
        "n_intervals": len(intervals),
        "min_target_margin_working": 0.0,
        "transport_pass": False,
        "wrong_any": False,
        "specificity_calibrated": False,
        "specificity_calibrated_ranking": False,
        "random_flip_rate": 1.0,
        "random_ranking_flip_rate": 1.0,
        "minimal": False,
        "seam_pass": False,
        "seam_working_pass": False,
        "seam_max_ratio_q99": 0.0,
        "range_out_values": 0,
        "noise_both_flip": 0,
        "noise_ranking_both_flip": 0,
        "noise_stable": False,
        "delay_pass_unchanged": False,
        "delay_pass_equivariant": False,
        "strong_except_delay": False,
        "strong_with_delay": False,
    }
    c.update(extra)
    return c


def test_blind_select_key_is_geometry_only():
    a = _cand(5, [[0, 5]])
    b = _cand(6, [[10, 16]])
    assert runner.blind_select([a, b]) == [[0, 5]]
    assert runner.blind_select([b, a]) == [[0, 5]]
    # Tie on total_samples broken by tuple(intervals) deterministically.
    c1 = _cand(5, [[10, 15]])
    assert runner.blind_select([c1, a]) == [[0, 5]]
    assert runner.blind_select([a, c1]) == [[0, 5]]
    assert runner.blind_select([]) == []


def test_blind_select_invariant_to_W_gate_post_edit_fields():
    base = [
        _cand(5, [[0, 5]], specificity_calibrated_ranking=True,
              seam_working_pass=True, minimal=True, noise_ranking_both_flip=5,
              min_target_margin_working=9.0, transport_pass=True,
              strong_with_delay=True, strong_except_delay=True),
        _cand(8, [[20, 28]]),
        _cand(6, [[40, 46]]),
    ]
    ref = runner.blind_select(base)
    assert ref == [[0, 5]]

    # Perturb or delete ALL fields except total_samples and intervals.
    gate_fields = [
        "n_intervals", "min_target_margin_working", "transport_pass",
        "wrong_any", "specificity_calibrated",
        "specificity_calibrated_ranking", "random_flip_rate",
        "random_ranking_flip_rate", "minimal", "seam_pass",
        "seam_working_pass", "seam_max_ratio_q99", "range_out_values",
        "noise_both_flip", "noise_ranking_both_flip", "noise_stable",
        "delay_pass_unchanged", "delay_pass_equivariant",
        "strong_except_delay", "strong_with_delay",
    ]
    for variant in range(4):
        mutated = copy.deepcopy(base)
        for i, c in enumerate(mutated):
            if variant == 0:  # delete every gate/post-edit field
                for f in gate_fields:
                    c.pop(f, None)
            elif variant == 1:  # flip booleans and negate numbers
                for f in gate_fields:
                    if isinstance(c.get(f), bool):
                        c[f] = not c[f]
                    elif isinstance(c.get(f), (int, float)):
                        c[f] = -1000.0 - i
            elif variant == 2:  # add fake W / issued / probabilities
                c["W"] = 1.0 - 0.4 * i
                c["working_confidence"] = 1.0
                c["issued"] = True
                c["target_probability_after"] = 0.99 - 0.2 * i
                c["verification_level"] = 5
            else:  # hide geometry? no: keep geometry fixed, randomise others
                for f in gate_fields:
                    c[f] = "garbage-" + f
        assert runner.blind_select(mutated) == ref, f"variant {variant}"
    # Sanity: changing geometry DOES change the choice.
    mutated = copy.deepcopy(base)
    mutated[1]["total_samples"] = 1
    assert runner.blind_select(mutated) == [[20, 28]]


def test_static_ast_audit_passes_and_rejects_leak():
    src = (HERE / "run_gt_bench.py").read_text()
    res = audit_selector.static_blind_select_audit(src)
    assert res["ok"] is True
    assert res["read_candidate_keys"] == ["intervals", "total_samples"]
    assert res["attribute_accesses"] == []

    # Negative control: a selector reading a gate/W field must fail the audit.
    bad_src = src.replace(
        'int(c["total_samples"]),',
        'int(c["total_samples"]) + int(c["transport_pass"]),',
    )
    # (replace inside blind_select only matters; this creates a bad key)
    bad = audit_selector.static_blind_select_audit(bad_src)
    assert bad["ok"] is False
    assert "transport_pass" in bad["bad_subscripts"]


def test_static_call_audit_no_explain_best_target_and_target_zero():
    src = (HERE / "run_gt_bench.py").read_text()
    res = audit_selector.static_call_audit(src)
    assert res["ok"] is True
    assert res["explain_best_target_calls"] == 0
    assert len(res["explain_call_sites"]) >= 1
    assert all(c["target_is_literal_0"] for c in res["explain_call_sites"])

    bad_src = src + "\n# injected\n# ex.explain_best_target(x)\n"
    # Comment alone is not an AST call; inject an actual call instead.
    bad_src2 = src.replace(
        "card = ex.explain(qX[qi], target=0, source_id=slot)",
        "card = ex.explain(qX[qi], target=0, source_id=slot)\n"
        "                    ex.explain_best_target(qX[qi])",
    )
    res2 = audit_selector.static_call_audit(bad_src2)
    assert res2["explain_best_target_calls"] == 1
    assert res2["ok"] is False


def test_no_aeon_import():
    res = audit_selector.static_no_aeon_audit()
    assert res["ok"] is True, res
