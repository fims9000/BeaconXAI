from scripts import run_card_audit_ablation as ab


def _rec(status, **vals):
    base = {
        "issued": True,
        "status": status,
        "transport_pass": False,
        "specificity_pass": False,
        "minimal": False,
        "seam_pass": False,
        "noise_stable": False,
        "delay_pass_unchanged": False,
        "delay_pass_equivariant": False,
        "delay_recomputed_pass": False,
        "n_candidates": 1,
        "mask_bins": [0],
        "strong_except_delay": False,
        "strong_with_delay": False,
    }
    base.update(vals)
    return base


def test_ablation_summary_funnel_denominators():
    records = [
        _rec(
            "strong_except_delay", transport_pass=True,
            specificity_pass=True, minimal=True, seam_pass=True,
            noise_stable=True, strong_except_delay=True,
            delay_pass_unchanged=False,
            strong_with_delay=False,
        ),
        {"issued": False, "status": "refusal", "n_candidates": 0},
        _rec("transport_failed", transport_pass=False),
    ]
    s = ab._summary_for_selection(records)
    assert s["n_pairs"] == 3
    assert s["n_issued"] == 2
    assert s["funnel"]["issued"]["pass"] == 2
    assert s["funnel"]["issued"]["fail"] == 1
    assert s["funnel"]["transport"]["pass"] == 1
    assert s["funnel"]["transport"]["fail"] == 1
    assert s["funnel"]["transport"]["skip"] == 1
    assert s["funnel"]["specificity"]["pass"] == 1
    assert s["funnel"]["strong_except_delay"]["pass"] == 1
    assert s["funnel"]["delay_unchanged"]["fail"] == 1
    assert s["strong_except_delay_rate_all"] == 1 / 3
    assert s["strong_with_delay_rate_all"] == 0.0
