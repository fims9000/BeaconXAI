import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_selector_pilot_report_is_honest_negative():
    r = json.loads(
        (ROOT / "artifacts/selector_pilot_2026_12_22/report.json").read_text()
    )
    assert r["status"] == "complete_exploratory_pilot"
    assert r["official_test_arrays_read"] is False
    assert r["aeon_data_loaded"] is False
    assert r["all_input_checks_pass"] is True
    assert len(r["inputs"]) == 4
    pooled = r["pooled_descriptive"]
    assert pooled["ranked_cal"]["L3_plus"] == 24
    assert pooled["ranked_cal"]["L4_plus"] == 13
    assert pooled["oracle"]["L3_plus"] == 33
    assert pooled["oracle"]["L4_plus"] == 17
    verdict = r["verdict"]
    assert verdict["supports_next_train_only_experiment"] == (
        "weak_conditional_phalanges_like_local_candidates_only"
    )
    assert verdict[
        "electricdevices_L4_L5_oracle_fully_closed_by_ranked_cal"
    ] is True
    assert "No broad post-audit selector improvement is supported" in verdict[
        "answer"
    ]
    doc = (
        ROOT / "docs/beacon_2026/selector_pilot_negative_ru.md"
    ).read_text()
    assert "не поддерживает" in doc
    assert "Phalanges" in doc
    assert "0 расхождений" in doc
    readme = (ROOT / "docs/beacon_2026/README.md").read_text()
    assert "selector_pilot_negative_ru.md" in readme
