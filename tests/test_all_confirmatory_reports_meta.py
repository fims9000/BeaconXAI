"""Cross-checks for all clean confirmatory TEST artifacts.

Pure JSON/stdlib checks: no aeon data loading and no network access.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

REPORT_PATHS = {
    "mpag": "artifacts/confirmatory_mpag_test_2026_12_19/report.json",
    "synthetic": "artifacts/confirmatory_synthetic_control_test_2026_12_19/report.json",
    "computers_k4": "artifacts/confirmatory_computers_k4_test_2026_12_21/report.json",
    "dpag_h1": "artifacts/confirmatory_dpag_h1_test_2026_12_22/report.json",
    "powercons": "artifacts/confirmatory_powercons_test_2026_12_22/report.json",
    "mtw_h4": "artifacts/confirmatory_mtw_h4_test_2026_12_22/report.json",
    "flood_sc6": "artifacts/confirmatory_flood_sc6_test_2026_12_22/report.json",
    "flood3_sc6": "artifacts/confirmatory_flood3_sc6_test_2026_12_22/report.json",
    "asphalt_pv4": "artifacts/confirmatory_asphalt_pv4_test_2026_12_22/report.json",
    "flood2_sc6": "artifacts/confirmatory_flood2_sc6_test_2026_12_22/report.json",
}
ABORTED_REPORT = "artifacts/confirmatory_proximal_h4_test_2026_12_22/aborted_report.json"
BURNED_TESTS = "artifacts/burned_tests.md"
AUDIT_REPORT = "artifacts/audit_benchmark_2026_12_19/report.json"
LEDGER = "artifacts/harness_squared_2026_12_22/ledger.json"

# Expected primary-row outcomes in the audit benchmark for the 10 protocols.
EXPECTED_AUDIT_PRIMARY = {
    "synthetic_control": ("artifacts/confirmatory_synthetic_control_test_2026_12_19/report.json", True, False),
    "middle_phalanx_outline_age_group": ("artifacts/confirmatory_mpag_test_2026_12_19/report.json", True, True),
    "computers": ("artifacts/confirmatory_computers_k4_test_2026_12_21/report.json", True, False),
    "distal_phalanx_outline_age_group": ("artifacts/confirmatory_dpag_h1_test_2026_12_22/report.json", True, False),
    "power_cons": ("artifacts/confirmatory_powercons_test_2026_12_22/report.json", True, False),
    "middle_phalanx_tw": ("artifacts/confirmatory_mtw_h4_test_2026_12_22/report.json", True, True),
    "flood_modeling1_disc": ("artifacts/confirmatory_flood_sc6_test_2026_12_22/report.json", True, True),
    "flood_modeling3_disc": ("artifacts/confirmatory_flood3_sc6_test_2026_12_22/report.json", True, True),
    "asphalt_regularity_uni": ("artifacts/confirmatory_asphalt_pv4_test_2026_12_22/report.json", True, False),
    "flood_modeling2_disc": ("artifacts/confirmatory_flood2_sc6_test_2026_12_22/report.json", False, False),
}


def _load_json(rel: str):
    return json.loads((ROOT / rel).read_text())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _levels_sums(level_counts: dict) -> tuple[int, int, int]:
    l3 = sum(int(v) for k, v in level_counts.items() if int(k) >= 3)
    l4 = sum(int(v) for k, v in level_counts.items() if int(k) >= 4)
    l5 = sum(int(v) for k, v in level_counts.items() if int(k) >= 5)
    return l3, l4, l5


def _primary_block(report: dict) -> dict:
    if isinstance(report.get("primary_evaluation"), dict):
        return report["primary_evaluation"]
    if isinstance(report.get("primary"), dict):
        return report["primary"]
    if isinstance(report.get("primary_consensus_k4"), dict):
        return report["primary_consensus_k4"]
    if isinstance(report.get("configs"), dict):
        cfg = report["primary_config"]
        return report["configs"][cfg]["summary"]
    raise AssertionError("no primary evaluation block found")


def _primary_n(ev: dict) -> int:
    if "n" in ev:
        return int(ev["n"])
    assert "n_pairs" in ev
    return int(ev["n_pairs"])


def _class_stats(ev: dict):
    for key in ("per_true_class", "per_class"):
        cs = ev.get(key)
        if isinstance(cs, dict) and cs:
            return cs
    return None


def _burn_rows() -> list[dict]:
    rows = []
    for line in (ROOT / BURNED_TESTS).read_text().splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if len(cols) < 6:
            continue
        if cols[0] == "Dataset" or set(cols[0]) <= set("-: "):
            continue
        rows.append({
            "raw": s,
            "dataset": cols[0],
            "date": cols[1],
            "purpose": cols[2],
            "protocol_cell": cols[3],
            "report_cell": cols[4],
            "status": cols[5],
        })
    return rows


@pytest.mark.parametrize("name,rel", sorted(REPORT_PATHS.items()))
def test_complete_report_metadata(name: str, rel: str):
    report_path = ROOT / rel
    assert report_path.is_file(), f"missing report: {rel}"
    report = _load_json(rel)

    assert report["status"] == "complete_confirmatory_one_shot"
    assert report["official_test_arrays_read"] is True
    assert report["official_test_burned"] is True

    sha = report.get("protocol_sha256")
    assert isinstance(sha, str) and sha.strip(), f"{name}: empty protocol_sha256"
    assert re.fullmatch(r"[0-9a-f]{64}", sha), f"{name}: bad protocol_sha256 format"

    protocol = report.get("protocol")
    assert isinstance(protocol, str) and protocol.strip(), f"{name}: missing protocol path"
    protocol_path = ROOT / protocol
    assert protocol_path.is_file(), f"{name}: missing protocol file {protocol}"
    assert _sha256(protocol_path) == sha, f"{name}: protocol sha mismatch"


@pytest.mark.parametrize("name,rel", sorted(REPORT_PATHS.items()))
def test_complete_report_sums_and_criteria(name: str, rel: str):
    report = _load_json(rel)
    ev = _primary_block(report)
    n = _primary_n(ev)
    assert n > 0

    levels = ev["level_counts"]
    assert sum(int(v) for v in levels.values()) == n, f"{name}: level counts != n"
    l3, l4, l5 = _levels_sums(levels)

    for field, expected in (
        ("L3plus_count", l3),
        ("L4plus_count", l4),
        ("L5plus_count", l5),
        ("valid_portable_L3plus_count", l3),
    ):
        if field in ev:
            assert ev[field] == expected, f"{name}: {field} != {expected}"

    cs = _class_stats(ev)
    if cs is not None:
        assert sum(int(v["n"]) for v in cs.values()) == n, f"{name}: per-class n sum != n"
        for field, expected in (("L3plus", l3), ("L4plus", l4), ("L5plus", l5)):
            if all(field in v for v in cs.values()):
                assert sum(int(v[field]) for v in cs.values()) == expected, f"{name}: per-class {field} sum"

    pc = report["primary_criteria"]
    c1_keys = [k for k in pc if k.startswith("criterion1")]
    c2_keys = [k for k in pc if k.startswith("criterion2")]
    assert len(c1_keys) == 1, f"{name}: criterion1 keys {c1_keys}"
    assert len(c2_keys) == 1, f"{name}: criterion2 keys {c2_keys}"
    c1 = pc[c1_keys[0]]
    c2 = pc[c2_keys[0]]

    assert pc.get("both_passed") == (c1["passed"] and c2["passed"]), f"{name}: both_passed != AND"

    # Criterion 1: L3+ rate >= 0.30 and binomial p < 0.05 (where fields exist).
    rate = c1.get("rate", c1.get("L3plus_rate"))
    pval = c1.get("binom_p", c1.get("L3plus_binom_p_gt_020", c1.get("L3plus_binom_p_gt_030")))
    assert rate is not None, f"{name}: criterion1 missing rate"
    assert pval is not None, f"{name}: criterion1 missing binomial p"
    assert c1["passed"] == (rate >= 0.30 and pval < 0.05), f"{name}: criterion1 passed condition"
    if "L3plus_count" in c1:
        assert int(c1["L3plus_count"]) == l3, f"{name}: criterion1 L3plus_count"

    named_c1 = []
    if "L3plus_rate_ge_0.50" in c1:
        named_c1.append(("L3plus_rate_ge_0.50", rate >= 0.50))
    if "binom_p_lt_0.05_vs_0.30" in c1:
        named_c1.append(("binom_p_lt_0.05_vs_0.30", pval < 0.05))
    if "transport_among_issued_ge_0.75" in c1:
        transport_rate = c1["transport_among_issued"]["rate"]
        named_c1.append(("transport_among_issued_ge_0.75", transport_rate >= 0.75))
    for key, expected in named_c1:
        assert c1[key] == expected, f"{name}: criterion1 named boolean {key}"
    if named_c1:
        assert c1["passed"] == all(c1[key] for key, _ in named_c1), f"{name}: criterion1 named AND"

    # Criterion 2: selected >= n_required, coverage >= 0.25, L3+ precision >= 0.80.
    selected = c2.get("selected")
    coverage = c2.get("coverage")
    precision = c2.get("L3_precision", c2.get("precision"))
    if selected is None or coverage is None or precision is None:
        nested = None
        for val in c2.values():
            if isinstance(val, dict) and "selected" in val and (
                "L3_precision" in val or "precision" in val
            ):
                nested = val
                break
        assert nested is not None, f"{name}: criterion2 missing selective block"
        selected = nested["selected"]
        coverage = nested["coverage"]
        precision = nested.get("L3_precision", nested.get("precision"))
    n_required = c2.get("n_required", math.ceil(0.25 * n))
    assert selected >= n_required, f"{name}: criterion2 selected < n_required"
    expected_c2 = (selected >= n_required) and (coverage >= 0.25) and (precision >= 0.80)
    assert c2["passed"] == expected_c2, f"{name}: criterion2 passed condition"
    if "coverage_ge_0.25" in c2:
        assert c2["coverage_ge_0.25"] == (coverage >= 0.25), f"{name}: coverage_ge_0.25"
    if "precision_ge_0.80" in c2:
        assert c2["precision_ge_0.80"] == (precision >= 0.80), f"{name}: precision_ge_0.80"
    if any(k in c2 for k in ("coverage_ge_0.25", "precision_ge_0.80")):
        assert c2["passed"] == (c2["coverage_ge_0.25"] and c2["precision_ge_0.80"]), f"{name}: criterion2 named AND"


def test_aborted_report_and_burn_row():
    report = _load_json(ABORTED_REPORT)
    assert report["status"].startswith("protocol_aborted")
    assert report["cards_evaluated"] == 0
    assert report["official_test_arrays_read"] is True
    assert report["official_test_burned"] is True

    sha = report.get("protocol_sha256")
    assert isinstance(sha, str) and sha.strip()
    assert re.fullmatch(r"[0-9a-f]{64}", sha)
    protocol_path = ROOT / report["protocol"]
    assert protocol_path.is_file()
    assert _sha256(protocol_path) == sha

    rows = _burn_rows()
    matches = [r for r in rows if r["dataset"] == "ProximalPhalanxTW"]
    assert len(matches) == 1, f"expected exactly one ProximalPhalanxTW burn row, got {len(matches)}"
    row = matches[0]
    assert "ProximalPhalanxTW" in row["raw"]
    assert ABORTED_REPORT in row["report_cell"]
    assert sha in row["protocol_cell"]


def test_burned_tests_registry():
    rows = _burn_rows()
    datasets = [r["dataset"] for r in rows]
    assert len(datasets) == len(set(datasets)), "duplicate dataset rows in burned_tests.md"

    for row in rows:
        report_paths = re.findall(r"`(artifacts/[^`]+\.json)`", row["raw"])
        assert report_paths, f"burn row for {row['dataset']} has no report path"
        assert any(p in row["report_cell"] for p in report_paths), (
            f"burn row for {row['dataset']} does not mention its report path"
        )
        for rel in report_paths:
            assert (ROOT / rel).is_file(), f"burn row report missing: {rel}"

    required = list(REPORT_PATHS.values()) + [ABORTED_REPORT]
    for rel in required:
        mentions = [r for r in rows if rel in r["raw"]]
        assert len(mentions) == 1, f"expected exactly one burn row for {rel}, got {len(mentions)}"

    for name, rel in REPORT_PATHS.items():
        report = _load_json(rel)
        matching = [r for r in rows if rel in r["raw"]]
        assert len(matching) == 1
        assert matching[0]["dataset"] == report["aeon_name"], (
            f"burn row dataset {matching[0]['dataset']!r} != aeon_name {report['aeon_name']!r}"
        )

    for row in rows:
        m = re.search(r"SHA-256 `([0-9a-f]{64})`", row["raw"])
        if not m:
            continue
        burn_sha = m.group(1)
        assert burn_sha in row["protocol_cell"]
        for rel in re.findall(r"`(artifacts/[^`]+\.json)`", row["raw"]):
            if (ROOT / rel).is_file():
                rep = _load_json(rel)
                if rep.get("protocol_sha256"):
                    assert burn_sha == rep["protocol_sha256"], f"burn sha mismatch for {rel}"


def test_audit_benchmark_clean_confirmatory_rows():
    audit = _load_json(AUDIT_REPORT)
    assert audit["n_rows_total"] == 82
    assert audit["split_scope_counts"]["confirmatory_clean_test"] == 15

    clean = audit["confirmatory_clean_tests"]
    assert len(clean) == 15
    counts = Counter(r["dataset"] for r in clean)
    assert counts["synthetic_control"] == 4
    assert counts["middle_phalanx_outline_age_group"] == 2
    assert counts["computers"] == 2
    assert len(counts) == 10
    for ds, cnt in counts.items():
        if ds not in ("synthetic_control", "middle_phalanx_outline_age_group", "computers"):
            assert cnt == 1, f"{ds}: expected 1 clean row, got {cnt}"

    primary_rows = [r for r in clean if r["extra"].get("primary") is True]
    assert len(primary_rows) == 10
    by_dataset = {r["dataset"]: r for r in primary_rows}
    assert set(by_dataset) == set(EXPECTED_AUDIT_PRIMARY)

    for ds, (source, exp_c1, exp_c2) in EXPECTED_AUDIT_PRIMARY.items():
        row = by_dataset[ds]
        assert row["source"] == source, f"{ds}: audit source mismatch"
        assert (ROOT / source).is_file()
        extra = row["extra"]
        assert extra.get("criterion1") == exp_c1, f"{ds}: audit criterion1"
        assert extra.get("criterion2") == exp_c2, f"{ds}: audit criterion2"
        if "co_primary_both_passed" in extra:
            assert extra["co_primary_both_passed"] == (exp_c1 and exp_c2), f"{ds}: audit both"
        assert extra.get("burned") is True, f"{ds}: audit burned flag"

        report = _load_json(source)
        ev = _primary_block(report)
        n = _primary_n(ev)
        l3, l4, l5 = _levels_sums(ev["level_counts"])
        assert row["n"] == n, f"{ds}: audit n mismatch"
        assert extra["L3_count"] == l3, f"{ds}: audit L3_count mismatch"
        assert extra["L4_count"] == l4, f"{ds}: audit L4_count mismatch"
        assert extra["L5_count"] == l5, f"{ds}: audit L5_count mismatch"
        if "protocol_sha256" in extra:
            assert extra["protocol_sha256"] == report["protocol_sha256"], f"{ds}: audit protocol sha"


def test_ledger_valid_and_status_counts():
    spec = importlib.util.spec_from_file_location(
        "harness_squared_meta", ROOT / "scripts/harness_squared.py"
    )
    hs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hs)

    ledger = _load_json(LEDGER)
    assert hs.validate_ledger(ledger, ROOT) == []
    counts = Counter(c["status"] for c in ledger["claims"])
    assert counts["verified_confirmatory"] == 4
    assert counts["negative"] == 5
    assert counts["aborted"] == 1
