# Burned official TEST splits

This file tracks official TEST splits that have been opened. Do not reuse a
burned TEST split for exploratory tuning; use fresh TRAIN splits or a new
unburned dataset and freeze the protocol before opening its TEST.

| Dataset | Date opened | Purpose | Protocol | Report | Status |
|---|---|---|---|---|---|
| ElectricDevices | 2026-12-19 | One-shot confirmatory test of frozen donor-isolated BEACON protocol (primary `mlp_flat`; secondary `logreg_flat`, `extra_trees_current12`); 140 stratified TEST cases (20/class) | [confirmatory_electric_devices_test_protocol_2026-12-19.md](confirmatory_electric_devices_test_protocol_2026-12-19.md) (SHA-256 `706d12707997db8f0675dedac96648146e8e54c15f4c1f11a5aad360a48ec112`) | `artifacts/confirmatory_electric_devices_test_2026_12_19/report.json` | **BURNED** — no further exploratory use |

All other datasets used in the BEACON-XAI repository reports were loaded from
official TRAIN splits only (`official_test_arrays_read: false` in prior
reports). If any other official TEST is opened later, add a row here before
using it.
