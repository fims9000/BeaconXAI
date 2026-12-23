# Implementation note (non-tuning)

`protocol.md` §5 describes the minimal proposal-only change as an optional
`proposal_intervals` option. To keep `beaconxai/explainer.py` untouched (so
frozen protocol manifests such as
`artifacts/external_apnea_2026_12_25/LOCK_MANIFEST.json` keep their locked
SHA-256 and all existing tests stay green), the option is implemented as the
artifact-local subclass
`proposal_explainer.ProposalBeaconExplainer`. Its `explain` method is a verbatim
copy of the frozen `BeaconExplainer.explain` with a single change: when
`proposal_intervals` is provided, the candidate mask list is restricted to
those single intervals (window-bound and `max_changed_fraction` filtered)
instead of the full lengths x starts grid. All helpers, target rule, donor
rule, gates, selectors and config defaults are inherited unchanged.

The algorithm, D(a,L), length grid, NMS, K, split, seeds, model, endpoints and
pass rule are exactly those frozen in `protocol.md`; no parameter was changed
after observing val outcomes. A re-run with this standalone implementation
reproduced the same per-window card outcomes as the earlier library-patch
diagnostic run.
