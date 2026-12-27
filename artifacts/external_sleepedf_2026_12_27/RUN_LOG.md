# RUN_LOG — Sleep-EDF TRAIN-only preflight (2026-12-27)

- Protocol DRAFT SHA-256 `d6a99d4575bf8b8e6553e50df46011cbcda69bcd3241ca2424b453b299c3efdc` (amended); SELECTED_RECORDS.tsv SHA-256 `947680556b8fc53d95d3974ebd43d88b468a283c5d0ee8eb4145c89bbf73e22f`; amendments `PROTOCOL_AMENDMENTS.md` SHA-256 `2b9582b18cecaad5dc3dbd3c845fd1da6907e608671a0946330bcd9ab6b01744`.
- Commands: `build_dataset.py` (allowed cache verify + extraction + locked sampling) -> `run_sleepedf_arch4.py --jobs 4`.
- TEST guard evidence: blocked codes=6, subjects=6, filenames=12, sha256=12, bytes=298222546; blocked record codes ['SC4091', 'SC4102', 'SC4332', 'SC4352', 'SC4382', 'SC4461']; self-test checks {'arm': True, 'record_code': True, 'subject': True, 'psg_file': True, 'hyp_file': True, 'psg_sha256': True, 'hyp_sha256': True, 'url': True} all_rejected=True; TEST files/bytes read = 0.
- Wrapper safety guard: {'fallback_extension': {'contiguous_slice': [2, 3], 'extended_heldout': [2, 10], 'distinct_records': 2, 'passed': True}, 'fallback_single_record_returns_empty': {'result': [], 'passed': True}, 'select_pooled_heldout_raises_on_shortage': True, 'caught_exceptions': {'shortage_runtime': {'issued': False, 'failure_reason': 'pooled_donor_shortage', 'expected': 'pooled_donor_shortage', 'counted_in_n': True, 'passed': True}, 'generic_exception': {'issued': False, 'failure_reason': 'wrapper_exception', 'expected': 'wrapper_exception', 'counted_in_n': True, 'passed': True}}, 'all_passed': True}
- Cache verify: 34 pairs / 68 files / 1695916618 bytes; all_34_files_sha_verified=True.
- Sampling locked (one rng.permutation, round-robin, record caps): fit {'0': 800, '1': 800} from {'0': 44093, '1': 19046}; donor {'0': 200, '1': 200} from {'0': 11425, '1': 5084}; val {'0': 100, '1': 100} from {'0': 9183, '1': 3874}.
- Parser/sampling amendment log: PROTOCOL_AMENDMENTS.md (A1 run-length expansion; A2 exact sampler; A3 TEST guard; A4 wrapper safety; A5 policy; A6 controls; A7 Decimal/alignment).
- Val result: balanced acc 0.75; issued 173/200; L3+^pool 134/200=0.67; transport 154/173; specificity 153/173; fixed policy 36/50=0.72; criterion2 False.
- Controls: perm val acc 0.52; spectral both reversed False; determinism [{'case_index': 0, 'identical': True, 'fields_compared': 40, 'diff_fields': [], 'issued': False, 'intervals': [], 'L3plus_pool': False, 'failure_reason': 'no_working_interval'}, {'case_index': 1, 'identical': True, 'fields_compared': 40, 'diff_fields': [], 'issued': True, 'intervals': [[651, 733]], 'L3plus_pool': True, 'failure_reason': 'delay_failed'}]; random all-val {'precision_mean': 0.670376, 'precision_p95': 0.76, 'precision_p99': 0.8, 'hits_mean': 33.5188, 'hits_max': 45, 'draws_all_K_issued': 2, 'all_K_issued_fraction': 0.0002}; random issued-only {'n_issued': 173, 'precision_mean': 0.774918, 'precision_p95': 0.86, 'precision_p99': 0.88, 'hits_mean': 38.7459, 'hits_max': 47, 'draws_all_K_issued': 10000, 'all_K_issued_fraction': 1.0}.
- Shortage/exception: fallback_used 0, pooled_donor_shortage 0, wrapper_exception 0.
- Gate: {'G1_acc': True, 'G2_L3plus': True, 'G3_transport_issued': True, 'G4_specificity_issued': True, 'G5_issued': True, 'all_pass': True} -> PREFLIGHT_GATE_PASS.
- TEST: never fetched/parsed/read; no burn row; no commit.
- Hashes: {'sleepedf_io.py': 'd761efa04298fcb4fb64851c6f06f3b6a906f6fc8a612007814c6f022d84f4f3', 'arch4_wrapper.py': '4692b1a782e7922185204a1ef7d3573d14e1d393652ea65d44a8d013c2b65d1c', 'pool_transport_wrapper.py': 'adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61', 'run_sleepedf_arch4.py': '459bc74c479d00668bff2656e70a8ab49330eabaab3444121177f2a15efe2141', 'build_dataset.py': '3fddecb4c01a1e5d14cd0192ab065db1dbc450cddaee27095022657c8de1d0ba', 'PROTOCOL_AMENDMENTS.md': '2b9582b18cecaad5dc3dbd3c845fd1da6907e608671a0946330bcd9ab6b01744', 'dataset_build_stats.json': '2a90188a374cb05e0cf23a7b255cb8ae92b380d9a6d2048b3b42093fb79f0c5e', 'PROTOCOL_DRAFT.md': 'd6a99d4575bf8b8e6553e50df46011cbcda69bcd3241ca2424b453b299c3efdc', 'SELECTED_RECORDS.tsv': '947680556b8fc53d95d3974ebd43d88b468a283c5d0ee8eb4145c89bbf73e22f'}
- Total runner seconds: 169.4.
- Deviation: LOCK_MANIFEST.json sealed after first report; cache directory deleted on server restart after dataset arrays persisted (arrays + verify record retained; no re-fetch).

## One-shot TEST (2026-12-27)

- Authorization: Sponsor message; burn row appended before any TEST byte; BURN_MANIFEST authorized; LOCK_MANIFEST verified; test_report.json absent.
- Download/verify: 6 TEST pairs/12 files/298,222,546 bytes SHA-256 matched; 6 records kept 2530-2857 epochs each; sampled 200 (100 Wake/100 Sleep; 6 subjects).
- Frozen model reproduced val predictions 200/200; one-shot scoring 200 cards.
- Result: PARTIAL (H1 met: L3+^pool 120/200=0.600, exact p=4.63e-35; H2 failed: 24/50=0.480; balanced acc 0.720; issued 174/200; transport 0.747; specificity 0.931).
- No tuning/retry; TEST burned.
