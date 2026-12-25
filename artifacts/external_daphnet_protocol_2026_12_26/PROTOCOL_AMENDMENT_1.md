# PROTOCOL AMENDMENT 1 — UCI 245 Daphnet pre-freeze split amendment

**Status: DRAFT AMENDMENT (pre-lock, pre-TEST; TEST `{S01,S09}` never read).**
Amends `artifacts/external_daphnet_protocol_2026_12_26/PROTOCOL_DRAFT.md`
before any SHA lock or TEST access.

## Trigger (disclosed)

The initial preflight on the original split (`fit {S02,S03,S06,S08}`,
`donor {S04,S10}`, `val {S05,S07}`) aborted with
`TRAIN_PREFLIGHT_ABORT_NO_BURN`: donor records `S04R01` and `S10R01` contain
**zero** annotation-2 (freeze) samples. The dataset `documentation.html`
states: **"Users 4 and 10 did not show any freeze."** Under the original
protocol, donor bank class 1 had 0 windows (<5, <10) and 0 distinct records,
so pooled transport v2 (`m=8, k=4`, ≥2 donor records) was impossible.
See `artifacts/external_daphnet_2026_12_26/initial_split_ABORT_archive/`.

## Amendment (only split changes)

1. **Exclude S04 and S10 from all arms** (fit, donor, val, TEST), because both
   subjects have zero freeze samples (documentation + TRAIN preflight).
   Records `S04R01`, `S10R01` are archived outside the active data dir and
   never loaded. Disclosure: this exclusion uses the documented/observed
   absence of freeze labels, and was decided after the initial split aborted.
2. **Keep TEST = `{S01, S09}` unchanged** (`S01R01`, `S01R02`, `S09R01`).
   TEST subjects were never downloaded/extracted/opened/parsed and remain
   unread before lock.
3. **Fixed deterministic split of the remaining six subjects**
   `{S02,S03,S05,S06,S07,S08}` sorted ascending:
   - **fit** (first 2): `{S02, S03}` → `S02R01,R02; S03R01,R02,R03`
   - **donor** (next 2): `{S05, S06}` → `S05R01,R02; S06R01,R02`
   - **val** (last 2): `{S07, S08}` → `S07R01,R02; S08R01`
   Documented rule/salt: `2026122603:daphnet:amendment1:excluded_S04_S10;
   sorted remaining -> fit2/donor2/val2`. The partition rule is fixed by
   sorted subject ID, not by freeze counts; donor S05/S06 and val S07/S08
   then verified at TRAIN preflight to contain freeze (code-2) windows.
   No re-split after the amended preflight.
4. **Everything else is unchanged** from `PROTOCOL_DRAFT.md`: preprocessing
   (col 2 ankle vertical, per-record z-score, 64 Hz check, T=128),
   zero-code-0 + ≥103/128 majority window rule, class mapping, caps
   (fit 300/class, donor 60/class, val 60/class, TEST 30/class),
   seeds, `extra_trees_current12`, frozen `BeaconConfig`, pooled wrapper
   `pooled_transport_m8_k4_v2` (SHA `adf0d511…`), fixed gate-blind margin
   policy (`-inf` unissued, K=ceil(25%)), no-burn gate G1–G5 (G2 default
   0.35; 0.30 descriptive), co-primary TEST criteria, abort rules,
   no-tuning/no-retry.

## Split fingerprints (sha256 of newline-joined sorted IDs)

| arm | subjects | records | subject sha256 | record sha256 |
|---|---|---|---|---|
| fit | S02,S03 | S02R01,R02; S03R01,R02,R03 | `63290de07593bcc42af5dddbd2c80854b5ec61335034edda930c21d8e74e0502` | `5f4fbcdddf5c7800f091a38c1b34c56896f756314057fe7dec74456e5d48b961` |
| donor | S05,S06 | S05R01,R02; S06R01,R02 | `69acb12c8eb956a164d29cf7dec62b51a63d256b8b7c7311a27153e629675b21` | `557f046a1513d14bba755f2f1505d69752200c63b48d881e2ebdb30192b14dbb` |
| val | S07,S08 | S07R01,R02; S08R01 | `d43ac3290c7b06961610d009ae95bba66432cb59d884da4ba54fa8ab7b797149` | `8d1c74d3eeec6c922319aee0548e1d3aa72361d901bba415ca97226e1e40dd4c` |
| TEST | S01,S09 | S01R01,R02; S09R01 | `8fcb7c5a69873503e0eb9c392778bfacfd8476fc44110868aca88e9461937d5f` | `ba83a5ba16a8897892ee2c8e700aba3fea77c749fc9ef5f3d36274235eb6bdba` |

Assert pairwise disjoint subjects and records. TEST remains unread until
SHA lock + burn manifest + burn-log row.

## Disclosures

- The amendment occurs before any TEST access and before lock; it is not a
  post-TEST change. The original ABORT run is preserved in
  `artifacts/external_daphnet_2026_12_26/initial_split_ABORT_archive/`.
- This is an explicitly amended split, not the original label-blind split;
  the choice excludes documented no-freeze subjects and fixes the remaining
  assignment deterministically by sorted ID. No TEST signal/class count was
  used. Any inference must disclose this amendment and carry the same
  design-optimism caveat as the original draft.
- No channel/model/config/gate/policy/threshold change. No `aeon`.
