# BLOCKERS — UCI 283 TRAIN-only preflight (STOP, no lock, no TEST)

1. **Val class 1 (ambulation) has zero data.** Split val subjects `{m8,m9}`
   contain only `sitdown_chair`/`standup_chair` files (8 files, 18 windows
   class 0; 0 positive files/windows). Protocol §2.5 abort `<5 windows/class`.
   Label-blind split cannot be re-split after counts were seen; a re-attempt
   requires a human-approved new protocol/design.
2. **Donor class 0 (sedentary) insufficient and single-subject.** Donor
   subjects `{f5,m4,m6}`: class 0 only from `m4` (`sitdown_chair` 1 file +
   `standup_chair` 1 file = 2 files, 5 windows, 1 subject; f5/m6 have no
   selected sedentary files). Fails `>=10 windows/class`, `>=2 donor
   subjects/class`, `>=3 donor files/class`, and pooled `m=8` donor pool from
   `>=2` subjects per class.
3. **Strict filename/layout deviation.** Archive has 7 `*_MODEL` folders
   (140 files) not accounted for in protocol metadata assumptions; 11
   `Walk_MODEL` filenames have non-documented `_N` volunteer tokens
   (`f1_1..f1_5, f3_1, f3_2, m1_1, m1_2, m2_1, m2_2`) outside the 16 known
   IDs. Protocol says strict parsing STOP on mismatch, no fuzzy remap.
   `*_MODEL` files / unknown-token files were never read.
4. **Downstream metrics N/A.** Because protocol §2.5 abort triggers before
   model/cards, `val_accuracy`, `L3+^pool`, issued, transport, specificity, and
   fixed top-25 policy are not evaluated (NOT zero; not run).
5. **Protocol decoding omission.** MANUAL §4.2 stores coded integers 0..63
   mapping to -1.5g..+1.5g; protocol §2.4 says magnitude
   `sqrt(x^2+y^2+z^2)` without stating coded->real decoding (decoding matters
   for magnitude because of the additive offset). Diagnostic window counts used
   the MANUAL mapping; any re-attempt protocol should state it explicitly.
6. **Other protocol blockers unchanged:** no frozen protocol copy, no human
   lock approval, no commit, no TEST-open runner/burn manifest, no independent
   Reviewer audit. TEST subjects `{f1,m3,m5}` were never opened/read.
