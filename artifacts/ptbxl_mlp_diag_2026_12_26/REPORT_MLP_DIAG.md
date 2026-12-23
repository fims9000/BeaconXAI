# PTB-XL fold-9 diagnostic: mlp_flat (EXPLORATORY)

**Status:** exploratory fold-9 diagnostic (selection on fold 9); NOT confirmatory. Fold 10 untouched; folds 1-9 only.

- Generated at unix: 1798058648.288705
- Model: `mlp_flat` (SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,), max_iter=80, early_stopping=True, random_state=0), scale=True))
- Fold-9 val accuracy: 0.555 (reference extra_trees_current12 = 0.71)
- Donor bank accuracy: 0.551
- Full lengths: `[5, 7, 9, 12, 16, 20, 24, 50, 80, 110, 160, 220, 300]`
- Case seed: `2026122606+ci`; target = 1 - pred

## Cards skipped

Val accuracy 0.555 <= 0.71; standard config A card evaluation NOT run per protocol.

## Baseline reference (standard config A, extra_trees_current12, read-only)

- val accuracy 0.710; issued 145/200 = 0.725; L3+ 30/200 = 0.15; transport among issued 39/145 = 0.269; specificity among issued 126/145 = 0.869; accuracy 0.710; confusion [[81,19],[39,61]].

## Notes

- Same fold-9 val windows, frozen fit/donor/val arms as the preflight.
- Model trained from scratch on the frozen fit arm, exact mlp_flat definition from next_clean_candidate_2026_12_19/run_dev.py.
- Exploratory diagnostic only: any config choice informed by fold-9 results would require a NEW protocol freeze before a one-shot fold-10 test.
- Fold-10 metadata/signals never read/downloaded; no frozen artifact or `.research` file edited; no commit; no aeon.
