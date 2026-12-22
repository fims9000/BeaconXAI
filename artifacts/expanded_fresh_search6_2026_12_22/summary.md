# Fresh search 6 summary (22 Dec 2026)

Attempted TRAIN-subsample screen for large zero-mention datasets
CardiacArrhythmia and InsectSound. Both names are absent from aeon 1.5
`tsc_datasets` classification download keys (`load_classification` raises
"not in the list of valid files to download"), so they could not be loaded
via the classification loader. No arrays loaded, no TEST read.
