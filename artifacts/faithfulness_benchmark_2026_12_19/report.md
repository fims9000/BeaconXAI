# Faithfulness benchmark: BEACON interval attribution vs KernelSHAP/LIME

Exploratory, official TRAIN ElectricDevices only; official TEST not read.
Protocol: `artifacts/faithfulness_protocol_2026-12-19.md`. Cases: 12.

## Method summary (means over cases)

| Method | Del AUC↓ | Ins AUC↑ | Compr@3↑ | Suff@3↑ | Stability↑ | Windows | Sec/case |
|---|---:|---:|---:|---:|---:|---:|---:|
| beacon_occlusion | 0.140 | 0.479 | 0.843 | 0.292 | -0.031 | 14 | 0.024 |
| shap_kernel_512 | 0.114 | 0.494 | 0.923 | 0.323 | 0.392 | 514 | 0.088 |
| lime_tabular_512 | 0.118 | 0.456 | 0.913 | 0.320 | 0.777 | 512 | 0.037 |
| shap_kernel_4096 | 0.111 | 0.501 | 0.929 | 0.328 | 0.454 | 4096 | 0.113 |
| lime_tabular_4096 | 0.117 | 0.457 | 0.907 | 0.311 | 0.649 | 4096 | 0.047 |

## Paired comparisons: BEACON occlusion minus baseline (95% bootstrap CI)

| Baseline | Metric | Mean diff | 95% CI | Wilcoxon p |
|---|---|---:|---|---:|
| shap_kernel_512 | deletion_auc | +0.026 | [+0.011, +0.044] | 0.003 |
| shap_kernel_512 | insertion_auc | -0.016 | [-0.037, +0.002] | 0.266 |
| shap_kernel_512 | comprehensiveness_at_3 | -0.080 | [-0.179, -0.002] | 0.094 |
| shap_kernel_512 | sufficiency_at_3 | -0.031 | [-0.067, +0.008] | 0.219 |
| shap_kernel_512 | stability_spearman | -0.423 | [-0.653, -0.195] | 0.005 |
| lime_tabular_512 | deletion_auc | +0.022 | [+0.007, +0.039] | 0.000 |
| lime_tabular_512 | insertion_auc | +0.023 | [-0.006, +0.052] | 0.176 |
| lime_tabular_512 | comprehensiveness_at_3 | -0.070 | [-0.166, +0.006] | 0.424 |
| lime_tabular_512 | sufficiency_at_3 | -0.028 | [-0.078, +0.017] | 0.470 |
| lime_tabular_512 | stability_spearman | -0.808 | [-1.045, -0.516] | 0.001 |
| shap_kernel_4096 | deletion_auc | +0.029 | [+0.013, +0.046] | 0.009 |
| shap_kernel_4096 | insertion_auc | -0.022 | [-0.038, -0.007] | 0.024 |
| shap_kernel_4096 | comprehensiveness_at_3 | -0.086 | [-0.183, -0.009] | 0.094 |
| shap_kernel_4096 | sufficiency_at_3 | -0.035 | [-0.073, +0.004] | 0.219 |
| shap_kernel_4096 | stability_spearman | -0.485 | [-0.680, -0.298] | 0.001 |
| lime_tabular_4096 | deletion_auc | +0.023 | [+0.007, +0.041] | 0.000 |
| lime_tabular_4096 | insertion_auc | +0.022 | [-0.002, +0.045] | 0.064 |
| lime_tabular_4096 | comprehensiveness_at_3 | -0.064 | [-0.165, +0.017] | 0.470 |
| lime_tabular_4096 | sufficiency_at_3 | -0.019 | [-0.076, +0.040] | 0.622 |
| lime_tabular_4096 | stability_spearman | -0.680 | [-0.952, -0.436] | 0.000 |

Notes: lower deletion AUC is better; higher insertion AUC, comprehensiveness, sufficiency and stability are better. BEACON occlusion uses 14 counted model windows in one batch versus 512/4096 for KernelSHAP/LIME. Evaluation curves use identical deletion/insertion gates for all methods and are not counted in cost. 12 cases are underpowered; all results are exploratory.
