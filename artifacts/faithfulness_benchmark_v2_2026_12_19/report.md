# Faithfulness benchmark v2: BEACON interval Shapley vs SHAP/LIME

Exploratory, official TRAIN ElectricDevices only; official TEST not read.
Protocol: `artifacts/faithfulness_protocol_v2_2026-12-19.md`. Cases: 12.

## Method summary (means over cases)

| Method | Del AUC↓ | Ins AUC↑ | Compr@3↑ | Suff@3↑ | Stability↑ | Windows | Sec/case |
|---|---:|---:|---:|---:|---:|---:|---:|
| beacon_shapley_512 | 0.112 | 0.492 | 0.925 | 0.320 | 0.411 | 512 | 0.035 |
| beacon_occlusion | 0.140 | 0.479 | 0.843 | 0.292 | -0.031 | 14 | 0.023 |
| shap_kernel_512 | 0.114 | 0.494 | 0.923 | 0.323 | 0.392 | 514 | 0.078 |
| lime_tabular_512 | 0.118 | 0.456 | 0.913 | 0.320 | 0.777 | 512 | 0.029 |
| shap_kernel_4096 | 0.111 | 0.501 | 0.929 | 0.328 | 0.454 | 4096 | 0.107 |
| lime_tabular_4096 | 0.117 | 0.457 | 0.907 | 0.311 | 0.649 | 4096 | 0.045 |

## Paired comparisons: BEACON Shapley 512 minus baseline (95% bootstrap CI)

| Baseline | Metric | Mean diff | 95% CI | Wilcoxon p |
|---|---|---:|---|---:|
| beacon_occlusion | deletion_auc | -0.028 | [-0.045, -0.013] | 0.014 |
| beacon_occlusion | insertion_auc | +0.014 | [-0.004, +0.032] | 0.301 |
| beacon_occlusion | comprehensiveness_at_3 | +0.082 | [+0.004, +0.178] | 0.078 |
| beacon_occlusion | sufficiency_at_3 | +0.028 | [-0.008, +0.063] | 0.156 |
| beacon_occlusion | stability_spearman | +0.442 | [+0.281, +0.631] | 0.000 |
| shap_kernel_512 | deletion_auc | -0.001 | [-0.005, +0.002] | 0.638 |
| shap_kernel_512 | insertion_auc | -0.002 | [-0.009, +0.006] | 0.204 |
| shap_kernel_512 | comprehensiveness_at_3 | +0.002 | [-0.003, +0.009] | 1.000 |
| shap_kernel_512 | sufficiency_at_3 | -0.003 | [-0.011, +0.003] | 0.625 |
| shap_kernel_512 | stability_spearman | +0.019 | [-0.105, +0.134] | 0.424 |
| lime_tabular_512 | deletion_auc | -0.006 | [-0.016, +0.002] | 0.733 |
| lime_tabular_512 | insertion_auc | +0.036 | [+0.012, +0.063] | 0.014 |
| lime_tabular_512 | comprehensiveness_at_3 | +0.012 | [-0.003, +0.032] | 0.266 |
| lime_tabular_512 | sufficiency_at_3 | -0.000 | [-0.027, +0.024] | 0.677 |
| lime_tabular_512 | stability_spearman | -0.366 | [-0.571, -0.124] | 0.012 |
| shap_kernel_4096 | deletion_auc | +0.001 | [-0.001, +0.003] | 1.000 |
| shap_kernel_4096 | insertion_auc | -0.008 | [-0.014, -0.002] | 0.016 |
| shap_kernel_4096 | comprehensiveness_at_3 | -0.004 | [-0.015, +0.003] | 0.875 |
| shap_kernel_4096 | sufficiency_at_3 | -0.008 | [-0.021, +0.003] | 0.375 |
| shap_kernel_4096 | stability_spearman | -0.043 | [-0.136, +0.042] | 0.339 |
| lime_tabular_4096 | deletion_auc | -0.005 | [-0.015, +0.003] | 0.850 |
| lime_tabular_4096 | insertion_auc | +0.036 | [+0.014, +0.061] | 0.009 |
| lime_tabular_4096 | comprehensiveness_at_3 | +0.018 | [+0.003, +0.037] | 0.123 |
| lime_tabular_4096 | sufficiency_at_3 | +0.009 | [-0.023, +0.045] | 0.695 |
| lime_tabular_4096 | stability_spearman | -0.237 | [-0.377, -0.089] | 0.012 |

Notes: lower deletion AUC is better; higher insertion AUC, comprehensiveness, sufficiency and stability are better. BEACON Shapley and SHAP/LIME 512 each evaluate 512 windows per case (BEACON in one batch); BEACON occlusion reference evaluates 14. Evaluation curves use identical gates for all methods and are not counted in explanation cost. 12 cases are underpowered; all results are exploratory, and Shapley parity with SHAP is expected by design. The unique BEACON claim is verified executable counterfactual cards with calibrated specificity and selective risk.
