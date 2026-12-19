# Closest competitor algorithms: concise review (2026-12-19)

Scope: what the closest time-series counterfactual/attribution methods actually
optimize, what data/model access they require, how they claim validity and
plausibility, and what they cost in black-box model queries. This is a
literature/protocol review, not a reproduction of the official codebases.

## Comparison table

| Method (citation) | Family / objective | Data and model access assumed | Validity and plausibility mechanism | Computational budget profile | Comparability in this harness |
|---|---|---|---|---|---|
| **Native Guide (NG)** — Delaney, Greene & Keane (2021), arXiv:2009.13211; code `e-delaney/Instance-Based_CFE_TSC` | Case-based: retrieve nearest unlike neighbor (NUN) from target class; replace the most influential contiguous subsequence by NUN values and grow its length until prediction flips. | Model-agnostic black-box `predict`/`predict_proba`; labelled training case base for NUN; feature-importance weights `w` (CAM for differentiable CNN, otherwise no-CAM DBA interpolation). | Validity is checked against the black box while growing the subsequence; worst case returns the NUN. Plausibility is argued from using a real in-distribution donor; proximity/sparsity via smallest contiguous region. No multi-donor transport, random-control specificity, seam, noise or delay gates. | Feature-importance computation (CAM/gradients or SHAP) plus sequential model checks for growing subsequence length; NG-DBA modifies the whole series and needs full DTW barycenter computation. No standard black-box query budget reported. | Proxy implemented: `native_guide_occlusion` (per-timestep occlusion saliency + contiguous donor splice + length expansion + audit). Official CAM/DBA code not run (sklearn models lack CAM; no torch). |
| **DiscoX** — Bahri, Li, Boura Boubrahimi & Hamdi (2024), *Data Mining and Knowledge Discovery* 38:3347–3371, doi:10.1007/s10618-024-01028-9 | Segment/discord-based: build matrix profile of query relative to concatenated target-class training corpus; replace highest-scoring discord (highest distance to target class) by its nearest target-class subsequence at same time indices, with weighted linear interpolation toward target class until flip or all subsequences changed. | Model-agnostic black-box prediction; training corpus of target class; Matrix Profile/STOMP computation (official code uses `stumpy`); univariate or multivariate (TSADIS); single hyperparameter window length `m` (paper uses `m=0.1L`); weight step `w_inc=1e-2`. | Validity is not guaranteed by design: loops until flip or all subsequences changed; paper notes fallback to NUN if no valid CF. Plausibility from real target-class nearest-neighbor subsequences and interpolation; proximity/sparsity from discords only. | Matrix-profile preprocessing roughly `O(L S^2)` univariate (`S` concatenated target-class length) and up to `~1/w_inc=100` prediction checks per discovered discord; no neural training but heavy MP computation for long series. | Not implemented: `stumpy` not installed; full target-class concatenation MP on large TRAIN donor bank would be costly. SHAP/LIME top-interval donor splices and Native-Guide proxy cover the real-donor discord-replacement idea. |
| **CoMTE** — Ates, Aksar, Leung & Coskun (2021), *2021 ICAPAI*, pp. 1–8, doi:10.1109/ICAPAI49758.2021.9462056 | Instance-based channel substitution for multivariate series: find NUN of target class (KD-tree); hill-climb over channel subsets + trimming to find smallest set of channels whose values are replaced from the NUN; greedy search if hill-climbing fails. | Model-agnostic classifier (paper evaluates multivariate neural/ML classifiers); labelled training set to build target-class KD-tree/NUN; multivariate series with channel semantics. | Replaces whole channels with a real target-class donor; validity checked by classifier during search; fallback returns NUN/greedy result. Plausibility from real donor; channel-level sparsity only, does not model cross-channel coherence or temporal locality. | KD-tree NUN lookup plus iterative hill-climbing/trimming classifier calls; generally modest per-instance but multivariate channel search scales with dimensions; no standard black-box query budget. | Not directly applicable: ElectricDevices/Wafer are univariate (`C=1`), where CoMTE reduces to whole-series NUN substitution. We use target donors from the same bank and mention this limitation; exact CoMTE code not run. |
| **FastPACE** — Refoyo, Boleas & Luengo (2026), *Data Mining and Knowledge Discovery* 40:69, doi:10.1007/s10618-026-01242-7; code `MarioRefoyo/FastPACE` | Sequential decision/planning: cast counterfactual mask generation over temporal/channel blocks as episodic MDP; hierarchical Cross-Entropy Method (CEM) look-ahead planner (3 granularity levels, horizon 3, 3 CEM iterations, elite 0.1, smoothing 0.75; objective weights α=.1 adv, β=.3 sparsity, η=.4 contiguity, λ=.2 plausibility IOS). | Model-agnostic black-box classifier probabilities for proposed CFs; support training set for Euclidean NUN; autoencoder trained on training data for IOS plausibility loss; channel clustering from training data; paper evaluates InceptionTime on UCR/UEA (torch). | Validity procedurally enforced: start from NUN mask (all ones, predicted target), store best valid candidate while progressively removing NUN values, invalidity penalty guides search. No transport-to-heldout-donor or random-interval specificity gate; plausibility via IOS autoencoder reconstruction increment. | CEM evaluates candidate action trajectories in parallel: paper samples `N=2|A^g|` sequences per iteration at each granularity (action spaces ~26, ~101, ~401 at 5×5/20×5/20×20) × K=3; many thousands of black-box evaluations per instance, plus AE training and planner; repo note reports thousands of classifier calls vs BEACON Q16, and `cf_max_plan_calls` is not a model-query count. | Exact official FastPACE not run (no torch/TF; pinned upstream SHA `4bbeae86...` has `FastPACECF.fit` raising `NotImplementedError` and planner uses hierarchical CEM; repo's earlier `native_fastpace_meter.py` explicitly meters real model calls). Our fixed 5k-call budget is far below default FastPACE planning cost; we compare literature positioning and report fixed-budget baselines instead of claiming a FastPACE reproduction. |
| **Multi-SpaCE / Sub-SpaCE** — Refoyo & Luengo (2024–2026), arXiv:2501.04009; Neurocomputing doi:10.1016/j.neucom.2026.134526; same `FastPACE` repo | Evolutionary (NSGA-II / GA) search over subsequence replacement masks from NUN, optimizing adversarial loss vs proximity, sparsity, contiguity, plausibility (IOS via autoencoder); Sub-SpaCE univariate, Multi-SpaCE multivariate. | Black-box `predict_proba` on generated CFs; labelled support set for NUN; autoencoder for IOS; torch implementation. | Claims perfect validity via starting from a valid NUN and retaining valid candidates/penalty; plausibility via autoencoder IOS; produces Pareto front of diverse CFs. No held-out donor transport or random-control specificity guarantee. | Population-based evolutionary search: dozens–hundreds of candidates per generation × generations, plus AE training. Population 100 already exceeds Q16; repo's earlier adapted MultiSubSpaCE pilot (pop 2/4, one iteration, Gaussian outlier replacement) found flips but >50% changed values; full publication settings not reproduced. | Not run at publication settings; repo's earlier pilot and FastPACE notes document budget mismatch and adapted settings. Our models are sklearn (no torch). |
| **LIMESegment / TimeSHAP** — Sivill & Flach (AISTATS 2022, PMLR 151:3418–3433); Bento et al. (KDD 2021) | Attribution/explanation, not counterfactual generation: LIMESegment adapts LIME to time series with meaningful segmentation and realistic perturbations; TimeSHAP extends KernelSHAP to temporal/feature coalitions with pruning. | Model-agnostic black-box `predict_proba`; training/background data for perturbations/coalitions; no target-class donor required unless used as a splice heuristic. | They explain prediction attribution/fidelity; no validity guarantee for class flip, no plausibility guarantee of an executable counterfactual, no specificity/transport gate. | Attribution query budget is explicit and tunable (coalition/sample count; TimeSHAP pruning reduces cost). BEACON Shapley attribution uses ≤512 model windows; existing repo result notes BEACON Shapley 512 matches KernelSHAP 512 on deletion/insertion. | Used as attribution baselines `shap_interval_donor` (existing BEACON interval Shapley map, 512 calls) and `lime_interval_donor` (LIME tabular, 256 samples), each converted to sparse intervals and donor-spliced until a flip, then audited with BEACON gates. |
| **SHAP / LIME tabular adaptations** — Lundberg & Lee (NeurIPS 2017); Ribeiro et al. (KDD 2016) | Feature attribution on flattened time steps or segments; LIME fits local weighted surrogate, SHAP estimates additive feature contributions. | Black-box `predict_proba`; background/perturbation distribution; dimensionality `T*C` or segmented bins. | No validity or temporal plausibility guarantee; raw tabular perturbation destroys temporal structure; segment-level variants improve interpretability only. | Explicit sample/coalition budget (KernelSHAP exponential/nsamples; LIME num_samples × features). | Implemented as top-feature interval donor-splice baselines; budgets counted in the same 5000-window cap. |
| **Counterfactual evaluation literature** — Li, Bahri, Boubrahimi & Hamdi (2026), *Machine Learning* 115:114, doi:10.1007/s10994-026-07056-4; Schlegel & Seidl (2026), arXiv:2603.27792 | Review/benchmark of univariate time-series CF methods (validity, proximity, sparsity, plausibility) and CFTS library; survey of optimization/evolutionary/instance/latent/segment/hybrid methods. | Mostly model-specific or model-agnostic black boxes with training data; evaluation setups vary widely (UCR/UEA, ResNet/InceptionTime/MrSQM, different training data and target choices). | Report that no method achieves all properties simultaneously; validity-only rates are high for many methods while proximity/sparsity/plausibility trade off; evaluation protocols are not standardized. | Reported runtimes range from seconds to hours; evolutionary methods most expensive; query counts often unreported. | Motivates our equal-budget, same-model, same-split, same-donor, fixed-target, explicit model-call accounting and BEACON gate audit. |

## Key takeaways for the paper

1. **None of the closest TS CF competitors (Native Guide, DiscoX, CoMTE,
   FastPACE, Multi-SpaCE) verifies a card with held-out-donor transport,
   wrong-class donor controls, calibrated random-interval specificity, seam /
   range, input-noise stability and delay equivariance.** Their plausibility
   claims rest on using real donors (NG/DiscoX/CoMTE/Multi-SpaCE) or an
   autoencoder reconstruction increment (FastPACE/Multi-SpaCE); their validity
   is either checked/iterated (NG, DiscoX, CoMTE), procedurally enforced from
   a valid NUN (FastPACE/Multi-SpaCE), or left as a soft objective. BEACON's
   selective L3+/L4+/L5+ card is therefore a different claim, not just another
   valid flip.
2. **Access assumptions are heterogeneous.** NG needs a NUN and either CAM
   weights or DBA interpolation; DiscoX needs target-class training corpus and
   Matrix Profile; CoMTE needs target-class KD-tree and multivariate channels;
   FastPACE needs a trained autoencoder for IOS plus channel clustering and
   thousands of planner queries; Multi-SpaCE needs an autoencoder plus a
   population GA. A fair comparison must equate at minimum model, target,
   donor bank and model-query budget, and must state whether any learned
   auxiliary model (AE) or training-set preprocessing cost is excluded.
3. **Budget accounting is a real differentiator.** FastPACE's published
   `cf_max_plan_calls` is planner steps, not classifier evaluations; repo notes
   and `native_fastpace_meter.py` show real classifier calls can be thousands.
   DiscoX's interpolation performs up to ~100 evaluations per discord on top of
   `O(L S^2)` MP preprocessing. Our harness fixes a single hard cap of 5000
   evaluated windows per case, charged uniformly to search, gates and final
   prediction.
4. **Attribution methods are not counterfactual methods by themselves.**
   LIMESegment, TimeSHAP, SHAP and LIME score inputs/coalitions; they do not
   guarantee a valid or temporally plausible counterfactual. Reporting them
   after top-feature donor splicing and the same audit makes them executable
   counterfactual baselines rather than apples-to-oranges attribution scores.
5. **Hard-to-reproduce items.** Official Native Guide (differentiable model
   CAM / DBA), DiscoX (`stumpy` MP over full target-class concatenation),
   CoMTE (multivariate; univariate collapse), and FastPACE/Multi-SpaCE
   (torch/TF, autoencoder IOS, publication populations exceeding small query
   budgets) are not exactly reproduced here. Earlier repo notes explicitly
   document the pinned FastPACE/MultiSubSpaCE pilot's budget adaptations and
   caution against claiming publication-level SOTA comparisons.

## Citation list

- E. Delaney, D. Greene, M. T. Keane. *Instance-based Counterfactual
  Explanations for Time Series Classification.* arXiv:2009.13211 (v2 2021);
  ICCBR 2021. https://arxiv.org/abs/2009.13211
- O. Bahri, P. Li, S. Filali Boubrahimi, S. M. Hamdi. *Discord-based
  counterfactual explanations for time series classification.* Data Mining and
  Knowledge Discovery 38, 3347–3371 (2024).
  https://doi.org/10.1007/s10618-024-01028-9
- E. Ates, B. Aksar, V. J. Leung, A. K. Coskun. *Counterfactual Explanations
  for Multivariate Time Series.* 2021 International Conference on Applied
  Artificial Intelligence (ICAPAI), pp. 1–8 (2021).
  https://doi.org/10.1109/ICAPAI49758.2021.9462056
- M. Refoyo, Y. Boleas, D. Luengo. *FastPACE: Fast PlAnning of Counterfactual
  Explanations for time series classification.* Data Mining and Knowledge
  Discovery 40, 69 (2026). https://doi.org/10.1007/s10618-026-01242-7
- M. Refoyo, D. Luengo. *Multi-SpaCE: Multi-Objective Subsequence-based Sparse
  Counterfactual Explanations for Multivariate Time Series Classification.*
  arXiv:2501.04009; Neurocomputing (2026).
  https://doi.org/10.1016/j.neucom.2026.134526
- T. Sivill, P. Flach. *LIMESegment: Meaningful, Realistic Time Series
  Explanations.* AISTATS 2022, PMLR 151:3418–3433.
- J. Bento, P. Saleiro, A. F. Cruz, M. A. T. Figueiredo, P. Bizarro. *TimeSHAP:
  Explaining Recurrent Models through Sequence Perturbations.* KDD 2021.
- S. M. Lundberg, S.-I. Lee. *A Unified Approach to Interpreting Model
  Predictions.* NeurIPS 2017; M. T. Ribeiro, S. Singh, C. Guestrin. *"Why
  Should I Trust You?": Explaining the Predictions of Any Classifier.* KDD 2016.
- P. Li, O. Bahri, S. Filali Boubrahimi, S. M. Hamdi. *Counterfactual
  Explanation Bake-Off: A Review and Experimental Evaluation for Time Series
  Classification.* Machine Learning 115:114 (2026).
  https://doi.org/10.1007/s10994-026-07056-4
- U. Schlegel, T. Seidl. *What-If Explanations Over Time: Counterfactuals for
  Time Series Classification.* arXiv:2603.27792 (2026).
- Internal repo notes: `artifacts/novelty_landscape_2026-11-19.md`,
  `artifacts/beacon_verified_counterfactual_2026-11-21.md` (FastPACE /
  MultiSubSpaCE pilot and budget caveats), `artifacts/burned_tests.md`
  (TRAIN-only exploration rules).
