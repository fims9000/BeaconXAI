## Theory: estimands, power, and design implications

**Scope and assumptions.** The unit is one beat-window card \(c=(x,I,B)\): a window \(x\), a contiguous interval \(I\), and target class \(B\ne A=\arg\max f(x)\). Discoveries are cards; inferential units are patients for clinical claims. The theory below separates (i) a card-level transport probability, (ii) the gate's pass probability, and (iii) sample proportions. Binomial calculations assume independent draws; patient/record clustering and nearest-donor selection violate that assumption and are treated as limitations, not as nuisance corrections.

### 1. Donor-isolated cards and transport estimands

Let \(W\) be working donors used for search, \(V\) held-out verification donors, and \(D_B\) the target-class donor bank. A card is **donor-isolated** if the donor bank is disjoint from classifier fitting/model selection and TEST, and \(V\cap(W\cup\text{fit})=\varnothing\). For a splice \(S(c,d)\) replacing \(I\) by a length-\(|I|\) segment from donor \(d\), define \(Y(c,d)=1\{\arg\max_y f(S(c,d))_y=B\}\). The donor-population transport probability is

\[
p_T(c)=\mathbb E_{D\sim P_B}[Y(c,D)\mid x,I,B],\qquad
\hat p_m(c)=\frac1m\sum_{j=1}^m Y(c,D_j).
\]

The original \(2/2\) gate is \(G_{2/2}=1\{\sum_{j=1}^2Y_j=2\}\); the pooled gate is \(G_{8/4}=1\{\sum_{j=1}^8Y_j\ge4\}\). Under i.i.d. donor sampling, \(S_m\sim\mathrm{Bin}(m,p_T)\), so \(\mathbb E\hat p_m=p_T\) and \(\mathrm{Var}(\hat p_m)=p_T(1-p_T)/m\). But the gates estimate a decision, not p_T: \(\Pr(G_{2/2}=1)=p_T^2\), and

\[
\Pr(G_{8/4}=1)=\sum_{s=4}^{8}\binom{8}{s}p_T^s(1-p_T)^{8-s}.
\]

Thus at \(p_T=0.5\), pass probabilities are \(0.25\) versus \(0.6367\) (the \(\ge4\) rule includes ties and is not a size-.5 test); at \(p_T=0.8\), \(0.64\) versus \(0.9896\). The \(2/2\) rule is an all-or-nothing veto: \(\mathrm{SE}(\hat p_2)\le0.354\), so a single donor failure vetoes a card even when population transport is high. With intraclass correlation \(\rho\), \(\Pr(Y_1=Y_2=1)=p_T^2+\rho p_T(1-p_T)\) and effective sample size is \(m_{\rm eff}=m/[1+(m-1)\rho]\); the two-donor gate is not automatically binomial.

The pooled gate is not an i.i.d. probability sample. Its eight donors are the MSE-nearest correctly predicted target donors, with only a two-`ecg_id` record constraint, not a patient constraint; donor \(j\) has a local probability \(p_j\), and the selected set is correlated. Hence \(\hat p_8\) estimates a local, selection-conditioned mean \(\bar p_{\rm NN}\), not \(p_T\), with undocumented bias (possibly optimistic, because near donors and correctly classified donors are privileged) and variance inflated by \(\rho\). The pooled gate reduces Monte Carlo variance and all-or-nothing fragility, but it is a relaxed, selected endpoint: L3+\(^{\rm pool}\) is not comparable with v1 L3+. In the reported data, benchmark gates used 2/2, while gate v2 was chosen as \(k=4\) from seven fold-9 thresholds.

### 2. Criterion-1 binomial test, power, and Wilson intervals

For \(n\) independent cards, \(X\sim\mathrm{Bin}(n,\theta)\); criterion 1 requires \(X/n\ge0.30\) and one-sided exact \(p=\sum_{x=X}^n\binom nx0.20^x0.80^{n-x}<0.05\). The exact-test critical count and the combined rule are:

| \(n\) | exact 5% critical \(x\) | combined threshold \(\max\{\lceil0.3n\rceil,x\}\) | exact \(p\) at threshold | power at \(\theta=.30\) | power at \(\theta=.35\) |
|---:|---:|---:|---:|---:|---:|
| 60 | 18 | 18/60=.300 | .0427 | .549 | .828 |
| 80 | 23 | 24/80=.300 | .0217 | .542 | .855 |
| 200 | 50 | 60/200=.300 | .000498 | .527 | .942 |

The normal-approximation sample size for one-sided level \(\alpha\) and power \(1-\beta\) is

\[
n\simeq\frac{\left[z_{1-\alpha}\sqrt{p_0(1-p_0)}+z_{1-\beta}\sqrt{p_1(1-p_1)}\right]^2}{(p_1-p_0)^2}.
\]

For \(p_0=.20,p_1=.30,\alpha=.05,\beta=.20\), this gives \(n\simeq109\); an exact-binomial search gives \(n=116\). However, the separate \(\ge30\%\) floor caps power at true \(\theta=.30\) near \(0.5\) at every large \(n\); 80% power requires \(\theta\) above the boundary (e.g. \(n=56\) at \(\theta=.35\)). Criterion 1 at \(n=60\) has only \(\sim55\%\) power at the stated alternative.

The Wilson \(95\%\) interval is

\[
\frac{\hat\theta+z^2/(2n)\pm z\sqrt{\hat\theta(1-\hat\theta)/n+z^2/(4n^2)}}{1+z^2/n}.
\]

At \(x/n=.30\): \(n=60\) gives \([0.199,0.425]\), \(n=80\) \([0.211,0.408]\), \(n=200\) \([0.241,0.367]\); at \(105/200=.525\), \([0.456,0.593]\). Even the largest test has a full 95% width of about 14 percentage points before cluster inflation.

### 3. Criterion-2 selective issuance

Let \(K=\lceil0.25n\rceil\) be the selected set and \(X\) the number of L3+ cards in it; with true selected precision \(p\), \(X\sim\mathrm{Bin}(K,p)\) if selections are independent. A point rule "precision \(\ge0.80\)" passes with

\[
P_K(p)=\Pr\{\mathrm{Bin}(K,p)\ge0.8K\}.
\]

At \(K=50\), \(P_{50}(.80)=0.584\) (and \(P_{50}(.75)=0.262\), \(P_{50}(.85)=0.880\)): a true-80% policy is a coin flip. At \(K=120\), \(P_{120}(.80)=0.554\); as \(K\to\infty\) it tends to \(0.5\). No finite \(K\) gives 80% power at true \(p=.80\) for this point rule. To obtain 80% power one must test a lower null, e.g. \(H_0:p\le0.70\) against \(p_1=.80\) at one-sided \(\alpha=.05\): the size formula gives \(K\simeq119\) (exact minimum \(K=119\), reject at \(X\ge92\), power .804; \(K=120\), cutoff 93, power .790). Thus \(K\ge120\) is justified for a non-inferiority/one-sided test against 70%, not for "80% point precision at true 80%". The criterion also conflates issuance and precision: unissued cards must not enter the top \(K\).

Ranking determines precision-at-coverage. With base rate \(q=\Pr(Y=1)\), coverage \(c=.25\), score threshold \(t_c\), and \(TPR=\Pr(S\ge t_c|Y=1)\), \(FPR=\Pr(S\ge t_c|Y=0)\),

\[
\mathrm{Prec}(c)=\frac{q\,TPR}{q\,TPR+(1-q)\,FPR},\qquad
q\,TPR+(1-q)\,FPR=c.
\]

Random ranking has \(TPR=FPR=c\), so precision is \(q\); at \(q=.525\), \(K=50\), it passes with probability about \(5\times10^{-5}\). To reach .80 precision at \(c=.25\) with \(q=.525\), one needs \(TPR\ge.20/.525=.381\) and \(FPR\le.05/.475=.105\): the top quarter must capture 38% of positives and only 10.5% of negatives. Under a binormal score model \(AUC=\Phi((\mu_1-\mu_0)/\sqrt2)\), this requires AUC \(\approx0.749\) at \(q=.525\) and \(\approx0.731\) at \(q=.55\); an AUC of .615 gives only \(\approx.65\) precision, and .69 gives \(\approx.74\). Observed L3+ base rates of 52.5%/51.5% therefore require strong, gate-blind ranking (roughly AUC .73–.75) to reach 80% top-25 precision; using post-search flip counts is circular because it is the gate label. The issued-conditional analogues are \(q=.686,c=.327\) (PTB) requiring AUC \(\approx.64\), and \(q=.595,c=.289\) (CinC) requiring \(\approx.71\).

### 4. Specificity calibration

With \(R=100\) random same-geometry control intervals, flips \(F\sim\mathrm{Bin}(R,q_R)\), where \(q_R\) is the population random-flip probability. The original gate passes when \(F/R\le0.10\), i.e. \(F\le10\). At \(q_R=.10\), \(\Pr(F\le10)=.583\); at \(q_R=.15\) it is .099 and at .20 it is .0057. Thus "at most 10/100" is not a 5% false-certification test at the nominal boundary.

The one-sided 95% Clopper–Pearson upper bound is \(\bar q_U(F)=\mathrm{Beta}^{-1}_{0.95}(F+1,R-F)\): at \(F=10\), \(\bar q_U=.164\) (the explained two-sided lower specificity .824 corresponds to upper .176). Passing 10/100 therefore certifies only \(q_R\lesssim.16\). To certify \(q_R\le.10\) at 95% one-sided confidence, require \(\bar q_U\le.10\): \(F\le4\) (upper .089 at 4/100; .102 at 5/100; exact size \(\Pr(F\le4|q_R=.10)=.0237\)). Controls must be independent; overlapping intervals or shared patients make them overdispersed and invalidate this binomial calculation. The wrong-class donor control is a separate deterministic test with no population false-certification bound unless enough held-out wrong-class donors/patients are sampled; in binary v1 it is empty.

### 5. Selection, multiplicity, and pre-registration

Gate v2 chose \(k=4\) from \(k=2,\ldots,8\) on fold 9, and fold 10 was tested only after selection. A fold-10 test conditional on an independently selected \(k\) can be valid for that fixed gate, but the reported p-values are not adjusted for searching seven thresholds, choosing the endpoint, or the 16 burned protocols. Under a global null, 16 independent one-sided .05 tests have family-wise error \(1-(.95)^{16}=.560\) (Bonferroni \(\alpha/16\approx.0031\)); treating 16 protocols \(\times\) 7 thresholds as 112 tests gives \(.997\) (\(\alpha/112\approx4.5\times10^{-4}\)). The criterion-1 p-values (\(2.3\times10^{-24}\), \(4.3\times10^{-23}\)) are so small that multiplicity does not reverse their rejection, but they do not remove selection or clustering bias; the criterion-2 p-value (.014 for 33/50 against .80) is not robust. Fold 10 is held-out within PTB-XL, and CinC was frozen after the PTB-XL burn, so the two are sequential replications of one selected gate, not independent confirmations. The v1 positives also rest on post-hoc TRAIN choices and a family of 16 attempts.

### 6. V3 design requirements and honest contribution

1. **Pre-specify the gate and endpoint.** Freeze 2/2 or \(m,k\) before TEST; preferably sample verification donors patient-disjointly from \(D_B\setminus W\) (at most one beat per patient, \(\ge4\) patients), not nearest/correctness-filtered. Report gate calibration; never compare v2 L3+\(^{\rm pool}\) with v1 L3+.
2. **Patient-cluster primary.** Use patient (or record when unavailable) as the primary unit, with patient-cluster bootstrap/permutation and cluster-robust intervals; exact binomial is secondary and anti-conservative. Inflate sample size for the design effect and require enough distinct patients, not just windows.
3. **Issued-only criterion 2 with \(K\ge120\).** Define \(A=\{\text{issued}\}\), require \(|A|\ge K\), score only \(A\), and set unissued score to \(-\infty\) (unit-test that no unissued card enters top \(K\)). Pre-register either a point rule or a one-sided lower-null test; \(K\ge120\) gives \(\sim80\%\) power only for \(H_0:p\le.70\) vs \(p_1=.80\). Report issuance and conditional precision separately.
4. **Fix the target and policy.** Use a fixed target (second-highest probability; binary \(1-\hat A\)), no target/score/threshold sweeps. Fit a gate-blind policy on TRAIN/nested CV, never on W, post-edit probabilities, or gate booleans.
5. **Pre-register baselines, controls, and multiplicity.** Run Native Guide-style donor replacement, random same-geometry interval, occlusion/attribution, raw-flip, and label-permutation controls under the same splits, gates, and call budget. Pre-specify the hypothesis family and correction; burn once, no retries, report all protocols.

The novel contribution is the donor-isolated verification protocol, burn registry, and negative selection audit. Binomial, Wilson, Clopper–Pearson, and selective-classification theory are standard; this is not a new explainer, causal/clinical claim, human study, SOTA result, or independent confirmation of v2.
