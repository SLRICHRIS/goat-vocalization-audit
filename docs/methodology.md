# Methods and mathematical foundations

[Study overview](../README.md) · [Phase index](phase-index.md) · [Definitions and units](MEASUREMENTS.md) · [Data sources](data.md) · [Reproduction](reproduction.md)

**Which observation can legitimately count as new evidence?** Two files can contain the same waveform. Two different calls can come from the same animal. Two models can share both the animals and training data used to compare them. This retrospective study investigates each dependency separately. The definitions below connect the analyses. The linked chapter methods specify the exact settings of each experiment.

## 1. Questions and populations

| Question | Unit and outcome | What limits interpretation |
|---|---|---|
| How much recorded material crosses a split? | Italian test file with at least one verified match in training | A shared interval can contain ambient sound. A missing match cannot establish independence. |
| Does an acoustic measurement change within a goat? | One paired difference per eligible UK goat | Feeding and isolation also differ in recording conditions. |
| Can a classifier distinguish contexts in unfamiliar groups? | Predictions for held-out UK animals or Italian recording groups | The Italian archive lacks verified caller IDs. |
| Does the choice of validation rule affect prediction? | Difference on the **same** held-out groups after separate model selection | Answers depend on allowed models, fold assignments, weighting and which fits succeed. |
| Can every required fit retain its training classes? | Probability under a stated rule for drawing whole groups | A feasible fit can still predict poorly. |

The only shared context is social isolation. [Cross-archive ranking](../extension/docs/transfer.md) compares isolation with seven other contexts in Italy and two feeding contexts in the UK. A change of direction changes the comparison population. Without comparable controls and independent sites, these data cannot isolate an effect of social isolation from site, equipment, animal composition or recording protocol. The seven-species analyses use protocol-assigned valence labels and reuse the UK goat recordings.

### How the denominators change

| Observation set | Records | Groups | Selection |
|---|---:|---:|---|
| [VOCAPRA](../results/IT_groups.csv) | 4,147 | 849 linked groups | 850 filename stems, with connected matches merged. Includes 146 isolation files. |
| [UK inventory](../results/UK_counts.csv) | 361 | 19 goats | 188 isolation, 80 frustration and 93 anticipation |
| [UK screened](../generalization/docs/multiclass.md) | 357 | 19 goats | Exclude both members of each of two flagged pairs. This removes four isolation files. |
| [UK paired classification](../audit/docs/selection.md) | 232 | 10 goats | Keep screened isolation and food frustration only, requiring both per goat. Counts are 166 and 66. |
| [Paired classification without 99030](../refits/docs/phase32.md) | 69 | 9 goats | Remove 146 isolation and 17 frustration calls from the paired panel. Counts become 20 and 49. |
| [Valence tasks](../extension/tables/species_features.csv) | 2,592 | 167 species-specific IDs | Seven species. Of these animals, 104 contribute both labels and 63 contribute one. |

These cohorts overlap. The original paired pitch test uses the full-file sample named **all_paired**. The screened classifier panel above has its own inclusion rule. Sharing a count of ten goats does not make those two sets of calls interchangeable.

## 2. Signal measurements and recording overlap

For the [acoustic descriptors](../analysis/acoustics.py), remove edge runs of exact zeros from the supported signal and resample it to 16 kHz. Let $r_t$ denote root mean square amplitude in a 10 ms cell, with full scale 1. A cell is active when $r_t\geq\max(10^{-5},Q_{0.95}(r)/10)$. The last partial cell uses its observed length. Active samples may include noise.

For spectral shape, centre a 40 ms frame on each active cell. Remove its mean, apply a Hann window and calculate a 1,024-point Fourier transform. For non-negligible in-band power let $P_{tk}$ be squared magnitude at bin frequency $f_k$ between 75 and 7,500 Hz. The clip centroid in hertz is

$$
\operatorname{median}_{t}\left(\frac{\sum_k f_k P_{tk}}{\sum_k P_{tk}}\right).
$$

Centroid describes energy distribution. Fundamental frequency estimates periodicity. For pitch, the normalized square difference function uses the overlapping samples of a filtered, mean-centred frame $x$ of length $L$ at lag $\ell$,

$$
R(\ell)=\frac{2\sum_{t=0}^{L-\ell-1}x_t x_{t+\ell}}
{\sum_{t=0}^{L-\ell-1}(x_t^2+x_{t+\ell}^2)}.
$$

The code guards against zero denominators. It refines the first local peak reaching both 0.60 and 90% of the highest peak. Retain estimates in 75–800 Hz belonging to runs of at least three accepted frames. [Praat autocorrelation](../analysis/extract.py) provides a second estimate. The strict filter requires quality checks and agreement within one semitone. Filtering can change which animals and conditions contribute. The [350 ms sensitivity analysis](../analysis/fixed_window.py) selects the first maximum-energy interval of 5,600 samples without padding. Matching duration leaves other acquisition differences unresolved.

**Overlap audit.** The [Italian detector](../analysis/italy_integrity.py) proposes alignments from fingerprints and verifies identical, nonconstant runs of at least 4,000 samples at 16 kHz. Count each affected test file once, even when it matches several training files. The rate is [158/837](../results/IT_integrity_contexts.csv). The [grouping procedure](../analysis/group_audit.py) joins filename stems transitively for these matches or absolute whole-waveform correlation of at least 0.95. The [UK screen](../analysis/near_duplicates.py) instead searches for containment of a complete shorter file with absolute correlation at least 0.999. These screens have different detection limits.

## 3. Within-animal and between-animal comparisons

**Paired contrasts.** For eligible animal $i$ take the median feature among isolation calls minus the median among frustration calls, then report the median of these animal differences. The [original pitch row](../results/UK_paired_tests.csv) gives −3.41 Hz with six negative and four positive differences. Under independent, equally likely nonzero signs, the two-sided exact sign test gives $2\Pr\{\operatorname{Binomial}(10,0.5)\leq4\}=0.75390625$. The rank interval has 97.85% coverage under the continuous common-median model because the binomial distribution is discrete. [Holm adjustments](../analysis/statistics_goats.py) cover eight features per comparison and 24 across three comparisons within each sample. Additional Praat pitch rows lie outside those families.

**Caller matching.** Among eight screened goats represented in all three contexts, compare each isolation median feature vector with anticipation medians by Euclidean distance after scaling each coordinate by its standard deviation across reference calls. Keep nearest candidates fixed and permute their identity labels. [Five matches](../results/linkage_results.csv) were observed. Exactly [116 of 40,320 assignments](../results/linkage_exact_null.csv) produced at least five. This tail probability assumes interchangeable reference identities under the null. The [separate context-swap test](../tests/checks_uk.py) exchanges complete context blocks within goats while holding references fixed. It asks whether personal reference adjustment improves context ranking. Evidence for caller matching does not establish that improvement.

**Valence model.** [Phase 27](../advanced/docs/statistics.md) uses 271 animal-by-label cell means. Code valence $v$ as $-0.5$ or $+0.5$ and let $\bar v_i$ average the observed codes for animal $i$ with equal cell weights. For standardized measurement $z$ in species $s$, the model is

$$
z_{isv}=\alpha+u_s+c_i+\beta_B\bar v_i+(\beta_W+w_s)(v-\bar v_i)+\epsilon_{isv}.
$$

Species intercepts and slopes, animal intercepts and conditional errors are independent Gaussian terms with separate scales. Only paired animals have nonzero within-animal covariates. [Numerical integration](../advanced/src/hierarchy.py) gives model-dependent posterior intervals. For log duration the interval for the positive-to-negative ratio includes one under a wider prior. Seven species give limited information about the distribution of species effects.

## 4. Validation and predictive scoring

A file split and a group split can test a classifier on different levels of familiarity. [Phases 6–13](../extension/docs/methods.md), [Phases 14–18](../followup/README.md) and [training composition experiments](../advanced/docs/donor.md) examine this distinction. [Metadata controls](../followup/docs/metadata.md) and [filename blocking](../advanced/docs/order.md) test sensitivity to archive organization. Filename distance is an ordering proxy with no verified time scale.

The [A19–A30 audit](../audit/src/selection.py) changes **inner model selection** while keeping each outer test group fixed. Three layouts each use four outer folds. The inner whole-group rule uses three folds. Its file comparator permutes inner fold numbers within each label, preserving class counts in the original panel. Resampling groups can break this count matching. Labels constrain split construction. No outer test features or outcomes enter fitted preprocessing, model selection or cutoff tuning.

For each training subset, class-balanced weights sum to 100. Fit the weighted means, standard deviations and feature ordering again. Four candidates use 14 acoustic features or the seven highest ranked by standardized between-class separation. They are two L2 logistic regressions, a random forest and ExtraTrees. The ensembles use 16 trees each without internal bootstrap. Binary decisions require probability strictly above a cutoff tested in the order 0.50, 0.35, 0.65. Choose the highest pooled inner macro F1, then lowest summed Brier loss, then earlier candidate. Refit on all development calls. [Phase 31](../refits/docs/phase31.md) applies the comparison across seven within-species tasks.

Let $n_i$ be the number of eligible calls of group $i$ and $m_i$ its draw multiplicity, one in the original sample. Each evaluation call receives weight $w_{ij}=m_i/n_i$ for equal group weighting or $w_{ij}=m_i$ for equal call weighting. Training and evaluation weights have different purposes. With true class $a$, predicted class $b$, probabilities $p_{ijc}$ and $C$ labels, define

$$
M_{ab}=\sum_{i,j}w_{ij}\mathbf{1}\{y_{ij}=a,\ \hat y_{ij}=b\},
\qquad
F_{\mathrm{macro}}=\frac{1}{C}\sum_{c=1}^C
\frac{2M_{cc}}{\sum_b M_{cb}+\sum_a M_{ac}}.
$$

Compute F1 from the pooled confusion matrix for each layout. A zero denominator contributes zero in the audit implementation. Compare this with the probability score

$$
B=\frac{\sum_{i,j}w_{ij}\sum_{c=1}^C(p_{ijc}-\mathbf{1}\{y_{ij}=c\})^2}
{\sum_{i,j}w_{ij}}.
$$

Lower loss is better. In binary tasks the per-call loss is $2(p-y)^2$. For the original A30 comparison, average the layout scores and give the seven species equal weight. [Whole-animal minus file selection](../audit/tables/30_performance.csv) changed macro F1 by +0.45 percentage points with equal animal weights and −1.22 points with equal call weights. These answer different sampling questions.

## 5. Probability that the evaluation can run

For $d$ ordered uniform draws with replacement from $N$ groups, let $I(E)$ indicate that no group in set $E$ was drawn. Then $\Pr(I(E)=1)=(N-|E|)^d/N^d$. Copies of a group retain its fold. For a fixed assignment let $D_c$ be the groups supplying class $c$, and $D_{cf}$ those in fold $f$. A class must occur in at least two occupied folds to survive every active validation holdout. If it has carriers in $k_c\ge2$ original folds, its success indicator is

$$
H_c=1-\sum_{f:D_{cf}\ne\varnothing}I(D_c\setminus D_{cf})+(k_c-1)I(D_c).
$$

The last term corrects repeated counting when the class vanishes entirely. Fewer than two original carrier folds makes success impossible. Expand the product over required classes and assignments using $I(A)I(B)=I(A\cup B)$. If the resulting integer coefficients are $a_E$, success probability is $\sum_E a_E(N-|E|)^d/N^d$. For a nested requirement with outer test set $T$ and training carriers $D$, failure has indicator $I(D)-I(D\cup T)$ since an empty outer test needs no fit. [Nested counting code](../refits/src/support.py) handles the shared draws.

[Phase 35](../partitions/docs/phase35.md) optimizes support across admissible three-fold carrier counts, then worst support given one absent group. Within-type exchanges reduce call imbalance heuristically. Conditioning on absence keeps $d=N$ draws from $N-1$ eligible IDs. Deleting one animal once and keeping each survivor once is a different design. [Phase 40](../generalization/docs/multiclass.md) extends the count to multiple labels. The optimized rule’s [98.24% mean single-layout feasibility](../generalization/tables/40h_within.csv) becomes 74.30% when all seven fixed species and all three layouts must work jointly. Multiplying marginal rates for layouts sharing animals would be invalid.

## 6. Uncertainty, selection and retraining

- **Fixed predictions.** Reweight observations by whole group, using the same weights for competing methods. Conditional ranges omit new model fits. The [specification analyses](../advanced/docs/statistics.md) and [audit A28](../audit/docs/curve.md) use simultaneous bands for defined families. No family covers the full exploratory program.
- **Full refits.** Rerun training, selection and evaluation with all calls of a sampled group together. [Phase 38](../generalization/docs/phase38.md) cycles three layouts over 256 draws. Rebuilding the constrained validation design requires at least three distinct providers per class per active development panel. Preserving the original assignments can tolerate single-label validation folds. Rebuilt optimization and GroupKFold worked together in [167 draws](../generalization/tables/38_contrasts.csv). Their paired macro F1 differences had a central 95% range of −4.53 to +5.70 points. Failed comparisons receive no score.
- **Finite-panel coverage.** [Phase 39a](../validation/docs/finite_plan.md) fixes each animal’s held-out Brier difference $d_i$ within a layout. Its known target is $\bar d_N$. Enumerate subsets of $m$ distinct animals without replacement and test whether the interval below contains this target, where $s_m^2$ uses denominator $m-1$.

$$
\bar d_m \ \pm\ t_{0.975,m-1}\sqrt{(1-m/N)s_m^2/m}.
$$

The finite correction applies to the variance of the unfiltered sample mean. The interval itself is approximate. Distinguish hits divided by intervals issued from hits divided by all attempts. In the [horse example](../validation/tables/39a_summary.csv), joint eligibility of both preserved designs yielded 7,275 hits among 8,075 issued intervals and 9,009 attempts. Each rate uses the same 15 animals.

**Retraining after deletion.** [Phase 39b](../validation/docs/jackknife.md) fixes outer layout 0. For each one-deletion parent of size $m=N-1$, let $T_{(-i)}$ denote its child statistic after deleting one more animal. When all required fits succeed, use

$$
V_J=\frac{m-1}{m}\sum_{i=1}^{m}(T_{(-i)}-\bar T_{\mathrm{child}})^2.
$$

The two interval variants centre on the parent statistic and use the same Student multiplier with variance $V_J$ or $(1-m/N)V_J$. The fixed-mean correction has no general guarantee after model reselection. The rebuilt UK Brier difference (Optimized minus GroupKFold) was −0.09794 on all ten goats and [averaged −0.01886 after one deletion](../validation/tables/39b_gap_excerpt.csv). Optimized had lower loss in five of those ten refits, tied in three and had higher loss in two. For this difference, [five of ten corrected intervals](../validation/tables/39b_coverage.csv) contained the full-panel target, compared with ten of ten ordinary intervals. Mean widths were 0.165 and 0.521. The [177 full and reduced panels](../validation/tables/39b_work.csv) reuse ten goats and 15 Przewalski’s horses. They do not measure future-herd coverage.

## 7. Scope and verification

[Phase 41](../validation/docs/prediction.md) tests grouped validation on voice prefixes, longitudinal visits and mission-level counts. It selects regularization by group-mean Brier loss, with a positive decision at 0.5 or higher. This differs from A19 selection. These external tasks provide no goat replication. [Phases 36 and 37](../validation/docs/evidence.md) still require independently reviewed call-free intervals and a suitable independent goat cohort, respectively.

Use the [reproduction guide](reproduction.md) to distinguish checksum verification, numerical recalculation, refitting and reconstruction from provider audio. Report the commit, phase or A-prefixed audit ID, cohort, label definition, held-out unit, comparison direction and successful denominator with any cited estimate. All analyses start from recorded observations. Exact counts, rearrangements and resampling describe specified designs and add no animals.

