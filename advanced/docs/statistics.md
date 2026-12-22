# Phases 26–27 · Robustness and acoustic variation

[Decisions before fitting](core_plan.md) · [Specification code](../src/specifications.py) · [Hierarchical model](../src/hierarchy.py) · [All numerical outputs](../tables/)

## 26 · A fixed set of 192 comparisons

The question is how the macro F1 of a file split compares with that of a split holding out linked sources in Italy or individual animals in the UK. Italy has eight contexts and 4,147 files. The three-context UK analysis uses the same screened 357 calls from 19 animals as the preceding work. The two tasks have different outcomes. They are summarized separately.

Each row of [scores](../tables/spec_scores.csv) uses the same observations in both test protocols. The file split preserves the number of files in every class and fold in the corresponding group split. The full cohorts use the earlier matched assignments. For a filtered cohort we restrict the original group folds and permute fold indices within each class with seed 17644. The UK uses the original caller folds, so file folds have uneven sizes, by design. A file-level fold can include familiar callers or shared audio. A group fold keeps each recorded unit intact. These comparisons do not distinguish the reasons for a score change.

### What varied

- **Window.** Use the full file or its highest-energy 350 ms from [the measurement study](../../docs/MEASUREMENTS.md). No padding or augmentation.
- **Eight feature and screening choices per window.** On all files compare the standard 14 features with the six mean cepstral coefficients alone. On rows with both pitch measurements, compare the standard features without explicit pitch, with NSDF pitch and with Praat pitch. Repeat these three choices on rows with the original strict pitch agreement flag. This leaves 1,173 full and 1,369 short-window Italian observations under strict filtering. UK counts are 189 and 188. Filtering changes the eligible population.
- **Three models.** Logistic regression with L2 penalty and C = 1, random forest and ExtraTrees. Both ensembles use 48 trees, minimum leaf size two, and seed 42. Training classes are balanced within a fold. The logistic scaler fits only training rows. It uses class weights for the UK to reproduce the earlier primary analysis. Italian standardization is unweighted.
- **Two scoring rules.** Pooled macro F1 gives each call unit weight or divides its weight by that group's number of eligible calls. The class-specific F1 scores then receive equal weight. This is a weighted confusion matrix, distinct from averaging one F1 per animal.

There are 48 paired fits and 96 score differences in each archive. Each fit produces a prediction for every eligible call in both protocols. The [Italian](../tables/spec_IT_predictions.csv.gz) and [UK](../tables/spec_UK_predictions.csv.gz) prediction files use the zero-based order in the original calls table after the published containment exclusions. The columns file_fold and held_fold allow exact recovery of the assignments. Classes use alphabetic order in the corresponding archive.

![Specification curves](../figures/16_specification_curve.png)

| Archive and scoring unit | Median gap, points | Range | Positive | Simultaneous lower end above zero |
| --- | ---: | ---: | ---: | ---: |
| Italy, file | 6.72 | 0.61 to 9.61 | 48/48 | 38/48 |
| Italy, linked group | 2.23 | −0.53 to 5.41 | 46/48 | 9/48 |
| UK, file | 14.10 | 3.19 to 21.98 | 48/48 | 19/48 |
| UK, goat | 7.67 | −3.73 to 25.61 | 44/48 | 0/48 |

### How the simultaneous bands work

For every specification, form one confusion matrix per group and protocol. For each of 4,000 draws give each group a positive exponential weight with mean one. Apply the same group weights to both protocols and all specifications within that archive. The only quantities varied are weights on observed predictions. For each draw find the largest absolute difference between the reweighted and original gap, standardized by each specification's resampling SD. The 95th percentile of those maxima is the common multiplier for that archive. The multiplier was 3.53 for Italy and 3.85 for the UK.

These approximate bands condition on the original fitted predictions, split construction, and menu of choices. They treat groups as exchangeable sampling units, a fragile assumption with ordered sources and only 19 UK goats. Model-fitting variability can be material. For example, the full-panel UK logistic file-weighted gap is 9.70 points. The conditional simultaneous band is 1.11 to 18.30, whereas the [Phase 18 full refits](../../followup/docs/uncertainty.md) span −1.79 to 23.10 in the middle 95% of draws. In Italy the corresponding 2.66-point gap had refit and basic bootstrap intervals that disagreed about the sign. The counts above are descriptive stability checks. They cannot be interpreted as independent tests or a number of replications.

The [choice summaries](../tables/spec_summary.csv) are marginal summaries of a fixed menu, not causal effects. A change of filter also changes sample size. Only directly comparable configurations are combined. Two [YAMNet seeds](../tables/spec_yamnet.csv) use saved file and held-group predictions with their original, unmatched splits. The [three overlap thresholds](../tables/spec_removal.csv) use the earlier targeted versus class-matched removal experiment on 837 fixed Italian test clips. All nine direct-removal conditional intervals include zero. These results are kept separate from the 192 comparisons.

## 27 · A Gaussian model for within- and between-animal change

This analysis uses the seven-species collection. Its 167 reported species-specific IDs form 271 observed animal-by-label cells. There are 104 paired animals and 63 with just one label. Each cell contributes its mean across actual calls. We take log base two of active duration and spectral centroid before averaging. Amplitude interquartile range remains in decibels and entropy in the original units. The [cell table](../tables/hierarchy_cells.csv) therefore contains log values in the first two measurement columns. Each cell has equal likelihood weight even when its call count differs. This prevents prolific animals from dominating and imposes a simplifying common residual variance. The stricter cohort tests sensitivity to sparse cells.

### Model

For each measurement, standardize the cell means on the training set. Let $v$ be −0.5 for a negative label and +0.5 for a positive label. Let $b_i$ be the mean of the observed label codes for animal $i$, counting distinct cells equally. Fit

$$
y_{isv}=a+u_s+c_i+\beta_B b_i+(\beta_W+w_s)(v-b_i)+e_{isv}.
$$

Here $u_s$ and $w_s$ are the species intercept and slope, and $c_i$ is the animal intercept within species. All three are independent mean-zero normals with separate scales. The residuals are independent normals conditional on the effects. The fixed intercept and two coefficients have independent normal priors with SD 2. The residual SD has a unit half-normal prior. The three random effect SDs have half-normal priors with scale 0.5, varied together to 0.25 and 1. Single-label animals have zero within-animal covariate. They inform the between-animal contrast and shared variance parameters. The between coefficient compares animals represented under only one label and may reflect which calls were available. It cannot be interpreted as a biological difference in baseline emotion.

For paired animals, the cell midpoint and the positive-minus-negative difference are conditionally independent under this model. The midpoint has residual variance half that of one cell. The difference cancels the shared intercept and has twice the single-cell residual variance. Integrate the Gaussian effects analytically, then integrate SDs numerically with positive quadrature weights. Conditional on the residual SD, the midpoint and difference calculations factor. This permits separate three-dimensional and two-dimensional integration. The standard grid has 62 residual points on a log scale from 0.035 to 3 and 36 points per random effect SD on a quadratic scale extending to the larger of 2.8 or five prior scales. Include the variable-change Jacobians. The fine grid uses 98 and 64 points respectively. The grids are finite numerical approximations.

The program checks the conditional posterior coefficients and variances against direct inversion of the full 271-cell covariance at two grid coordinates per outcome. The maximum absolute change in the fitted mean or 95% interval endpoints between base and fine grids was under 0.00003 cell SD. It also checks mass at the outer integration boundaries. No simulated calls, observations or inferred labels enter the likelihood.

### Estimates and checks

| Positive minus negative | Model mean | 95% credible interval | Species intercept share | Animal intercept share |
| --- | ---: | ---: | ---: | ---: |
| Log2 active duration | −0.343 | −0.666 to −0.018 | 81.6% | 9.1% |
| Log2 centroid | −0.121 | −0.443 to 0.190 | 76.8% | 9.2% |
| Amplitude IQR, dB | 0.066 | −0.380 to 0.516 | 23.2% | 18.6% |
| Spectral entropy | −0.0127 | −0.0497 to 0.0220 | 32.5% | 19.7% |

The shares are posterior means of component variance divided by total variance at zero within-animal covariate, excluding the varying slope. They are cell-level variance shares. The duration shift converts to a geometric ratio of 0.788, with limits 0.630 to 0.987. Under the wider prior the log interval reaches +0.018. Removing goat 99030 leaves a mean log difference of −0.343. Requiring three calls in each cell leaves 71 animals and a mean difference of −0.410. The 95% intervals are outcome-specific. The four exploratory endpoints were not selected as independent discoveries.

![Species-level duration estimates](../figures/20_duration.png)

The [species estimates](../tables/hierarchy_species.csv) vary from a duration ratio of about 0.55 in wild boar to 0.99 in goats. Each [held-species prediction](../tables/hierarchy_held.csv) repeats scaling and estimation on six species. It predicts the mean within-animal difference of the held species, accounting for its number of paired animals. Prediction error improved slightly over a zero change for duration only. The model assumes exchangeable species, without phylogenetic or recording-site adjustment. Seven dependent fits provide limited calibration evidence.

Two [UK pitch trackers](../tables/hierarchy_pitch.csv) were checked on common eligible calls with a two-sided exact sign test on animal-mean semitone differences, first with both trackers and then with strict agreement. All four Holm-adjusted p values were 1. These analyses compare food anticipation with the combined negative label in 12 animals. The original seven-species feature panel does not contain pitch. No cross-species pitch estimate is inferred.

[Complete posterior summaries](../tables/hierarchy_posterior.csv) · [Prediction errors](../tables/hierarchy_prediction.csv) · [Model code](../src/hierarchy.py)
