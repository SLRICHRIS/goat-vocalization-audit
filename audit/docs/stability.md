# What changes when a goat is missing?

[Analysis plan](../PLAN.md) · [Reproducible code](../src/stability.py) · [Original UK experiment](../../followup/docs/individual.md)

**The influence of goat 99030 depends on training weights, the choice of model and the performance measure.** Holding the evaluation animals fixed, the logistic model lost 14.20 balanced accuracy points when 99030 was excluded. Matching the total training weights within each paired comparison reduced this to 8.33 or 11.42 points. In the tree model with equal weight per recording, removing this animal improved accuracy at a threshold of 0.5 while worsening the ranking of calls. The direction of an effect on one measure need not carry over to another.

This retrospective study uses archived measurements. The one-goat logistic result and two weighting checks were known before this series. The other analyses examine sensitivity to analytical choices on the same recordings. The project has no independent held-out cohort for confirmation.

## A22. Compare training on the same nine evaluation animals

The [UK archive](../../results/UK_calls.csv) contains 361 recordings. Removing all four files from two [near-contained pairs](../../results/UK_near_duplicates.csv) left 357. Of these, 264 have short isolation or food frustration labels. Ten goats contributed both labels, accounting for 232 recordings. Of those, 166 were isolation calls and 66 were frustration calls. Goat 99030 contributed 146 and 17, respectively. Only three of the ten animals had three or more calls per label.

For each of ten candidate exclusions, set aside that goat for the comparison. For each of the other nine goats, fit a model with all available training goats except the one being tested. Fit the comparison model after also removing the candidate goat. Neither model ever trains on the test goat. The two models are evaluated on the **same test calls**. Changing membership in the training set also changes the number of calls, which is why these effects describe sensitivity of a fitted pipeline. The same-weight comparisons alone cannot isolate the biological information carried by an animal.

Each test goat gets one vote. Balanced accuracy averages the two context recalls. A probability strictly above 0.5 predicts isolation. AUC compares every isolation call against each frustration call from that goat, awarding ties half credit. The Brier loss averages squared probability error within each label and then takes the mean across labels. All three quantities are averaged across goats. The reported loss is the reduction in balanced accuracy or AUC, or the increase in Brier loss, after omission. Positive values mean that the refitted model performed worse.

### Models and training weight

We used the original 14 acoustic measures including active duration, amplitude variation and change, zero crossings, spectral summaries and six cepstral coefficients. A weighted mean and standard deviation were fitted on each training set. In the balanced specification each goat and context cell receives the same total weight, using inverse call counts within cells. In the equal-call sensitivity every recording receives the same weight. The scoring procedure always gives equal weight to animals and contexts.

The L2 logistic model uses the LBFGS solver, a tolerance of 0.0000001 and up to 500 iterations. With total sample weight $S$ and inverse penalty parameter $C$, the penalty relative to average weighted loss is $\|\beta\|^2/(2SC)$ in [scikit-learn 1.8](https://scikit-learn.org/1.8/modules/linear_model.html#binary-case). The original procedure lets $S$ equal each training set's call count. Omitting a goat therefore changes effective regularisation even when $C$ is fixed. We repeated the contrast with $S$ matched to each fold's larger or smaller call count, then set $S=100$ for every fold and swept $C$. These choices are sensitivity checks. We did not select a penalty based on the measured losses. The tree comparison uses 120 extremely randomized trees with a minimum leaf of two, default square-root feature sampling and seed 42.

### Sensitivity to removing goat 99030

| Model and weighting | With 99030 in training | Excluding 99030 | Accuracy loss in points | AUC loss in points | Brier increase |
|---|---:|---:|---:|---:|---:|
| Logistic, original | 73.43% | 59.23% | 14.20 | 7.87 | 0.0439 |
| Logistic, larger matched total | 73.43% | 65.09% | 8.33 | 5.86 | 0.0490 |
| Logistic, smaller matched total | 70.65% | 59.23% | 11.42 | 5.56 | 0.0373 |
| Logistic, fixed total, C = 0.1 | 64.63% | 57.69% | 6.94 | 6.60 | 0.0159 |
| Logistic, fixed total, C = 1 | 70.65% | 59.69% | 10.96 | 7.41 | 0.0421 |
| Logistic, fixed total, C = 10 | 74.27% | 65.56% | 8.72 | 3.09 | 0.0550 |
| Logistic, equal calls, C = 1 | 62.25% | 56.79% | 5.46 | 2.38 | 0.0181 |
| ExtraTrees, balanced | 66.48% | 54.75% | 11.73 | 21.02 | 0.0465 |
| ExtraTrees, equal calls | 55.31% | 66.67% | −11.36 | 16.20 | −0.0022 |

The earlier ten-goat accuracy of 73.45% includes 99030 as a test goat. The 73.43% here averages the other nine only. Under the three original or matched-total logistic comparisons, excluding 99030 led to the largest loss among the ten exclusions. Different training choices shifted the largest loss to other goats. One cannot generalise a fixed magnitude of influence to other recording protocols.

[All 90 comparisons](../tables/22_influence.csv) · [810 paired test folds and training weights](../tables/22_folds.csv)

## A23. How many exclusions can change the conclusion?

We evaluated all 637 distinct omissions of one to five goats, plus the full ten-goat reference. For every retained cohort we fit logistic regression on the remaining training goats for each held-out member. Balanced weights sum to 100 and $C=1$ throughout. The code reuses a fitted result only when the training members and model settings are identical. Each cohort also has a scoring-only comparator that averages the original ten-goat pipeline's predictions over the same test goats at this fixed penalty. This controls for which animals are scored when attributing a difference to refitting.

| Excluded goats | Cohorts | Minimum balanced accuracy | Median | Maximum | At or below 50% |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 70.91% | 70.91% | 70.91% | 0 |
| 1 | 10 | 59.69% | 68.68% | 76.17% | 0 |
| 2 | 45 | 55.21% | 66.48% | 80.18% | 0 |
| 3 | 120 | 49.21% | 67.22% | 82.93% | 1 |
| 4 | 210 | 42.13% | 64.87% | 85.04% | 9 |
| 5 | 252 | 37.22% | 63.05% | 88.00% | 21 |

The first cohort below 50% omitted goats 99010, 99017 and 99030. All 31 cohorts at or below 50% excluded 99030. The two most extreme five-goat scores also both excluded it. The lowest included 36 recordings and the highest just 28. This is consistent with substantial instability across combinations of animals. It does not establish a required sample size. A 50% balanced accuracy is a descriptive reference, and crossing it carries no significance test. The configurations reuse the same ten goats and their training sets overlap extensively. The frequencies and quartiles describe the finite list of subsets and cannot estimate probabilities for a new herd.

[Every subset](../tables/23_subsets.csv) · [3,820 held-out goat scores](../tables/23_tests.csv) · [Ranges with and without 99030](../tables/23_ranges.csv)

## A25. Separate the animal's baseline from the change within it

### Data and interpretation

We used positive, finite active durations and spectral centroids measured from real calls. Each task includes only animals with both labels. We used short isolation relative to food frustration for the ten UK goats. For each of seven species, we used the [screened OpenFARM features](../../extension/tables/species_features.csv) and compared positive to negative experimental valence. That comparison includes 104 animals contributing 2,147 calls. The UK goats recur in this second task under a different label definition. The two tasks supply dependent evidence. The same session or recording conditions may influence many calls. Location, elicitation procedure and state are not separable in these data.

A pooled ratio divides the geometric means across calls. An equal-animal ratio takes the geometric mean of the ratios within each animal. Ratios above one denote longer active duration or a higher spectral centroid in isolation or in the positive context, respectively. The mixed model estimates a third quantity, a typical multiplicative contrast under the model's variance and sampling assumptions.

| Task | Animals | Calls | Duration, equal animals | Duration, mixed model | Centroid, equal animals | Centroid, mixed model |
|---|---:|---:|---:|---:|---:|---:|
| UK isolation vs frustration | 10 | 232 | 0.977 | 0.986 | 0.860 | 0.837 |
| Cattle | 18 | 593 | 0.987 | 0.919 | 1.071 | 0.963 |
| Goat valence | 13 | 341 | 1.002 | 0.963 | 0.999 | 0.943 |
| Domestic horse | 12 | 195 | 0.838 | 0.846 | 0.971 | 0.939 |
| Pig | 26 | 516 | 0.593 | 0.594 | 1.120 | 1.121 |
| Przewalski’s horse | 4 | 32 | 0.770 | 0.687 | 0.637 | 0.684 |
| Sheep | 19 | 281 | 0.923 | 0.924 | 1.122 | 1.128 |
| Wild boar | 12 | 189 | 0.532 | 0.528 | 0.603 | 0.605 |

For UK isolation, pooling recordings gives a duration ratio of 1.086, while weighting goats equally gives 0.977. Only four of ten goats had higher mean log duration in isolation. Spectral centroid increased in two of ten goats. Both Holm-adjusted p values equal 1. The results do not establish either a common effect or equivalence. Among the seven species only pig duration (25 of 26 decreases, adjusted p = 0.0000129) and wild boar duration and centroid (12 of 12 decreases each, adjusted p = 0.00732 for each) pass 0.05. These are associations with the specific experimental labels. Testing an emotional mechanism would require a different design.

### Model and numerical checks

For each task and feature separately we fit the following Gaussian random-effects model to the log measurement of call $j$ from animal $i$.

$$
\log Y_{ij} = \beta_0 + \beta_1 x_{ij} + b_{0i} + b_{1i}x_{ij} + \epsilon_{ij}.
$$

The context code is −0.5 or +0.5. Its unit change makes $\exp(\beta_1)$ a ratio. The animal intercept captures variation in the midpoint of the two context means, the random slope captures variation in their difference, and the residual captures remaining variation within a cell. We assume independent animals and conditionally independent residuals of equal variance. These assumptions can be optimistic when shared sessions, procedures and recording equipment are unobserved. Informative recording counts can also shift the resulting contrast.

We estimated variance components using restricted maximum likelihood. For each animal, the two log means have covariance $ZGZ^T+\sigma^2\operatorname{diag}(1/n_{i0},1/n_{i1})$, where the rows of $Z$ are the two intercept and context designs. The residual term also includes the sum of squared deviations within each cell. This reduction retains the Gaussian likelihood up to parameter-independent constants. The independent verification reconstructs the full observation-level covariance, generalized least squares estimates and likelihood for every fitted model. The model table includes standard errors conditional on the estimated variance components. They omit uncertainty in the variance estimates and any dependence between animals, so we do not use them for hypothesis tests.

Our main specification fixes the intercept-slope covariance to zero. The second specification estimates their correlation. For a third, stricter check we require three recordings per cell and at least five eligible animals. The UK isolation sample and Przewalski’s horse sample have only three and two such animals, respectively. Their stricter mixed fits are omitted. Unweighted summaries remain available. Three starting values were tried for each model. We retained the converged fit with the smallest objective and report the spread among starts. Several solutions are close to a variance or correlation boundary. Using a standard deviation below 0.00001 or absolute correlation above 0.999 as a diagnostic, five of 16 main fits and seven of 16 correlated fits are on the boundary. The slope standard deviation estimated for both UK features is zero in the main model. The small cohort provides little information about variation in slopes. A fitted zero does not prove a shared response.

The exact sign tests compare observed within-animal mean log changes against equal probabilities of either direction, excluding ties. Each test counts animals, with no extra weight for more recordings. We apply Holm's adjustment across the 16 two-sided tests. The null assumes independent fair directions within each test. Relatedness, common procedures or unequal noise distributions can undermine that interpretation. The correction covers these 16 tests only. Other analyses in this project remain exploratory.

[Contrasts and exact tests](../tables/25_contrasts.csv) · [All 44 fits and diagnostics](../tables/25_models.csv) · [Observed and partially pooled animal changes](../tables/25_animals.csv)

### Reproduce

From the repository root, run the first command to verify the archived results. The second recomputes all eight tables and repeats the checks. No new recordings, simulated observations, synthetic calls, label assignments or imputed measurements are needed.

```bash
python audit/src/stability.py --check
python audit/src/stability.py
```
