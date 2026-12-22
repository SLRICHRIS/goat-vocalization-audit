# Phase 18 · How much uncertainty remains after retraining?

The following analyses address three distinct questions. They use measurements and out-of-fold predictions from the two goat archives and the OpenFARM extension. The seven-species analysis includes the UK goats again. All differences and interval endpoints below are **macro F1 percentage points**. All choices in this phase were made after the original scores were available.

## 1. Resample whole recording groups or goats and fit the models again

We compared random file assignment and a class-count-matched file assignment with the stricter protocol in each archive. A positive gap means the file split had a higher score. The matched protocol preserves each strict fold's label counts in the original data. The random UK comparison also changes the training fraction because its five folds are compared with 19 leave-one-goat-out folds.

| Task | File split | Observed | Frozen 95% range | Refit 95% range | Basic refit interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Italy, eight contexts | Random | +2.65 | [1.56, 3.77] | [2.41, 6.66] | [−1.36, 2.89] |
| Italy, eight contexts | Matched | +2.66 | [1.63, 3.62] | [2.50, 6.66] | [−1.33, 2.83] |
| UK, three contexts | Random | +14.59 | [7.88, 17.76] | [6.49, 27.52] | [1.66, 22.69] |
| UK, three contexts | Matched | +9.70 | [0.27, 12.34] | [−1.79, 23.10] | [−3.69, 21.20] |
| UK, two contexts | Random | +8.60 | [0.00, 12.52] | [1.00, 31.63] | [−14.43, 16.19] |
| UK, two contexts | Matched | +4.99 | [−6.87, 8.06] | [−18.06, 24.40] | [−14.42, 28.04] |

**Both UK matched refit ranges span zero.** The original UK three-context random gap remains positive under both interval conventions. The Italian matched refit distribution centres substantially higher than the observed gap, with a mean of 4.31 points against an observed 2.66. As a result, its percentile and basic intervals disagree about the sign. Changes in the number of distinct training groups and their relative weights can shift how much the classifier benefits from familiar sources. Treat the ranges as sensitivity results. A claim that every observed positive gap reliably generalises would go beyond this evidence.

All 1,000 draws were usable for Italy and for the UK three-context task. In the UK two-context task, 31 draws left no isolation calls in the training portion of matched fold 10. These draws were excluded from **all** comparisons for this task to maintain pairing, leaving 969. This conditions the UK two-context results on the ability to fit all three protocols. All 31 failures occurred when goat 99030 was absent.

![Comparison of refitted and frozen prediction intervals](../figures/16_uncertainty_refits.png)

**What was repeated.** Each of 1,000 bootstrap draws per task samples 849 linked source groups in Italy or 19 goats in the UK, with replacement. We represent this operation by integer weights on the existing recordings. Every recording retains its original fold, including all its copies. The strict protocols keep every linked Italian source group or every UK caller together. The two file protocols deliberately allow groups to span folds. Each draw uses the same weights across protocols and the same UK goat multiplicities for both UK tasks. Fold class counts can differ after resampling.

For each draw we calculate two sets of scores on exactly the same resampled calls.

- **Frozen** uses the original held-out predictions and changes only scoring weights.
- **Refit** estimates feature means and standard deviations, balances training classes and fits logistic regression at C = 1 inside each training fold again. As in the earlier experiments, Italy uses an ordinary training scaler and the UK uses a class-weighted scaler. Integer multiplicities enter all relevant training and scoring steps. Calls from a cluster drawn zero times are absent.

The metric pools out-of-fold predictions before computing the average F1 over classes. A replicate is ineligible if any evaluated fold lacks a training class. The table records all exclusions. The original unit weights give identical predictions to the published logistic predictions across all nine task and protocol combinations.

**How to interpret the intervals.** We report central percentile ranges across refits and supply basic bootstrap intervals, which reflect the percentiles around the observed gap, in the [interval table](../tables/uncertainty_intervals.csv). The four columns with `mc` in their names give 95% binomial order-statistic bounds for the numerical uncertainty of each endpoint from the finite number of eligible draws. They do not measure sampling uncertainty of the scientific effect. These are exploratory, pointwise ranges. Full retraining here covers the fixed acoustic panel and the logistic classifiers. The original feature extraction, fold construction, classifier choice and tuning decisions are held fixed. The intervals exclude new farm and acquisition effects. In Italy a filename group is an imperfect proxy for recording provenance. In the UK, results can be skewed by unequal numbers of calls per goat. The fraction of draws above zero is a descriptive frequency.

### Influence of one individual

Goat 99030 contributed 217 of 357 screened calls and 163 of 264 calls for the two-context task. In the earlier [one-goat omission experiment](../../extension/tables/callers_influence.csv), removing that goat and refitting reduced caller-holdout macro F1 from 49.45% to 41.79% for three contexts and from 66.96% to 54.09% for two. Here we examine the file-minus-caller difference across the resamples.

For the two-context matched comparison, the median refit gap was −1.65 points when this goat was absent (339 eligible draws), +10.87 when drawn once (376 draws) and +12.22 when drawn twice or more (254 draws). For three contexts the medians were +11.06, +13.13 and +13.96. The shifts reflect changes throughout the sample as a whole, so these comparisons cannot identify the causal contribution of one goat.

![UK refitted gap distributions by number of draws of the dominant goat](../figures/17_uncertainty_influence.png)

[All bootstrap scores](../tables/uncertainty_draws.csv) · [Intervals](../tables/uncertainty_intervals.csv) · [UK sensitivity](../tables/uncertainty_dominance.csv)

## 2. How small might the direct overlap effect be?

In Phase 7 we deleted the 177 training recordings that shared at least 250 milliseconds of identical audio with the fixed Italian test set, leaving 3,133 training recordings. Each comparator deleted the same number per class from recordings without a direct match. The contrast below is the mean class-matched comparator score minus the score after targeted removal, on the same 837 test cases.

| Model | Gap | Unadjusted 90% interval | Adjusted p at ±1 | At ±2 | At ±3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic | −0.01 | −0.75 to +0.73 | 0.096 | <0.001 | <0.001 |
| Random forest | +0.86 | −1.52 to +3.24 | 0.923 | 0.856 | 0.415 |
| XGBoost | +1.37 | −0.56 to +3.31 | 0.923 | 0.889 | 0.415 |

Only logistic regression supports equivalence within ±2 and ±3 points after correction. The evidence remains inconclusive at ±1 point for every classifier. The margins were chosen for sensitivity analysis. They have no independently established biological or operational meaning.

![Direct removal contrast and equivalence tests](../figures/18_uncertainty_equivalence.png)

**Method.** The paired leave-one-group-out jackknife over 509 test groups estimates scoring uncertainty for the mean contrast. We also include the standard deviation over independent control draws divided by the square root of their count, using 20 logistic fits and five fits per tree method. We combine variances additively and use approximate Welch–Satterthwaite degrees of freedom. This approximation can double count some control-by-test interaction. It conditions on the original training set and fitted targeted-removal model. It does not refit an entire train/test experiment. For each margin we take the larger of the two one-sided test p-values for the null that the effect lies outside or on that margin. Holm correction covers all nine model and margin combinations in this family.

The sensitivity column in the [equivalence table](../tables/uncertainty_equivalence.csv) uses a zero true gap, the observed standard error and a normal approximation to the probability of fitting an unadjusted 90% interval inside the margin. At 80% probability the required margins are approximately 1.31, 4.21 and 3.44 points for logistic, random forest and XGBoost. This calculation describes precision at the present standard errors. It provides no prospective power guarantee.

## 3. Does the result extend to another species?

For each of the seven species, we average five paired file-minus-animal gaps, keeping the two algorithms separate. Each individual is omitted from scoring once across all five repetitions to estimate its influence and the conditional jackknife standard error. The five repetitions contribute **one estimate per species**. Reweighting the same predictions to give every animal identical total weight reduces the goat ExtraTrees gap from 14.87 to 2.87 points.

![Single animal omission ranges for the seven species](../figures/19_uncertainty_species.png)

### Hierarchical estimates

| Weight in scoring | Model | Posterior mean and central 95% interval | Central 95% interval for another exchangeable species |
| --- | --- | ---: | ---: |
| Equal per call | ExtraTrees | 4.13 [1.59, 7.22] | [−1.76, 10.73] |
| Equal per call | Logistic | 2.65 [−0.74, 6.20] | [−6.25, 11.73] |
| Equal per animal | ExtraTrees | 3.14 [1.27, 5.12] | [−1.21, 7.64] |
| Equal per animal | Logistic | 2.63 [0.58, 4.78] | [−2.36, 7.74] |

The arithmetic mean over the seven observed species from the earlier analysis remains 6.28 points for ExtraTrees with call weighting. The 4.13-point result estimates a different quantity. The model gives less influence to species with imprecise estimates and incorporates the prior on the population mean. All four baseline predictive intervals span zero. This model cannot establish a positive effect for a new species.

![Sensitivity to assumptions in the hierarchical model](../figures/20_uncertainty_hierarchy.png)

**Model.** Let each species gap follow an independent normal distribution with mean μ and variance equal to its squared conditional jackknife standard error plus τ². In point units, μ has a zero-centred normal prior with standard deviation 10 and τ a half-normal prior with scale 5. We integrate μ analytically conditional on τ, then use deterministic midpoint quadrature over τ from 0 to 80 with a 0.01-point step. Halving the step changes the reported baseline summaries by less than 0.001. The posterior predictive distribution adds τ² to the conditional variance of μ and concerns a latent species gap. It excludes the observation error from a hypothetical new recording sample.

Sensitivity analyses vary the scale for τ to 2 and 10, double the prior standard deviation for μ, double the within-species standard errors and omit each species in turn. Omitting one species at a time moves the call-weighted ExtraTrees posterior mean between 3.72 and 4.89 points. Omitting goats yields 4.01 points [1.40, 7.04]. Doubling the standard errors puts the lower endpoint for the ExtraTrees mean near zero, at 0.12 points. For call-weighted logistic regression the interval for the mean changes sign at its lower end under a narrower prior on τ. Species share ancestry and recording protocols. Seven species from one prepared archive cannot verify exchangeability or independent external performance. This synthesis is conditional on the previously fitted species predictions.

[Conditional species estimates](../tables/uncertainty_species.csv) · [Posterior estimates and sensitivity](../tables/uncertainty_hierarchy.csv)

## Reproduction

Run from the repository root in the environment specified by [the extension requirements](../../extension/requirements.txt). These commands use published tables. Source recordings are unnecessary for these calculations.

```bash
python followup/src/uncertainty.py --check
python followup/src/uncertainty.py --reuse-draws
python followup/src/uncertainty.py --jobs 3
```

The first command checks all archived frozen scores, repeats the original fit and two selected refits per task, reconstructs the summary tables and verifies the equivalence and hierarchical calculations. The second regenerates tables and figures using the archived bootstrap draws. The final command repeats every bootstrap refit and all subsequent checks. Draw zero holds the observed scores. The seed is 82463 combined with an archive indicator and draw number. The two UK tasks share the same goat order.

[Analysis code](../src/uncertainty.py) · [Source protocols](../../extension/docs/methods.md) · [Comparators](../../extension/tables/italy_removal_summary.csv)
