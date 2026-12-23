# Phase 41 · Prediction after optimizing the validation folds

[Analysis plan](predict_plan.md) · [Source data and design definitions](external.md) · [Fitting code](../src/predict.mjs) · [Scores by rule](../tables/41p_summary.csv) · [Paired differences](../tables/41p_paired.csv)

## Main finding

The layout that best protected training against losing a class did not consistently improve predictions on withheld groups. On voice data both exact strategies chose the same regularization in all 12 outer tests. On the seizure panel they differed in seven tests and optimization increased mean loss. On the O-ring panel they differed in only one test and optimization decreased mean loss by 0.000027. None of the three comparisons can establish a general predictive benefit.

![Change in structural support and change in loss](../figures/41_tradeoff.svg)

| Panel | Change in support, percentage points | Mean loss difference | Better / tie / worse layouts | Change in macro F1, points |
|---|---:|---:|---:|---:|
| Voice prefixes | 0.00000 | 0.000000 | 0 / 3 / 0 | 0.000 |
| Seizure visits | +0.00422 | +0.001361 | 1 / 0 / 2 | −0.039 |
| O-ring missions | +0.61829 | −0.000027 | 1 / 2 / 0 | 0.000 |

Support is the exact full-panel probability that all complementary training folds contain both labels after resampling whole groups. Each support change uses a uniform distribution over equally good layouts for the corresponding objective. Predictive differences are OptimizedExact minus BalanceExact after tuning separately in each outer development set. These two quantities have different denominators. The comparison is descriptive and cannot estimate a causal effect of support on loss.

## All six rules

Mean held-out summed Brier loss gives one vote to each group, with lower values preferred. The reference predicts training prevalence from observed counts. Fixed logistic uses C = 1 without tuning. Greedy load balances the total observed count, placing the largest remaining group in the lightest fold. Its tie handling is documented in the code and can differ from library versions of GroupKFold.

| Rule | Voice prefixes | Seizure visits | O-ring missions |
|---|---:|---:|---:|
| OptimizedExact | 0.306022 | 0.182656 | 0.139576 |
| BalanceExact | 0.306022 | 0.181294 | 0.139603 |
| Greedy load | **0.297996** | 0.181201 | 0.141248 |
| Shuffled | 0.301913 | 0.179543 | 0.139512 |
| Fixed logistic | 0.364719 | 0.179718 | **0.136351** |
| Training prevalence | 0.402958 | **0.178859** | 0.154420 |

![Mean held-out loss by rule and panel](../figures/41_prediction.svg)

The best observed rule differed by panel. The displayed minima are descriptive and selected after inspecting these same data. All O-ring methods had the same macro F1 of 0.479245, equal to the prevalence reference. A probability change need not move a decision across the 0.5 threshold. The UCI catalogue and observed speaker-prefix counts disagree, so speaker independence remains uncertain. Absolute loss values across these three endpoints are not comparable measures of task difficulty.

## Protocol and diagnostics

For each of three layouts per panel, each group appeared once in an outer test and was excluded from every corresponding training and tuning operation. Outer assignment uses label counts to require both classes in each test and at least three providers per class in development. One of nine outer layout draws required a second permutation, O-ring layout 1. This conditioning limits the scope of the reported scores. The seeded order gives reproducible assignments. No repeated layout is treated as a new population.

Inner three-fold selection minimizes mean group loss over four C values. Each exact optimizer enumerates all counts by group profile in its current development set. Ties are resolved in enumeration order, using a shared permutation within profiles for the two exact approaches. This choice is one reproducible implementation. It does not average every possible predictive tie break. A shuffled rule takes the first feasible permutation. The simple load rule places no restriction on mixed validation labels. Every required training fold was checked.

For each row with n observations and y positive outcomes, the logit model minimizes the sum of n log(1 + exp(η)) − yη plus the squared slope length divided by 2C. The intercept is unrestricted. Means and standard deviations are fitted on training folds using row counts. The O-ring calculation takes original paired counts directly, with one predictor value per mission. The other panels use one observation per source row. A held-out row contributes 2[(n−y)p² + y(1−p)²] to its group's loss total. Divide by group count before averaging groups. Macro F1 uses the group-normalized confusion counts summed across all tests, with a positive decision at probability 0.5.

All [216 outer fold records](../tables/41p_folds.csv) were evaluable, spanning six rules, four tests, three layouts and three panels. [54 layout scores](../tables/41p_layouts.csv) retain each complete set of predictions in aggregate. We publish group counts and aggregate scores without person-level predictions or raw clinical measurements.

## Numerical checks and interpretation

Identical training sets share a cached fit within a given outer test. There were 1,589 distinct penalized fits in this run after caching. The largest final absolute gradient component was 9.59 × 10⁻⁸ or smaller. We repeated them with [pivoted elimination](../tests/solver.mjs) replacing Cholesky factorization and a 10⁻⁸ gradient tolerance. Maximum differences were below 5.74 × 10⁻⁹ across the fold table and 4.95 × 10⁻¹⁰ across the summary table. This verifies the numerical solution under the specified design. It does not address the data's representativeness.

None of the panels measures goat isolation. They test a statistical method under different patterns of class concentration. They offer no evidence about clinical use, treatment, engineering safety or a new goat population.
