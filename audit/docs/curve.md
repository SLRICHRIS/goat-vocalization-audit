# A28. Does the file-split advantage survive pitch and quality choices?

[Study plan](../PLAN.md) · [Full specification curve](../tables/28_curve.csv) · [Support and family bands](../tables/28_support.csv) · [Fold audit](../tables/28_folds.csv) · [Code](../src/curve.py)

**The file-split advantage persisted more often for the Italian calls than the UK goats once uncertainty and unequal representation were considered.** In the UK cohort with both pitch estimates, all 24 macro F1 gaps were positive. Only two of their simultaneous lower limits exceeded zero, both with file weighting. Among the 12 equal-goat comparisons, none of the simultaneous lower limits for either metric exceeded zero.

| Task and filter | Calls | Groups | Macro F1 gap range, points | Median gap, points | Positive F1 gaps | F1 lower limits above zero | Brier lower limits above zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| Italy, both estimates | 4,047 | 840 | −0.49 to +8.59 | +2.48 | 22/24 | 12/24 | 23/24 |
| Italy, strict agreement | 1,173 | 464 | −1.94 to +6.41 | +1.97 | 21/24 | 3/24 | 17/24 |
| UK, both estimates | 226 | 10 | +4.39 to +20.67 | +14.41 | 24/24 | 2/24 | 6/24 |
| UK, strict agreement | 91 | 5 | −5.70 to +25.01 | +11.89 | 20/24 | 8/24 | 0/24 |

All ranges in this table span observed analytic choices. The intervals on individual specifications appear in the full curve. The strict UK filter left 109 eligible calls before checking both contexts, then only five paired goats and 91 calls. Goat 99030 contributed 70 of these 91. In that small subset, eight positive F1 lower limits coexisted with no positive Brier lower limit. Shorter conditional bands or more positive limits in a restricted sample would not establish robustness to a new animal.

### Did adding pitch improve the grouped result?

For each tracker, we compared grouped macro F1 with the same classifier, feature panel, support and scoring weights after omitting pitch. Each row below contains eight matched comparisons per tracker. The changes are descriptive and were not among the split-gap bands.

| Cohort | Median effect of NSDF in points | NSDF gains | Median effect of Praat in points | Praat gains |
|---|---:|---:|---:|---:|
| Italy, both estimates | +0.50 | 6/8 | +0.63 | 7/8 |
| Italy, strict agreement | +1.40 | 7/8 | +1.34 | 8/8 |
| UK, both estimates | −3.43 | 2/8 | −0.82 | 4/8 |
| UK, strict agreement | −2.10 | 1/8 | −2.53 | 1/8 |

These results give little support to a general advantage for adding pitch across the two tasks. The species is the same, but the outcomes, acoustic recording protocols and grouping units differ.

## What the curve measures

Each point compares a random file split with a split that keeps recording groups or animals together. Both procedures train and evaluate on the same eligible recordings and use the same number of calls per label in every fold. The comparison addresses how a prediction score changes with the split. The split can change training composition and familiarity at the same time, so this comparison alone does not measure a causal effect of caller identity.

The [earlier specification study](../../advanced/docs/statistics.md) varied model and evaluation choices on a different grid. In this analysis the no-pitch, NSDF and Praat comparisons share **exactly the same surviving files within each support condition**. Pitch exclusion in this experiment retains a quality-selected population. It does not recreate the original full archive. The [measurement dictionary](../../docs/MEASUREMENTS.md) describes the feature extraction and pitch screens.

## Four separate support conditions

- Italy uses the eight archive context labels. A group links filename stems and overlapping recordings according to the [released design](../../extension/tables/italy_design.csv). Such groups do not identify farms, animals or recording sessions. We retain the five released group folds.
- The UK analysis starts from the ten goats represented in isolation and frustration after the [containment screen](stability.md). Each goat must retain at least one call per label after the pitch filter. Every group fold holds out a whole goat.
- The first filter requires positive estimates from both pitch trackers. The strict filter additionally requires the archived agreement and quality flag. Quality selection can change which animals and contexts remain. Comparing these two cohorts cannot isolate a causal effect of filtering.

For random file assignments, shuffle the group-fold codes separately within each class. We use seeds 28301, 28302 and 28303. For each, compute scores over all out-of-fold predictions, then average the three scores. We report the standard deviation of these three scores as a diagnostic. The same group assignment is used throughout each cohort. The three file assignments share the data and provide no independent replication.

## Twenty-four choices per cohort

| Dimension | Choices |
|---|---|
| Acoustic features | All 14 archived features or a compact panel of active duration, amplitude IQR, zero-crossing rate and spectral centroid |
| Pitch | Omitted, NSDF estimate in Hz or Praat estimate in Hz |
| Classifier | L2 logistic regression with C = 1 and training-only standardisation, or ExtraTrees with 80 trees and a minimum leaf size of two, seed 42 |
| Scoring | Each file counts equally or each group has total weight one |

Both training methods use class weights inverse to training frequencies. Group membership affects the split and the evaluation weights. No raw identities or filenames enter the feature matrix. The number of training and test calls per label is checked for every fold. Class scores use the largest predicted probability with alphabetical tie-breaking. Macro F1 averages class F1 values computed from the pooled weighted confusion matrix. Brier loss sums squared errors over all classes and averages over the weighted observations. In this report its binary version is twice the single positive-class squared error commonly used elsewhere. Gaps are file minus grouped for macro F1, and grouped minus file for Brier. A positive value always favours file splitting.

## Paired conditional uncertainty

For each task and support condition we resample entire recording groups or whole goats with replacement. Every fitted model, split and both score definitions receive the same cluster multiplicities. In Italy we use 5,000 draws per cohort. In the UK we can enumerate all ways of drawing $n$ goats from $n$ with replacement, ignoring order. Each vector of animal counts $m$ receives probability $n!/(n^n \prod_i m_i!)$. This computes the exact empirical bootstrap distribution under the observed goats. It does not turn five or ten animals into a large population sample. Draws lacking any outcome label would be excluded jointly from the entire family, and their excluded probability is recorded.

For each of the 48 gaps per cohort (24 specifications times two metrics), calculate the standard deviation of its bootstrap estimates. In each draw take the maximum over all 48 absolute deviations from the observed gaps, each divided by its own bootstrap standard deviation. Use the weighted 95th percentile of this maximum as a common multiplier for the 48 standard deviations. These give approximate, simultaneous conditional bands for the four families separately. The same bootstrap scale is used in every draw. No Gaussian approximation or simulated observations enter the calculation.

The bands address scoring variation conditional on fitted predictions and fixed grouping choices. They omit retraining, reacquiring calls, new farms and uncertainty in the definition of a recording group. Small cohorts can give poor coverage even with exact enumeration. Comparisons share the same calls, overlapping quality filters and many trained models. Counts of positive gaps are descriptive. We make no joint 95% claim over all four families, the earlier specification curve or the full research programme.

All 5,000 Italian draws in each cohort retained all eight labels. Both labels were present in all 92,378 UK count vectors for the ten-animal cohort and all 126 for the five-animal cohort. No training fold lacked a class. The multipliers for Italy were 3.131 and 3.133, and those for the UK were 3.500 and 3.502, respectively. No upper limit fell below zero.

## Reproduction

Run from the repository root. The first command checks the stored scores, verifies fold counts and the UK resampling moments and repeats four logistic configurations using an independent score calculation. The second regenerates the data tables and calls the same checks. The archived pitch estimates are used directly.

```bash
python audit/src/curve.py --check
python audit/src/curve.py
```
