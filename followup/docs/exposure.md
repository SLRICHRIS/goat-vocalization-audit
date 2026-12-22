# Phase 15 · Changing which sources the model has heard

[Study guide](../README.md) · [Design and fits](../src/exposure.py) · [Group assignments](../tables/exposure_plan.csv) · [Results](../tables/exposure_summary.csv) · [Per-pair changes](../tables/exposure_contrasts.csv)

## Why swap sources?

A comparison between a random split and a grouped split can change both the test recordings and the composition of the training set. In this experiment the same real test recordings stay in place. A source is one linked recording group, derived from archive names and shared audio. Italian animal IDs are unavailable.

Start with the supplied 837 test recordings and 3,310 training recordings. Exclude the single linked group containing two contexts and any training recording in an audio component connected to a test recording by runs of at least 250 ms of identical samples. This screen operates against **all** supplied test recordings. It leaves 436 single-context groups with usable clips on both sides.

1. Within each context, randomly leave one group aside when the count is odd. Sort the remaining groups by their usable training counts after shuffling ties. Pair adjacent groups and randomly designate their sides A and B. The random generator begins at seed 8125.
2. Fix the same number of candidate training files on each side of a pair by taking a random subset without replacement from the larger side. The pair contributes only one side to each fit. Keep a common set of 589 training recordings from 340 other groups. None of these groups occurs on the test panel.
3. Hold all 754 test files from the paired groups fixed. There are 382 on A and 372 on B. Of the original test set, 83 recordings lack a place in this comparison. The restricted estimate applies to groups with viable source swaps.
4. Every fit uses 1,789 training files from 556 groups, with identical counts of files, groups and group sizes within each context. The counts by class in alphabetical order are 397, 484, 92, 195, 93, 239, 216 and 73. These are the original recordings without augmentation. Groups can share other unmeasured properties.

## What the horizontal axis means

To give panel A 20% exposure, use side A for 43 of the 216 training pairs and side B for the rest. Panel B then has the complementary exposure. For each of 12 paths, randomly order the pairs, switching the first rounded fraction into training at each step. The nine targets are 0, 10, 20, 40, 50, 60, 80, 90 and 100 percent. Seeds run from 9090 to 9101. The endpoints require just two fits per model because the order of swaps no longer matters.

Each panel is scored at its own exposure level. For each path and level we average the two panel scores, then average across paths. Half the **combined** paired groups are familiar throughout. A 100% score describes the panel that has all its groups represented, and 0% describes its reciprocal. Individual clips are weighted by the reciprocal of their test group size. Macro F1 is the average of the eight class-specific F1 scores on this weighted confusion matrix. File weighting is also reported.

We reuse the [14 audio features](../../extension/src/design.py) and [balanced logistic regression and random forest](../../extension/src/bench.py) with the earlier settings. Both models see audio features only. The forest has 120 trees, a minimum leaf size of two and seed 42. Scores use the most probable context. The class-weighted probability of the true class is a model score and has no calibration guarantee.

![Macro F1 by source exposure](../figures/06_exposure_response.png)

| Model | 0% | 100% | Change in points | Conditional 95% interval | Increasing steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic | 41.50% | 42.31% | +0.82 | −2.65 to +4.27 | 3 of 8 |
| Forest | 55.40% | 61.99% | +6.58 | +1.19 to +12.18 | 7 of 8 |

The interval uses 10,000 paired resamples within context, recomputing both panel scores from fixed endpoint predictions. It measures variation over these pairs conditional on the fits. It excludes retraining, new pair constructions and new archives. Paths reuse test sources and are dependent. The forest curve generally rises with familiarity. Its small reversals and the logistic response caution against claiming a universal monotonic law or a particular saturation point.

## Local changes and the separate randomization test

Flip a fair coin per pair (seed 15868). The realised allocation uses 105 A groups and 111 B groups. Fit the model once on this background. Then change **one** pair at a time, fitting 216 additional models and rescoring only that pair. For each side, subtract the average probability for the true class while its partner was in training from the average while its own source was in training. Average the two differences within the pair.

| Model | Mean local change in points | Conditional 95% interval | Pairs favouring familiarity | Local accuracy change |
| --- | ---: | ---: | ---: | ---: |
| Logistic | +1.86 | +1.53 to +2.24 | 204 of 216 | +3.20 |
| Forest | +3.77 | +3.13 to +4.43 | 166 of 216 | +6.45 |

The local intervals resample 216 pairs 10,000 times with fixed fitted predictions. These changes differ from endpoint changes because most other training sources stay identical. The fitted models share training data. The seven isolation pairs provide a particularly weak basis for context-specific claims.

![Probability changes by context](../figures/07_local_swaps.png)

The initial coin allocation supports a separate Fisher-style check. Contrast the true-class probabilities of the represented and unrepresented groups in each pair using that single model. Under the sharp null that no allocation changes any predicted probability, randomly reversing pair orientations gives a reference distribution. Use 100,000 sign assignments, count two-sided extremes and add one to numerator and denominator. Bonferroni correction covers the two models. The logistic difference was +1.71 points (adjusted p = 0.616), and the forest difference was +1.85 (adjusted p = 0.645). Neither test rejected. This check compares **different groups** under one randomized allocation and can be noisy. The one-pair refits measure the change for **the same group** across allocations. A conditional interval on the latter cannot replace the randomized test.

## Reproduce

Run `python followup/src/exposure.py` at repository root. The per-call tables retain the predicted class, probability assigned to the observed class and row index into the plan. Rows are zero-based and classes follow alphabetically ordered Italian contexts. The forest and logistic tables contain all allocations and the one-pair comparisons. Run `python followup/src/charts.py` after also producing the block and estimator tables.

[Exposure levels](../tables/exposure_doses.csv) · [Context estimates](../tables/exposure_context.csv) · [Forest local predictions](../tables/exposure_Forest_swaps.csv) · [Logistic local predictions](../tables/exposure_Logistic_swaps.csv) · [Forest paths](../tables/exposure_Forest_paths.csv) · [Logistic paths](../tables/exposure_Logistic_paths.csv)
