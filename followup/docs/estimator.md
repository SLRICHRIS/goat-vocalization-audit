# Phase 16 · Can we predict the performance gap in advance?

**Result.** The proposed graph score failed the internal comparison. A simple estimate using the average gap in the other six species was more accurate for six of seven held species with each model. The proposal should stay out of reporting and deployment decisions.

## What was predicted

The task here is binary valence in the screened OpenFARM collection. It uses 2,592 calls from 167 animals across seven species. It differs from the narrower isolation versus frustration task. The UK goats also appear in this analysis, so it cannot independently replicate the UK result.

For each species and classifier, subtract macro F1 on unseen animals from macro F1 in a file split. Compute both measures on all out-of-fold predictions in each repetition, using a positive threshold strictly above 0.5. Average the five paired differences to form one target. All 14 targets must match the earlier [species results](../../extension/tables/species_scores.csv). The [original design](../../extension/src/species.py) matched class counts by fold.

## What the graph measures

For each file fold, connect each test recording to its five nearest training recordings in the 14-feature panel. Standardize each coordinate from that training fold and use Euclidean distance. Let $n$ be the training size, $p$ the proportion labelled positive and $m_i$ the number of training calls from the test animal. Let $a_i$ be the fraction of the five neighbours from that animal. For represented animals, $p_i$ is their training proportion positive.

* The excess same-caller share is $A_i=a_i-m_i/n$. This discounts animals that supply many training calls.
* The concentration score is $C_i=(p_i-p)^2/[p(1-p)]-(n-m_i)/[m_i(n-1)]$. The subtraction is the standardized finite-sample variance under random allocation of a fixed training label count. Set the score to zero when the animal has no training calls. The correction permits negative values.
* Average $A_iC_i$ across test calls and repetitions, then truncate this species average at zero. This gives $G$. A large value requires both unusually close calls from the same animal and an association between caller and class.

Scoring uses test features and IDs, training labels and the file-fold assignments. Ground truth for the test folds enters the later performance evaluation. No held-animal predictions enter the graph. A recording used for testing in one fold can contribute its label to training in another. The folds themselves are stratified by outcome and were constructed for the earlier audit.

For each model and each held species fit the nonnegative slope $b=\max(0,\sum_s G_s d_s/\sum_s G_s^2)$ on the other six species, with zero fallback for a vanishing denominator. The forecast gap is $bG$ and the corrected score is file F1 minus this forecast. Here $d_s$ is the observed training-species gap. Holding out a species removes all its repetitions from estimation. Models are fitted separately.

## Comparisons and sensitivity

| Gap predictor | Logistic MAE | ExtraTrees MAE |
| --- | ---: | ---: |
| No correction, or exact hashes after duplicate removal | 4.50 | 6.28 |
| Other six species’ mean | 4.40 | 4.25 |
| Caller exposure alone | 4.36 | 4.12 |
| Acoustic affinity alone | 4.78 | 4.90 |
| Label concentration alone | 5.44 | 7.29 |
| Linear regression on signed graph score with intercept | 4.39 | 4.07 |
| Ridge regression | 5.24 | 4.65 |
| Proposed nonnegative graph score | 5.65 | 7.74 |

Errors are mean absolute differences in macro F1 percentage points across seven held species. The three single-component models use the same nonnegative slope rule. Ridge uses standardized training-species exposure, concentration, affinity, sum of squared ID proportions and absolute class imbalance, with an intercept and penalty 6. The small differences among the better comparisons are descriptive. We did not select a winner or optimize parameters across these seven cases.

Using one or ten neighbours in the graph changed logistic error to 5.38 or 6.39 points, and ExtraTrees error to 7.01 or 8.87. For goats, the graph score before truncation was negative. It forecast no loss, while the observed ExtraTrees gap was 14.87 points. A single caller accounted for a large proportion of UK calls. The simple product misses ways in which a rare class, an influential animal or a shifted training distribution can change predictions. Exposure alone also has limited variation, ranging from about 90% to 100%.

This is retrospective development on previously inspected data. Neither a new archive nor a prospective test was available. Species share a collection and the seven evaluation folds reuse training species. Report their individual errors, without treating folds as independent samples. The delete-one summaries in the score table omit one evaluated error at a time and retain the original estimates.

## Reproduce

From the repository root run `python followup/src/estimator.py`. The [fold inputs](../tables/estimator_folds.csv), [species features](../tables/estimator_features.csv), [held-species forecasts](../tables/estimator_predictions.csv) and [score table](../tables/estimator_scores.csv) contain the full calculation. Run `python followup/src/charts.py` after the exposure and block analyses to redraw the associated figures.
