# Which goats appear in training?

[Study overview](../../README.md) · [Classifier results](../tables/callers_scores.csv) · [Paired gaps](../tables/callers_gaps.csv) · [Source code](../src/callers.py)

## Questions

The UK data support three different tests. The first predicts context when training may include calls from the same animal. The second withholds each animal entirely. The third assigns calls to a set of known animals, which tests whether features carry information about the caller. Distinguishing these questions matters because identifying a familiar animal can also help predict its most frequently recorded context.

## Main findings

Across all four acoustic classifiers, macro F1 was lower for unseen goats than for random files. The gap was sensitive to the method and the animals included. The comparison below uses seed 42 and class-balanced training for the acoustic classifiers.

| Task | Model | Random files | Matched files | Unseen goats | Supplied test |
| --- | --- | ---: | ---: | ---: | ---: |
| Three contexts | Majority | 22.7% | 11.6% | 11.6% | 14.9% |
| Three contexts | ID only | 48.1% | 40.6% | 11.6% | 14.9% |
| Three contexts | Logistic | 64.0% | 59.2% | 49.5% | 44.4% |
| Three contexts | SVM | 68.7% | 63.2% | 42.5% | 35.0% |
| Three contexts | Forest | 67.6% | 59.6% | 39.2% | 39.6% |
| Three contexts | XGBoost | 68.0% | 61.9% | 46.7% | 56.7% |
| Isolation vs frustration | Majority | 41.1% | 20.3% | 20.3% | 28.3% |
| Isolation vs frustration | ID only | 80.0% | 75.4% | 20.3% | 28.3% |
| Isolation vs frustration | Logistic | 75.6% | 71.9% | 67.0% | 55.4% |
| Isolation vs frustration | SVM | 81.2% | 71.1% | 57.1% | 45.3% |
| Isolation vs frustration | Forest | 81.6% | 64.7% | 48.7% | 43.7% |
| Isolation vs frustration | XGBoost | 82.1% | 73.0% | 61.1% | 57.6% |

The random split included the test animal elsewhere in training for 354 of 357 calls in the three-context task and 260 of 264 in the binary task. **Using the caller ID alone** reached 80.0% binary macro F1. This diagnostic shows how much the context frequencies differ by caller. It cannot establish how much of any acoustic classifier’s score arises from recognising the caller.

The three-context logistic gap was **14.59 percentage points** with a conditional 95% goat-bootstrap interval of 7.40 to 18.04 points. Matching the training sizes and class counts fold by fold reduced the gap to 9.70 points (0.98 to 12.51). The corresponding binary gaps were 8.60 points (0.37 to 12.70) and 4.99 points (−6.99 to 8.13). Across five split seeds the three-context logistic gap ranged from 12.59 to 14.59 points. The two logistic prediction-swap checks gave adjusted p values of 0.00391 for three contexts and 0.09375 for the binary task. Resampling animals and swapping predictions rely on different assumptions.

![Five-fold caller identification and recall for known animals](../figures/16_caller_identification.png)

**Figure 16** · [PDF](../figures/16_caller_identification.pdf) · Logistic mean recall was 67.1% over 14 known callers, compared with 7.1% for the majority rule. The most common animal supplied 62% of these calls, so a majority rule had a higher raw accuracy than logistic regression (62.0% versus 44.6%).

![Comparing random files and leave-one-goat-out context predictions](../figures/17_context_generalisation.png)

**Figure 17** · [PDF](../figures/17_context_generalisation.pdf) · Training context frequencies also change between folds. When the most prolific goat is excluded, the training set’s most common context changes, explaining why even the majority baseline can perform differently.

![Change in context prediction after each animal was removed](../figures/18_caller_influence.png)

**Figure 18** · [PDF](../figures/18_caller_influence.pdf) · Removing goat 99030 reduced leave-one-goat-out logistic macro F1 from 49.5% to 41.8% in the three-context task and from 67.0% to 54.1% in the binary task. Training and evaluating only on the ten goats represented in both binary contexts yielded 48.8% macro F1. Including the original four overlapping calls yielded 50.3% and 67.6% respectively on the full 19-goat sample.

![Descriptive variation in 14 measurements from the earlier panel](../figures/19_caller_variation.png)

**Figure 19** · [PDF](../figures/19_caller_variation.pdf) · Among the original eight goats observed across all three contexts, the goat-associated share of squared variation ranged from 47.8% to 92.3% across the 14 inputs. Recording conditions could contribute to these associations.

![Macro F1 under training and testing weights](../figures/20_caller_weighting.png)

**Figure 20** · [PDF](../figures/20_caller_weighting.pdf) · The default result is the top-left cell. Changing the scoring weights changes the population given priority. Weighting animals equally gives rare and frequent callers equal total influence.

### A secondary question about score ordering

A classifier could order two calls from one animal correctly while placing both on the same side of a decision threshold. In this additional exploratory check, each goat was held out during training. For the ten animals with recordings in both contexts, each isolation score was compared with every frustration score **from the same animal**, with half credit for ties. Each goat then contributed one area under the ROC curve (AUC) to the mean. The small number of calls made some individual comparisons particularly uncertain.

| Fixed binary model | Mean within-goat AUC | Mean within-goat balanced accuracy at the fitted decision rule |
| --- | ---: | ---: |
| Caller ID only | 0.500 | 0.500 |
| Logistic | 0.823 | 0.666 |
| SVM | 0.915 | 0.655 |

The [individual scores](../tables/callers_within_goat.csv) and [summaries for every classifier](../tables/callers_ranking.csv) use only stored held-out predictions. The table uses the 19-goat screened cohort for leave-one-goat-out training. Restricting evaluation to goats with three or more calls per target retained just three animals. Mean within-goat AUC was then 0.836 for logistic regression and 0.893 for SVM. The reported intervals for the ten-animal analyses resample those ten animal-level AUCs with the fitted scores held fixed.

These measurements address context ordering and a fixed decision rule separately. A high ranking score does not establish a stable threshold for a new goat. The source study also recorded isolation and frustration in different settings, leaving location inseparable from context in these comparisons. See the [recording protocol](https://doi.org/10.1016/j.anbehav.2014.11.002).

## Sample and outcome definitions

The [361 original UK calls](../../results/UK_calls.csv) have 19 animal IDs. The primary analysis removes both files from each of the [two UK pairs with near-identical excerpts](../../results/UK_near_duplicates.csv). One pair has conflicting IDs. All four files were labelled isolation and were in the original training partition.

| Analysis | Calls | Goats | Isolation | Frustration | Anticipation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three contexts after screening | 357 | 19 | 184 | 80 | 93 |
| Isolation versus frustration after screening | 264 | 19 | 184 | 80 | — |
| Three contexts available for each animal | 302 | 8 | 164 | 57 | 81 |
| Both negative contexts available for each animal | 232 | 10 | 166 | 66 | — |
| Supplied UK test split | 59 | 5 | 17 | 26 | 16 |

The classifier can score an animal with only one recorded context. The complete-case analyses separately restrict the cohort to goats that have calls in every target context. Goat 99030 contributes 217 of 357 screened files, including 146 of the 184 isolation recordings.

## Evaluation design

| Protocol | Test construction | Interpretation |
| --- | --- | --- |
| `random5` | Five stratified file folds | A caller can occur on both sides, especially the most frequently observed animals. |
| `logo` | Leave one goat out, repeated across all goats | Every prediction concerns an animal absent from its training set. |
| `matched` | Shuffle file indices within each context over the leave-one-goat-out folds | This control preserves the exact number of training files per context in every fold while relaxing the caller constraint. |
| `supplied` | Use the original train and test files | Fourteen goats supply training data and five supply evaluation data. The same archive was explored previously, so this is a descriptive check. |

For each cross-validation protocol the study scores each test call once and pools the predictions before calculating metrics. The fixed feature panel includes active duration, two measures of amplitude variation, zero-crossing rate, spectral centroid, rolloff, entropy, flatness and the first six cepstral coefficients. [Definitions and units](../../docs/MEASUREMENTS.md) follow the earlier matching analysis. The panel has no missing values. Neither the caller ID nor the target context enters the acoustic features.

All settings are fixed. No model or hyperparameter is selected by validation score. The primary logistic and support vector classifiers use inverse-frequency class weights and a weighted standardisation fitted in each training set. Both use C = 1. The RBF support vector classifier uses gamma set to scale and fits its probability conversion internally to training calls. For consistency the highest estimated probability determines the class. The random forest uses 100 trees with at least two training rows per leaf. XGBoost uses 80 trees, a maximum depth of three, a learning rate of 0.07 and a training subsample fraction of 0.9. Both tree models receive the same sample weights as the linear model. The majority baseline uses training context frequencies. The ID-only baseline uses the caller’s observed training frequencies and falls back to the overall training frequencies for an unseen caller. No test labels enter predictions.

The main split and model seed is 42. Logistic split checks repeat at seeds 17, 31, 67 and 101. SVM, forest and XGBoost use additional random-fold and caller-held-out checks at seeds 17 and 101. The `all`, `without_99030` and `complete` cohorts repeat all model families using the respective eligible populations. The smaller complete cohorts use random files and leave-one-goat-out comparisons.

## Uncertainty and sensitivity

- The main score is unweighted macro F1 on the fixed label set, assigning zero to an absent class with no predictions. A paired gap subtracts the leave-one-goat-out score from the corresponding random-file score. Positive numbers favour file splitting.
- For each interval, 10,000 bootstrap draws resample the observed animals as whole units and recompute scores from their confusion counts. The same animals appear in each half of a paired comparison. These are percentile intervals conditional on fitted predictions. Overlapping training sets, small cohorts and the concentration of calls in one animal limit interpretation. The five-animal supplied test intervals deserve particular caution.
- Two exploratory checks swap the two sets of logistic predictions as entire caller blocks across the 19 goats. All 524,288 assignments are represented by symmetry. Two-sided absolute gaps are compared with the observed gaps and adjusted with Holm across the two context tasks. This requires exchangeable prediction blocks under the null. Shared training data and different training sizes complicate that assumption. These diagnostics cannot establish a causal effect of identity.
- For influence, the logistic classifier is refitted after excluding each goat from all folds. The overall effect includes the change in the evaluation population. The training effect compares the refit with the original held-out predictions restricted to the same remaining calls.
- `train_weight` controls fitting and `score_weight` controls scoring. Call weighting gives every file weight one. Class weighting assigns equal total weight to each outcome. Goat weighting assigns equal total weight to each animal. Cell weighting gives every observed goat–context pair equal total weight. All weights have mean one and are computed on the relevant partition. Single-call cells can have high influence.
- Caller identification uses 350 calls from 14 IDs with five or more screened calls each. A five-fold stratified split keeps each identity in both training and testing. This measures matching of known callers and has no unseen-identity interpretation. The varying class frequencies make macro F1 and mean recall important. Caller intervals are omitted here because resampling IDs changes the target label set.

## Files and repeatability

Run these commands from the repository root with the extension dependencies installed.

```bash
python extension/src/callers.py
python extension/src/callers.py --check
```

Use `--plots` to verify the stored tables and redraw Figures 16–20 without refitting. No audio downloads are needed for this module.

| File | Contents |
| --- | --- |
| [Scores](../tables/callers_scores.csv) | Macro F1, intervals, balanced accuracy, macro precision, accuracy, MCC, macro one-vs-rest AUROC and average precision, sum-of-classes Brier score and ten equal-width top-confidence calibration bins summarised by ECE |
| [Class measures](../tables/callers_class_metrics.csv) | Precision, recall, F1, support, ROC area and average precision by target |
| [Context predictions](../tables/callers_predictions.csv) | Per-call probabilities, predictions, caller and fold membership at seed 42. The binary task has no anticipation probability. |
| [Identity predictions](../tables/callers_identity.csv) | Known-identity classification probabilities and observed IDs |
| [Paired gaps](../tables/callers_gaps.csv) | Differences in macro F1, goat-resampled intervals and the two conditional swap checks |
| [Influence](../tables/callers_influence.csv) | All 38 refits, one for each goat and context task |
| [Fold composition](../tables/callers_folds.csv) | Training counts and test-label counts in alphabetical order, using ascending ID order for identity |

Figure 19 reproduces the existing [two-way decomposition](../../results/UK_variance.csv) for the 14 acoustic features, based on the 24 original goat–context medians **before** removing the four UK files. It is a descriptive comparison with the earlier analysis. The [random-intercept models](../../results/UK_mixed.csv) use individual calls and address a different estimand. The archives lack sufficiently detailed session IDs for additional session-level random effects.
