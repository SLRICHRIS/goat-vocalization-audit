# Phase 32 · Can we evaluate UK calls without the dominant goat?

[Decisions made before fitting](phase32_plan.md) · [Earlier selection experiment](../../audit/docs/selection.md) · [Code](../src/phase32.py) · [Exact support calculation](support.md)

**Removing goat 99030 still permits a complete evaluation if we rebuild the folds.** In the original panel without this goat, the model chosen by whole-goat validation attained 57.57% macro F1 and missed all isolation calls from four of the nine test goats. The fixed logistic comparator reached 62.62%. These estimates come from 20 isolation and 49 frustration calls. Neither the number of repeated fits nor the number of calls increases the nine distinct reported caller identities available for this comparison.

## Why the previous evaluation could fail

Goat 99030 contributed 146 of the 166 isolation calls and 17 of the 66 food-frustration calls among the ten paired goats. In the earlier A27 procedure, the inner and outer fold assignments were constructed once and then kept when a resample omitted a goat. In all 89 resamples without 99030, at least one file-based training set lost every isolation example. Two additional draws containing 99030 lacked enough occupied inner folds. Only 165 of 256 draws supported both selectors.

Every enrolled goat has calls from both contexts. This permits a different arrangement of the same observed files. With at least three distinct goats, holding out one for testing and a second for validation always leaves at least one paired training goat. Shuffling validation-fold identifiers within label retains exactly the same class counts on unique recordings, so the file selector also has both training classes. The minimum of three is a condition for evaluating the comparison. At the minimum, inner training depends on one animal.

## What changed inside each fit

1. Hold out one goat and every one of its calls. The remaining goats form the development set. Each call receives one outer prediction in each policy. Resampled copies of a goat remain together.
2. For the **strict** selector, hold out each development goat in turn. For the **file** selector, permute the inner fold IDs separately across the two labels. Both selectors use the same outer test goat and the same complete development set. In the nine-goat analysis, 99.64% of internal file-validation calls have a training example from that goat. The strict selector has none.
3. Repeat A19's four candidate fits. Use either logistic regression on all 14 measurements with C = 0.1 or on seven ranked features with C = 1, a 16-tree random forest on all features, or 16 extremely randomized trees on seven. Both ensembles have no internal bootstrap, at least two recordings per leaf and square-root feature sampling. Balance training classes to equal weight, fixing total weight at 100. Compute scaling and between-class rankings on that fit’s training recordings only.
4. Pool inner held-out probabilities. Allow cutoffs 0.5, 0.35 and 0.65 for the probability of isolation. Select by highest animal-weighted macro F1, then lowest summed Brier loss, then original menu order. Classify a call as isolation only when its probability is strictly greater than the cutoff. Test outcomes never choose the model or cutoff. The outer model uses all development calls, and both selectors can use the same fitted candidate if they choose it.
5. Also evaluate the fixed 14-feature logistic regression with a 0.5 cutoff, and a constant 0.5 probability. The constant predicts frustration on ties. Its balanced accuracy and summed Brier loss are both 0.5. Its macro F1 depends on class proportions.

The outer and inner holdout counts now depend on which animals remain. This also changes the training fractions and random seeds relative to A27. A change in score between protocols cannot be attributed solely to rebuilding partitions.

[All original fold assignments](../tables/32_assignments.csv.gz) · [Training support](../tables/32_design.csv) · [Candidate scores, thresholds and selections](../tables/32_selections.csv) · [Held-out probabilities and decisions](../tables/32_predictions.csv.gz)

## Original observations

The nine test goats contribute exactly the same 69 calls to each side of the main comparison. With 99030 available, each test goat has nine training peers. After removing 99030 it has eight. Each analysis uses the same 14 measured acoustic predictors, excluding the identity, context and filename as features.

| Same nine test goats | Macro F1 with 99030 | Macro F1 without 99030 | With minus without, points | Brier with | Brier without |
|---|---:|---:|---:|---:|---:|
| Whole-goat selection | 62.23% | 57.57% | +4.66 | 0.451 | 0.490 |
| File selection | 67.35% | 60.46% | +6.89 | 0.472 | 0.495 |
| Fixed logistic | 59.86% | 62.62% | −2.76 | 0.448 | 0.421 |
| Constant 0.5 | 40.74% | 40.74% | 0.00 | 0.500 | 0.500 |

The strict-minus-file macro F1 gap was −5.12 points when 99030 was available and −2.89 points after removal. The two procedures chose different candidates in six of the nine donor-absent tests. Including the cutoff, every one of the nine choices differed. The fixed logistic model had the highest observed macro F1 among the three learned procedures without 99030. Its ranking here does not establish superiority on new goats. Adding one animal also adds 163 calls and changes the training composition.

Each goat has total weight one before calculating the pooled confusion matrix. For macro F1, compute F1 separately for isolation and frustration from this matrix and average the two. For the Brier score, average the sum of squared probability errors over both labels using those same goat weights. This equals twice the mean squared error for the isolation probability. Lower values are better. In the full ten-goat comparison, including 99030 as a test animal, the strict and file selectors attained 58.73% and 63.90% animal-weighted macro F1 respectively.

### Isolation recall after removing 99030

| Method | Isolation calls correct | Pooled isolation recall, equal goat weights | Frustration recall, equal goat weights | Mean within-goat balanced accuracy |
|---|---:|---:|---:|---:|
| Whole-goat selection | 9/20 | 36.64% | 78.10% | 59.54% |
| File selection | 11/20 | 55.08% | 67.91% | 58.53% |
| Fixed logistic | 15/20 | 60.49% | 67.75% | 59.85% |
| Constant 0.5 | 0/20 | 0.00% | 100.00% | 50.00% |

The first column counts actual test recordings. The next two use a weight of one divided by the total calls from that goat, then compute recall within the relevant class. The last gives each goat and each of its two contexts equal influence. The two aggregation rules differ because the ratio of calls across contexts varies considerably. Four of the nine goats each have just one isolation call. This makes individual isolation recall especially unstable.

[Both scoring conventions](../tables/32_scores.csv) · [Per-goat results](../tables/32_animals.csv)

## Reusing the original 256 animal draws

For each [previous A27 draw](../../audit/tables/27_draws.csv), use the exact original vector of animal multiplicities. Each draw sampled ten animal IDs with replacement. A positive count includes every recording from that animal once with its multiplicity as a weight. Missing goats supply no recordings. Refit both policies on the active animals. Next, set the count of 99030 to zero, leaving the counts on every other goat unchanged. Repeat the full procedure. For draws without 99030 the result is already available. When estimating the difference made by including 99030, restrict both sides to its 167 initially present draws and score only the same other goats on each side.

The count assigned to an animal multiplies its evaluation weight. During training, the count multiplies the weight on every observed call before equalizing total weight per label. Two calls with the same weight remain two observations for tree splitting. The algorithm does not synthesize, duplicate or augment recordings. The two inner policies use exactly matched counts per context on distinct files. With unequal animal weights, the sums of weights in the matched folds can differ. We record the largest discrepancy for each draw.

The earlier folds and revised folds can only be compared directly on the 165 draws supporting the earlier analyses. The redesigned rule also evaluates the 91 previously failed compositions. Including these changes the sample being summarized. To keep these questions distinct, the results include estimates on shared and recovered draws separately. Resample ranges use empirical quantiles with linear interpolation. These describe sensitivity to observing the available animals with different multiplicities. They do not guarantee statistical coverage on a new farm.

### Recovery and numerical stability

All 256 reconstructed draws completed, including all 89 in which 99030 never appeared. Deleting its entries from every draw also left 256 successful evaluations. The [exact calculation](support.md) gives 64.2218544% structural support for the original A27 rule, 99.9995400% after rebuilding and 99.9793872% after deletion and rebuilding. These estimates assume the original ten-ID sampling rule. The empirical schedule happened to include no structurally impossible draws under either revised rule.

Across the 256 draws after deletion, three to eight distinct test animals remained, with a median of six. Three draws had only three remaining animals, requiring some inner models to train on just one goat. The median largest class-count imbalance between inner training policies, counting multiplicities, was seven after deleting 99030 and nine before deletion. The corresponding largest discrepancies were 32 for both designs. Exact count matching on distinct files coexists with deviations in the weighted training populations.

| Strict minus file, macro F1 points | Draws | Mean | Median | Central 95% |
|---|---:|---:|---:|---:|
| Original A27, shared draws | 165 | +3.00 | +1.61 | −12.78 to +24.33 |
| Rebuilt over all active goats, shared draws | 165 | +2.66 | +2.03 | −13.38 to +21.81 |
| Rebuilt over all active goats, formerly failed draws | 91 | −0.87 | −0.04 | −19.41 to +17.29 |
| Rebuilt over all active goats, all draws | 256 | +1.41 | +1.46 | −16.56 to +19.13 |
| Rebuilt only where 99030 was never drawn | 89 | −1.17 | −0.34 | −19.41 to +12.77 |
| Rebuilt after deleting 99030 from every draw | 256 | −0.24 | +0.42 | −19.06 to +19.23 |

The paired change in the strict-minus-file gap after rebuilding on the 165 shared draws averaged −0.34 points. The middle 95% extended from −25.63 to +22.22. Including the 91 formerly unsupported draws in the revised evaluation then lowered the mean gap from +2.66 to +1.41. The newly supported draws have different composition. They cannot provide missing scores for the earlier fixed rule.

### What survived resampling without the dominant goat?

| Refit quantity | Original observation | Draws | Median across draws | Central 95% |
|---|---:|---:|---:|---:|
| Strict macro F1 without 99030 | 57.57% | 256 | 57.75% | 43.77% to 76.92% |
| File macro F1 without 99030 | 60.46% | 256 | 59.29% | 40.25% to 78.44% |
| Fixed logistic macro F1 without 99030 | 62.62% | 256 | 58.33% | 44.23% to 73.40% |
| Strict mean within-goat balanced accuracy | 59.54% | 256 | 56.29% | 45.47% to 75.33% |
| Strict isolation recall, equal goat weights | 36.64% | 256 | 47.11% | 16.42% to 80.88% |
| Strict macro F1 with minus without, points | +4.66 | 167 | +3.55 | −21.12 to +23.92 |
| File macro F1 with minus without, points | +6.89 | 167 | +0.53 | −25.71 to +25.07 |
| Fixed logistic macro F1 with minus without, points | −2.76 | 167 | +3.43 | −22.60 to +22.01 |

The wide paired ranges permit either a loss or a gain for each learned procedure when 99030 contributes training data. The strict balanced accuracy range includes 50%. The smaller panels also change the number of available training goats, so the resample mean can differ appreciably from the original score. With only 256 draws, each end of the reported 95% range depends on roughly six or seven ordered observations.

### Removing one more animal

In [nine complete re-evaluations](../tables/32_omissions.csv) we removed 99030 and one additional animal and then repeated both levels of model selection on the remaining eight goats. The strict macro F1 ranged from 53.45% after excluding 99010 to 69.19% after excluding 99070. The strict-minus-file gap ranged from −9.70 to +6.52 points. The strict score was higher in two of the nine comparisons. Each omission jointly changes the training and test populations. None is an independent test of the selection policy.

**Conclusion.** Rebuilding the folds makes it possible to evaluate the other goats even when 99030 is absent. The remaining records provide weak evidence for reliable isolation recognition. They do not establish whether recognition persists in a new recording environment or after a change in protocol.

## Reading and reproducing the tables

The input records are the [UK measurements](../../results/UK_calls.csv) after excluding both sides of the flagged [containment links](../../results/UK_near_duplicates.csv), skipping anticipation, and retaining goats observed in both remaining contexts. The 232 calls have distinct stored WAV and trimmed PCM hashes. No review established that all background conditions or recording sessions are independent.

- The original [scores](../tables/32_scores.csv) use `all` for ten goats, `with` for the nine common test goats when 99030 is available, and `without` for the same nine after excluding it. In resampled data, only goats with positive multiplicity contribute, and the labels refer to the corresponding active subsets. The test records in `with` also occur in `all`. The tables keep this duplication explicit to permit exact pairing.
- In the [assignment table](../tables/32_assignments.csv.gz), `strict` and `shuffled` are inner validation fold identifiers. A shuffled identifier gives the name of a fold with the corresponding size and label counts. It says nothing about the identity of that particular file’s caller. `test_goat` names the outer held-out animal. The training records are the complement of each validation fold within that development panel. The [candidate table](../tables/32_selections.csv) gives each candidate’s preferred threshold, the final winner, and the column indices for the seven-feature outer model in the original [A19 feature order](../../audit/src/selection.py).
- The [draw support table](../tables/32_draw_support.csv) stores A27 status, multiplicities and new training checks. Counts use the order 99003, 99006, 99010, 99012, 99017, 99018, 99022, 99030, 99034, 99070. The `ten` fields use all active goats. The `nine` fields remove 99030. The largest weighted gap is measured before class balancing. The file share measures the fraction of unique inner validation records with a training record from that goat, pooled over outer folds.
- The [refitted scores](../tables/32_draws.csv.gz) and [selection decisions](../tables/32_draw_choices.csv.gz) give the outcomes for each draw. The [range summaries](../tables/32_ranges.csv) include `difference` for with minus without and `strict-file` for the choice of validation. `old` is A27 and `rebuilt-old` compares paired strict-minus-file gaps under the two evaluations. `shared` and `recovered` classify draws by A27 eligibility. `present` and `absent` classify them by whether 99030 appeared before deletion. These are overlapping summaries. The `mean_ba` column always averages per-goat balanced accuracy with the recorded animal multiplicities. The `balanced` column uses pooled confusion counts under the specified weights.
- The minimum and maximum columns report the full observed sensitivity. The 2.5th and 97.5th percentiles give the central 95% range. A secondary 10th to 90th percentile range and standard deviation aid comparison with Phase 31. The Monte Carlo standard error uses the draw SD divided by the square root of the number of contributing draws. It measures precision in calculating a conditional mean, excluding all uncertainty about the data collection. The two previously unsupported compositions with the donor present have too few observations for meaningful percentile ranges. We retain their scores and omit those interval endpoints.

Use the repository root with the pinned Python environment. Commands below check released outputs, regenerate all fits, or regenerate through public scikit-learn estimators for every fit, respectively.

```bash
python refits/src/phase32.py --check
python refits/src/phase32.py --jobs 2
python refits/src/phase32.py --reference --jobs 2
```

The observation-level training uses the original [A19 implementation](../../audit/src/selection.py) with the settings in the [decision record](phase32_plan.md). During resampling, the default procedure uses [the accelerated forest implementation](../src/engines.py). A cache can reuse inner predictions when training data, multiplicities and settings are identical. Only indices for the designated inner validation goat enter model selection. The checks compare accelerated and public estimator predictions for all four candidate models across all 19 observed outer folds, verify original held-out scores using separate metric functions, reconstruct the inner assignments and weighted counts, and refit selected draws using the public estimators.
