# Working protocol for Phases 20, 21 and 25

Written before fitting these models, after review of earlier numerical results, available contexts and sample counts. This retrospective protocol is not a preregistration. Neither the original archive nor prior held-species predictions are fresh validation.

## Common rules

Use the 2,592 calls kept in Phase 13, join to the source manifest, and use only its 14 acoustic predictors. An animal key combines species and reported animal ID. All model comparisons use original observations, training-only scaling and fixed settings. Do not synthesize recordings, impute data or fit on target labels. Outcome labels come from the recording protocols. Call pairs from one animal share recordings and never count as independent trials.

Use each eligible animal's AUC, giving half credit to tied scores. Give all eligible animals within each species equal weight and give each tested species equal weight. A tied score yields an AUC of 0.5. Scores rank calls from a single animal. They have no absolute threshold or probability interpretation.

## Phase 20

Primary contrast is the paired ranker minus the conventional regression model on the same eligible animals, averaged over the seven omitted species. Refit each model on six species. Standardize inputs on the training data under equal species, animal and label weighting. Minimize mean squared error for a predicted difference of one across positive–negative pairs from the same animal, plus 0.1 times the squared coefficient norm. The absolute comparator uses the same weights on calls, response −0.5 or +0.5, the same ridge penalty 0.1 and an unpenalized intercept. Give both models the same scaling and data. Keep prior Phase 13 models as descriptive comparators with different training eligibility.

Report a 95% percentile range from 2,000 paired cluster resamples. For every draw, resample eligible IDs within each species with replacement, use that same draw in all seven training and test allocations and refit both models including scaling. Species and archive are fixed. Report separate sensitivity results when requiring at least three calls per valence and when excluding goat 99030. Include a penalty check at 0.01 and 1 for the primary cohort. No parameter selection. Do not count overlapping folds or species as independent replications.

## Phase 21

Keep the paired primary test cohort fixed. Omit each target species and exclude its context codes from all training species. Use the paired ranker and recheck both-label eligibility. Also remove broad context families, pooling separations and isolation, pooling reunions, and pooling food-related procedures. Keep affiliative and agonistic interactions distinct. This is a deliberately severe proxy for similar protocols. Record folds with no remaining eligible training animals as unsupported.

For each supported comparison draw 50 matched training subsets from the six source species before context removal. Use exactly the surviving animals with exactly their remaining per-valence counts, drawing observed recordings without replacement. Compare actual removal with the mean of these controls on the same test animals. This addresses which recordings remain for surviving animals. It cannot explain the loss of entire animals and species. Report the number of animals with any alternative training calls. When no alternatives exist there is no test of a removal effect. Do not infer significance across the control draws.

## Phase 25

Where the archive contains at least two distinct positive codes and two distinct negative codes within a species, run the reciprocal comparisons below, keeping all test animal calls out of training. Use only animals with both signs in the specified training or target protocol. Evaluate on paired target animals in turn and compare on the same target calls against a model trained on other animals under the target protocol. Report the numbers of animals. Results based on fewer than three test animals or fewer than three paired training animals in any fold are descriptive case checks only. Suppress a model fit when no paired training animal remains.

- Domestic horse. Group reunion versus group separation, and individual reunion versus individual separation.
- Cattle. Visual reunion versus full separation, and physical reunion versus physical separation.
- Przewalski’s horse. Food anticipation versus group separation, and affiliative versus agonistic interactions.

These combinations are analytical comparisons based on the codes. The archive does not establish equivalence between protocols, independently measured emotions or common recording conditions. Treat all contrasts beyond the primary as exploratory. No hypothesis tests across folds, contexts, controls or seeds.

## Addition after inspection of the exact-code result

The unadjusted drop from 0.6092 to 0.5003 and much smaller difference against the matched control motivated one explicitly post hoc uncertainty check. Reuse the 2,000 Phase 20 draws. For each target refit the exact-code exclusion and each of its original matched allocations with the source animal multiplicities in that draw. Give each remaining source species equal weight, omitting a species if no paired source animal remains. Record such omissions. The test animal multiplicities and seven held-species sets are identical across arms. Compute a separate difference of means over the six target species other than Przewalski’s horse, where only four eligible test animals were available. This sensitivity changes only which target scores are averaged. Training for other targets is unchanged. The allocation set, protocols, species identities and screening are held fixed. No significance test or claim about unobserved species is intended.
