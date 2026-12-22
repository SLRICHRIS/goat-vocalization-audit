# Analysis plan for phases 6–13

This is an exploratory follow-up. The recording counts, shared excerpts and paired pitch results in the original report were available when we designed it. This plan is a working specification, with no external preregistration. The analysis uses measured audio only. No augmented calls, oversampling, synthetic labels or generated observations are used. Resampling for uncertainty acts on observed groups.

## Primary comparisons

1. On the unchanged 837-file Italian test set, compare a fixed logistic classifier trained after excluding all direct training matches of at least 250 ms with the same classifier after deleting as many clean training files per class. Compare the average control score and the score after targeted removal. The primary metric is eight-class macro F1. Show uncertainty conditional on the fitted models and compare the affected and remaining files separately.
2. On all Italian files, compare out-of-fold predictions from the same learner under file-level splits and five folds which isolate all linked filename groups. Repeat after matching class counts and compare with intermediate grouping rules. Italy lacks verified caller IDs.
3. On UK goats with detected containment pairs excluded, compare shared-caller cross-validation with predictions on held-out callers. Pool predictions for the main score because several animals lack some labels. Report the sample composition, one-goat influence and caller-weighted checks. Within the seven-species comparison, evaluate binary valence independently in each species with and without shared individuals.

## Supporting analyses

Assess source identification on the shared label, two directions of isolation retrieval, feature subsets, model dependence, calibration, temporal sensitivity, and label and source quality. Prefer fixed model settings specified before the comparisons. There is no tuning on the evaluation folds. For searches over hyperparameters use inner folds restricted to the outer training set. Use multiple seeds as sensitivity checks, never as biological replicates. Account for repeated observations with grouped intervals. Use exact calculations for small assignment spaces and 10,000 draws for large primary resampling checks when feasible. Label secondary comparisons as exploratory.

The exposure categories are overlapping risk factors. Avoid adding their effects. Distinguish audio reuse from a measured change in scores. Do not identify animal, emotion or farm effects from filename groups. A lowest-energy excerpt has no verified background-only label. Do not classify it as background without independent annotation. The seven species share one prepared collection. External archive validation requires compatible provenance and labels.
