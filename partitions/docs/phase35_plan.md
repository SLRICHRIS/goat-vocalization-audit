# Phase 35 · Decisions before benchmarking

23 December 2026. Retrospective study. Earlier A19–A30 and Phase 31–32 scores, support counts and the availability of both labels per training panel were known. This is a local analysis record. No external registration or new animals are claimed.

## Question

Can we assign animals to a fixed budget of validation folds so that changing the mix of animals is less likely to leave a training set without a class? Separately, do the resulting choices predict calls from held-out animals any better?

## Fixed data and outer tests

Use the 2,592 screened OpenFARM valence calls from seven species. Also analyze the UK isolation versus frustration task separately with all ten paired goats and with 99030 removed. The two UK panels overlap each other and the goat valence task. Keep the three sets of four animal-held-out outer folds from A19 for all archived tasks. For the reduced nine-goat panel, repeat that partitioning routine from scratch with the same seeds. Outer test eligibility uses the original stratification. All optimization, scaling, cutoff choice and estimation inside an outer fold use its development animals only. No Italian label-to-animal linkage is assumed.

## Assignment objective

Each development set with n observed animal IDs is evaluated under n uniform draws of animal IDs with replacement, keeping the inner fold assignments fixed. Feasibility requires every used validation fold to have both classes available in its complementary training data. With two labels this is equivalent to requiring each label to be represented in at least two active folds. Empty validation folds are skipped. A single-class test fold is scored as part of a pooled test set. No split may share an animal between training and validation.

For three folds with animal counts differing by at most one and both labels in every original validation fold, enumerate every possible allocation of animal types (negative only, positive only, both). Optimize in order:

1. Maximize the exact fraction of supported ordered draws, with integer comparisons.
2. Among ties maximize the minimum feasibility conditional on any one fixed ID never appearing in the n draws.
3. Reduce class-count imbalance. Use the mean across the two labels of the total variation distance between their validation fold shares and a uniform allocation. Use deterministic assignment and best improving within-type exchanges. Claim optimality only for the first two objectives within the stated constraints. Retain scores for an unoptimized assignment of the same optimal types and the best and worst margins.
4. Report the smallest number of carriers of one label in any training fold, feasibility after each single-ID deletion, worst conditional support, and class imbalance. Verify the exact support calculation with an independent set-intersection implementation. Where all IDs are paired, show why balanced fixed-fold layouts can tie exactly.

## Comparators

Apply GroupKFold, StratifiedGroupKFold (both without shuffle), one uniformly shuffled whole-animal split conditioned on validation coverage, five such splits used together for repeated grouped validation, leave-one-animal-out, a balance-only search using the same balanced fold sizes and validation coverage, and the proposed assignment. Include the optimal-type assignment before class balancing as an ablation. Keep all eight rules, unsupported designs and failures. Compare like budgets directly. Leave-one-out uses more fits, smaller test folds and a different training size. For repetitions report both mean per-repeat feasibility and the exact probability that all five repetitions work simultaneously on the same draw. Also test all methods on the full nested design with a common resample from the original panel, preserving fixed outer and inner folds. Require all nonempty outer test folds to be trainable. Do not interpret matching a design criterion as improved predictive performance.

## Prediction and interpretation

Use the existing A19 four candidates, training-only feature ranking and scaling, label-balanced training weights, thresholds and tie rule. Fix the same model seeds for the same outer fold across methods. Select by pooled animal-weighted inner macro F1, then lower summed Brier loss, then earlier index. Average inner validation scores over the five repeated partitions for the repeated comparator. Score the common held-out predictions with equal animal weights as primary and equal recording weights as sensitivity. Average partitions per species and the seven species equally. Report the UK contexts separately. Include the fixed 14-feature logistic candidate at 0.5 as a prediction-only reference. No tuning on accuracy of outer tests, no artificial observations, no new labels and no tests treating folds as independent subjects. Use paired whole-ID reweighting of fixed predictions for descriptive uncertainty across 2,048 draws with species-specific streams. The predictions stay fixed in this secondary sensitivity analysis. Do not equate it with Phase 31 full retraining or use it to declare a winner.
