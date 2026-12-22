# Analysis plan for the model selection audit, A19–A30

22 December 2026 · Input revision [78c07e1f](https://github.com/SLRICHRIS/goat-vocalization-audit/tree/78c07e1fbd4deacbe4173c7508781bbc77fa39b2)

This is a retrospective extension. A19–A30 identify the twelve questions in this series. The separate [archive study](../advanced/README.md) keeps its original numbering. This plan precedes the extension fits, not the underlying investigations. We have already inspected both archives, their previous analyses, the seven-species model ranking changes, animal coverage and the weight-sensitive influence of goat 99030. This is neither preregistration nor independent confirmation.

## Main question

Does selecting models with disjoint animal or recording groups improve performance on unseen groups relative to selection with random files? Our principal comparison is the paired change in group-equal macro F1 on identical outer test cases. Report individual tasks, giving each species equal importance in the summary of OpenFARM valence tasks. Keep UK context, Italian context and valence separate. Higher F1 and lower Brier loss are better. A near tie or a disadvantage for grouped selection is a valid result. Report score differences even when the winning model is unchanged.

## Experiments

| ID | Design and target |
|---|---|
| A19 | Compare inner file and whole-group model selection inside unseen outer groups. Use known animals for OpenFARM and proxy recording groups for VOCAPRA. Match file fold label counts to strict ones where possible. Report rank agreement, reversals, choice frequency, held-out loss and selection regret. |
| A20 | Revisit the Italian 216 matched source pairs. Draw independent training allocations paired with their complements, keeping actual test calls fixed. Measure reduction in group- and context-balanced Brier loss for familiar sources, with macro F1 secondary. Vary pairing and learner. |
| A21 | Compare familiar and withheld callers under observed and balanced label weights with fixed test calls and matched donor budgets. Use paired Brier changes and balanced accuracy. Require sufficient support in both labels. |
| A22 | Test each UK caller omission on common evaluation goats under original, matched and fixed training weights. Compare regularisation strengths, unweighted logistic and tree models. |
| A23 | Enumerate exclusions of one to five of the ten paired goats. Refit the retained folds at fixed total training weight. Report worst, median and best performance, threshold crossings and training vs scoring effects. |
| A24 | Hold test animals and class-balanced call budgets fixed while varying training animal diversity. Use real calls without replacement within a fit. Report feasible designs and comparisons separately. |
| A25 | Separate variation within and between animals for log active duration and log spectral centroid using animal intercepts and context slopes. Inspect boundary fits, covariance sensitivity, sparse cells and exact paired sign tests with Holm correction across both features and eight tasks. |
| A26 | Compare metadata, caller, duration, amplitude, blinded and acoustic feature controls. Use observed context-block exchanges and unrelated-source controls. Frequency feature ablation uses existing spectral summaries. Do not infer verified background or isolated frequency bands from summary features. |
| A27 | Refit selection from training folds, including scaling, feature and model choices, tuning and threshold choice, under cluster resampling and separate split and fit perturbations. Record failures and distinguish fixed-prediction uncertainty. Focus costly refits on UK tasks. |
| A28 | Report a specification curve including pitch, quality, weighting, feature subset, grouping, model and scoring choices. Matched support for each contrast. Use simultaneous conditional bands for related contrasts and explicit multiplicity families. |
| A29 | Compare species and family holdouts, domestic and wild strata and goat exclusion. Assess prior sensitivity and conditional cross-species predictions. |
| A30 | Evaluate the group-aware selection rule against conventional file validation on the A19 outer predictions. Release a runnable protocol and retain the earlier failed gap estimator as a distinct benchmark. |

## Evidence rules

Use only measurements and recorded metadata from the existing archives. No generated examples, simulated data, fabricated calls, new labels, augmentation or imputation. Randomisation, permutation, quadrature and cluster resampling operate on observations or their fitted likelihoods. All protocols sharing calls are dependent. Do not count folds, paths, combinations, seeds, bootstrap draws or overlapping task definitions as independent biological replicates. Separate allocation variation, algorithm sensitivity, sampling variation and Monte Carlo error. Check paired support, leakage, thresholds and label direction. Report failed or infeasible designs, exploratory protocol changes, and small cells. Avoid declaring an overall winner by counting nominally significant tests.

No Italian animal IDs are assumed. Numeric order is not an observed timestamp. The two goat collections do not support a common negative class. UK context and location can covary. Valence is assigned by experimental protocol and reuses the UK goats. Neither independent farm validation nor verified background-only analysis is supported by these inputs.
