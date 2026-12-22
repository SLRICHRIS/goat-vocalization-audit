# Fixed analysis choices for Phases 23 and 24

Written before these fits. Prior phases and feasibility counts were already inspected. This is a retrospective protocol for an exploratory study.

## 23 · Training contribution

Target the nine paired UK goats other than 99030. In turn withhold all calls of one test animal. From each of the other eight retain at least one recording of each class. Withhold a random quota of the remaining calls per class. Compare the reduced set, restoring the withheld recordings, and adding the same number per class from 99030. No replacement and no test calls in training. Report balanced accuracy per goat and the mean over the same nine goats. The primary contrast is addition from 99030 minus restoration at two real calls of each class. Repeat at one, four and six as sensitivity checks. Use 32 quota selections and identical folds within each comparison. Reproduce the untruncated Phase 17 comparison. Each training animal has equal total weight and contributes equally from both classes. Use the earlier 14 features and logistic regression at C = 1 with weighted scaling, cutoff 0.5. The new donor adds one ID, so distinguish adding another caller from adding more examples of known ones.

Resample the nine recipient IDs with replacement 500 times with a fresh quota selection, refitting and scoring with multiplicities while keeping the focal donor fixed. Retain original folds. Record unsupported draws, requiring all active folds to be feasible. Show central ranges, not tests of significance. Separately vary the two-quota donor against every eligible alternative on identical tests with both donors absent from the shared base. Refit after excluding pairs of UK goats. Extend the main two-quota design to the most prolific paired ID within each species for protocol-assigned valence when feasible. Do not pool the seven results with the UK study.

## 24 · Factorial evaluation on the original Italian test recordings

Use unambiguous, single-token, single-context sources represented on both sides after removing training components linked to any test call by a detected 250 ms shared excerpt. Use only the supplied training and testing partitions. Score all test calls per target source. The acoustic model receives no metadata. For each target fit every combination of these four binary changes.

1. Exchange one distant same-context training source for a call from the target source.
2. Exchange three other distant same-context sources for the three nearest other sources by filename rank within context.
3. Use all available common training recordings instead of one per common source.
4. Use class-balanced rather than unit loss weights.

Common sources omit all switchable candidates. Select the four distant alternatives from the more distant half without replacement. Freeze call selections and background across cells. Use fixed multiclass logistic regression with training-only scaling and C = 1. Evaluate probability assigned to the recorded label as the primary measure, with top-one accuracy as a sensitivity check. Average calls within source then sources equally. Compute exact Shapley allocations over 24 paths and factorial interaction terms. For sources with a directly overlapping training call also fit the eight combinations that exchange a clean same-source recording for a directly overlapping same-source recording. This extra contrast requires a familiar source. It cannot be a fifth independent switch. Inspect conditional variability across target groups, keeping predictions fixed. No biological ID, session, farm or context effect can be separated by this design. Archive rank does not imply chronology.

All labels, inputs and quotas come from observed calls. Repeated selections or folds do not count as independent animals. No inference uses a seed count as its sample size.
