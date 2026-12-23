# Phase 34 · Decisions before the cross-species calculations

23 December 2026. This is a retrospective test of the mechanism in the [earlier UK analysis](../../refits/docs/support.md). The previous three partitions, average support, small number of paired Przewalski’s horses and UK dependency were known. This document records decisions before generating the additional species partitions and computing their dependency results. It is not an external preregistration.

## Question

Can any one observed animal be indispensable to a nested comparison of validation policies? The seven valence outcomes come from OpenFARM. The goat valence task includes animals and calls from the UK isolation study but uses different labels. Do not pool the seven valence results with the UK result or call them seven independent replications.

## Designs

- Preserve all Phase 31 labels, species-specific IDs and screening. Report the three existing A19 partitions separately and their joint rule on the same ID draws.
- Generate 512 further A19 partitions per species from seeds 3400000 + 10000 times the zero-based A19 species index + the zero-based partition number. Sample balanced group counts, conditional on every outer and inner fold containing both labels, with the original A19 rejection limit. Apply the original within-label permutation for file validation. Keep any failed construction as an explicit failure, without replacement.
- Analyze each partition in three ways. Require both selectors (primary), only the file selector, or only whole-animal selection. Compute feasibility for a fixed design without refitting acoustic models. An outer fold with no active test animal requires no model. All other rules follow A27.
- No generated recordings, inferred labels or simulated features. Randomness enters only in partition assignment. Within each partition use exact integer counts of possible resamples of the observed animals. Retain the same number of draws as there are animals in a species, including when conditioning on an ID’s absence.

## Measures

For every animal and partition distinguish three questions.

1. Does the complete panel remain evaluable after deleting only that ID while preserving the original folds?
2. Is the probability of a trainable comparison **exactly zero** conditional on the ID being absent from an animal resample? This is a stronger condition. If deletion fails, other animals can also be absent and the design can sometimes work again.
3. How much does feasibility change between samples containing and samples omitting the ID? Report the signed probability difference, distributions across partitions and Monte Carlo error of the partition mean. Summarize thresholds of 5, 10 and 20 percentage points for sensitivity, with 10 as the main descriptive flag. These thresholds are descriptive only. Recording counts, valence and possible changes in the number of distinct active animals prevent causal interpretation.

Report the raw frequency of any single deletion failure and any exactly indispensable ID, per species. For the most sensitive ID, show both the largest **mean** gap and the mean of each partition’s largest gap. They answer different questions. Use analytic conditional probabilities over all label-matched file shuffles to quantify rare deletion failures even if no sampled file assignment exhibits them. These probabilities condition on the selected grouped partitions. Derive a count-based sufficient condition that can rule out deletion failure across every A19 partition, where supported.

## Verification and interpretation

Check against previous aggregate probabilities, independently enumerate subsets for the smallest species, check full-panel deletion rules directly through the training sets and verify that both arms use the same training-class counts before deletion. Include all zero and negative differences. Express Monte Carlo precision for random partition sampling separately from uncertainty about any new animals. No hypothesis tests across correlated animals, folds or partitions. Record design viability separately from score accuracy, which is outside this phase.
