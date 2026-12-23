# Phase 39a · Coverage for a known, finite target

**Question.** If every animal's loss is known, how often does an interval based on a smaller subset contain the full-panel average? Can requiring the selection procedure to run change the answer? Phase 39b separately examines what happens when models are retrained.

These choices were set before calculating the subset results on 23 December 2026. This is an exploratory internal study. The investigators already knew which panels had selection failures or influential individuals. There was no independent registration or new holdout.

## Observations and target

Use [Phase 35 held-out predictions](../../partitions/tables/35_predictions.csv.gz) for UK paired (isolation versus food frustration), UK nine (excluding goat 99030 with separately constructed layouts), and Przewalski’s horse (valence, selected because of earlier validation failures). Each of three layouts has its own outer test assignments. Never pool animals across panels. UK nine and UK paired share animals.

For each layout and rule, average the summed binary Brier loss, twice the squared probability error, over each animal's calls. Each animal then gets one vote. For animal i, let dᵢ be optimized loss minus GroupKFold loss. Negative values favor optimization. The target is the finite mean of all N such scores in that layout. Fixed logistic loss supplies a second outcome for the same gates. A win requires dᵢ < 0. A tie is a non-win. All predictions stay fixed, including the models trained with information from subsequently omitted groups. This isolates selection and evaluation effects.

## Enumerate the design

For each size m from 3 to N − 1, enumerate every subset of distinct animals once. The primary size rounds two thirds of N up. Use each layout with equal probability and each subset at a fixed size with equal probability. Each row represents a design outcome. Layouts and subsets overlap. No independent-sample inference is made from the number of outcomes.

Use five eligibility rules.

1. **All** issues an interval for every subset.
2. **Preserve optimized** requires that each complementary training set of the saved optimized assignment have both labels for each occupied outer test.
3. **Preserve GroupKFold** applies the same requirement to its saved folds.
4. **Preserve both** requires both checks on precisely the same animals. This is the primary filtered comparison.
5. **Fresh mixed** checks existence of a new near-equal three-fold design with both labels in each validation fold. In each active development panel, each label must occur in at least three distinct animals. This gate checks the possibility of rebuilding. No predictions are changed.

For each occupied outer test, the training complement of a vacated validation fold is the full development set. Testing that complement adds no constraint if any other training fold works. If development is empty, the fit fails. The code verifies animal identity, pairing of calls, outer membership and class counts. It reconciles each individual saved gate with [Phase 35 exact integers](../../partitions/tables/35_nested.csv) and the fresh gate with [Phase 38 probabilities](../../generalization/tables/38_exact.csv). A subset of size m represents Σⱼ (−1)^(m−j) choose(m,j) jᴺ ordered samples with replacement. These weights apply only to reconciliation. They never enter the without-replacement results.

## Estimation

For each eligible subset use its ordinary mean and nominal 95% interval with half-width t(0.975, m−1) × √[(1−m/N) s² / m], where s² has denominator m−1. Zero-width intervals count. Endpoints use an absolute tolerance of 10⁻¹². The finite correction is exact for the variance of an unfiltered sample mean with fixed scores under simple random sampling. The t interval is approximate. All t quantiles are checked by integrating the transformed t density.

Report signed bias relative to each layout's own finite target, root mean squared error (RMSE), mean width, number issued and number covering. Conditional coverage divides hits by intervals issued. Joint success divides hits by attempts. Pool the counts before forming ratios. Blanks mean the denominator is zero or a quantity is inapplicable.

Let πᵢ be the fraction of eligible subsets containing animal i at fixed layout and size. Check that Σ πᵢ dᵢ / m equals the enumerated mean. When every πᵢ is positive, also compute the Horvitz–Thompson estimate Σ(included) dᵢ / (N πᵢ). Its mean error must vanish over eligible subsets. The correction uses knowledge of the full panel and eligibility design. It gives no guarantee after retraining or for animals absent from the archive. Compare RMSE only on matching denominators.

A separate exact reference targets the integer number K of winning animals. If x wins are observed in a subset, keep K when both inclusive tails of Hypergeometric(N, K, m) at x are at least 0.025. All comparisons use integer products. Uniform sampling without replacement guarantees at least 95% coverage before filtering. This reference measures a different quantity from the mean loss contrast. Selection can change its coverage. No fictitious observations or normal draws enter either calculation.
