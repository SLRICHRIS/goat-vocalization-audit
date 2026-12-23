# Phase 35 · How often could any fully grouped nested design work?

This diagnostic was added after the [main analysis plan](phase35_plan.md) for context. It uses only the observed animal IDs and labels. It asks how often the resampled animals could support every required fit if both outer and inner fold sizes were free to change. No acoustic model was trained for this calculation.

**Przewalski’s horse has the lowest ceiling at 99.7356%.** Even with the most permissive fully grouped design, about 2.64 in 1,000 resamples cannot support a complete nested analysis. Larger failure rates under grouped designs on the same resamples reflect how those designs hold animals out together. This comparison concerns class availability alone.

## Conditions and proof

Draw $n$ times independently and uniformly with replacement from $n$ observed animals. Each selected animal brings all its observed calls. All copies of an ID stay together. An active animal appears at least once. Every active animal enters an outer test set and, in each development set containing it, an inner validation set. Empty holdouts are skipped. Every required training set needs both classes. Single-class holdouts can contribute to a pooled score.

**Necessity.** Each label needs at least three distinct active animals. A missing label already fails the training requirement. If just one animal contributes the label, holding it out for testing removes the label. With two contributors, either a test set contains both, or a test set removes one and an inner validation set can remove the remaining contributor. Either way a required fit fails. This argument applies to any complete nested whole-animal partition.

**Attainment.** Leave one animal out (LOAO) at both levels. Each outer training set excludes one animal and each inner training set excludes two. With three distinct contributors per label, at least one remains for every required fit. Thus the probability of having three or more active animals per label is an attainable ceiling when fold sizes are unrestricted.

The Phase 35 benchmark keeps four outer folds and uses LOAO only inside the development set. For that comparator, each nonempty outer test must leave at least two distinct active contributors per class. A test fold can remove several contributors at once. Fully nested LOAO changes the number of fits and the training fraction. Its ceiling need not be attainable with four outer folds. The argument also excludes file-level inner splits, which can put the same animal on both sides, and does not bound predictive accuracy.

## Results

The last column reports the probability of structural failure as a fraction of ordered draws. Small probabilities remain visible even where success would round to 100%.

| Panel | Animals | Only label 0 | Only label 1 | Both | Failure probability |
|---|---:|---:|---:|---:|---:|
| Cow/cattle | 32 | 11 | 3 | 18 | 5.456 × 10⁻¹¹ |
| Goat | 19 | 6 | 0 | 13 | 4.878 × 10⁻⁶ |
| Horse | 18 | 2 | 4 | 12 | 2.189 × 10⁻⁷ |
| Pig | 30 | 3 | 1 | 26 | 1.584 × 10⁻²¹ |
| Przewalski’s horse | 15 | 6 | 5 | 4 | 2.644 × 10⁻³ |
| Sheep | 34 | 12 | 3 | 19 | 1.555 × 10⁻¹¹ |
| Wild boar | 19 | 7 | 0 | 12 | 3.664 × 10⁻⁵ |
| UK paired | 10 | 0 | 0 | 10 | 4.600 × 10⁻⁶ |
| UK nine | 9 | 0 | 0 | 9 | 4.741 × 10⁻⁵ |

Labels 0 and 1 are negative and positive for the seven valence panels, food frustration and short isolation for the UK panels. UK nine excludes 99030 before resampling and uses nine draws from nine animals (69 calls). UK paired uses ten draws from ten animals (232 calls). The two UK panels and the goat valence task overlap.

## Exact counts and checks

The [calculation](../src/ceiling.py) tracks the number of distinct animals already drawn of each type. From a state with $k$ active animals, there are $k$ ways to draw a previous ID and one way to draw each remaining ID. Counts sum to $n^t$ after each step $t$. At step $n$, sum counts in states meeting the two thresholds. For fully paired panels the failure count reduces to $n+\binom{n}{2}(2^n-2)$ by counting sequences with one or two distinct IDs.

An independent check evaluated actual training sets for every nonempty active subset of 9, 10 and 15 animals (34,301 subsets total). Each subset of size $k$ receives weight $\sum_{j=0}^k(-1)^{k-j}\binom{k}{j}j^n$ by inclusion–exclusion. Every pass/fail decision matched the threshold rule. The weighted counts matched the integer recurrence exactly. The [CSV](../tables/35_ceiling.csv) gives exact numerators and denominators, rounded probabilities and the three independently verified totals. These are conditional probabilities for the observed panels, with no inference about future animals.

From the repository root, regenerate the CSV and verify it with

```bash
python partitions/src/ceiling.py
python partitions/src/ceiling.py --check
```
