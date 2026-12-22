# How often can the evaluation run?

**Decision record.** This extra calculation followed a feasibility pilot with the observed ID lists and preceded the new model results. The original A19 and A27 results were known. We calculated the probability of meeting the archive’s class and fold requirements under repeated sampling of whole animals. The calculation depends only on observed IDs, labels, the existing fold assignments and the resampling rule. It never predicts the outcome of a failed fit.

We fixed three checks. First, compute the exact support for each original partition and their intersection in each of seven species. Second, verify the two most fragile cases by enumerating all nonempty subsets of animal IDs. Third, apply the paired-goat redesign with and without 99030 to the same original ten-draw resampling space. We will check observed eligibility flags against each set of rules. The exact probabilities describe these sampling designs only. They say nothing about expected accuracy or the number of independent farms.

[Exact fractions and observed counts](../tables/support_exact.csv) · [Draw-level flags](../tables/support_draws.csv) · [Subset counts](../tables/support_subsets.csv) · [Verification code](../src/support.py) · [Original validation methods](../../audit/docs/selection.md)

## The main result

**The seven-species comparison can run in full on 56.0621% of its possible animal resamples.** The realized schedule supported 141 of 256 attempts (55.0781%). The difference between these two values is expected when using only a finite number of draws. The exact result follows from the allocation of recorded animals to labels and folds. No classifier or predicted probabilities enter its calculation.

| Fixed A19 task | Animals | First partition | All three together | Viable sets of draws out of 256 |
| --- | ---: | ---: | ---: | ---: |
| Cattle | 32 | 99.9902% | 99.9653% | 256 |
| Goat valence | 19 | 98.9807% | 95.7419% | 247 |
| Domestic horse | 18 | 99.3684% | 98.3876% | 254 |
| Pig | 30 | 99.9999% | 99.9997% | 256 |
| Przewalski’s horse | 15 | 80.5145% | 63.4815% | 164 |
| Sheep | 34 | 99.9891% | 99.9761% | 256 |
| Wild boar | 19 | 96.9630% | 93.8069% | 235 |
| **Seven species jointly** | **167** | **76.7695%** | **56.0621%** | **141** |

The last column requires all three partitions. A row for one species can remain usable even if another species fails for the same draw index. The joint result uses the seven fixed species separately. Each species receives its own independent set of animal draws. Each of its three partitions uses the *same* draw, so multiplying the three partition probabilities would be incorrect.

### UK isolation versus food frustration

Here the task changes from the protocol-assigned valence label to two specific contexts. Ten animals have calls in both. We start with the original A27 design of ten animal indices drawn with replacement. Compare the original first partition with the [Phase 32 leave-one-animal-out design](phase32_plan.md). The latter reconstructs the folds for the distinct animals present.

| Evaluation rule | Ordered selections with support | Exact probability | Scheduled successes |
| --- | ---: | ---: | ---: |
| A27 fixed first partition | 6,422,185,440 of 10,000,000,000 | 64.2218544% | 165/256 |
| Rebuild with all active goats | 9,999,954,000 of 10,000,000,000 | 99.9995400% | 256/256 |
| Rebuild after deleting every 99030 entry from those same draws | 9,997,938,720 of 10,000,000,000 | 99.9793872% | 256/256 |
| A27 fixed, conditional on 99030 never being drawn | 0 of 3,486,784,401 | 0% | 0/89 |
| Rebuild, conditional on 99030 never being drawn | 3,486,747,600 of 3,486,784,401 | 99.9989446% | 89/89 |

Deleting 99030 from an existing draw can leave fewer than ten indices, including repeated IDs. Conditioning on never drawing 99030 leaves ten indices drawn from the nine alternatives. The final two rows use the second question. The denominator counts ordered selections of the recorded animals, without creating new calls or measuring any new goats.

**Why the original design fails whenever 99030 is absent.** In the original first partition, the file-based inner procedure has three decisive training cells. Fold numbers below start at zero.

| Outer fold held out | Inner fold held out | Isolation recordings still in training | Animals supplying them |
| --- | ---: | ---: | --- |
| 1 | 2 | 9 | 99030 only |
| 2 | 1 | 7 | 99030 only |
| 3 | 2 | 11 | 99030 only |

When 99030 is absent, any test animal in fold 1, 2 or 3 triggers an unsupported fit. If all sampled animals instead fall in fold 0, the outer training set is empty. The same conclusion follows by checking all 511 nonempty subsets of the other nine goats. None qualify. This establishes a property of the original folds. It cannot establish whether the omitted goat is biologically necessary to detect isolation.

**Why rebuilding helps.** Every active goat supplies both labels. With three or more distinct goats, the outer test removes one goat and the inner test removes one further goat, leaving at least one paired training animal. Permuting the inner fold assignments within each class preserves those class counts on the distinct files. Multiplicity changes positive weights without making an observed class disappear. With fewer than three active animals, this procedure cannot complete both levels of validation. A mathematically feasible fit can still have only one training animal or make very poor predictions.

## Exact calculation for fixed folds

Consider one species with $n$ observed IDs. Each of the $n^n$ ordered selections of $n$ IDs with replacement is equally likely. Let $X$ be the set of distinct IDs present. Class availability depends on $X$ alone. The resulting fitted scores can also depend on multiplicities.

The original rules skip empty outer tests and admit two or three occupied inner folds. They require two classes in every necessary training fit and in the pooled evaluation. For each outer test ID set $O$, inner policy, held inner fold and required label, collect the IDs $D$ supplying that label to the corresponding inner training set. Define $A$ as the complement of $D$ in the species and $B=A\setminus O$. The rule fails if all sampled IDs lie in $A$ and at least one lies in $O$.

The indicator of passing this rule is

$$
1-\mathbf{1}\{X\subseteq A\}+\mathbf{1}\{X\subseteq B\}.
$$

This also handles empty inner validation folds. If the held inner fold is empty and a training label is missing, the entire outer development set lacks that label. Every occupied inner fold then encounters the same problem or there are too few occupied folds. If there is only one occupied inner fold, leaving it out empties the training set. A globally absent class also fails these rules for every occupied outer test.

The code multiplies all the required indicators, combining identical intersections as it goes. This works because being contained in two sets is equivalent to being contained in their intersection. For an intersection $Z$ the number of ordered selections it contains is $|Z|^n$. If $c_Z$ is its signed coefficient after expanding the product, the exact numerator is

$$
\sum_Z c_Z |Z|^n .
$$

The implementation uses integer bit masks and integer counts. For all three partitions jointly, we combine their restrictions before taking the sum. For independent species, we multiply their resulting probabilities. The seven-species joint numerator and denominator in the table are products of these integers. Keep the original CSV fields as strings or arbitrary-precision integers to avoid spreadsheet rounding.

### Independent verification

For the UK paired goats and Przewalski’s horses we separately examined every nonempty subset, directly checking which tests and training classes were present. A particular subset of size $k$ can arise in

$$
\sum_{j=0}^{k} (-1)^{k-j} {k\choose j} j^n
$$

ordered draws. This counts sequences that use every ID in the specified subset at least once. Uniform weighting of the subsets would give the wrong probability. The explicit enumeration found 438 supported subsets of 1,023 for the original UK comparison and 8,951 of 32,767 for the three horse partitions combined. Both weighted sums matched the corresponding integer intersection calculation exactly.

For a second check on the reconstructed UK rule, exactly ten samples use a single goat throughout. A further $\binom{10}{2}(2^{10}-2)$ samples use exactly two. These are all 46,000 failures in the ten-goat design. With the donor removed, count draws containing zero, one or two distinct other goats, allowing 99030 to appear any number of times. This gives 2,061,280 failures among the same ten billion ordered possibilities.

### Reproduction

From the repository root, rebuild with `python refits/src/support.py`. After the two phases have run, `python refits/src/support.py --check` verifies the files and compares the derived support flags with the A27 records, the Phase 31 training statuses and the Phase 32 paired replay. A numerical error in a supported fit would require separate investigation. Class availability cannot guarantee numerical convergence.

- In [support_exact.csv](../tables/support_exact.csv), `fixed` uses the original assignments, `rebuilt` includes every sampled goat and `remove99030` removes all entries for 99030 before building new folds. The `reps` field gives the original partition number or `all` for the full rule. The two redesigned UK rules each build one nested leave-one-out design. Conditions `present` and `absent` refer to the initial draw. Only `supported` and `attempted` are finite schedule counts.
- In [support_draws.csv](../tables/support_draws.csv), `fixed_all` requires every relevant partition and `donor` indicates the presence of 99030. Empty fields mark inapplicable comparisons.
- In [support_subsets.csv](../tables/support_subsets.csv), `active` counts distinct IDs before donor removal. A donor value of −1 means the task does not involve the UK goat intervention.
