# Phase 33 · Is the UK dependency on goat 99030 an accident of the split?

[Decision record](phase33_plan.md) · [Exact fractions](../tables/33_exact.csv) · [Design summaries](../tables/33_summary.csv) · [Figures](../figures/README.md) · [Code](../src/phase33.py)

**All three previously published UK partitions had the same failure. Across all possible assignments under the original randomization rule, the probability of that failure is 48.19%.** In those assignments, no ten-draw sample of the nine other goats permits both selection procedures to run. This is a frequent feature of this archive and this evaluation design. It does not hold for every partition.

The analysis uses the 232 UK calls from ten goats with both isolation and food-frustration recordings. Goat 99030 supplied 146 of 166 isolation calls and 17 of 66 frustration calls. All nine other animals together supplied the remaining 20 isolation and 49 frustration calls. No new recordings, animals, labels or acoustic measurements enter this analysis. We count whether the training sets contain the classes required by the evaluation. We do not measure prediction accuracy here.

## Main results

Keep the original four outer and three inner folds fixed **after** assigning them to the ten-goat panel. Next consider omitting goat 99030. An assignment includes both the whole-goat inner splits and the file-based splits derived from them. A paired evaluation requires that both rules can run in every required fold, as in [A27](../../audit/docs/selection.md).

| Fate of an assignment without 99030 | Exact share under the design | Observed among 4,096 seeded assignments |
|---|---:|---:|
| No nonempty subset of the other goats can support both rules | 48.1870% | 1,934 (47.22%) |
| Some proper subset works but all nine together fail | 26.8243% | 1,126 (27.49%) |
| All nine together work | 24.9887% | 1,036 (25.29%) |

These events partition the assignment space. The middle row arises because the A27 rule skips empty outer test folds. Removing all test animals of a problematic outer fold can remove a required comparison. A successful smaller subset can therefore cover a different population of test animals. Passing with nine active goats does not imply passing with every smaller set.

For the first row, the seeded estimate has a nominal 95% Wilson interval of **45.69% to 48.75%**. This describes how accurately the 4,096 assignments estimate the known design probability. It does not describe statistical uncertainty across herds or farms. The [three earlier assignments](../tables/33_original.csv), seeds 190037 through 190039, were checked separately. They are excluded from the 4,096 assigned for this study.

### How often would an animal resample work?

The preceding table counts assignment types. This table asks about a random assignment together with a particular rule for selecting the animals in it. Exact probabilities average over both sources of variation where relevant.

| Animal composition | Both rules required | Whole-goat rule alone | Seeded estimate for both |
|---|---:|---:|---:|
| All nine others active, no 99030 | 24.99% | 100.00% | 25.29% |
| Ten draws conditional on 99030 being absent | 13.04% | 97.11% | 13.21% |
| Draw ten times from all goats, then delete 99030 | 11.69% | 94.49% | 11.85% |
| Ten draws conditional on 99030 being present | 98.05% | 98.56% | 98.06% |
| Ten draws without conditioning | 68.41% | 98.05% | 68.48% |

The whole-goat control retains the same outer animals, inner grouped assignments and animal samples. We omit only the extra requirement that file-based validation also run. Consequently its feasible set must contain the paired feasible set. The difference quantifies how often the additional file evaluation blocks the comparison. It cannot establish that one classifier predicts better.

The distinction is pronounced when all nine others are active. Every one of those whole-goat assignments still works. Adding the file comparator prevents roughly **75.01%** of those evaluations. The file assignment precisely matches the original validation counts by class and fold, but those counts can become misleading as soon as all calls of an individual are removed. No fitting algorithm can recover a missing training class under the original rules.

The conditional absence result of 13.04% still uses ten draws from the nine other goats. Deleting 99030 from an unrestricted draw can leave fewer than ten indices. The two operations produce different probabilities. Both retain the original fold assignments. [Phase 32](../../refits/docs/phase32.md) instead rebuilt the validation folds after identifying the active animals.

## Calculating the design probabilities

### 1. Average over original outer and inner assignments

The [A19 selection code](../../audit/src/selection.py) first partitions the ten goats into outer groups of sizes 3, 3, 2 and 2. All goats have both labels, so no initial class filter rejects an allocation. Under uniform shuffling there are

$$
\frac{10!}{(3!)^2(2!)^2\,2!\,2!} = 6{,}300
$$

equally likely outer groupings after removing interchangeable group labels. Each outer development panel has seven or eight animals. The seven-goat panels allow 105 equally likely grouped inner arrangements of sizes 3, 2, 2. The eight-goat panels allow 280 arrangements of sizes 3, 3, 2. The feasibility check is invariant to renaming folds of equal size. No fitted scores, tree seeds or ordering of the candidate models enter the count.

For each grouped inner arrangement, the file procedure permutes fold indices separately among the observed calls of each label. This preserves the original class counts. Fix one outer development panel, one label and an active set of IDs. Let $N$ be the number of files with the label in the original development panel. Let $m$ be the number still active and $c_j$ the number originally assigned to validation fold $j$ for that label.

For the class to appear in every required training set, its active files must occupy at least two validation folds. If $m>0$, placing all active files in any one fold gives disjoint failure events. The pass probability is

$$
1-\frac{\sum_{j=1}^3 \binom{c_j}{m}}{\binom{N}{m}}.
$$

For $m=0$ use zero. A binomial coefficient with $m>c_j$ is zero. Within a grouped assignment the file permutations for the two labels are independent, so multiply their pass probabilities. The whole-goat rule also requires active animals in at least two grouped validation folds. Since every active goat has both labels, this is sufficient. Multiply by that indicator for the paired rule, then average the product over grouped inner assignments. The control averages just the indicator. This calculation preserves the dependence between the rules through shared class counts.

Denote the resulting probability for outer test group $f$ by $p_f(X)$, where $X$ is the set of active goats. Set it to one for an empty outer test, following A27. Given a fixed outer grouping and a nonempty $X$, the inner randomizations are independent between outer panels. The probability of completing the evaluation is the product of the four $p_f(X)$. An entirely empty sample has no score and never passes.

### 2. Count which assignments fail for every subset

The event of interest is stronger than the failure of one particular animal resample. We want the probability that **no** nonempty set of the remaining nine goats works under one common assignment. Different active sets on the same assignment are dependent. Multiplying their marginal failure probabilities would be incorrect.

Each outer group still contains at least one goat after removing 99030. If a subset works, adding animals inside already occupied outer groups preserves every required training class and cannot introduce a new outer test. We can therefore restrict the search to the 15 nonempty unions of the four remaining outer groups. Unions of feasible collections are feasible, as every active test had its requirements met in at least one constituent collection. This gives a unique largest feasible collection, allowing the empty collection when no test works.

For any set $K$ of outer groups, imagine that the groups in $K$ are forced active and their own requirements waived. Write $Q(K)$ for the probability that no further groups can be added in a feasible extension. Let $X_T$ contain the non-donor animals of the groups in $T$. Start with $Q(\{1,2,3,4\})=1$ and work downward.

$$
Q(K)=1-\sum_{T\supsetneq K} Q(T)\prod_{f\in T\setminus K}p_f(X_T).
$$

For a particular larger $T$ to be the largest extension, each group newly added to $K$ must work at $X_T$. No groups outside $T$ may extend it. The first event uses only the inner assignments of the newly added groups. The second uses only groups outside $T$. These are independent under the specified assignment rule. Distinct largest extensions are mutually exclusive. This establishes the recursion without assuming independence across animal subsets. Averaging $Q(\varnothing)$ over the 6,300 groupings gives the primary 48.1870% result.

### 3. Weight subsets by the number of ordered draws

For an active set of exactly $k$ specified IDs, the number of ten-draw sequences that contain every one of them and no others is

$$
w(k)=\sum_{j=0}^{k}(-1)^{k-j}\binom{k}{j}j^{10}.
$$

Conditional absence uses weight $w(k)$ on non-donor subsets and denominator $9^{10}$. Deleting every 99030 entry after drawing uses $w(k)+w(k+1)$ on those same subsets and denominator $10^{10}$, because 99030 can be absent or present before deletion. The all-donor sequence leaves no active goat and fails. For conditional presence the denominator is $10^{10}-9^{10}$. We used these exact ordered counts for all subsets. Multiplicities affect fitted scores, but only the presence of an animal affects class feasibility.

## Verification and scope

- Two calculations used the same finite design law. The first used floating-point probabilities and summed over all groupings. The second scaled probabilities to integer counts using common denominators, then reduced the final fractions. The twelve aggregate estimates agreed to within $3\times10^{-16}$ in the release environment. The [exact fractions](../tables/33_exact.csv) have numerators and denominators too large for ordinary spreadsheet precision. Import them as text or arbitrary-precision integers.
- Independently, we ran the original A19 assignment procedure with seeds 330000 through 334095. Each assignment was checked on all 1,023 nonempty ID subsets. There were no rejected assignments. For each, an additional calculation repeatedly removed infeasible active outer groups until stable. It always agreed with direct subset enumeration about the existence of any feasible non-donor sample. Direct checks using observation-level arrays also matched the subset masks for the first four and last new seeds and the three original seeds.
- Seed-based uncertainty describes numerical variation only. The [summary](../tables/33_summary.csv) uses Wilson intervals for assignment proportions and normal Monte Carlo intervals for mean support. The latter use the empirical SD of the assignment-level probabilities divided by 64. Three strict-only exact values fell outside their corresponding nominal 95% Monte Carlo ranges. Relative to exact values, the estimates for conditional absence, post-draw removal and conditional presence differed by +2.14, +2.16 and −2.29 Monte Carlo standard errors, respectively. The intervals are pointwise. The exact design means are primary.
- The calculation treats A19 permutations as uniformly random, independently for each label within each development panel. Its exact fractions describe this ideal permutation law. Frequencies across software seeds may differ. Feasibility is necessary for training under these rules. It does not guarantee numerical convergence, accurate predictions or transfer to a new farm.

## Reproduction and files

From the repository root run `python partitions/src/phase33.py` to regenerate all five tables. Run `python partitions/src/phase33.py --check` to recompute them and compare with the committed tables. The required measurement files are [UK calls](../../results/UK_calls.csv) and [earlier containment flags](../../results/UK_near_duplicates.csv).

The [assignment table](../tables/33_assignments.csv.gz) gives the 4,096 seeded designs. The [original table](../tables/33_original.csv) reports the three earlier seeds separately. The [grouping table](../tables/33_groupings.csv.gz) averages all possible inner choices conditional on each outer grouping. Its four outer masks use the increasing ID order returned by the A19 data reader, with the lowest ID occupying the least-significant bit.

The `paired` rule requires both selectors and `strict` requires the whole-goat selector only. The field `zero_absent` means there is no feasible donor-absent subset. The field `all_nine` tests the full non-donor set. The `absent`, `remove`, `any` and `present` fields describe the four sampling rules above. Columns ending in `_ordered` count successful ordered samples. The `lo` and `hi` fields describe uncertainty in the seeded estimate. The `q025` and `q975` fields describe the distribution across assignments.
