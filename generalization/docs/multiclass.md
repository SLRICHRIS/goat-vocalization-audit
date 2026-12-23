# Phase 40 · Exact training-class coverage with three goat call contexts

[Decision record](multiclass_plan.md) · [Code and checks](../src/multiclass.py) · [Search certificates](../tables/40m_panels.csv) · [Design comparisons](../tables/40m_designs.csv) · [All admissible type tables](../tables/40m_patterns.csv)

**The optimizer found a provable three-fold maximum, but the practical gain in this UK panel was small.** With all 19 goats, the exact probability that the training sets would retain all three contexts was **99.992235%** at the optimum. The corresponding average over all eligible animal shuffles was **99.977257%**. The gain was **0.014977 percentage points**, or about 1.50 fewer failures per 10,000 possible resamples in expectation. We counted probabilities analytically. We did not collect or generate 10,000 new observations.

A further distinction matters. In the selected design, the three validation folds contained 6, 6 and 7 goats, yet they contained **153, 15 and 16 isolation calls**. Balancing the animals contributing each context does not equalize the number of recorded calls or guarantee useful classification.

## Data and question

The [archived UK measurements](../../results/UK_calls.csv) contain 361 recordings. We excluded all four members of the [two earlier flagged pairs](../../results/UK_near_duplicates.csv) using the existing containment flag. Here we retain all three original context labels, including food anticipation. This differs from the two-context panel used in [Phase 35](../../partitions/docs/phase35.md). The denominator for the 146 isolation calls from goat 99030 therefore changes from 166 in that ten-goat panel to **184** in this 19-goat panel.

| UK panel | Animals | Recordings | Anticipation calls / IDs | Frustration calls / IDs | Isolation calls / IDs |
|---|---:|---:|---:|---:|---:|
| All screened calls | 19 | 357 | 93 / 13 | 80 / 13 | 184 / 16 |
| Remove 99030 and rebuild | 18 | 140 | 39 / 12 | 63 / 12 | 38 / 15 |
| Goats recorded in all three contexts | 8 | 302 | 81 / 8 | 57 / 8 | 164 / 8 |

These panels overlap. Only the first is primary. The second excludes a previously identified high-volume contributor, and the third tests the special case where every animal supplies every label. We used no inferred labels, synthesized calls or synthetic groups.

This analysis studies the feasibility of **one grouped validation scheme**. There is no outer holdout here. If used within nested model selection, the allocator must receive only the development animals for the applicable outer test. This is an analysis of label availability alone. The model refits in Phase 38 use the earlier binary outcomes.

## Exact support for an arbitrary number of classes

Let $n$ denote the observed animals and let $d$ be the number of independent, uniform ID draws with replacement. Here $d=n$. Drawn copies stay in their animal's original fold. A draw succeeds if each nonempty validation fold has a complementary training set containing every class. Empty validation folds are skipped. A validation fold with a single label can contribute to a pooled score.

For class $c$, let $D_c$ contain all animals contributing that class, and $D_{cf}$ those in fold $f$. Let $k_c$ count folds with at least one original carrier of $c$. Define $I(E)$ to equal one if the draw avoids all IDs in $E$. Every class must occur in at least two **occupied** folds. If absent, the class prevents every fit. If confined to one fold, holding out that fold removes it. Conversely, if represented in at least two folds, removing any one fold leaves the class available.

For each class with $k_c \ge 2$ its success indicator is

$$
H_c=1-\sum_{f:D_{cf}\ne\varnothing}I(D_c\setminus D_{cf})+(k_c-1)I(D_c).
$$

If no carrier appears, all $k_c$ confinement indicators are one and the correction cancels their multiple count. If one fold alone contributes, exactly one confinement indicator is one. If two or more contribute, all confinement indicators are zero. If any class originally has fewer than two carrier folds, the overall probability is zero.

Products of exclusion indicators obey $I(A)I(B)=I(A\cup B)$. Expand the product over classes, combining identical exclusions with integer coefficients $w_E$. The exact success numerator and probability are

$$
S=\sum_E w_E(n-|E|)^d,\qquad P=S/n^d.
$$

For several assignments required on the same draw, multiply **all** class-by-assignment indicators before counting. Multiplying their marginal probabilities would disregard the common animals. For an animal $i$ omitted on every draw, replace $E$ by $E\cup\{i\}$ in the sum and divide by $(n-1)^d$. For the conditional probability given presence, subtract the omitted numerator from $S$ and divide by $n^d-(n-1)^d$.

### Factoring the count

Connect two labels when at least one ID contributes both. Distinct connected components have disjoint carrier sets. Within a component, retain exact sets until all its indicators are combined. Then group coefficients by exclusion size into a polynomial. Across components multiply the polynomials, since disjoint exclusion sizes add. Apply the power formula only at the end. This algebraic factorization handles many single-class groups efficiently without assuming independent event probabilities. The number of exclusions can still grow exponentially for dense overlaps.

## Exact optimization and what the certificate covers

Represent each animal by the nonempty set of labels it contributes. There are at most $2^C-1$ types for $C$ labels. All permutations of IDs with the same type leave the unconditional probability and the minimum conditional probability over single-ID absences unchanged. A type table records the numbers of animals of each type in each fold.

1. Enumerate all nonnegative integer type tables with the observed type totals. Require three fold sizes differing by at most one and original coverage of every class in each validation fold.
2. Remove duplicate permutations of equal-sized rows. Compute $S$ by exact integer operations and maximize it. Among maximizers, prefer the highest minimum conditional success given one ID absent throughout. Use lexicographic order to break any remaining tie.
3. Draw eight seeded initial assignments of the real IDs to the chosen type slots. From each start, swap two IDs of identical type across folds until no pair improves the call-balance score. Select the best result. The balance score is the mean over contexts of total variation distance between each context's call shares and a uniform distribution on folds. **This last step is heuristic.** It keeps the exact class-availability optimum fixed.

Rows are ordered by nondecreasing fold size. For type counts $m_t$, table entries $a_{ft}$, multiplicities $u_s$ of fold sizes and multiplicities $v_r$ of identical complete rows, the number of distinct labelled animal assignments represented by the table is

$$
W=\frac{\prod_s u_s!}{\prod_r v_r!}\,
\frac{\prod_t m_t!}{\prod_{f,t} a_{ft}!}.
$$

The first factor restores permutations of equal-sized rows. The second assigns distinct animals to their slots. Thus the exact shuffle mean is $\sum W S/(n^n\sum W)$ with sums over admissible tables. Averaging tables equally would describe a different experiment. Using any fixed order of the three fold sizes gives the same probabilities because permuting fold labels preserves success.

| Panel | Sizes | Balanced assignments | Eligible assignments | Distinct type tables | Assignments at optimum |
|---|---|---:|---:|---:|---:|
| All | 6 / 6 / 7 | 46,558,512 | 46,551,648 | 4,519 | 420 |
| Without 99030 | 6 / 6 / 6 | 17,153,136 | 17,147,592 | 1,421 | 45,360 |
| All contexts per goat | 2 / 3 / 3 | 560 | 560 | 1 | 560 |

| Panel | Minimum | Weighted mean | Maximum | Worst conditional support at optimum |
|---|---:|---:|---:|---:|
| All | 99.848625% | 99.977257% | 99.992235% | 99.980918% |
| Without 99030 | 99.848013% | 99.951488% | 99.985055% | 99.969450% |
| All contexts per goat | 99.920261% | 99.920261% | 99.920261% | 99.772360% |

Every panel had just one maximizing type pattern up to the permitted permutations. Thus the second criterion broke no primary ties. In the complete subset there is only one type. Its support is exactly $1-(2^8+3^8+3^8)/8^8$ because the only failures put all eight draws in one fold. The global certificates cover the first two objectives inside the prescribed fold constraints. They do not cover looser size constraints, alternative sampling distributions, call balance, outer partitions, predictive performance or estimation error.

### The winning UK assignment

The following table shows how the chosen assignment simultaneously distributes label carriers and concentrates calls. The minimum number of training carriers over all holdouts and labels is eight.

| Held-out fold | Goats | Anticipation IDs / calls | Frustration IDs / calls | Isolation IDs / calls |
|---|---:|---:|---:|---:|
| 0 | 6 | 4 / 60 | 4 / 27 | 6 / 153 |
| 1 | 6 | 4 / 21 | 5 / 31 | 5 / 15 |
| 2 | 7 | 5 / 12 | 4 / 22 | 5 / 16 |

The carrier matrix is available in [fold counts](../tables/40m_carriers.csv) and the actual IDs in [all assignments](../tables/40m_assignments.csv). Goat 99030 alone supplied 217 of 357 calls. Removing it and recomputing the allocation leaves 18 goats and 140 calls. Holding the original allocation fixed and requiring all 19 draws to omit this animal instead gives 99.980918% support. The rebuilt 18-goat design uses 18 draws, a different target.

## Comparison with observed baselines

GroupKFold and StratifiedGroupKFold run without shuffling. They may return unequal numbers of goats per fold. Shuffled takes one animal permutation accepted only when all original validation folds cover all labels. Repeated requires the first five accepted partitions jointly on one draw. Balance searches eight such starts, permitting swaps across types when validation coverage is retained. Types is the first assignment before balancing within the winning type table. Leave-one-out holds out each animal separately and changes the number of fits and the training fraction. Reported fit counts are per candidate on the original panel, before resampling.

| Rule | All 19 | Without 99030 | Complete 8 | Worst omission, all 19 | Minimum training carriers, all 19 | Fits, all 19 |
|---|---:|---:|---:|---:|---:|---:|
| GroupKFold | 99.891292% | 99.954400% | 99.570262% | 99.696333% | 6 | 3 |
| StratifiedGroupKFold | 99.921998% | 99.956888% | 99.570262% | 99.783345% | 6 | 3 |
| Shuffled | 99.966565% | 99.922433% | 99.920261% | 99.906941% | 7 | 3 |
| Repeated | 99.905634% | 99.682171% | 99.621177% | 99.794304% | 7 | 15 |
| Leave-one-out | 99.999986% | 99.999906% | 99.999952% | 99.999963% | 12 | 19 |
| Balance | 99.963671% | 99.975332% | 99.920261% | 99.899756% | 7 | 3 |
| Types | 99.992235% | 99.985055% | 99.920261% | 99.980918% | 8 | 3 |
| Optimized | 99.992235% | 99.985055% | 99.920261% | 99.980918% | 8 | 3 |

The primary gain was **0.100942 percentage points over GroupKFold** and **0.028564 points over Balance**. Average class imbalance fell from 32.03% for Types to 28.94% for Optimized. Balance achieved 24.58% at lower support. The mean of the five individual repeated probabilities was 99.980322%, higher than their joint success of 99.905634%. Leave-one-out had the highest probability but a larger fit budget. On both incomplete panels, some of its original validation folds lack a context, although every required training complement contains all contexts.

All **360** panel-by-rule-by-animal single deletions preserved training coverage when every other animal remained. As the conditional probabilities show, draws from the remaining IDs can still fail if they omit additional animals. The [full omission table](../tables/40m_conditional.csv) separates these two questions.

## Reproduction and numerical checks

From the repository root with the pinned dependencies, run

~~~sh
python generalization/src/multiclass.py
python generalization/src/multiclass.py --check
~~~

The second command recomputes and verifies all six tables. No raw synthesis, audio processing or model fitting is needed. The checks include the following.

- **Assignment cardinality.** Independently assign each animal to each available fold in a counting recurrence, tracking the three fold loads and sets of observed contexts. This reproduces the weighted number of admissible assignments.
- **All 5,941 patterns.** For each of the $2^9$ possible fold-by-context availability masks, count ordered draws restricted to that mask. This count is the number of permitted IDs raised to the panel size. Invert the subset sum on the nine-bit Boolean cube to recover the success count, checking every type pattern independently of the exclusion-set recursion.
- **All 24 named designs.** Explicitly test each nonempty subset of active IDs, examining every nonempty holdout and its actual training complement. Weight a fixed subset of size $s$ by the onto-count recurrence $T(d,s)=s[T(d-1,s)+T(d-1,s-1)]$ with $T(0,0)=1$ and zero for impossible arguments. All **6,293,480** design-subset combinations reproduce the integer success and omission counts.
- **Binary reduction.** Each pair of real UK contexts retains every goat with at least one of those labels. The general formula matches the [Phase 35 binary formula](../../partitions/src/assignment.py) on 30 fixed assignments and both optimum numerators for each of the three pairs.

Use the exported support and balance fields as fractions. Read large integer fields as strings before conversion to arbitrary-precision integers. In the search tables, a type mask gives weight 1 to anticipation, 2 to frustration and 4 to isolation. Add the weights for the labels supplied by an ID. Table rows are separated by vertical bars and columns follow the listed type-mask order. Fold, assignment-repeat and seed conventions are fixed by the [decision record](multiclass_plan.md). The omission numerator has denominator $(n-1)^n$.

For other observed development data, the function **support_count(counts, fold, draws=None)** takes one integer count row per group and one column per label, plus a single integer fold per group. The return value is the integer numerator, with denominator $n^d$. The function **optimize(counts, seed=500100, starts=8)** returns the fold vector, best success numerator and best worst-omission numerator. The exact enumeration is intended for modest numbers of groups and incidence types. When each class has at least three carriers, it is still necessary to check whether a joint feasible allocation exists. The solver rejects infeasible designs.
