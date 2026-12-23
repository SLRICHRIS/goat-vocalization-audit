# Phase 40 · Exact support for eight Italian contexts

[Decision record](italy_plan.md) · [Computation](../src/italy.py) · [Designs](../tables/40i_designs.csv) · [Carrier counts and failure probabilities](../tables/40i_labels.csv) · [Assignments](../tables/40i_assignment.csv)

**All four Italian layouts are effectively at the ceiling for training-class availability.** A constrained three-fold optimum exists, but the difference from standard GroupKFold is only about 1.50 × 10⁻¹⁴ in failure probability. This is a mathematical check on a large number of recorded groups. It provides no reason to expect better prediction.

## Data and design

The [archived group table](../../results/IT_groups.csv) links 4,147 VOCAPRA files into 849 recording groups. The groups represent filename stems joined where the original audit found a direct audio match. There are eight context labels. Only one group contributes two labels, feed distribution and presence of unknown visitors. Social isolation has 146 calls in 50 recording groups. These are proxies for recording sources. The archive does not establish the number of independent goats, farms or sessions.

Consider 849 draws with replacement from 849 groups. A sampled group brings every linked file and keeps its fold. A fit must retain all eight training labels. Empty tests are skipped. This is a **single** group-wise validation design. There is no acoustic refitting in this experiment. These probabilities are conditional on the observed assignments and a uniform sampling rule for source groups.

| Group allocation | Groups per fold | Fewest training carriers for any class | Guaranteed deletions | Failure probability |
|---|---|---:|---:|---:|
| GroupKFold | 283, 283, 283 | 31 | 30 | 2.07376 × 10⁻¹⁴ |
| StratifiedGroupKFold | 282, 284, 283 | 32 | 31 | 9.57292 × 10⁻¹⁵ |
| Certified three-fold | 283, 283, 283 | 33 | 32 | 5.71404 × 10⁻¹⁵ |
| Original five-fold | 170, 168, 170, 170, 171 | 38 | 37 | 1.81026 × 10⁻¹⁷ |

The guaranteed deletion count gives the largest number of arbitrary removals that must leave each original training set with every label. The five-fold layout changes both the training size and number of fits. Keeping it is a practical choice given the negligible class-loss risk. Class overlap, recording ambience and label meaning still require independent attention.

## How to verify the result

Let $N=849$, $d=N$, and $Q(r)=(N-r)^d$. For class $j$, $m_j$ groups carry the label, with $a_{jh}$ in each of $k$ folds. Failure means that all active carriers of the label lie in at most one fold. The number of failed ordered draws for that class is

$$
F_j = \sum_h Q(m_j-a_{jh})-(k-1) Q(m_j).
$$

The subtraction corrects the repeated count of draws with no active carrier. The exact union across labels uses [multiclass inclusion–exclusion](multiclass.md). It retains shared groups. The implementation checks that the joint failure lies between the largest marginal and their sum. A second calculation conditions on whether the mixed group is active. When absent, exclude that group and apply the single-label expressions to the exclusive carriers. When present, each shared label needs a sampled carrier outside the mixed fold. For each set of $r$ excluded exclusive groups, $Q(r)-Q(r+1)$ counts draws containing the mixed group. Both calculations agree as integers for every reported assignment. All large counts in the tables should be read as text before conversion to arbitrary-precision integers.

## Why the three-fold result is optimal for this archive

The proof concerns success probability alone. It also establishes an upper bound without imposing equal fold sizes. It is specific to the observed incidence structure and the prescribed sampling law.

1. **Construct a feasible candidate.** Balance the number of carriers for each class as evenly as possible among three folds. Put the mixed group into fold zero without loss of generality. There are 213 label-count tables with 283 distinct groups per fold under this convention. For a fixed multiset of balanced per-class counts, all classes except the two sharing one group are disjoint. Permuting a disjoint class’s fold counts leaves the union probability unchanged, as every such permutation preserves the class’s polynomial of avoided set sizes. For either shared class, swapping the two non-mixed folds also leaves the union unchanged. Check all four choices of how many carriers of each shared label lie in fold zero. Each is attainable with 283 groups per fold. Let $U$ count failed orders of the best such choice.
2. **Restrict any competing global optimum.** Even when group-size constraints are relaxed, every candidate with failure count at most $U$ must have at least 33 carriers of each label outside every fold. Missing the outside carriers is itself a failure, and $Q(32)>U\ge Q(33)$. Every pair of labels shares at most one group.
3. **Bound overlap of failures.** Fix one class $j$. Each of its three confinement events excludes some $r$ groups. Intersecting it with a confinement event for a different class excludes at least 32 additional groups, so the intersection is at most $Q(r)(1-32/N)^d$. Since $Q(r)\le F_j$, the overlap of the failure of class $j$ with any other class’s failure is at most $63(1-32/N)^d F_j$ by the union bound. The multiplier is below $4.30\times10^{-13}$.
4. **Rule out unbalanced classes.** Convexity of $Q$ gives a minimum $B_j$ at balanced counts. Enumerating all unordered nonnegative triples summing to $m_j$ gives the smallest failure count $C_j$ outside those balanced permutations. For every class, $(C_j-B_j)/C_j>0.20$. Thus if the class is unbalanced, replacing its assignment by balanced counts removes a larger marginal failure mass than could have overlapped with other labels. Keeping the mixed group fixed, move only exclusive carriers. This leaves every other class unchanged and strictly reduces total failure. Writing $\epsilon=63(1-32/N)^d$, the decrease in the union is at least $(1-\epsilon)F_j-B_j \ge (1-\epsilon)C_j-B_j>0$. In this step the fold-size restrictions are relaxed. It follows that every unconstrained optimum is balanced for every label.
5. **Restore equal sizes.** The unrestricted best was realized in step 1 with equal sizes. It therefore attains the constrained optimum too. The [four mixed-fold alternatives](../tables/40i_variants.csv) differ at precision beyond the displayed probabilities. Integer comparison selects 63 feed-distribution and 30 visitor groups in the mixed fold. Ties among individual group identities remain. A deterministic largest-first assignment uses remaining carrier quotas to improve call balance. No optimality for call balance is claimed.

The decisive inequality in the [certificate](../tables/40i_certificate.csv) are tested with integer arithmetic. The improvement is numerically small. A class-availability optimum cannot by itself resolve dependence among recordings or tell us whether a model would transfer to a new animal.

From the repository root run `python generalization/src/italy.py --check` to recompute the design, verify the second count and compare all five exports.
