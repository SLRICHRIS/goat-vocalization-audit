# Phase 40 · What changes when species and animals can both be absent?

[Decision record](hierarchy_plan.md) · [Exact counting code](../src/hierarchy.py) · [Within-species results](../tables/40h_within.csv) · [Whole-species results](../tables/40h_pooled.csv) · [Phase 35 reference](../../partitions/docs/phase35.md)

**A high average probability of training does not ensure that an entire comparison can run.** The optimized animal-level validation rule had 98.24% mean feasibility in Phase 35. Using one animal draw per species, the probability that *all seven species and all three layouts* have the required classes is **74.30%**. Requiring GroupKFold to work on the very same draws reduces this to **53.12%**.

A separate question concerns **one pooled classifier tested on species held out of training**. We studied how assigning species to validation pairs would affect training eligibility. Coordinating those pairs across the outer tests raises feasibility from **95.93%** for independently chosen pairs to **98.14%** when resampling species and animals. Holding out just one species at a time inside each outer test reaches **99.68%** at twice the inner fold count. The paired improvement arises almost entirely from which species are present. These are exact class-availability calculations. No classifier was trained for either calculation here.

## Data and design

We used the [2,592 screened OpenFARM calls](../../extension/tables/species_features.csv) from 167 animals across seven species and the [Phase 35 validation assignments](../../partitions/tables/35_assignments.csv.gz). Species-specific IDs identify the animals. The labels are the recorded positive and negative valence categories. The smaller UK context panels overlap the goat data and contribute no additional species. No new labels or synthetic calls were introduced.

Each animal brings every recorded call belonging to it. Every occurrence of an animal stays in the same fold. For species holdouts, all occurrences of that species stay together, regardless of which animals recur. We skip empty test folds. Each nonempty test requires both classes in its complementary training data, including the training sets for all active inner validation folds. A single-class test can contribute to a pooled score.

Three sampling rules make different claims about what is held fixed.

| Law | Species sampled | Animals sampled within species |
|---|---|---|
| Fixed panel | Each of the seven species appears once | Draw $n_s$ IDs uniformly with replacement in species $s$ containing $n_s$ observed animals |
| Redraw | Seven uniform species draws with replacement | For each occurrence draw $n_s$ IDs independently, pooling all occurrences of the same species before testing |
| Reuse | Same species law as redraw | Repeat the first animal sample whenever its species recurs |

All probabilities condition on these data and rules. The species draws are a mathematical stress test. We have no evidence that the seven species were selected at random from a biological population. No new species, animals or herds enter the analysis.

## A. Independent training tasks within species

Every animal's membership in the [four outer folds and corresponding inner splits](../../partitions/tables/35_assignments.csv.gz) remains fixed under resampling. The three outer layouts use the same drawn animal IDs. Each species must support every applicable fit across all three layouts. In the two species-resampling columns only represented species need to pass. The reference logistic regression has no inner selection stage.

| Rule | Mean, one layout | Mean, all three per species | All seven fixed | Redraw | Reuse | Redraw, also require Optimized |
|---|---:|---:|---:|---:|---:|---:|
| GroupKFold | 97.15% | 93.81% | 60.91% | 83.27% | 73.19% | 79.57% |
| StratifiedGroupKFold | 96.58% | 93.99% | 62.18% | 83.61% | 74.02% | 79.63% |
| Shuffled | 97.41% | 94.21% | 63.20% | 84.35% | 74.81% | 81.04% |
| Five repeated layouts | 92.08% | 85.71% | 24.97% | 63.69% | 44.77% | 63.02% |
| Inner leave-one-animal-out | 99.50% | 98.94% | 92.62% | 97.05% | 95.11% | 89.39% |
| Balance only | 97.14% | 94.43% | 64.29% | 84.86% | 75.64% | 81.12% |
| Optimal types only | 98.23% | 96.04% | 73.88% | 89.21% | 82.37% | 85.81% |
| Optimized | 98.24% | 96.11% | 74.30% | 89.39% | 82.66% | 89.39% |
| Fixed logistic, outer only | 99.98% | 99.95% | 99.64% | 99.86% | 99.76% | 89.39% |

The first column averages 21 separate probabilities. The second takes each species’ three-layout intersection before averaging seven probabilities. The third requires the intersection across all 21 tests. Those endpoints differ from evaluating one scheduled layout per draw or rebuilding inner folds after sampling. Neither an arithmetic average nor a product over layouts gives their joint probability when layouts share sampled IDs.

Against GroupKFold, Optimized improves the all-seven fixed probability by **13.38 percentage points**. With both required, the probability of a successful comparison is **53.12%**. Thus a method can individually support more resamples than a comparator while also losing cases on which the comparator could run. The intersection matters for paired comparisons.

### Which species are represented when the evaluation succeeds?

| Species | All three, GroupKFold | All three, Optimized | All three, both | Included given Optimized passes, redraw | Included given both pass, redraw |
|---|---:|---:|---:|---:|---:|
| Cattle | 99.92% | 99.98% | 99.91% | 65.95% | 65.90% |
| Goat | 95.67% | 98.63% | 94.93% | 65.77% | 65.22% |
| Horse | 98.97% | 99.05% | 98.23% | 65.83% | 65.67% |
| Pig | 100.00% | 100.00% | 100.00% | 65.95% | 65.91% |
| Przewalski’s horse | 69.50% | 79.98% | 63.46% | 63.04% | 60.11% |
| Sheep | 99.97% | 99.98% | 99.95% | 65.95% | 65.90% |
| Wild boar | 92.67% | 95.12% | 89.90% | 65.29% | 64.50% |

The first three columns use one animal sample per species. Values displayed as 100% can hide small failure rates. The last two are probabilities of appearing in the species sample conditional on **all represented species** supporting all three layouts. Every species has an unconditional inclusion probability of $1-(6/7)^7=66.01\%$. Conditioning on both methods passing reduces the inclusion of Przewalski’s horse to 60.11%. Reporting only successful draws can therefore shift which species contribute.

Redraw is a different target from the fixed panel. Seven species draws contain an average of 4.62 distinct species before conditioning and 4.58 given that Optimized passes. Omitted species impose no training requirements. A repeated species can contribute more distinct IDs because every occurrence brings another animal sample. For Przewalski’s horse, drawing the species twice gives Optimized 99.77% feasibility versus 79.98% with one draw. Reusing the first animal sample removes the extra opportunity for different IDs to appear.

### Exact calculation

Let $T$ be the animals in an outer test and $C$ those providing one class in an inner training set. With $X$ the active animal IDs, the requirement is

$$
(X\cap T=\varnothing)\quad\text{or}\quad(X\cap C\ne\varnothing).
$$

For a fixed model, $C$ uses all outer training animals with that class. For selection, form one requirement per inner training class and fold, including every repeat. Checking a fold whose validation set is empty only asks for the outer training class, which is already required. For a joint comparison combine both rules’ requirements before counting.

The program computes the number $b_{sj}$ of feasible active-ID subsets of size $j$. A decision diagram branches on whether each animal is present. Once a carrier appears, that requirement is satisfied. If its test is active and no potential carrier remains, the branch fails. If no test can become active for an untriggered requirement, drop it. Add the absent branch's generating polynomial to the present branch's polynomial multiplied by $x$. Coefficients are packed in base $2^{n_s+1}$, larger than every possible subset count, and all arithmetic uses integers. This calculation avoids explicit enumeration of $2^{34}$ subsets for sheep.

For $k$ independent occurrences of species $s$, the $kn_s$ ID draws land on any particular set of exactly $j$ animals in

$$
A(d,j)=\sum_{i=0}^{j}(-1)^{j-i}{j\choose i}i^d,\qquad d=kn_s
$$

ordered ways. Hence the probability that this species can be evaluated is

$$
p_s(k)=n_s^{-kn_s}\sum_{j=0}^{n_s}b_{sj}A(kn_s,j).
$$

Set $p_s(0)=1$ for an absent species. The fixed-panel probability is $\prod_s p_s(1)$. For redraw, sum over all 1,716 species multiplicity vectors with seven entries summing to seven.

$$
P=\frac{1}{7^7}\sum_{k_1+\cdots+k_7=7}
\frac{7!}{\prod_s k_s!}\prod_s p_s(k_s).
$$

Reuse replaces $p_s(k)$ by $p_s(1)$ for each $k>0$. Restricting the redraw sum to $k_s>0$ and dividing by the total success mass gives the conditional inclusion of $s$. A separate recurrence allocates the species occurrences one species at a time using binomial coefficients and recovers the same integer total.

## B. Pooled training with a whole species held out

Each outer test holds out one represented species. The original six development species are assigned to three inner pairs, and both species in a pair are held out together. We compare four rules. The first three have three planned inner fits per candidate per outer test before skipping empty holdouts. Inner leave-one-species-out has six.

- **Coordinated.** Use the first seven-triple system in lexicographic order, without consulting predictions or class loads.
- **Balance.** In each development set choose a partition into pairs that minimizes the mean over classes of the total variation distance of fold call shares from equal thirds. Resolve ties lexicographically.
- **Independent.** Average exactly over independent uniform choices from the 15 pairings available for every outer test. This averages $15^7=170{,}859{,}375$ possible layouts.
- **Leave one out.** Hold out one development species per inner test. This changes the training fraction and fit budget.

| Pooled design | Fixed panel | Redraw | Reuse | Species drawn without resampling IDs | Redraw with exactly three species |
|---|---:|---:|---:|---:|---:|
| Coordinated | ≈100% | 98.14278% | 98.14277% | 98.14278% | 80.00% |
| Balance | ≈100% | 96.38840% | 96.38840% | 96.38841% | 57.14% |
| Independent | ≈100% | 95.93227% | 95.93226% | 95.93227% | 51.20% |
| Leave one out | ≈100% | 99.67785% | 99.67785% | 99.67786% | ≈100% |

Results with a fixed panel round to 100% because even a single complete development species with both classes can supply training examples. The exact [fractions](../tables/40h_exact.csv.gz) retain rare failures. Probabilities with and without animal resampling differ by less than 0.000006 percentage points for each design under the seven species draws. The coordinated gain of **2.21 points** over independent pairs therefore mostly reflects the geometry of repeated species holdouts.

### Why exactly three species matter

Let $C_y$ be the represented species carrying class $y$ after sampling all animals. For each outer test $h$ and inner pair $i,j$, the excluded triple is $\{h,i,j\}$. Let $B$ collect every distinct triple excluded anywhere by a fixed design. Every class must satisfy

$$
|C_y|\ge 3 \quad\text{and}\quad C_y\notin B.
$$

With fewer than three carriers, some outer and inner holdouts can remove them all. With exactly three, failure occurs if this triple is ever excluded. All three carriers are present in that event, so its outer test and inner validation are active. More than three carriers guarantee at least one remains. Holding out a single species at both levels requires only $|C_y|\ge 3$.

Under seven species draws, exactly three distinct species occur with probability **7.6754%**. If all three retain both labels, coordinated folds protect 28 of 35 possible triples. Balance protects 20 of 35. In a random pairing, the other two species are grouped together with probability $1/5$ in each of the three active outer tests. Independent pairings therefore succeed with probability $(4/5)^3=51.2\%$. The final column of the table recomputes these probabilities allowing animals to drop labels. The [occupancy table](../tables/40h_occupancy.csv) separates this event from all other species counts.

### Coordination rule and an optimality certificate

Every layout has 21 excluded triple occurrences, three per outer test. A triple can occur at most three times because its outer species must be one of its three members. At least seven distinct triples must therefore be excluded. When the minimum seven is attained, every triple must occur in all three orientations. Every species pair then appears in exactly one distinct triple. To see uniqueness, hold out the first member of a pair. Its partner belongs to just one of the three inner folds, which determines the third member of that triple.

Conversely, any seven triples covering each pair once define an admissible layout. For each outer species use the three triples containing it and remove that species to recover the three pairs. This is a Steiner triple system on seven elements. The code constructs these systems directly by choosing a triple containing the first uncovered pair, forbidding reuse of any covered pair and continuing until all pairs are covered. There are 30 labeled solutions. This argument uses standard combinatorial structure, with no claim of discovery of Steiner systems.

The fixed species order is 0 cattle, 1 goat, 2 horse, 3 pig, 4 Przewalski’s horse, 5 sheep and 6 wild boar. The planned system consists of the triples **012, 034, 056, 135, 146, 236 and 245**. For example, when cattle are held out, validation pairs are goat with horse, pig with Przewalski’s horse, and sheep with wild boar. The [systems table](../tables/40h_systems.csv) includes the full allocation for every outer test.

Layouts excluding at least eight distinct triples have an upper bound on their success probability, independent of how many animal IDs per species retain both labels. They must fail when at most two species occur, or when exactly three occur and constitute one of the excluded triples. For a specific triple, $A(7,3)=1{,}806$ ordered sequences use all three. This gives

$$
P(\mathrm{pass})\le 1-
\frac{7+{7\choose 2}A(7,2)+8 A(7,3)}{7^7}
=0.9792348426\ldots
$$

All 30 seven-triple systems exceed this bound even with independent animal resampling at every species occurrence. Thus the global best redraw probability in the entire family of fixed paired layouts occurs among the 30 enumerated designs. The retrospective best is **Cover06**. Its advantage over the prespecified **Cover01** is only $2.25\times10^{-37}$ in probability. Even the largest difference among these 30 systems is below $4\times10^{-26}$. Exact fractions are needed to distinguish them. This retrospective optimization uses recorded class availability across species and serves only as a structural bound. The planned Cover01 allocation is independent of the test labels.

The certificate applies to seven original species with one outer species held out and exactly three fixed inner pairs per outer test. Changing the species count, fit budget, sampling law or eligibility requirements can change the optimal design. The mean class-load imbalance is 18.69% for Cover01 and 13.23% for Balance, so the coordinated rule sacrifices some call balance. No predictive superiority follows from the certificate.

### Exact joint probability at both sampling levels

For species $s$, let $a_s$ and $b_s$ count animal IDs carrying only the negative or only the positive label. One occurrence of $s$ with $n_s$ draws retains negative alone with probability $(a_s/n_s)^{n_s}$ and positive alone with probability $(b_s/n_s)^{n_s}$. All remaining draws retain both labels. These are the only possible outcomes because every sampled animal contributes at least one observed call.

Start with both species masks $C_0,C_1$ empty. A species occurrence adds its bit to either or both masks according to those probabilities. Update by set union over seven ordered species draws. All masses use integer weights scaled by $D=\operatorname{lcm}_s(n_s^{n_s})$ and common denominator $(7D)^7$. The calculation preserves dependence of the two labels. It does not multiply their marginal probabilities.

For the independent-pairing mean, determine which inner pairings avoid all forbidden class triples for each outer test. Multiply the seven counts of allowed pairings and divide by $15^7$. An inactive outer test permits all 15 choices. Average over the joint species masks.

A second calculation obtains the probability that both support masks are subsets of a given pair of allowed sets. For one draw, sum the permitted masses over species. Taking the seventh power gives the cumulative probability for seven draws. Subset inversion recovers all $2^{14}$ joint mask masses and agrees exactly with the forward calculation. Under reuse, each active species contributes a single label outcome regardless of multiplicity. Weight support sets of size $k$ by $A(7,k)$ species sequences.

## Reproduction and exports

From the repository root, run either command with Python assertions enabled.

```sh
python generalization/src/hierarchy.py
python generalization/src/hierarchy.py --check
```

The first command regenerates all seven tables. The second recomputes and compares the exports. The program uses Python's standard library. It verifies every recorded call count against the archived animal folds and reproduces all 168 single-layout numerators for the eight validation rules. Independent direct enumeration of the 32,767 nonempty animal subsets for Przewalski’s horse verifies all nine rules and eight paired intersections across the three layouts. For the pooled task it checks the structural criterion against fold-level training requirements for every possible active species and carrier mask on all 30 coordinated systems and the balance comparator. The random-pairing mean is checked against a separate count of successful pairings per outer test.

| Table | Contents |
|---|---|
| [Within species](../tables/40h_within.csv) | Single-layout means, three-layout means, simultaneous probabilities and expected number of represented species among successful redraws |
| [Species details](../tables/40h_species.csv) | Layout-specific probabilities, probability of inclusion before and after conditioning on success, and feasibility for one through seven independent occurrences |
| [Animal subsets](../tables/40h_subsets.csv) | Number of feasible ID subsets by size across all three layouts. The empty subset is counted only for an absent species |
| [Pooled](../tables/40h_pooled.csv) | Success, failure, effect of resampling animals, bound for eight or more triples and signed difference from the best paired design |
| [Systems](../tables/40h_systems.csv) | All coordinated systems, balance comparator, excluded triples, pair assignments, imbalance and probability summaries |
| [Species occupancy](../tables/40h_occupancy.csv) | Probability of each number of represented species, conditional success and contributions to overall success and failure |
| [Exact probabilities](../tables/40h_exact.csv.gz) | Reduced integer numerator and denominator by law for all within-species and pooled analyses, including every coordinated design |

Values in the tables are unit fractions. In the first three files, `joint=1` additionally requires Optimized on the same sampled IDs. Read long numerator and denominator fields as text before converting to arbitrary-precision integers. The number of copies measures species occurrences under the redraw law. High feasibility when resampling species may arise because some difficult species disappear. A higher percentage under such a law cannot be read as improvement in generalization to a new species.
