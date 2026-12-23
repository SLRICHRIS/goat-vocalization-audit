# Phase 34 · When does a validation design depend on one animal?

**In seven of 512 new partitions of Przewalski’s horse calls, the comparison could run only if a particular horse was present.** Three different horses were indispensable across those seven cases. The original three partitions for each of the seven species all tolerated deletion of any one animal. Testing those partitions alone would have missed this failure mode.

The earlier [UK isolation versus frustration result](../../refits/docs/support.md) concerned a different task. Here we examined 2,592 retained calls from 167 animals across seven OpenFARM species. We held the recorded IDs and protocol-assigned valence labels fixed. The goat samples overlap with the UK study, so these results cannot count as an independent replication. No new recordings, inferred labels, synthetic animal observations or acoustic predictions enter these calculations.

[Decisions before computing](phase34_plan.md) · [Analysis code](../src/phase34.py) · [Species results](../tables/34_species.csv) · [All animal summaries](../tables/34_animals.csv)

## What changes when an animal is missing?

Each validation design compares two ways to select a model. The outer test always holds out whole animals. Within each outer training panel, one selector groups all calls from a given animal together. The other distributes individual files across inner folds while matching the grouped selector’s call counts in each class and fold. Our primary analysis requires both procedures to be feasible on the same sample.

We distinguish three properties of a fixed partition.

- **Single deletion failure.** Remove one animal, keep all others and preserve the folds. At least one required training set loses a class.
- **Complete dependence.** No resample omitting that animal can support the comparison. This is stronger. If other animals are absent too, an outer test fold may become empty and its problematic training step can be skipped.
- **Presence gap.** Subtract the probability of feasibility given the animal is absent from that given it is present. A gap of 10 percentage points is the main descriptive flag in the [plan](phase34_plan.md). Even a large gap can occur without either failure above.

### Results for 512 new partitions per species

All 3,584 attempted partitions were constructed successfully. The table counts partitions with **at least one** animal meeting each criterion. Support is the mean probability that both procedures have the required classes and folds under whole-animal resampling. The final column counts animals for whom the count bound below rules out a single deletion failure across **every** valid A19 partition.

| Valence task | Animals | Mean support | Single deletion fails | Complete dependence | Gap ≥10 points | Protected by bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cattle | 32 | 99.9767% | 0 | 0 | 0 | 28 |
| Goat | 19 | 96.8311% | 1 | 0 | 107 | 13 |
| Domestic horse | 18 | 99.4307% | 0 | 0 | 0 | 11 |
| Pig | 30 | 99.9999% | 0 | 0 | 0 | 30 |
| Przewalski’s horse | 15 | 78.0295% | 17 | 7 | 512 | 7 |
| Sheep | 34 | 99.9833% | 0 | 0 | 0 | 29 |
| Wild boar | 19 | 97.5169% | 0 | 0 | 45 | 12 |

Across 85,504 animal–partition combinations, 18 failed single deletions. Seven had zero feasible draws in the absence of that animal. The other eleven had some feasible draws. All 18 failures came from the file selector. The grouped selector alone survived every single deletion. Of the seven complete dependencies, six were already present for the file selector alone. In the seventh, seed 3440110, each selector could operate on some samples without horse 99044, but no such sample worked for both.

**Monte Carlo precision.** Seven of 512 is 1.37%, with an estimated partition-sampling standard error of 0.51 percentage points. At zero events in 512 independent trials, a one-sided 95% binomial upper limit is 0.583% for a single prespecified task under this partition generator. Zero observed events alone cannot exclude a rare failure. This calculation concerns repeated partition choices on the archived animals. It gives no interval for new farms or animals.

### The same ID can matter very differently across partitions

Only six of the 167 animals had a mean signed presence gap of at least five points. Four exceeded ten points and none reached twenty. The table shows all six. Counts in the second column are numbers of calls. Each rate is averaged over the same 512 partitions. The error column is the sample standard deviation of the gap divided by the square root of 512.

| Species and ID | Negative / positive | Support absent | Support present | Mean gap, points | MC error, points | Deletion failures | Complete dependencies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Przewalski’s horse 99011 | 5 / 4 | 68.22% | 83.43% | 15.21 | 0.48 | 3 | 2 |
| Przewalski’s horse 99014 | 5 / 3 | 68.37% | 83.35% | 14.98 | 0.47 | 3 | 1 |
| Przewalski’s horse 99044 | 0 / 7 | 68.67% | 83.19% | 14.52 | 0.66 | 11 | 4 |
| Przewalski’s horse 99061 | 11 / 2 | 69.80% | 82.56% | 12.76 | 0.39 | 0 | 0 |
| Przewalski’s horse 99015 | 1 / 1 | 71.79% | 81.47% | 9.68 | 0.35 | 0 | 0 |
| Goat 99030 | 163 / 54 | 92.86% | 99.05% | 6.19 | 0.40 | 1 | 0 |

The highest mean gap for any one Przewalski’s horse was 15.21 points. Taking the largest gap **within each partition first** and then averaging gives 27.76 points. Which animal matters depends on the allocation. Horse 99061 never caused a deletion failure despite its 12.76-point mean gap. Wild boar illustrates the same distinction at the species level. At least one animal reached ten points on 45 partitions, yet the largest individual mean was just 1.99 points.

For **goat 99030**, support without that animal was 98.64%, 95.77% and 94.45% on the three original valence partitions and 90.52% when requiring all three on the same draw. Across the new partitions its median gap was 3.53 points. On seed 3410347 the gap was 99.25 points, with feasibility of 0.18% when absent and 99.43% when present. That partition failed the single deletion test but still had some feasible resamples without the goat. This distinction matters when interpreting the earlier, smaller UK context task.

## Why file-level matching can leave a single provider

In [A19](../../audit/src/selection.py), four balanced outer folds hold out whole animals. Each outer training panel has three balanced inner groups, each of which must contain both classes. Holding out any inner group leaves at least two distinct animals contributing each class. One deletion therefore cannot eliminate a training class in the grouped selector. Every outer test here has at least two animals before deletion.

The file selector preserves those class totals by shuffling inner-fold assignments separately within each class. Two different folds may then rely on the same animal for every training call of a class. A single deletion fails exactly when one animal supplies an entire class for some inner training set.

### Averaging over every allowed file shuffle

Fix an outer fold and a class with M available calls. Animal i supplies aᵢ of them and the training complement of inner fold k needs tₖ. Under the matched shuffle, the chance of taking this entire training class from i is

$$
P_{ik} = \frac{\binom{a_i}{t_k}}{\binom{M}{t_k}}.
$$

Use zero when the quota exceeds the animal’s supply. For this outer fold and class, events for different animals or held folds are disjoint. Two distinct training complements share a nonempty fold, and their union contains every call of the class from at least three animals. Consequently they cannot both have a sole provider. Sum the probabilities over i and k, then take one minus the product of the no-failure probabilities across independently shuffled outer folds and classes. This integrates over file assignments conditional on each grouped allocation. It measures **single deletion failure**, which is an upper bound on complete dependence.

Averaging these probabilities over 512 grouped allocations gave **3.287%** for Przewalski’s horse and **0.532%** for goat, with Monte Carlo standard errors of 0.259 and 0.072 percentage points. The realized file assignments produced 17/512 and 1/512, respectively. Differences are expected because each grouped allocation used only one realized shuffle. For the other five species these averaged conditional probabilities were below 0.0001%. Such small estimates can depend on a single sampled layout. Only a structural bound can rule out risk for unexamined layouts.

### A guarantee from the recorded counts

For n animals, at least d = n − ⌈n/4⌉ remain in the outer training panel. An inner training set in the grouped selector contains at least h = d − ⌈d/3⌉ animals. For a label missing from Z animals, at least k = max(2, h − Z) distinct animals must supply that label.

If animal i is among these grouped training contributors, the matched quota exceeds its own total because another animal also contributes. If i is outside the grouped training set, sum the k smallest positive call counts for the label among the other animals. A sum greater than i’s total rules out i as sole provider. So does having fewer than k other contributors. Passing this sufficient condition for both labels protects **130 of 167 animals**, including all 30 pigs. The remaining 37 are unresolved by this bound. They need not all be vulnerable. See [label-specific bounds](../tables/34_limits.csv).

## Counting feasible resamples exactly

We reused the [screened OpenFARM table](../../extension/tables/species_features.csv) and [earlier eligibility rules](../../refits/docs/support.md). Seeds 190037 through 190039 identify the original partitions. For each species in A19 order, 512 additional seeds begin at 3400000 plus 10000 times its zero-based index. A19 rejects groupings lacking either label in a required fold, with a limit of 10,000 attempts per grouping. We retained all successful designs without selecting them on support.

A draw selects n observed animal IDs uniformly with replacement. Every selected ID contributes all its retained calls. We count the possible ordered draws with integer arithmetic. Let X be the set of distinct active IDs. For a training class with provider set D and outer test set O, write A for all IDs outside D and B for those also outside O. The rule passes when at least one provider is present or the test is empty. Its indicator is

$$
1 - I(X \subseteq A) + I(X \subseteq B).
$$

Multiplying these rules also ensures at least two occupied inner folds for every active outer test. If only one inner fold is occupied, its training complement is empty. The product expands into signed subset indicators with an integer coefficient for each set R. Let S count successful draws overall and Sᵢ count successful draws omitting i.

$$
S = \sum_R c_R |R|^n, \qquad
S_i = \sum_R c_R (|R|-I(i \in R))^n.
$$

The conditional probabilities are

$$
P(\mathrm{pass}\mid i\ \mathrm{absent})=\frac{S_i}{(n-1)^n},\qquad
P(\mathrm{pass}\mid i\ \mathrm{present})=\frac{S-S_i}{n^n-(n-1)^n}.
$$

Both conditions retain n draws. Complete dependence requires the integer Sᵢ to equal zero exactly. Conditioning changes which other animals are sampled and how many distinct animals are present. A negative gap is possible. Neither the gap nor the deletion flag estimates an animal’s causal influence on classification, emotional state or welfare. No observed partition creates an additional biological replicate.

## Reproduction and checks

From the repository root run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python partitions/src/phase34.py --jobs 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python partitions/src/phase34.py --check
```

The checks matched all 28 original species-by-design exact numerators, including the same-draw intersection of the three partitions per species. The program checks matched class quotas and compares deletion flags directly against each training requirement. An independent implementation of the eligibility rules enumerated every nonempty subset for the first original and first new Przewalski’s horse partitions. It also evaluated **540,654** nonempty subsets across all 18 flagged exclusions, reproducing all 18 conditional numerators. The check command rebuilds all original designs and three additional designs per species and validates every stored primary conditional probability against the integer counts.

| Data file | Contents |
| --- | --- |
| [Species](../tables/34_species.csv) | Counts, Monte Carlo precision and gap summaries for both selectors together and each separately |
| [Animals](../tables/34_animals.csv) | Every animal in each arm, signed gap distribution, thresholds, deletion and dependence counts |
| [Original designs](../tables/34_original.csv) | Each original partition plus their same-draw intersection, coded as seed −1 |
| [All designs](../tables/34_designs.csv.gz) | Construction status, arm, exact support numerator, deletion counts and conditional shuffle risk |
| [New conditional counts](../tables/34_conditional.csv.gz) | Both selectors required, one row per animal and new partition, including the exact absent numerator |
| [Count bounds](../tables/34_limits.csv) | Protection by animal and label, with 0 for negative and 1 for positive |

Use both species and ID as the animal key. Read large integer numerators as text before converting to integers. Conditional probabilities and gaps in the files use unit fractions. Partition quantiles describe variation over assignments, without implying a population confidence interval.
