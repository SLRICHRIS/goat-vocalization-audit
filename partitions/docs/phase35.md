# Phase 35 · Can a three-fold design protect training classes when animals are missing?

**Yes, within a specified resampling model. Improved training class coverage did not consistently improve prediction.** Across seven valence tasks, optimizing the allocation of animals raised mean inner feasibility from **99.3548% to 99.6521%** compared with balancing class counts alone. Mean class availability for a complete four-fold nested analysis rose from **97.1402% to 98.2434%**. On the same held-out animals, macro F1 fell from **0.6168 to 0.6029** and summed Brier loss rose from **0.4337 to 0.4376**. The paired sensitivity ranges for both predictive differences included zero.

The largest change occurred in Przewalski’s horse. Nested feasibility rose by **6.26 percentage points** while F1 fell by **0.0834**. For the two UK context panels, every animal contributed both labels. Every admissible balanced three-fold allocation then had exactly the same inner feasibility, even when the selected models differed.

[Analysis plan](phase35_plan.md) · [Prior work](prior_work.md) · [Assignment algorithm](../src/assignment.py) · [Benchmark code](../src/phase35.py) · [Summaries](../src/summary35.py) · [Independent checks](../tests/check35.py) · [Unrestricted ceiling](ceiling.md)

## Data and study design

This retrospective analysis uses the [screened OpenFARM measurements](../../extension/tables/species_features.csv) for 2,592 calls from 167 animals in seven species. We predict the assigned negative or positive valence within each species. The separate [UK calls](../../results/UK_calls.csv) compare food frustration with short isolation. The [A19 loader](../../audit/src/selection.py) excludes calls in flagged [containment pairs](../../results/UK_near_duplicates.csv), excludes food anticipation and retains animals with both contexts. UK paired has 232 calls from ten goats. UK nine removes goat 99030 before partitioning and retains 69 calls from nine goats. The UK panels overlap each other and the goat valence panel. They contribute no extra species to the main average. Italian VOCAPRA animal identities could not be linked reliably to these labels, so this analysis is limited to tasks with observed animal IDs.

We held whole animals out in four outer folds, repeated with seeds 190037, 190038 and 190039. The original A19 allocation routine shuffles IDs into folds of sizes differing by at most one and requires both labels in every original outer test fold. We verified agreement with the archived A19 partitions for the seven species and UK paired. UK nine uses the same routine and seeds on the reduced panel. Thus the UK comparison changes the sample, assignments and training sets together. It cannot isolate a causal effect of goat 99030.

Each task supplies 12 development sets, one for each outer training panel. All inner designs see only these development animals. The 84 species panels and 24 UK panels reuse animals. Their counts describe design comparisons, with no assumption that panels are independent observations. The [plan](phase35_plan.md) records which earlier findings were known. This is a retrospective benchmark without an independent test archive.

## What feasibility measures

Fix an inner partition of $n$ development animals. Draw $n$ IDs independently and uniformly with replacement from those animals. An ID brings all its observed calls and retains its original fold even if sampled repeatedly. Empty holdouts are skipped. Each nonempty validation fold needs both labels in its complementary training set. Single-class holdouts can contribute to pooled scores.

A label must occur in **at least two occupied folds**. If it occurs in one, validating on that fold removes it from training. If it occurs in none, every required training set lacks it. Conversely, when it occurs in at least two folds, any one holdout leaves a contributor in training. Both labels must meet this condition. Feasibility therefore depends only on which animals occur, while their sampling multiplicities determine how frequently each active set arises.

The denominator counts all ordered ID sequences, including every failure. This probability describes class availability if the animal mix changes under this particular resampling law. It does not estimate the frequency of missing goats on farms, numerical convergence, model quality or the number of independent animals needed for inference.

### Exact count for one partition

In fold $i$ of $K$ folds, write $(a_i,b_i,c_i)$ for the numbers of animals with label 0 alone, label 1 alone and both labels. Let $A=\sum_i a_i$, $B=\sum_i b_i$, $s_i=a_i+b_i+c_i$ and $m=\sum_i s_i$. For $d>0$ draws from these $m$ eligible IDs, each set of $q$ eligible animals supports $q^d$ ordered sequences.

For a failure of label 0, all label 0 carriers in the sequence must lie in some single fold $i$. This permits the $B$ animals with only label 1 anywhere plus the $a_i+c_i$ label 0 carriers in that fold. Sequences consisting entirely of animals with only label 1 are counted $K$ times. Subtract the extra $K-1$ copies. Reversing labels gives the second count.

$$
F_0=\sum_i (B+a_i+c_i)^d-(K-1)B^d
$$

$$
F_1=\sum_i (A+b_i+c_i)^d-(K-1)A^d
$$

For both labels to fail, the two designated folds can coincide, giving $s_i^d$ sequences. If the folds differ, the eligible IDs have only label 0 in $i$ or only label 1 in $j$. A sequence containing just one label in one fold is again counted $K$ times. Hence

$$
J=\sum_i s_i^d+\sum_{i\ne j}(a_i+b_j)^d-(K-1)\sum_i(a_i^d+b_i^d).
$$

Inclusion–exclusion gives the success count $S=m^d-F_0-F_1+J$. The primary probability uses $m=d=n$ and equals $S/n^n$. For the probability **conditional on one named animal never being drawn**, decrement its cell by one, set $m=n-1$ and retain $d=n$. Divide by $(n-1)^n$. Animals in the same cell have identical conditional counts. The smallest of these probabilities is the worst single-ID absence result. Removing one animal once while retaining every other animal is a separate deterministic check. With at least two carriers of each label in every original training set, every such deletion is safe.

### Optimization and its limits

[The implementation](../src/assignment.py) enumerates all three-row type tables with the observed type totals, animal counts per fold differing by at most one and both labels in each original validation fold. It enumerates two rows and recovers the last by subtraction, dropping infeasible rows and equivalent fold permutations. Every admissible assignment produces one of these tables and every retained table can be realized by distributing animals within type. Both exact objectives depend only on the table.

1. Maximize the integer success count $S$.
2. Among ties maximize the smallest integer success count conditional on one animal’s absence. All candidates share the relevant denominators. Resolve remaining ties by deterministic table order.
3. Assign IDs to the chosen cells using eight seeded starts. At each start, swap two animals of the same type in different folds whenever the best available exchange strictly reduces call imbalance. Retain the best result. **Types** uses the first assignment before any exchanges. **Optimized** uses the final allocation.

For $L_{ij}$ calls of class $j$ in fold $i$ and total $L_j$ in the development panel, imbalance is the mean of two total variation distances from uniform allocation.

$$
D=\frac14\sum_{j=0}^1\sum_{i=1}^K\left|\frac{L_{ij}}{L_j}-\frac1K\right|.
$$

The exchange step compares integer multiples of $D$ and preserves the type table. Only the first two objectives have a global optimality guarantee, restricted to the stated three-fold family. The balance search is local. There is no guarantee of a global minimum of $D$, maximal feasibility across all four outer folds jointly or improved prediction.

Across 108 development panels there were 3,453 admissible patterns counting recurring panels, with 1 to 252 per panel. Twelve panels had multiple patterns tied for maximum feasibility. The absence criterion did not break any of these ties. As one [worked case](../tables/35_optima.csv), Przewalski’s horse, repetition 2, outer fold 2 had 11 training animals and 20 patterns. The winning rows were $(1,0,2)$, $(2,2,0)$ and $(2,2,0)$. The best and worst patterns supported 276,800,110,752 and 244,733,176,578 sequences out of $11^{11}=285,311,670,611$, respectively. The best pattern retained 94,717,324,416 of $10^{11}$ draws under its worst single-ID absence.

In a fully paired panel $a_i=b_i=0$. Failure means all draws land in one fold, so feasibility reduces to $1-\sum_i(s_i/n)^n$. Balanced sizes fix this value and the worst absence probability. This explains the UK ties. The result also shows why expanding the number of folds can change the answer even when every ID is paired.

## Benchmark

**GroupKFold** and **StratifiedGroupKFold** use the unshuffled three-fold scikit-learn routines. They may allocate different numbers of animals per fold. **Shuffled** uses a uniform whole-animal permutation conditioned on label coverage with balanced fold sizes. **Repeated** uses the first five such partitions, including Shuffled. **Balance** takes eight such starts, permits exchanges across animal types while preserving fold sizes and validation label coverage, and retains the smallest observed $D$. It shares the same admissibility constraints and three validation fits per candidate as Optimized. **LeaveOneOut** holds out one development animal at a time. This changes training size, validation size and the fit budget. **Fixed logistic** skips inner selection and serves only as an outer prediction reference.

For a single partition, the count above agrees with a separate calculation using intersections of ID sets. For each training requirement let $C$ be its carrier set. Failure occurs if all draws lie in its complement. Intersections of such events correspond to intersections of the permitted ID sets. Expanding the product of the success indicators and summing signed powers of set sizes yields the exact count, including the joint requirement for all five repeats on **the same draw**. For Repeated, mean feasibility per partition was 99.4057% across species. Requiring all five lowered it to 97.8846%.

**Nested feasibility** uses one common sample of $N$ draws from all $N$ animals in a task, with outer and inner assignments fixed. For each outer test set $T$ and required inner training class with carriers $C$, the forbidden event is missing $C$ while sampling at least one ID from $T$. With $I(U)$ indicating all draws lie in $U$, this event has indicator $I(C^c)-I(C^c\setminus T)$. The [signed intersection routine](../../refits/src/support.py) multiplies the complementary indicators and counts the surviving sequences out of $N^N$. The inner condition guarantees that the outer fit is trainable. Empty outer tests impose no requirements. Nested probabilities can differ for identical inner type tables because the identities shared across outer training panels matter.

### Structural results

All 864 original panel–rule combinations were trainable. The minimum carrier count in any original training class was two across all rules and four under Optimized. Thus every single deletion passed. Zero panels had an ID whose conditional absence made all draws fail. Multiple missing animals still caused failures.

The table averages the 12 development panels per species equally, then the seven species equally. Nested values average the three complete outer partitions per species. Fits count validation folds per candidate before caching. Carriers and absence give the means of each panel’s minimum carrier count and worst conditional probability. Lower $D$ means better call balance. The raw [benchmark](../tables/35_benchmark.csv) retains all rules and tasks.

| Rule | Fits | Inner feasibility | Worst absence | Carriers | $D$ | Nested feasibility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GroupKFold | 3.00 | 99.3679% | 98.3772% | 7.43 | 0.1089 | 97.1452% |
| StratifiedGroupKFold | 3.00 | 99.1022% | 97.5813% | 7.27 | 0.0708 | 96.5833% |
| Shuffled | 3.00 | 99.4447% | 98.6417% | 7.48 | 0.1620 | 97.4055% |
| Balance | 3.00 | 99.3548% | 98.3684% | 7.50 | 0.0513 | 97.1402% |
| Types | 3.00 | 99.6521% | 99.3042% | 8.04 | 0.1398 | 98.2257% |
| Optimized | 3.00 | 99.6521% | 99.3042% | 8.04 | 0.0675 | 98.2434% |
| Repeated | 15.00 | 97.8846% | 95.4926% | 6.89 | 0.1653 | 92.0757% |
| LeaveOneOut | 17.89 | 99.9285% | 99.8279% | 11.61 | 0.3721 | 99.5044% |

Optimized surpassed Balance in 57 of 84 species panels and tied in 27 on inner feasibility. Against Shuffled, the counts were 64 improvements and 20 ties. GroupKFold and StratifiedGroupKFold each exceeded Optimized on three panels. All six exceptions had fold sizes differing by more than one animal, outside the constrained search. LeaveOneOut had higher inner feasibility on all 84 panels. These are comparisons of overlapping designs, so we use no test based on a sample size of 84. The [comparison table](../tables/35_advantages.csv) treats differences within $10^{-13}$ as ties.

Optimized and Types had exactly equal inner support. Exchanges improved call balance in 81 species panels and tied in three. Balance still achieved lower mean imbalance than Optimized. Balance and Optimized selected different models or cutoffs on 60 of 84 species panels.

| Task | Balance inner | Optimized inner | Balance nested | Optimized nested |
| --- | ---: | ---: | ---: | ---: |
| Cow/cattle | 99.9985% | 99.9994% | 99.9878% | 99.9942% |
| Goat | 99.7482% | 99.9264% | 98.5705% | 99.4786% |
| Horse | 99.9331% | 99.9618% | 99.4959% | 99.6600% |
| Pig | 100.0000% | 100.0000% | 100.0000% | 100.0000% |
| Przewalski's horse | 96.2262% | 98.0197% | 84.2023% | 90.4583% |
| Sheep | 99.9993% | 99.9994% | 99.9937% | 99.9949% |
| Wild boar | 99.5784% | 99.6582% | 97.7313% | 98.1176% |
| UK paired | 99.8118% | 99.8118% | 98.0671% | 98.0640% |
| UK nine | 99.6746% | 99.6746% | 96.7671% | 96.7671% |

Rounded values of 100% may hide a small failure count. Przewalski’s horse accounted for 86.2% of the summed inner gain and 81.0% of the summed nested gain over Balance. As a descriptive check, omitting this species reduces the mean gains to 0.0480 and 0.2443 percentage points, respectively. The [additional ceiling analysis](ceiling.md) shows that leaving one animal out at **both** levels gives 99.7356% feasibility for Przewalski’s horse. The benchmark’s inner-only LeaveOneOut retained the four outer tests and reached 96.9702%. Changing the outer design changes the comparison.

## Prediction on held-out animals

We used the [A19 candidate menu and features](../../audit/src/selection.py). Each training split supplied class-balanced weights, means, standard deviations and the ranking by standardized between-class variation. Model weights sum to 100 with half assigned to each class. The candidate order was logistic regression on 14 features ($C=0.1$), logistic regression on the top seven ($C=1$), random forest on 14 features and Extra Trees on the top seven. Each ensemble used 16 trees, a minimum leaf size of two, square-root feature subsampling and no tree bootstrap. All methods shared the same inner tree seed within each outer fold and the same final candidate fits on the full development set.

Within a partition, pool validation predictions across folds. Give each call weight equal to the reciprocal of its animal’s call count. For each candidate choose the cutoff with highest macro F1 among 0.50, 0.35 and 0.65 in that order. Predict label 1 only for probabilities strictly above the cutoff. Choose the candidate by highest F1, lower summed Brier loss and earlier index, using the same ordering for cutoff ties. Repeated averages scores over its five partitions before selecting a cutoff and model. Fixed logistic always uses the first candidate at 0.50. Outer test labels play no role in these choices.

Pool the four outer tests for each repetition. Macro F1 is the mean of the two class F1 scores computed from the weighted confusion matrix. Summed Brier loss is the weighted average of $2(p-y)^2$, where $p$ is the probability of label 1. Its range is 0 to 2. Higher F1 and lower Brier are better. Average the three repetitions within task, then average the seven species equally. Under the primary weighting each animal contributes equal total weight. The call-weighted sensitivity gives each recording equal weight within task.

### Paired uncertainty

Each of 2,048 draws per task samples as many whole animal IDs as the task contains, uniformly with replacement, preserving all their calls. The same ID counts weight all rules and repetitions in a task. Task-specific random streams use seed pairs $[350811,i]$ with zero-based task index $i$. Each draw recomputes the pooled scores and averages, retaining the pairing across rules. A draw missing an observed class would be excluded from both score comparisons and counted in the table. All 2,048 draws were usable for every reported contrast.

Both tables show **Optimized minus comparator** followed by the 2.5th and 97.5th percentiles of these paired differences. The predictions, selected candidates, cutoffs and partitions stay fixed. These descriptive ranges omit retraining, split selection and archive sampling uncertainty. They provide neither simultaneous coverage over the many comparisons nor a test of equivalence. A range crossing zero leaves both directions compatible with animal reweighting. No correction for multiple comparisons or population-level significance claim is made.

| Seven-species rule | F1 | Brier | ΔF1 [central 95%] | ΔBrier [central 95%] |
| --- | ---: | ---: | ---: | ---: |
| GroupKFold | 0.6004 | 0.4375 | +0.0025 [−0.0165, +0.0194] | +0.0001 [−0.0196, +0.0166] |
| StratifiedGroupKFold | 0.6163 | 0.4354 | −0.0133 [−0.0295, +0.0022] | +0.0022 [−0.0136, +0.0186] |
| Shuffled | 0.6106 | 0.4419 | −0.0076 [−0.0197, +0.0046] | −0.0043 [−0.0170, +0.0090] |
| Balance | 0.6168 | 0.4337 | −0.0138 [−0.0354, +0.0084] | +0.0040 [−0.0168, +0.0228] |
| Types | 0.6116 | 0.4448 | −0.0086 [−0.0245, +0.0082] | −0.0071 [−0.0226, +0.0073] |
| Optimized | 0.6029 | 0.4376 | — | — |
| Repeated | 0.6157 | 0.4351 | −0.0127 [−0.0309, +0.0050] | +0.0025 [−0.0098, +0.0154] |
| LeaveOneOut | 0.6062 | 0.4358 | −0.0033 [−0.0166, +0.0096] | +0.0018 [−0.0133, +0.0181] |
| Fixed logistic | 0.6193 | 0.4334 | −0.0164 [−0.0418, +0.0081] | +0.0042 [−0.0101, +0.0196] |

Every aggregate animal-weighted range against another rule includes zero. With equal call weights, Optimized scored 0.6414 F1 and 0.3792 Brier versus 0.6459 and 0.3671 for Balance. The paired differences were −0.0046 [−0.0215, +0.0073] and +0.0121 [−0.0017, +0.0255]. The [full performance table](../tables/35_performance.csv) includes both weightings for every comparator.

| Task | Optimized F1 | Optimized Brier | ΔF1 vs Balance [central 95%] | ΔBrier vs Balance [central 95%] |
| --- | ---: | ---: | ---: | ---: |
| Cow/cattle | 0.6070 | 0.3790 | +0.0313 [−0.0655, +0.1279] | −0.0091 [−0.0878, +0.0490] |
| Goat | 0.5605 | 0.4711 | −0.0596 [−0.1252, +0.0036] | −0.0052 [−0.0468, +0.0376] |
| Horse | 0.6204 | 0.4801 | +0.0299 [+0.0097, +0.0549] | −0.0065 [−0.0354, +0.0307] |
| Pig | 0.8036 | 0.2640 | −0.0026 [−0.0167, +0.0117] | −0.0026 [−0.0121, +0.0051] |
| Przewalski's horse | 0.4846 | 0.5964 | −0.0834 [−0.1411, −0.0298] | +0.0452 [−0.0377, +0.1273] |
| Sheep | 0.4914 | 0.4578 | −0.0416 [−0.0963, +0.0116] | +0.0171 [−0.0347, +0.0626] |
| Wild boar | 0.6529 | 0.4151 | +0.0293 [−0.0102, +0.0749] | −0.0111 [−0.0457, +0.0248] |
| UK paired | 0.5622 | 0.5083 | +0.0103 [−0.0315, +0.0681] | −0.0096 [−0.0344, +0.0141] |
| UK nine | 0.5837 | 0.4435 | −0.0511 [−0.1392, +0.0114] | +0.0074 [−0.0257, +0.0478] |

Against Balance, F1 increased in three of seven species. The largest decline was in the species with the largest feasibility gain. The opposing F1 differences in domestic and Przewalski’s horses deserve particular caution because these are selected task-level contrasts from a shared benchmark.

The UK result depends strongly on weighting. In UK paired, Optimized scored 0.5622 F1 and 0.5083 Brier by animal, compared with 0.4378 and 0.5929 by call. Goat 99030 contributes 163 of the 232 calls. In UK nine the corresponding scores were 0.5837 and 0.4435 by animal, 0.5687 and 0.4746 by call. Neither UK comparison with Balance shows a stable advantage under animal reweighting. Phases [33](phase33.md) and [34](phase34.md) address the additional requirements of running a file-level selector alongside a grouped selector. This benchmark uses grouped inner validation throughout.

**Practical implication.** Count class carriers and report the chance that a planned analysis can run under a stated resampling scheme. With a fixed three-fold budget, the allocation rule can improve that chance when labels are unevenly distributed across animals. Predictions still require separate evaluation. These data establish no general improvement in acoustic classification, no independent replication in new herds and no direct measurement of an animal’s emotional state.

## Reproduction and table dictionary

From the repository root, run the following commands with assertions enabled. The first three regenerate tables. The final three verify saved outputs.

```bash
python partitions/src/phase35.py --jobs 2
python partitions/src/summary35.py
python partitions/src/ceiling.py
python partitions/src/summary35.py --check
python partitions/src/ceiling.py --check
python partitions/tests/check35.py
```

The benchmark seed is $350000+1000i+10r+h$ for task index $i$, repetition $r$ and outer fold $h$ in the task order above. The assignment search adds 200000. Inner and final tree seeds use $300071+10h$ and $300074+10h$. The public scikit-learn estimator run using `--reference` matched the seven outputs of [the accelerated benchmark](../../refits/src/engines.py) byte for byte in the analysis environment. The [independent checks](../tests/check35.py) enumerate type tables by columns, count failures by unions of forbidden ID sets, separate nested draws by occupied outer tests and recompute prediction scores from the screened labels.

For a separate development panel, [assignment.py](../src/assignment.py) accepts `--manifest` and `--out`. Supply one row per recorded call with unique `file`, animal `unit` and binary `label`. The output gives a fold per unit. Use a new destination path. Each label requires at least three animal carriers for the requested validation coverage. Apply this tool within development data only.

The table indices `rep`, `outer`, `repeat`, `fold`, `row` and `unit` start at zero. `unit` is local to a task. Use `animal_id` together with the task to identify an animal. Read large count fields as arbitrary-precision integers to recover exact probabilities. The prediction rows reuse calls across rules and repetitions.

| Table | Rows | Unit and contents |
| --- | ---: | --- |
| [Assignments](../tables/35_assignments.csv.gz) | 20,088 | One development animal per rule and inner repeat, with original ID, class counts and fold. |
| [Optima](../tables/35_optima.csv) | 108 | One development set. Pattern counts, best and lowest numerators, tie counts, worst conditional numerator, denominators, starts and exchanges. |
| [Panels](../tables/35_panels.csv) | 864 | One rule per development set. Exact counts, mean per-partition support, worst absence, minimum carriers, fit count, label coverage, status, model and cutoff. |
| [Nested](../tables/35_nested.csv) | 216 | One rule per complete four-fold partition. Exact joint numerator and denominator on all task animals. |
| [Candidates](../tables/35_candidates.csv.gz) | 3,456 | One candidate per panel and rule. Pooled validation scores at the chosen cutoff, with selection indicator. |
| [Predictions](../tables/35_predictions.csv.gz) | 78,111 | One held-out call per task, repetition and prediction rule. Label, class 1 probability, cutoff and hard decision. |
| [Scores](../tables/35_scores.csv) | 486 | One pooled outer F1 and Brier pair per task, repetition, rule and weighting. |
| [Benchmark](../tables/35_benchmark.csv) | 80 | Structural means for each task and the seven-species aggregate, by rule. |
| [Advantages](../tables/35_advantages.csv) | 84 | Paired panel counts and differences for four design metrics. Positive values favor Optimized, including after reversing the sign for imbalance. |
| [Performance](../tables/35_performance.csv) | 360 | Observed score, signed Optimized minus rule difference, draw counts and difference percentiles for both weightings. |
| [Paired draws](../tables/35_paired.csv.gz) | 18,441 | Seven-species animal-weighted scores and contrasts by rule. Draw −1 is the original panel and 0–2047 are paired reweightings. |
| [Ceiling](../tables/35_ceiling.csv) | 9 | Additional unrestricted nested result per panel, with label definitions, type counts and exact failure totals. |
