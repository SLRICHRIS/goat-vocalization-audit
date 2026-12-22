# Phases 19 and 22 · What does the archive design let us compare?

[Analysis decisions](order_plan.md) · [Executable code](../src/order.py) · [Context contrasts](../tables/order_contrasts.csv) · [Tests](../tables/order_tests.csv)

**Two findings have different implications.** In the Italian data, only 8 of 28 context differences can be estimated under a model allowing a separate additive effect for each broad ingestion prefix. Separately, removing nearby numbers in the file ordering lowered the eight-context classifier’s macro F1 from **38.05% to 31.01%**, with context, prefix and group-size counts matched in training. Neither result establishes the physical origin of the dependence.

## Phase 19 · Separating the context from the archive marker

The input is the same Italian subset as the [earlier block analysis](../../followup/tables/blocks_folds.csv). Remove the five files from the linked source containing two contexts. The remaining 4,142 calls have 848 linked source groups and 846 distinct numeric filename tokens. The [earlier metadata table](../../followup/tables/metadata_inputs.csv) retains both token and ingestion string. The prefix is the portion of the ingestion string before the last hyphen. Each retained token belongs to one context and one prefix. The two tokens present in more than one full ingestion ID are each counted once in the prefix analysis. For the UK comparison, the original caller IDs are available for 357 screened calls in three contexts.

We constructed one row for each occupied context–marker cell. It contains a one for the context and a one for the marker, with zero for all other entries. The graph has an edge for every occupied cell. Repeated files in an occupied cell increase the information about that cell without adding an edge.

![Occupied cells by prefix and contrast support in the two archives](../figures/01_context_support.png)

[Vector figure 1](../figures/01_context_support.pdf) · [Cell counts](../tables/order_cells.csv) · [Graph statistics](../tables/order_graph.csv) · [Singular values](../tables/order_singular.csv) · [Null-space basis](../tables/order_components.csv)

| Design | Occupied cells | Rank | Components | Independent cycles | Nonzero condition number | Direct comparisons | Estimable under additivity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Italy, 5 prefixes | 10/40 | 10 | 3 | 0 | 4.33 | 6/28 | 8/28 |
| Italy, 15 full ingestion IDs | 30/120 | 20 | 3 | 10 | 4.68 | 6/28 | 8/28 |
| Italy, 848 linked source groups | 848/6,784 | 848 | 8 | 0 | 13.82 | 0/28 | 0/28 |
| UK, 19 reported callers | 42/57 | 21 | 1 | 21 | 4.54 | 3/3 | 3/3 |

The five ingestion prefixes in Figures 1–3 are A = `766775b6cb`, B = `6c6c958649`, C = `57d4dcd5f5`, D = `67f8c46c97` and E = `5658b4dcf`. These are administrative strings. A marker could reflect processing, upload order, recording conditions or an association with context. Their correspondence to farms, callers, microphones and time is unknown.

### What the rank proves

Represent a cell mean as $m_{ij}=a_i+b_j$, with $a_i$ the context effect and $b_j$ the marker effect. An intercept can be absorbed into either set of coefficients. Adding the same number to every context coefficient and subtracting it from every marker coefficient in a connected component leaves every fitted value unchanged. Along any path the null-space relation forces these alternating values. One free shift per component therefore spans the null space. If the numbers of contexts, markers and components are $C$, $B$ and $K$, the design rank is $C+B-K$. The independent cycle count is occupied cells minus rank.

A contrast $a_i-a_j$ is estimable exactly when the two contexts belong to the same component. We checked every contrast numerically against the right singular vectors of the design and independently by graph reachability. The condition number above is the largest divided by the smallest **nonzero** singular value. The full coefficient vector is underdetermined.

- The first component joins feeding, heat, parturition and injury or death. Two contrasts use indirect paths through feeding. Their interpretation requires additivity.
- The second joins mother–kid reunion and mother–kid separation.
- The third joins social isolation and the presence of unknown visitors. **The visitor context is the only comparison for isolation within a shared prefix.** The six other isolation contrasts depend on assumptions about the prefixes.

At the broad prefix level there are no cycles. Every observed cell mean can be fitted by an additive model, so agreement with that model offers no empirical test of additivity. The more detailed ingestion IDs yield cycles but leave the same contexts disconnected. The linked-source finding follows directly from restricting the design to single-context groups. The UK design identifies all three contrasts algebraically. This says little about their precision or the influence of the most frequently recorded goat.

### How sensitive is an unresolved contrast?

For an illustration, we used the mean over tokens of the base-two logarithm of each token's median spectral centroid in Hz. A difference of one unit corresponds to a doubling of spectral centroid. We solved two linear programmes per contrast, minimizing and maximizing $a_i-a_j$ subject to the empirical cell equations and $|b_u-b_v|\le B$ for every prefix pair. The minimum feasible spread was 1.114895 octaves. We increased that bound by 0.25, 0.50 and 1 octave and also removed it entirely. These choices illustrate sensitivity and have no independently validated physical interpretation.

For visitors minus isolation the fitted contrast is +0.043 octaves at every bound. For feeding minus isolation, a cap of 1.615 octaves allows values from −1.690 to +0.425. Removing the cap leaves that contrast unbounded in both directions. The endpoints are sharp for these cell equations with the stated restrictions. They condition on empirical averages and omit sampling error. A bounded interval here is not a confidence interval.

![Spectral-centroid bounds and within-marker audio classification](../figures/02_context_bounds.png)

[Vector figure 2](../figures/02_context_bounds.pdf) · [All contrast bounds](../tables/order_bounds.csv) · [Probe scores](../tables/order_probes.csv) · [Held-out predictions](../tables/order_probe_predictions.csv)

A separate five-fold classifier used only the per-token medians of the [14 acoustic features](../../extension/src/design.py). Each task used stratification, training-only standardization and class-balanced logistic regression with C = 1. Accuracy was averaged over classes. Among the two contexts spanning prefixes, prediction of the prefix reached 75.02% for feeding and 91.44% for injury or death. Within prefix E, isolation versus visitors reached 81.22%. Each comparison had two classes. The score for this particular binary task is distinct from isolation recall in the eight-context analysis. These probes still allow neighbouring tokens to be present in training.

## Phase 22 · Does the position of a recording matter?

Sort the 846 occupied numeric tokens, then assign consecutive ranks from 1 to 846. Rank differences count positions among observed values. The data provide no verified mapping to elapsed time. Aggregating measured features by their median gives one observation per token and prevents larger sources from receiving more votes solely because they contain more files.

### Acoustic similarity and shifts

Within each occupied context–prefix cell, standardize each feature using the cell mean and population standard deviation. This normalization is for a descriptive dependence statistic only. The classifier below estimates all of its moments from training tokens alone.

For an integer lag $h$, use all pairs $E_h$ whose overall rank difference is $h$ and whose cell is the same. With $p$ features and standardized vectors $z_i$, the semivariance and average Moran statistic are

$$
\gamma_h=\frac{1}{2p|E_h|}\sum_{(i,j)\in E_h}\|z_i-z_j\|^2,
\qquad I_h=\frac{1}{p|E_h|}\sum_{(i,j)\in E_h}z_i^\top z_j.
$$

Here the binary edge matrix is symmetric. The variance normalization in Moran’s I is one per coordinate after standardization. A semivariance near one provides a reference scale for unrelated observations. The test uses the actual matched permutation distribution.

| Rank difference | Eligible pairs | Semivariance | Mean Moran’s I |
| ---: | ---: | ---: | ---: |
| 1 | 835 | 0.763 | +0.234 |
| 2 | 824 | 0.758 | +0.235 |
| 5 | 791 | 0.834 | +0.152 |
| 10 | 737 | 0.901 | +0.079 |
| 20 | 637 | 1.022 | −0.028 |
| 40 | 457 | 1.092 | −0.094 |

For neighboring tokens, the average Moran statistic was 0.178 for duration and level, 0.223 for the five spectral features and 0.272 for the six cepstral coefficients. Conditioning only on context yielded 0.255 for all features. The pair sets change with lag. These estimates give neither an exact independence threshold nor a physical correlation length.

For each cell of $n$ tokens, consider cuts after $k$ ordered observations with at least 20% of the cell on each side. Compute $k(n-k)\|\bar z_L-\bar z_R\|^2/(np)$. The test takes the **largest** value over every eligible cut in all ten cells, including in each permutation. The largest shift occurred between occupied ranks 152 and 153 in the heat context, with 143 and 38 tokens on the two sides. This scan detects a change along a file ordering. It cannot identify an event or date.

![Rank dependence and strongest changes along the filename sequence](../figures/03_acoustic_rank.png)

[Vector figure 3](../figures/03_acoustic_rank.pdf) · [Lag curves and sensitivities](../tables/order_lag.csv) · [Cell-wise maxima](../tables/order_cuts.csv)

### Keeping training composition fixed as the exclusion grows

1. Test each token once, using only its measured feature medians as predictors. The fold definition can use metadata and labels to match training composition, as in stratified sampling. This is an archive audit. A prospective application would not know a new recording’s label.
2. Define the maximum exclusion around the test token as the occupied ranks within 20 positions either way, including the test token. Count these exclusions within each combination of context, prefix and exact number of files per token.
3. For each smaller radius, exclude the forced nearby tokens. Fill each remaining exclusion quota by uniform selection without replacement from its own combination. For a given test token, this preserves all training counts by class, prefix and group size, including the number of represented files. A zero radius still excludes the test token and its matched quota. At a sequence boundary the available span can be shorter.
4. Fit an equal-prior linear discriminant with pooled within-class covariance shrunk 25% towards its diagonal. Compute the means and covariance anew for every training set. The model uses no tuning or thresholds selected on test scores. Classify by the largest discriminant. Pool all held-out predictions before averaging the eight class F1 values.
5. The first allocation is the reference for inference. Eleven further random allocations check sensitivity. The maximum-radius decision is deterministic. Differences use unrounded scores.

| Excluded ranks on each side | Fixed allocation macro F1 | Average macro F1 across allocations | Mean loss in points against radius zero |
| ---: | ---: | ---: | ---: |
| 0 | 38.05% | 37.80% | 0.00 |
| 1 | 36.83% | 36.91% | 0.89 |
| 2 | 36.04% | 36.24% | 1.56 |
| 5 | 34.32% | 34.87% | 2.93 |
| 10 | 32.24% | 33.31% | 4.50 |
| 20 | 31.01% | 31.01% | 6.79 |

The primary difference is **7.04 macro F1 points**. Across 12 allocations the loss ranged from 5.97 to 7.74 points. This range measures sensitivity to matched exclusions on these recordings. It cannot be interpreted as 12 independent replications. Isolation recall in the fixed allocation was 25/50 at zero and 23/50 at 20.

At radius 40 we required at least eight remaining training tokens per context. This excluded 108 test positions including 46 of the 50 isolation tokens. In 66 of the 108 positions an entire class would be absent from training. On the reduced 738-token panel, a new matched radius-zero control scored 27.23% and radius 40 scored 21.00%. This is a separate contrast. It cannot extend the primary curve without changing the population and training quotas.

![Buffer sensitivity and conditional reference under restricted permutations](../figures/04_rank_buffer.png)

[Vector figure 4](../figures/04_rank_buffer.pdf) · [Scores by radius](../tables/order_buffer.csv) · [All allocations](../tables/order_allocations.csv) · [Predicted classes](../tables/order_predictions.csv.gz)

### What the statistical tests establish

The conditional null allows whole acoustic vectors to exchange positions within each combination of context, prefix and exact file count. Of 142 matching strata, 37 contain only one token. The remaining 809 tokens can exchange positions within their strata. The 999 random permutations retain the real values, ordering slots, training masks, labels and cell counts. Each repeats both endpoint fits for every token and rescans all candidate cuts. No new observations or audio are generated.

| Directional statistic | Observed | Middle 95% of permutation reference | One-sided p | Holm p |
| --- | ---: | ---: | ---: | ---: |
| Lag-one Moran’s I | 0.2344 | −0.0239 to +0.0391 | 0.001 | 0.003 |
| Maximum change | 23.38 | 5.02 to 11.04 | 0.001 | 0.003 |
| Radius 0 minus 20, F1 points | +7.04 | −1.91 to +1.80 | 0.001 | 0.003 |

All three observed values exceeded every corresponding permutation value. Adding one to each count and to the number of permutations gives the minimum attainable p of 0.001. Holm adjustment covers these three directional tests. The intervals describe **null distributions**, not parameter uncertainty. The alternatives overlap conceptually, so three small probabilities do not imply three independent discoveries. Unobserved grouping, call sequence, caller identity or other acquisition effects may violate exchangeability. The measurements show an association with order in this archive and cannot distinguish these explanations.

[All restricted permutations, including the observed row 0](../tables/order_permutations.csv) · [Test summary](../tables/order_tests.csv)

## Reproduction

Run from the repository root with the project dependencies installed. The first command checks the published tables. The second reruns the full experiment. The third redraws the four figure pairs from the tables.

```bash
python advanced/src/order.py --check
python advanced/src/order.py
python advanced/src/order.py --plots
```

The script uses seed 194722 for the probes and permutation stream. For the exclusion priorities it adds 100 times the maximum radius and the zero-based allocation number. Column `cap20_r5_seed0`, for example, is the first radius-five assignment matched to radius 20. Class codes follow alphabetical context order from zero. A value of −1 marks a test position excluded under the support rule for radius 40. The verification reconstructs graph reachability and the ranks, checks bounds for nesting, recomputes every allocation score, reconstructs selected discriminants from direct residual sums, checks the cell maxima and verifies all three permutation probabilities and their adjustment.
