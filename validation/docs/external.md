# Phase 41 • What does balancing the number of records miss?

A training set can have many records of a class and still rely on a single group for that class. We tested whether this matters for three public panels with different patterns of within-group variation. We exhaustively counted the three-fold assignments for each panel. **Only the O-ring panel forces a choice between the best record balance and the highest probability of retaining both training classes.** The other two show agreement and a tie-breaking problem, respectively.

## Results

Each cell is the percentage of whole-group bootstrap samples in which **every training fold** retains both classes, averaged over the specified layouts. All three-fold rules below require both classes in each original validation fold. The last column changes the number and size of folds.

| Panel | Uniform feasible shuffle | Minimum record imbalance | Maximum support | Leave one group out |
|---|---:|---:|---:|---:|
| Voice prefixes | 98.02692 | 99.01926 | 99.01926 | 99.77358 |
| Seizure counts | 99.96964 | 99.99056 | 99.99478 | 99.99987 |
| O-ring missions | 96.82529 | 97.48222 | 98.10051 | 99.47289 |

- **Voice.** Every best-balanced layout also attained maximum support. The gain over a feasible shuffle was 0.99234 percentage points. No additional gain over an exact balance optimizer was possible.
- **Seizure counts.** Only 12.105% of the best-balanced layouts attained maximum support. Choosing among tied layouts by their support improved the mean by just 0.00422 percentage points while preserving the minimum imbalance. The small absolute gain matters for interpretation.
- **O-rings.** All 57,657,600 best-balanced layouts fell short of maximum support. One mission contributed five of 11 damaged rings. A best-balanced layout allocated the damaged rings as 3, 3 and 5 across folds, from 3, 3 and 1 missions. One support optimum allocated 2, 3 and 6 damaged rings from 2, 3 and 2 missions. The latter cost 0.04283 in mean class imbalance (0.07373 to 0.11656), with a support gain of 0.61829 percentage points. Under the worst single-mission omission, support rose from 93.201% to 95.444%. Both layouts had a minimum of four training missions with damage. This difference escapes a check of the minimum alone.
- **Leave-one-group-out** achieved higher support on all three panels. It needs 32, 59 or 23 fits per candidate instead of three and changes the training fraction. Single-group validation sets can contain a single class. Its support cannot determine whether a validation metric is defined or predictively reliable.

The absence tie-breaker eliminated no support-optimal layouts here. No data-driven predictor enters this calculation. These three purposefully selected examples tell us when two design goals align or conflict. They provide no estimate of how common the conflict is across studies and no independent evidence about goats, disease detection, treatment effects or flight safety.

## Observations and provenance

[Published count matrices](../tables/41s_counts.csv) record two frequencies per unit. IDs were sorted within panel and replaced by consecutive zero-based indices. No observations were simulated. Group labels are structural units for this calculation. Their real-world independence is unverified.

| Panel | Units | Class 0 | Class 1 | Only 0 / only 1 / both |
|---|---:|---:|---:|---:|
| Voice | 32 recording prefixes | 48 status 0 | 147 status 1 | 8 / 24 / 0 |
| Seizures | 59 subjects | 213 positive counts | 23 zero counts | 44 / 1 / 14 |
| O-rings | 23 missions | 127 undamaged | 11 damaged | 16 / 0 / 7 |

1. **Voice.** M. Little, [Parkinsons](https://doi.org/10.24432/C59C74), UCI, 2007, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See also Little et al., *Suitability of dysphonia measurements for telemonitoring of Parkinson's disease*, IEEE Transactions on Biomedical Engineering. The [UCI overview](https://archive.ics.uci.edu/dataset/174/parkinsons) lists 197 instances, while its prose describes 195 recordings from 31 people, 23 with Parkinson's. The [pinned CSV](https://raw.githubusercontent.com/ncdingari/Datasets/cff4625651c52b459e1d7242b46394beb30f3bdb/oxford-parkinsons/parkinsons_classification_data.csv) has 195 observations and 32 distinct names after removing the last underscore and take number, 24 with status 1. We kept all prefixes separate. There is no verified crosswalk here to resolve the discrepancy, so patient independence cannot be claimed.
2. **Seizures.** Thall and Vail (1990), *Biometrics* 46, 657–671. The [MASS documentation](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/epil.html) describes four two-week follow-ups per subject. The [pinned CSV](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/MASS/epil.csv) contains the corrected value 23 at row 31. The binary variable is our recoding of each observed follow-up count. Baseline and treatment do not define labels. [MASS](https://cran.r-project.org/web/packages/MASS/index.html) is distributed under GPL-2 or GPL-3.
3. **O-rings.** [OpenIntro orings](https://openintrostat.github.io/openintro/reference/orings.html) attributes its data to D. Draper, [Challenger USA Space Shuttle O-Ring](https://doi.org/10.24432/C5PW2T), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used the [OpenIntro table](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/openintro/orings.csv) exactly as provided. Each row summarizes six rings, and the mission index follows temperature order. We used the two recorded frequencies directly. The grouping calculation makes no claim about launch chronology or within-mission independence.

## Exact calculation

For a fixed layout of $n$ groups, consider the $n^n$ ordered samples of $n$ whole groups drawn uniformly with replacement. Keep each group in its assigned fold. A label survives every training split precisely when its sampled groups occupy at least two folds. Both labels must satisfy that condition jointly. Worst absence is the minimum of the same probability conditional on omitting one specified group, with $n$ draws and denominator $(n-1)^n$. The code uses the binary identity in [Phase 35](../../partitions/src/assignment.py) and independently verifies all three-fold support counts, including exclusions, by inclusion–exclusion over six training requirements.

For each panel the three ordered fold widths differ by at most one group. We enumerate every allocation of the observed group count pairs to those widths, including layouts with incomplete class coverage for the unrestricted comparison. If profile $j$ has $m_j$ groups and fold $h$ takes $m_{jh}$, its contribution to the layout multiplicity is

$$
\frac{m_j!}{\prod_h m_{jh}!}.
$$

Multiplying across profiles gives the number of labeled layouts. The code verifies that their sum equals $n! / \prod_h w_h!$ for widths $w_h$. This integrates over **every order** of a uniform group shuffle with the stated widths. It also avoids overweighting rare count tables. The ordered layouts and permutations are dependent design alternatives on the same data. They are never counted as independent experiments. No sampling interval or significance test is attached to a finite enumeration.

| Panel | Count tables | With both classes per validation fold | Fraction of labeled layouts passing |
|---|---:|---:|---:|
| Voice | 449 | 210 | 93.0942% |
| Seizure counts | 3,465 | 3,108 | 99.7731% |
| O-rings | 84 | 45 | 90.0908% |

Imbalance is the mean over classes of the total variation distance between their fold record shares and a uniform three-way allocation. For class totals $A,B$ and fold counts $a_h,b_h$, its integer cost is $\sum_h [B|3a_h-A|+A|3b_h-B|]$, divided by $12AB$. Lower is better. All optimization and tie checks use exact integer counts.

## Rules and audit trail

[Summary](../tables/41s_summary.csv) gives multiplicity-weighted means and extrema. `mean_difference` is the optimal three-fold support minus the rule mean. `p_joint_optimum` measures exact equality with the best feasible three-fold support. The leave-one-out row uses another design space, making that equality purely descriptive.

| Rule | Population of layouts averaged uniformly |
|---|---|
| Uniform | Every near-equal-width three-fold layout |
| Shuffled | Uniform restricted to both labels in each original validation fold |
| BalanceExact | All Shuffled layouts with minimum record imbalance |
| Joint | All Shuffled layouts with maximum joint training support |
| Robust | Joint layouts maximizing worst single-group absence support |
| OptimizedExact | Robust layouts with minimum record imbalance |
| LeaveOneOut | One held-out group per fold, fixed layout |

This is an exhaustive comparison of objectives. Phase 35 used local swaps for record balance. Here both the standalone balance optimum and the last balance tie-break are global because each external panel has only three or four distinct count pairs. No claim is made that a particular seeded software splitter or heuristic reaches these limits.

- [Exact integers](../tables/41s_exact.csv) contain weighted successes and total opportunities, including the conditional omission result. Read large fields as integers or strings to preserve precision.
- [Strata](../tables/41s_strata.csv) list fold widths and profiles as triples of class 0 count, class 1 count and number of units.
- [Pareto frontier](../tables/41s_frontier.csv) reports every undominated support–imbalance pair. In each example, vertical bars separate the profiles in strata order. Each triple allocates that profile's groups across folds.

## Reproduction

With Node.js 20 or newer, run from the repository root. The first command uses the released count matrices offline. The optional second command downloads the pinned input files to an external directory, validates SHA-256 digests and checks all five tables byte for byte. Omit `--check` to regenerate them.

```sh
node validation/src/external.mjs --check
node validation/src/external.mjs --external ../external41 --download --check
```

The [source](../src/external.mjs) records all three pinned URLs and expected SHA-256 values. The Node.js 24.24.0 command-line checks reproduced the five tables using both the published count matrices and the three local, hash-verified source CSVs. The optional network fetch was not needed.
