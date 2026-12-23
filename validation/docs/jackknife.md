# Phase 39b · Does a validation advantage survive removing an animal?

[Analysis record](jackknife_plan.md) · [Phase 38 design](../../generalization/docs/phase38.md) · [Code](../src/jackknife.py) · [Deletion errors](../tables/39b_gap_excerpt.csv) · [Interval frequencies](../tables/39b_coverage_excerpt.csv)

The first UK layout gave Optimized a 0.09794 lower Brier loss than GroupKFold. Keeping the selected predictions fixed preserved that advantage in all ten one-goat deletions. **Refitting with rebuilt validation folds kept it in five, erased it in three and reversed it in two.** The mean gap after dropping two goats was −0.00205. This large change can occur even when every one of the compared pipelines completes.

![Observed one-goat deletion gaps and interval containment for both tasks](../figures/39b_deletions.svg)

[Individual UK deletion gaps](../tables/39b_uk_excerpt.csv)

## What we measured

We tested the 232 UK food-frustration and short-isolation recordings from ten paired goats and the 65 valence recordings from fifteen Przewalski’s horses. The two tasks have different labels. We chose them in light of previous results, including sensitivity to UK goat 99030 and the high failure rate in horses under bootstrap resampling. The design is retrospective. Every deletion uses measured calls from distinct observed animals, with no generated observations, relabeling or replacement.

We held the original four outer test folds fixed at layout 0. Within each surviving development panel we either rebuilt validation folds or preserved the prior validation assignments for surviving animals. Both routes refit models, including feature selection, scaling and candidate selection where applicable. Fixed logistic always trains the same model with cutoff 0.5. The frozen control instead removes animals only from the evaluation of the archived full-panel predictions. The original fold assignments can encode information about the complete panel. This design isolates deletion sensitivity conditional on those assignments.

We evaluated the two full panels, all 25 one-animal deletions and all 150 two-animal deletions. Two UK deletions emptied an outer test fold. Each remaining animal was still tested once. The 177 panels required 33,973 calls to the four-candidate fitting routine across 706 nonempty outer tests. Methods share fits on identical data within an outer test. The counts do not represent independent replications.

## How much the gap changed

The gap is Optimized minus GroupKFold. Lower summed binary Brier loss favors a rule, so a negative gap favors Optimized. For each animal the loss averages $2(p-y)^2$ across its calls. The score gives each animal equal weight. The target is the corresponding original layout-0 statistic $T$ over all animals. We define finite-design error as the reduced-panel statistic minus $T$. Each possible deletion set of a given size has equal weight.

| Task · mode | Removed | Full gap | Mean refitted gap | Mean error | RMSE | Negative / tie / positive |
|---|---:|---:|---:|---:|---:|---:|
| UK · rebuild | 1 | −0.09794 | −0.01886 | +0.07908 | 0.08462 | 5 / 3 / 2 |
| UK · rebuild | 2 | −0.09794 | −0.00205 | +0.09589 | 0.10593 | 17 / 11 / 17 |
| UK · preserve | 1 | −0.09794 | −0.01476 | +0.08318 | 0.09098 | 5 / 1 / 4 |
| UK · preserve | 2 | −0.09794 | +0.00393 | +0.10187 | 0.11323 | 20 / 6 / 19 |
| Horse · rebuild | 1 | +0.05313 | +0.02526 | −0.02787 | 0.05123 | 4 / 0 / 11 |
| Horse · rebuild | 2 | +0.05313 | +0.00520 | −0.04793 | 0.07740 | 48 / 3 / 54 |
| Horse · preserve | 1 | +0.05313 | +0.01027 | −0.04286 | 0.09362 | 6 / 0 / 9 |
| Horse · preserve | 2 | +0.05313 | +0.00308 | −0.05005 | 0.08653 | 48 / 2 / 55 |

Ties allow absolute differences up to $10^{-12}$. The direction counts are an additional descriptive summary. Dropping 99030 gives a tie under both modes. With rebuilt folds, dropping 99010 or 99070 also gives a tie. The UK reversals occur after omitting 99003 or 99017. The frozen UK gap stays negative in all 45 two-goat deletions too.

For a surviving subset $S$, write $R_S$ for the refitted statistic and $F_S$ for the frozen statistic. Then

$$
R_S-T=(F_S-T)+(R_S-F_S).
$$

For Brier loss, each animal appears equally often across all subsets, so the mean of the first term is exactly zero before restricting to successful refits. If only some subsets complete, the mean frozen error among those subsets can differ from zero. The complete deletion error export separates that change in composition from the mean refitting term. For the paired gap every refit completed, so all the mean Brier change comes from refitting. On the UK one-goat deletions with rebuilt folds, Optimized loss rose by 0.04148 while GroupKFold loss fell by 0.03759 on average. Fixed logistic rose by 0.00579. The refitting term combines reduced training size, changed data composition and any changes in validation, feature or model choices. It cannot distinguish causal contributions from these mechanisms.

## Interval diagnostic

For each parent panel omitting one animal, let $m=N-1$. Delete each remaining animal in turn to form its $m$ children. Let $r_j$ be the child statistic and $\bar r$ its average. An interval requires the parent and all its children. For the paired gap, compute differences within each child before estimating variability. The ordinary jackknife variance and finite correction are

$$
V_J=\frac{m-1}{m}\sum_{j=1}^{m}(r_j-\bar r)^2,\qquad
V_F=(1-m/N)V_J.
$$

For each variance, center the interval on the parent statistic and use half-width $t_{0.975,m-1}\sqrt V$. Endpoints count as covered within $10^{-12}$. We use the target only when testing containment. The frozen control uses archived predictions throughout. Widths below are averages over issued intervals.

| Paired Brier gap | Frozen, finite · hits / issued | Refit, finite · hits / issued | Refit, finite width | Refit, ordinary · hits / issued | Refit, ordinary width |
|---|---:|---:|---:|---:|---:|
| UK · rebuild | 9/10 | **5/10** | 0.16481 | 10/10 | 0.52117 |
| UK · preserve | 9/10 | **6/10** | 0.17704 | 10/10 | 0.55985 |
| Horse · rebuild | 14/15 | 15/15 | 0.23320 | 15/15 | 0.90317 |
| Horse · preserve | 14/15 | 12/15 | 0.25869 | 15/15 | 1.00191 |

Every interval in the table could be issued. In the UK rebuild analysis, the finite intervals covered the original **individual** Brier scores in 10/10 panels for Optimized, 9/10 for GroupKFold and 10/10 for fixed logistic. The paired gap had much lower containment. Estimating each method separately would miss this sensitivity.

For an ordinary mean of fixed animal losses, $V_J=s^2/m$ where $s^2$ is the parent sample variance. Under uniform sampling without replacement, multiplying by $1-m/N$ gives an unbiased estimator of the variance around the full mean. This identity does not imply 95% coverage for a Student interval. Reselection changes the loss of animals still present, and macro F1 is nonlinear. Neither has the fixed-mean justification. The uncorrected intervals are wider by $\sqrt N$ for this design. Their complete containment for the gap comes at a substantial cost in width.

**Metric sensitivity.** For animal-weighted macro F1, larger values favor a rule. The full Optimized minus GroupKFold gaps were −0.01431 for UK and −0.06822 for horse. The UK full-panel ranking therefore depended on the metric. Finite intervals after refitting covered the F1 gap in 10/10 UK panels under each mode and in 14/15 rebuilt and 11/15 preserved horse panels. Brier was chosen for this diagnostic because its frozen version is an additive mean. Phase 38 used macro F1 as its primary score.

**Missing intervals.** Of 3,186 rule attempts, one failed. Preserving StratifiedGroupKFold after removing horse IDs 99011 and 99044 left an inner training set without one class in outer fold 3. That child belongs to two parents. For this rule the finite Brier intervals contained the original score in 13/13 issued panels, or 13/15 possible panels. The corresponding frozen results were 12/13 on the same parents and 14/15 unrestricted. We did not impute values for failed fits.

## Limits and reproduction

These are exhaustive frequencies for the chosen finite panels, outer assignment, learner menu and seeds. The 10 or 15 parent panels overlap, and each two-deletion fit serves two parents. Coverage therefore changes in steps of 10 or 6.67 percentage points. We make no binomial or population confidence claim. A smaller training panel changes the fitted procedure. Error against the full-panel statistic cannot estimate the generalization bias of that procedure on new herds. This audit does not validate the optimizer's local feasibility criterion as a measure of predictive accuracy.

**Verification and recovery.** The [first release](https://github.com/SLRICHRIS/goat-vocalization-audit/tree/9c4475119646ce700dfbc74d3b72a7f513b2a9a5/validation) preserved rounded results after a workspace interruption. Rerunning the public script produced all seven tables below. Four public-estimator replays passed. The [independent comparison](../tests/check_deletions.py) matched all 362 numerical values in 38 keyed excerpt rows at the original printed precision. The first run’s full file hashes were unavailable, so the comparison is numerical.

Use the [pinned Phase 38 environment](../../generalization/requirements.txt) from the repository root. To check the published tables and compare them to the earlier excerpts, run the last two commands. The first command is optional and overwrites the seven generated files.

    python validation/src/jackknife.py --jobs 4
    python validation/src/jackknife.py --check
    python validation/tests/check_deletions.py

Checks compare full-panel scores with Phase 35, reconstruct both weighting schemes from 36,887 animal-level rows, verify membership and class counts, check assignment support and paired differences, and verify the fixed-mean variance identity. The four public-estimator replays omit UK 99030 alone and with 99034, and horse 99007 alone and with 99011. Numerical tolerance is $10^{-12}$ absolute.

| Files generated in `validation/tables` | Interpretation |
|---|---|
| [39b_work.csv](../tables/39b_work.csv) | Task and draw identify a subset. Draw −1 is the full panel. Mask bits index omitted animals in sorted source ID order. |
| [39b_fits.csv.gz](../tables/39b_fits.csv.gz) | Mode, rule, first failure, outer choices, and both animal- and call-weighted scores. |
| [39b_held.csv.gz](../tables/39b_held.csv.gz) | Local zero-based animal index, confusion counts and summed loss for each complete rule. |
| [39b_estimates.csv.gz](../tables/39b_estimates.csv.gz) | Full target, frozen and refitted estimates, errors and their decomposition by subset. |
| [39b_bias.csv](../tables/39b_bias.csv) | Attempts, feasible fits, mean signed errors, RMSE and maximum absolute error by deletion size. |
| [39b_intervals.csv](../tables/39b_intervals.csv) | Parent ID, number of successful children, bounds, issuance and containment. |
| [39b_coverage.csv](../tables/39b_coverage.csv) | Conditional coverage, joint issuance and containment, mean and zero widths. Frozen rows repeat across modes to support matched comparisons. |
