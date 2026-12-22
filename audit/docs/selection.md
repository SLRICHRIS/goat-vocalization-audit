# Does the validation strategy change which model works on unfamiliar animals?

A19, A27 and A30 | [Design record](../PLAN.md) · [Code](../src/selection.py) · [Tables](../tables/)

**Group-aware model selection often changed the chosen model. Its average advantage on unseen animals was small and uncertain.** Across seven valence tasks it changed the winning configuration in 58 of 84 paired selection decisions. The mean test macro F1 increased by 0.45 percentage points when every animal received equal weight. Giving every call equal weight instead yielded a 1.22-point decrease. The practical result depends on the intended population of predictions.

The same seven species supply all of the valence results. The UK isolation analysis reuses calls from that collection. Its question differs from valence prediction. The Italian comparison groups files by inferred source. It cannot establish generalisation to unfamiliar goats.

## A19. What changed inside training?

### Three distinct comparisons

1. **Previously observed rankings.** Comparing ExtraTrees and logistic regression across the released call-weighted valence scores, four of seven species changed winners when entire animals were held out. Two changed under equal animal weighting. These [exploratory comparisons](../tables/19_legacy_reversals.csv) were known before this extension. They compare two sets of test scores.
2. **Choices during model development.** Compare model selection using random files with model selection using whole groups, always inside the same development set. We compare the four candidate rankings by Kendall's tau and count reversals among the six candidate pairs per decision. Different selected configurations need not imply different classifier families. A new binary threshold alone does not count as a model change.
3. **Performance after selection.** Score both selection policies on the same, untouched outer groups. This directly addresses whether a change in validation improves future choices under the specified sampling rules. Both policies are evaluated on unfamiliar groups. Outer outcomes are used for evaluation only.

### Design

The measured acoustic predictors were active duration, amplitude IQR and change, zero crossing rate, spectral centroid, 85% rolloff, entropy, flatness and six mean cepstral coefficients. Group metadata determines folds and scoring weights. The 14 inputs contain no group identity or filename. A group is a species-specific animal ID in OpenFARM and a linked recording group in VOCAPRA.

- For each of three seeds, shuffle the groups into four nearly equal-sized outer folds, accepting the first split containing every label in every fold. Inside each development set repeat this procedure with three folds. All labels refer to recorded contexts or protocol-assigned valence. The feasibility constraint uses labels when assigning folds and excludes deployment populations missing entire classes.
- The **strict** inner procedure keeps all calls of a group together. The **file** procedure shuffles its fold numbers within each label. This reproduces exact validation class counts and training sizes in each corresponding inner fold of the original data. Under file validation, the mean fraction of inner validation calls with the same animal also in training was 96.59% across species.
- The Italian **excerpt** procedure holds together components formed by 437 previously measured pairs sharing at least 250 ms of waveform. This extra grouping is independently partitioned. Its class counts are not forced to match the other policies. All 849 linked groups still remain separate across the outer training and test boundary.
- The choice of model, input subset and threshold uses training data only. Each fit balances total training weight across labels and fixes total weight at 100 so the logistic penalty scale is comparable. Standardisation uses weighted training means and variances. Rank features by the between-label variance of their standardised training means. Resolve ties by original column order. Repeat this filtering in every fitting subset.
- Candidate configurations in order are L2 logistic regression on all 14 predictors with C = 0.1, L2 logistic regression on the top seven with C = 1, a random forest on 14 predictors and ExtraTrees on the top seven. Both ensembles use 16 trees, a minimum of two observations per leaf, square-root feature subsampling and no internal bootstrap. These small ensembles make repeated full retraining feasible. Algorithm conclusions are limited to these settings.
- Pool each candidate's inner out-of-fold probabilities. For binary prediction try probability cutoffs 0.50, 0.35 and 0.65 in that order, with strict greater-than for the second alphabetically ordered class. Multiclass decisions take the maximum probability. Select the highest unit-weighted macro F1, breaking ties by lower Brier loss then candidate order. A tie between cutoffs of the same model keeps the first. Refit on the full development subset and apply its inner-selected cutoff unchanged.

### Choices and disagreement

| Task | Grouping units | Calls | Different choices out of 12 | Reversed candidate pairs out of 72 | Mean rank correlation |
|---|---:|---:|---:|---:|---:|
| Cattle | 32 | 756 | 6 | 19 | 0.472 |
| Goats, valence | 19 | 357 | 7 | 37 | −0.028 |
| Domestic horses | 18 | 223 | 9 | 19 | 0.472 |
| Pigs | 30 | 564 | 10 | 25 | 0.306 |
| Przewalski's horses | 15 | 65 | 10 | 35 | 0.028 |
| Sheep | 34 | 396 | 10 | 37 | −0.028 |
| Wild boar | 19 | 231 | 6 | 36 | 0.000 |
| UK isolation versus frustration | 10 | 232 | 9 | 24 | 0.333 |
| Italian eight-context classification | 849 proxy groups | 4,147 | 0 | 2 | 0.944 |

The seven valence tasks gave 208 reversals out of 504 comparisons and mean Kendall's tau 0.175. In order of candidate specification the selection counts were 28, 25, 17 and 14 under file validation and 32, 26, 17 and 9 under strict validation. These folds, comparisons and repeated partitions share observations. No binomial inference from those counts is warranted. The model-selection problem is clearest when two candidates are nearly tied, making rank reversal possible even with a small difference in scores.

[All candidates, selected flags, thresholds and outer losses](../tables/19_candidates.csv) · [Choice frequencies](../tables/19_choices.csv) · [Reversal counts](../tables/19_ranks.csv) · [Task summaries](../tables/19_rank_summary.csv)

### How to read the performance measures

Within a task, each observation receives weight equal to one divided by the number of observations of its group. Each group therefore contributes total weight one to the confusion matrix. Macro F1 averages the per-class F1 entries calculated from that matrix. Computing an F1 separately for every individual would be problematic for individuals missing labels. The secondary analysis replaces the weights with one per recording. Brier loss sums squared probability errors across classes before averaging across observations. For two classes it is twice the single-probability Brier score. Lower is better.

For each repeat we pool predictions from all four unseen-group outer evaluations, score once, then average the three scores. Regret is the shortfall from the best observed outer-fold score among the four candidates with their own inner-selected thresholds. This optimistic hindsight comparator is descriptive. Regret uses the selector-specific threshold oracle and unit-weighted outer folds averaged equally across folds. This is the same unit-weighted comparison in both the unit and call rows of the tables. It is separate from the difference of pooled F1 scores. File and strict policies had 7.16 and 7.15 points of mean valence regret respectively.

## A30. Did selecting on unfamiliar groups improve performance?

| Task | File selection, F1 % | Strict selection, F1 % | Strict minus file, points | Conditional 95% range, points |
|---|---:|---:|---:|---:|
| Cattle | 59.14 | 63.77 | +4.63 | +0.48 to +8.81 |
| Goats, valence | 53.23 | 58.31 | +5.08 | −1.22 to +12.72 |
| Domestic horses | 63.13 | 62.23 | −0.90 | −5.57 to +3.24 |
| Pigs | 80.63 | 81.87 | +1.24 | −0.39 to +3.28 |
| Przewalski's horses | 55.84 | 49.08 | −6.76 | −12.00 to −1.90 |
| Sheep | 50.85 | 48.74 | −2.11 | −8.53 to +4.51 |
| Wild boar | 62.28 | 64.21 | +1.94 | −1.48 to +5.31 |
| **Equal-species valence average** | **60.73** | **61.17** | **+0.45** | **−1.40 to +2.34** |
| UK isolation versus frustration | 57.39 | 58.73 | +1.34 | −5.25 to +7.91 |
| Italian contexts | 47.80 | 47.80 | 0.00 | 0.00 to 0.00 |

The table uses equal unit weights. Differences come from unrounded values. Each conditional range uses 5,000 paired whole-unit bootstrap draws, carrying every call and all three repeat predictions together. Draws require all target labels. All 5,000 first attempts qualified in every task. The cross-species mean gives each of these seven species equal weight, resampling animals separately within each. These are pointwise descriptive ranges conditioned on fixed predictions, observed tasks and partitions. No family of confirmatory tests was conducted. Italy's zero-width range reflects exactly identical selected predictions under these configurations. All three inner procedures picked the 14-feature forest in every Italian fold. A large change in validation score can coexist with unchanged selection.

The seven-species change was +1.52, −2.38 and +2.20 points across the three partitions. Omitting one species at a time put the average change between −0.33 and +1.65 points. Equal-unit Brier loss decreased from 0.4427 to 0.4370. Under equal call weighting, F1 decreased from 64.84% to 63.62% and Brier loss rose from 0.3701 to 0.3812. The UK context contrast likewise changed direction with scoring weights, from +1.34 to −5.80 F1 points.

[Complete paired scores](../tables/30_performance.csv) · [By repeat](../tables/30_repeats.csv) · [Conditional ranges](../tables/30_conditional.csv) · [Species omission](../tables/30_omission.csv)

### Earlier correction model

The earlier graph estimator attempted to predict the gap between file and animal test scores for the original two classifiers, a different quantity from the benefit of selecting one of four candidates on new outer folds. We applied the original k = 5 predictions to the original two-classifier choice. The graph correction selected the higher animal-holdout score for four of seven species, compared with three for no correction and five for the leave-one-species mean correction. The corresponding mean absolute gap errors across species and models were 6.70, 5.39 and 4.33 points. These [archived-target checks](../tables/30_legacy.csv) do not rehabilitate a failed estimator.


## A27. What changes when models are trained again?

Only the two UK tasks underwent complete pipeline perturbation. In each cluster draw sample the original number of animals with replacement, carrying every call for a sampled animal together as a block. Multiplicity enters as an integer weight. Units receiving zero weight are removed before fitting. Repeated copies retain their original assignments. Within each development set we rerun all scaling, feature ranking, model fitting, threshold choice and selection using the first partition. The 16-tree ensembles operate on distinct rows with case weights. Leaf-size constraints therefore count distinct observed rows. Giving a row weight two does not duplicate it when enforcing a minimum leaf size. All comparisons use the same draws for the two policies.

### Loss of support

Every original inner fold is count matched by label across the two main procedures. Once whole animals receive new weights, the layout remains fixed and those fold counts can diverge. This experiment probes stability under a changed mix of animals. It cannot isolate the contribution of familiarity alone. We record the maximum resulting training count difference in each draw. Empty outer tests make no contribution. We reject an attempted comparison if a non-empty test needs an unavailable training class, or fewer than two inner folds remain. The exclusion applies jointly to both selectors. Any occurrence of insufficient inner folds makes at least one inner fit empty.

We expanded an initial 128 draws per task to 256 to examine the tails more closely. The same first 128 draws remain in the results. The change was made after inspecting their spread. The estimates are exploratory.

| Task | Draws with goat 99030 retained | Draws with goat 99030 omitted | Total viable |
|---|---:|---:|---:|
| UK isolation and frustration | 165 / 167 | 0 / 89 | 165 / 256 |
| UK valence | 164 / 165 | 90 / 91 | 254 / 256 |

**All 89 UK context draws omitting goat 99030 lacked isolation calls in at least one file-based inner training fold.** Two more draws retaining the goat had insufficient inner folds. Both valence failures lacked a training class. For supported context and valence draws, the median of the largest absolute class-count discrepancies between corresponding inner training folds was 16 and 40 calls, respectively, counting animal multiplicity. The matched design applies exactly in A19 and to the unweighted original folds. The cluster perturbations in A27 preserve the folds but change case weights.

| Strict minus file, unit-weighted F1 points | Central 95% frozen | Central 95% after refitting | Mean after refitting | Monte Carlo SE of refit mean |
|---|---:|---:|---:|---:|
| UK isolation and frustration | +0.29 to +9.71 | −12.78 to +24.33 | +3.00 | 0.74 |
| UK valence | −6.62 to +13.11 | −13.35 to +14.31 | +1.03 | 0.45 |

In the UK context comparison all viable draws retained the dominant goat. This limits the result to resamples supporting this particular fold design. The data do not establish that absence of that goat always makes assessment impossible under other partitions. The frozen range above zero disappears when the classifiers and selection procedure are rebuilt.

A27 conditions on the first partition for refits and paired frozen comparisons. A30's main conditional analysis averages three partitions, so its conditional ranges answer a different question. In A27, frozen scoring recalculates confusion matrices and losses while holding the first partition's original predictions unchanged. The table uses only refittable draws for both summaries. The central 95% ranges are descriptive sensitivity summaries. Failed comparisons select which compositions remain eligible. Limited sample size, discontinuous model choices and a small number of eligible replicates make interval endpoints unstable. Monte Carlo standard errors apply to the draw means alone.

The independent perturbation runs each change one ingredient at a time. Twelve new data partitions vary which development and test groups occur together, including the inner file assignment. Twelve fit seeds vary the ensembles on the original partitions. These smaller collections illustrate algorithmic and split dependence. The same animals occur repeatedly, so the spread does not give uncertainty across new farms. The perturbations hold the measurement algorithms and candidate menu fixed. They cannot account for the retrospective choice of study question or feature library.

[Every attempt](../tables/27_draws.csv) · [Support failures](../tables/27_support.csv) · [Presence of goat 99030](../tables/27_presence.csv) · [Split and fit variation](../tables/27_variability.csv) · [Frozen versus refit draws](../tables/27_fixed.csv) · [Matched ranges](../tables/27_paired.csv)

## Reusing the procedure

The procedural safeguard is to reserve independent outer groups before any choice. To use an additional measured archive, first verify waveform overlap, experimental labels, group provenance and caller concentration with the [manifest audit](../../advanced/docs/audit.md). Assign one stable group ID to all related observations. Connect groups sharing verified audio before splitting. Resolve ambiguous labels and report losses of coverage. Use the group unit relevant to the claim, for example whole farms for claims about new farms. A filename proxy alone cannot demonstrate animal independence.

The optional archive command accepts a CSV with columns `file`, `group`, `label` and the 14 [acoustic columns](../src/selection.py) in `PANEL`. Including `sha256` enables the check for repeated hashes across groups. Multiple rows for exactly identical observations should be reviewed before use. It requires at least four groups per class and feasible grouped partitions. If a common test set cannot be supported, report the gap. Do not silently weaken independence. A binary cutoff refers to the alphabetically second label.

```bash
python audit/src/selection.py --archive measurements.csv > selection_scores.csv
python audit/src/selection.py --check
python audit/src/selection.py --jobs 3
```

We tested the archive command on the existing 232 UK paired rows and reproduced all 12 model-selection score rows. The archive command prints the three paired evaluations without overwriting the study tables. The second command verifies the published study, including direct recomputation of 114 pooled scores from held-out probabilities and six complete refits. The third rebuilds all three phases. Scores depend on library versions, in particular tree fitting and numeric tie breaking. Work from the pinned input tables.

The [animal predictions](../tables/19_predictions_animals.csv.gz) and Italian predictions for [repeat 0](../tables/19_predictions_it0.csv.gz), [repeat 1](../tables/19_predictions_it1.csv.gz) and [repeat 2](../tables/19_predictions_it2.csv.gz) index rows from zero after filtering in the order of the pinned input tables. Integer units and outcome codes use the order of sorted unique values in each task. The task loader returns those keys and the original filenames. Each record includes the outer fold, observed outcome, selected threshold and probabilities. In multiclass prediction the threshold column is unused. Feature index lists in the candidate table refer to the seven highest-ranked columns of the outer training fold. Only the seven-feature candidates use them. The [pooled scores](../tables/19_outer.csv) supply primary and auxiliary weightings including the Italian excerpt comparison.

Across the current tasks, evaluating models on disjoint groups remains necessary when the target is unfamiliar animals or sources. The evidence for *selecting* a better model that way is less certain. Report both the validation design and the outer outcome. Treat an unchanged choice and a harmful change as legitimate results.
