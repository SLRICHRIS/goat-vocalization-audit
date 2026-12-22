# Phase 31 · Does retraining change the seven-species comparison?

[Analysis decisions](phase31_plan.md) · [Data and code](../README.md) · [Exact feasibility](support.md) · [All ranges](../tables/31_ranges.csv) · [Individual refits](../tables/31_fits.csv.gz)

## What was compared

Both procedures evaluate a classifier on animals that never appear in its training data. They differ in the **inner** choice of model and probability cutoff. One uses subsets of files for validation. The other keeps all the calls of each animal together. We report the change from file to whole-animal selection. A positive macro F1 difference favours selection by animal. A negative Brier difference favours selection by animal.

We started from the [screened call measurements](../../extension/tables/species_features.csv) and the [A19 procedure](../../audit/src/selection.py) at revision a7d8f576. All 2,592 eligible calls from 167 species-specific animal IDs contribute to the original comparison. Of those IDs, 104 have both valence labels. Each species has its own models. The comparisons concern prediction within seven species, evaluated on new individuals. They do not hold out species for training.

We use the archive’s protocol-assigned positive and negative labels. The Italian archive has no comparable animal identifiers or binary valence outcomes. It cannot enter this calculation. The UK calls appear in both phases of the present study under different outcome definitions.

![Eligible animals and recordings](../figures/01_animals.png)

## How a fit works

1. Use the three original outer partitions with seeds 190037 through 190039. Each has four folds of whole animals. Keep the test animals outside preprocessing, feature selection, tuning and training. The original assignments require both labels in every fold. Feasibility depends on this particular design.
2. Within each development set, use the three A19 validation folds defined by animal. For the file comparison, permute those fold indices within label. This preserves fold-by-label counts in the original panel. Removing animals or changing multiplicities can break that balance on resampled panels. Both arms retain the original masks. The comparison measures the performance of the two procedures under these perturbations.
3. Fit standardization on training calls using class-balanced weights. Rank features by the two squared standardized class means summed across labels. Recompute rankings in each inner and outer fit. The model choices are L2 logistic regression on all 14 features (C = 0.1), logistic regression on the top seven (C = 1), a random forest on 14 features and ExtraTrees on seven. Both ensembles use 16 trees, no internal bootstrap, minimum leaf size two and square-root feature subsampling. Each fit uses the original fixed tree seed schedule.
4. For each candidate, compare the cutoffs 0.5, 0.35 and 0.65 using pooled validation macro F1 with one total vote per animal before multiplicity. A positive classification requires a score strictly above the cutoff. Break ties by smaller summed Brier loss and then the listed order. Refit the candidates on all available development calls and apply the two chosen rules to the same unseen animals.
5. Pool predictions within each species and partition before scoring. Average the three partition scores and then the seven species equally. A species gets the same weight as each other species regardless of its animal count. Use the identical predictions to calculate the alternative score giving every call the same weight within its species.

## Resampling and checks

In each of 256 draws, sample as many animal IDs with replacement as there are IDs in each species. Carry an animal’s complete collection of measured calls with it. The [multiplicity table](../tables/31_weights.csv.gz) includes every ID and any zero counts. For goat valence the seed is 270001 plus the draw index. Each other species has an independent stream initialized by the sequence 310031, its index in the A19 species list and the draw index. Within a species the same counts enter all three partitions, both selection arms and both scoring rules.

Write $m_i$ for how often animal $i$ was drawn and $n_i$ for its number of eligible calls. A zero count excludes an animal. Training uses the weight $m_i$ for each call before normalizing each class to half of the total training weight of 100. One distinct recording remains one row for the minimum tree leaf count. Within each validation set, scoring uses $m_i/n_i$ for each eligible call when animals receive equal total weight and $m_i$ for call weighting. In a file validation arm, the count is taken over all pooled validation predictions in the development set.

For a weighted confusion matrix with entries TN, FP, FN and TP, compute macro F1 as

$$
F = \frac{TN}{2TN + FP + FN}+\frac{TP}{2TP + FP + FN}.
$$

The binary Brier loss sums the squared errors of both predicted class probabilities. Under this convention an uninformative 0.5 probability forecast has loss 0.5. The [held-out ID table](../tables/31_held.csv.gz) stores unweighted confusion counts and summed losses before multiplicity, so all reported scores can be recalculated independently.

The frozen calculation uses each original model’s unperturbed held-out predictions with the same animal weights as the refit. Its score difference is computed **only on the same supported draws**. The full refit also changes the training examples, scaling, feature ranking, classifier weights, selected model and cutoff. Frozen predictions cannot reflect these changes. Their comparison is descriptive. The difference between their variances cannot uniquely attribute uncertainty to a single stage.

### What counts as a failed comparison

For comparability with A27, skip an empty outer test fold. Require both labels in the pooled evaluation, at least two occupied inner folds per selector and both classes in every training set required for a nonempty validation or test fold. If any required step fails, the whole species-by-partition result is unavailable for that draw. Failed fits keep the first recorded reason and no score. A usable within-species result needs three completed partitions. A usable pooled result needs all 21. A further [exact count](support.md) checks these conditions without relying on the model outputs.

![Exact probabilities and observed support](../figures/02_exact_support.png)

## Results

**Full retraining changed the picture.** The primary comparison favoured selection by whole animal in 70 of 141 supported draws and selection by file in 71. With predictions fixed, these counts were 96 and 45. The original animal-weighted score rose from 60.73% to 61.17% macro F1, a gain of 0.45 points from the unrounded values. There is insufficient evidence for a consistent advantage.

| Animal-weighted macro F1 difference | Original, points | Complete draws | Refit median | Central 95% of refits |
|---|---:|---:|---:|---:|
| Cow/cattle | +4.63 | 256 | +0.27 | -10.32 to +8.97 |
| Goat | +5.08 | 247 | +0.85 | -8.29 to +8.79 |
| Horse | -0.90 | 254 | -0.23 | -10.24 to +8.52 |
| Pig | +1.24 | 256 | -0.58 | -4.47 to +2.12 |
| Przewalski's horse | -6.76 | 164 | +0.10 | -11.68 to +11.71 |
| Sheep | -2.11 | 256 | +0.26 | -8.07 to +7.54 |
| Wild boar | +1.94 | 235 | +0.45 | -5.54 to +6.37 |
| Seven species | +0.45 | 141 | -0.11 | -3.46 to +3.17 |

Each species uses every draw in which all of its partitions succeeded. The pooled row requires all seven species on the same draws. Individual species rows therefore cannot be averaged to reproduce that row’s percentiles. The two analyses of goats have different denominators. Phase 31 uses the 19 UK goat IDs represented in the valence sample. Phase 32 uses ten with both isolation and frustration calls.

![Species-specific changes](../figures/03_species_refits.png)

### Comparing the same 141 compositions

| Score change | Original | Frozen middle 95% | Refit middle 95% |
|---|---:|---:|---:|
| Animal-weighted F1, points | +0.45 | −1.21 to +2.09 | −3.46 to +3.17 |
| Call-weighted F1, points | −1.22 | −2.49 to +0.75 | −2.70 to +2.49 |
| Animal F1 gap minus call F1 gap, points | +1.67 | +0.14 to +2.87 | −2.63 to +2.21 |
| Animal-weighted Brier loss | −0.0057 | −0.0239 to +0.0121 | −0.0184 to +0.0315 |
| Call-weighted Brier loss | +0.0111 | +0.0011 to +0.0194 | −0.0216 to +0.0311 |

The standard deviation across animal-weighted F1 changes increased from 0.85 points to 1.68 points. The width of the central range roughly doubled. Reweighting fixed predictions suggested a positive difference between the two scoring rules. That pattern no longer held across the middle 95% of paired full refits. These are sensitivities to the empirical animal mix. They do not give a calibrated test of equality.

![Frozen versus fully retrained results](../figures/04_frozen.png)

The full-refit mean on complete draws was −0.10 points. Its Monte Carlo standard error was 0.14 points. The central 80% range was −2.36 to +1.96 points. With 141 draws, only about four observations lie near each tail of a central 95% range. Selection is discontinuous. When many IDs are absent, the set of trainable configurations can change sharply. These properties limit the value of the endpoints as population confidence limits. The earlier A30 frozen ranges used a larger set of draws. Here both methods use the same 141 compositions that permit full refits.

![Dependence on evaluation weights](../figures/05_weighting.png)

### What is missing from that average?

- Of 5,376 attempted species-by-partition evaluations, 5,178 completed. All 198 failures lacked a required training class. Of the failures, 157 involved Przewalski’s horse, 27 wild boar, 12 goats and two domestic horses. Of the successful comparisons, 77 had fewer than four occupied outer test folds. All sampled animals still received held-out scores in these comparisons.
- Of the 256 draws, 115 lacked at least one of the 21 required results. The [exact eligibility calculation](support.md) reproduces every feasibility flag independently. A probability of 56.06% for joint support agrees with 141 eligible draws under the scheduled resampling rule. Retaining only successful draws changes which animal combinations enter the comparison.
- A second calculation uses every eligible draw for each individual species and averages those seven supported means. This yielded −0.07 points with a Monte Carlo standard error of 0.11 points. Independent species streams allow us to sum the seven estimated mean variances and divide by 49. This still conditions on each species being evaluable.
- To describe the effect of missing comparisons, let $S$ be the sum of available F1 differences in a draw and $m$ the number of failed comparisons. Even if the missing comparisons could be assigned any valid difference, the completed average could only lie between $(S-m)/21$ and $(S+m)/21$. For Brier loss replace $m$ with $2m$. Averaging the two F1 endpoints separately across all 256 draws gave **−3.76 to +3.61 points** with equal animal weights. These limits concern hypothetical completion of a finite calculation. Failed fits have no measured performance. No values were filled in.
- When we dropped one species from the final average at a time, the observed F1 gap varied from −0.33 points without goats to +1.65 without Przewalski’s horse. The two species whose omission reversed the original sign were goats and cattle. Keeping the same 141 draws, every six-species refit range spanned zero.

![Species sensitivity and missing cells](../figures/06_species_sensitivity.png)

### Decisions and verification

Changing inner validation changed the candidate model in 58 of 84 original outer decisions. Including changes to just the cutoff makes this 69. Across 20,635 active outer decisions from complete species-by-partition refits, 13,283 changed the candidate and 16,754 changed the model or cutoff. The decisions share training data and cannot be used as independent trials.

We independently recomputed all scores from the per-animal counts and losses. All 84 original score rows and the status and available scores from 256 earlier A27 goat-valence attempts matched. We used the [original selection code](../../audit/src/selection.py). A [faster tree implementation](../src/engines.py) calls the compiled scikit-learn 1.8.0 splitters directly with the same seed sequence and tree construction settings. It is restricted to these finite, two-label inputs. The [equivalence tests](../tests/check_engine.py) compare all four candidates on 16 original and perturbed test cases and a full 28-step nested fit with the public API. Predictions, rankings and cutoffs agreed. The original estimator route is also available for full regeneration.

## Table guide

- [Animal weights](../tables/31_weights.csv.gz) include draw −1 for the observed sample, followed by draws 0–255. A species and its zero-based unit index identify the same animal in the [held results](../tables/31_held.csv.gz). The latter contains unweighted TN, FP, FN, TP and summed Brier per caller for each arm and successful fit. The class order is Negative, Positive.
- [Fit log](../tables/31_fits.csv.gz) includes every failure. In the choices field, each space-separated entry gives the outer fold, then the file and animal choices in order. Each choice gives the zero-based candidate index and cutoff joined by an @ sign. Model order follows step 3 above. [Decision counts](../tables/31_choices.csv) distinguish the original panel from perturbed panels.
- [Paired differences](../tables/31_paired.csv.gz) contains one row per supported species or pooled comparison per draw, after averaging partition scores. [All summaries](../tables/31_ranges.csv) use the mean and empirical quantiles with linear interpolation. The fields positive, negative and exact_zero describe signs across the same supported draws. Brier signs have the opposite interpretation to F1.
- [Support](../tables/31_support.csv), [limits for incomplete draws](../tables/31_envelopes.csv.gz), [averages](../tables/31_aggregate.csv) and [leave-one-species results](../tables/31_omit_species.csv) identify the populations entering each estimate.

For the full rebuild use the [repository commands](../README.md). The individual programs are [train.py](../src/train.py) and [summarize.py](../src/summarize.py).
