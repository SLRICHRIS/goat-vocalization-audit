# Caller familiarity, sampling budgets and transfer

[Plan](../PLAN.md) · [Analysis code](../src/animals.py) · [Results index](../README.md)

**A familiar caller improved the average probability forecasts under both weighting rules.** Balancing the two labels within callers reduced the apparent advantage in the UK isolation experiment. Across the seven valence tasks the advantage grew under balancing. Fitting a model to very few calls also revealed how the scoring rule can change the conclusion. At the four-call budget, UK threshold decisions improved on average while within-animal ranking worsened.

## Observations and estimands

The [OpenFARM features](../../extension/tables/species_features.csv) are joined to the [source manifest](../../results/Ungulate_manifest.csv) by file, animal, species and valence. We apply the existing duplicate and metadata screen. Of 2,592 retained recordings from 167 species-specific identities, 2,147 calls come from the 104 identities observed under both valences. The labels represent experimental contexts. All seven species have at least three callers with two calls per valence. The analysis cannot establish the animals' subjective states.

The [UK sample](../../results/UK_calls.csv) excludes all four members of the two [flagged containment pairs](../../results/UK_near_duplicates.csv). Among the 357 remaining recordings, 264 correspond to short isolation or food frustration. Ten animals contribute 232 calls across both conditions. Short isolation is coded as 1 for this task. Both conditions are coded as negative in the valence task, which uses anticipation as the positive condition. The two tasks use overlapping animals and recordings. Recording location can differ by UK context.

All fits use the same 14 measured predictors. They represent active duration, amplitude range and change, zero-crossing rate, spectral centroid, rolloff, entropy, flatness and six cepstral coefficients. No files are generated or modified. Identities and labels define admissible comparisons and training weights. No ID, name or directory enters the predictors.

For a fitted probability of label 1, Brier loss is the squared difference between the probability and the label. We average loss within each test animal and label before averaging the two labels, then animals, and finally species for the seven-task mean. Under this target distribution a constant 0.5 forecast scores 0.25. Balanced accuracy uses a strict probability threshold above 0.5 for label 1. Within-animal AUC counts the fraction of positive and negative pairs in the right order, giving ties half credit.

The weighted logistic model minimises mean weighted log loss plus the squared coefficient norm divided by 200. The intercept has no penalty. The training weights sum to one in the loss, so the penalty stays constant as the sample changes. This is equivalent to the [scikit-learn logistic objective](https://scikit-learn.org/1.8/modules/linear_model.html#binary-case) with C = 1 and total sample weight 100. The scale was fixed across experiments for comparability. It is a modelling choice, and a relatively weak penalty can yield overconfident predictions in tiny samples. Standardisation uses weighted training moments only, with scale one for a constant feature. A damped Newton solver requires a maximum absolute gradient below 2 × 10⁻⁹. The verification command independently compares predictions against scikit-learn.

## A21. Does a familiar caller help when labels are balanced?

[Support](../tables/21_support.csv) · [All matched draws](../tables/21_trials.csv.gz) · [Animal means](../tables/21_animals.csv) · [Task summaries](../tables/21_familiarity.csv) · [Deletion checks](../tables/21_scoring.csv)

For each caller with at least two observations per label we sample one other eligible caller uniformly from the same task. The following operations repeat 40 times per target, using seed 210421. There were 3,840 paired draws, each with four fitted models.

1. Reserve one randomly chosen call of each label from both animals. The target pair is scored in every arm. The donor pair is set aside to maintain symmetry.
2. For each label take the smaller remaining count across target and donor. Sample that many calls without replacement from each animal's remaining pool. Keep the complete records of all other paired animals as a common training set.
3. Use the target's matched training calls in the familiar condition. Substitute the donor's calls in the unseen condition. Training file counts, per-label counts and number of animals match exactly.
4. Each training animal receives equal total weight. In the empirical rule, divide that weight between its labels in proportion to counts available after reserving the pair and before matching. This preserves the observed remaining proportions even when one block is subsampled. In the balanced rule, give each label half the animal's weight. Repeat scaling and fitting for each rule and training allocation.

The familiarity gain equals unseen Brier loss minus familiar Brier loss. Positive values favour a familiar caller. The interaction is empirical gain minus balanced gain.

| Target | Eligible callers | Empirical gain | Balanced gain | Interaction |
|---|---:|---:|---:|---:|
| Cattle | 13 | 0.0002 | 0.0221 | −0.0219 |
| Goats, valence | 10 | 0.0119 | 0.0215 | −0.0096 |
| Domestic horses | 11 | 0.0108 | 0.0286 | −0.0178 |
| Pigs | 26 | 0.0123 | 0.0128 | −0.0006 |
| Przewalski's horses | 3 | −0.0357 | −0.0268 | −0.0089 |
| Sheep | 15 | 0.0096 | 0.0259 | −0.0163 |
| Wild boar | 12 | 0.0180 | 0.0198 | −0.0018 |
| **Valence, equal species** | **90** | **0.0039** | **0.0149** | **−0.0110** |
| UK goats, isolation vs frustration | 6 | 0.0409 | 0.0216 | 0.0193 |

Under balanced weighting the mean balanced accuracy was 71.17% on familiar valence callers and 69.31% on unseen callers. For UK context it was 72.29% and 68.33%. The UK Brier interaction moved from 0.0137 to 0.0280 when omitting one animal from scoring. The seven-species interaction ranged from −0.0127 to −0.0091 when omitting one target species from the mean. These calculations hold the fitted models fixed.

The comparison changes which animal supplies training examples. The reweighting also changes coefficients and the feature scaling. Recording conditions, context associations and ease of prediction can all contribute. The residual gain under balancing cannot be assigned uniquely to biological voice recognition. The matched training design applies to eligible paired callers. It does not recover the prevalence in routine farm recordings.

## A24. More animals or more calls per animal?

[Design grid and feasibility](../tables/24_support.csv) · [Paired trials](../tables/24_trials.csv.gz) · [Animal results](../tables/24_heldout.csv) · [Budget results](../tables/24_budget.csv) · [Four-call deletion checks](../tables/24_scoring.csv)

For every paired test animal, all its calls stay outside training. For each pair of positive integers b and k, the depth arm uses b training animals with 2k calls of each label. The breadth arm uses 2b animals with k calls of each label. Both train on 4bk calls with equal class counts and unit weight per call before loss normalisation.

The grid crosses b in {1, 2, 3, 4, 6, 8} with k in {1, 2, 3, 4}. A design must be possible for every test animal, so at least 2b + 1 animals must each have 2k observations per label. From that common pool, excluding the test animal, draw 2b donors without replacement and randomly select 2k calls per label from each. The first b donors contribute all selected calls in the depth arm. All donors contribute the first k selected calls per label in the breadth arm. Half the training calls coincide, and sampling is without replacement within each fit.

The analysis used 24 allocations per test animal and design with seed 240424. Of 192 task-by-budget combinations, 69 were supported, producing 30,048 paired fits. Model differences in these tables are breadth minus depth. Lower values favour breadth for Brier loss, and higher values favour breadth for balanced accuracy and AUC.

| Four-call comparison | Depth, one donor | Breadth, two donors | Difference |
|---|---:|---:|---:|
| Valence, balanced accuracy | 56.33% | 59.33% | +3.00 points |
| Valence, within-animal AUC | 0.619 | 0.647 | +0.029 |
| Valence, Brier loss | 0.383 | 0.351 | −0.032 |
| UK context, balanced accuracy | 53.64% | 55.10% | +1.47 points |
| UK context, within-animal AUC | 0.653 | 0.619 | −0.034 |
| UK context, Brier loss | 0.421 | 0.401 | −0.020 |

Differences use unrounded values. The four-call design is common to all tasks. For valence, omitting Przewalski's horses, with only four paired test animals, reduces the balanced accuracy gain to 1.78 points. Both valence and UK four-call mean probability forecasts performed worse than constant 0.5. An increase in accuracy does not guarantee reliable probability estimates.

The largest feasible UK budget was eight calls. Moving from two to four donors there increased balanced accuracy from 55.93% to 57.39%, while the change from one to two donors at the same budget was only 0.15 points. The eligible donor pools differ. Only pigs supported all 24 allocation combinations. At the 128-call pig budget, balanced accuracy was 81.81% with eight donors and 82.73% with 16. Individual budgets should be interpreted independently because changing the required call count also changes who can supply training data.

For A21 and A24 the Monte Carlo standard errors quantify numerical variation from sampling calls and donors conditional on these data. A21 uses the standard deviation across repetition means divided by the square root of 40. A24 sums the variances of independently drawn animal means, then takes the square root and divides by the number of test animals. Deletion checks exclude individual scoring units while retaining fitted predictions. The repeated draws, overlapping budgets and shared test observations cannot be counted as independent evidence across farms or biological populations.

## A29. Does excluding a whole taxonomic family change transfer?

[Training sets](../tables/29_training.csv) · [Call probabilities](../tables/29_predictions.csv.gz) · [Animal estimates](../tables/29_heldout.csv) · [Species results](../tables/29_transfer.csv) · [Strata](../tables/29_strata.csv) · [Hierarchical sensitivity](../tables/29_hierarchy.csv)

A model learned from all other species is compared with one excluding every member of the target's family. Bovidae includes cattle, goats and sheep. Equidae includes domestic horses and Przewalski's horses. Suidae includes pigs and wild boar. Each source species receives equal training weight, each paired animal equal weight within species and each label half the animal's weight. The target includes all its paired callers. The within-caller AUC is averaged over callers and then species.

We also fit all training subsets with the same number of species as the family holdout, excluding the family holdout itself. These matched reference subsets each contain at least one relative of the test species. Their mean AUC matches species counts, while training animal counts, context composition and call counts can still differ. Each test target also has a fit trained exclusively on the opposite domestic or wild category. The wild category refers to the two taxon labels, wild boar and Przewalski's horse. It implies nothing about whether the animals were recorded in captivity. The analysis evaluates 95 training configurations.

| Test targets | Species withheld | Family withheld | Family minus species |
|---|---:|---:|---:|
| All seven | 0.5924 | 0.5939 | +0.0015 |
| Five domestic taxa | 0.5434 | 0.5411 | −0.0024 |
| Two wild taxa | 0.7148 | 0.7259 | +0.0110 |
| Goat excluded from evaluation | 0.6109 | 0.6072 | −0.0038 |
| Goat excluded from fitting and evaluation | 0.6135 | 0.6029 | −0.0107 |

The near-zero overall change includes −0.0670 in sheep and +0.0649 in wild boar. A family-held-out AUC of 0.431 in pigs is still below 0.5 despite an improvement over the species holdout. Neither the domestic/wild contrast nor the family comparison identifies an evolutionary effect.

### Conditional hierarchical model

For each target species compute the mean paired difference in caller AUC and its standard error across callers. Treat those observed means as approximately normal about the species effects with the estimated scoring variances. Species effects have a normal distribution with mean μ and standard deviation τ. The baseline priors are normal with standard deviation 0.20 and mean zero for μ, and half-normal with scale 0.05 for τ. The analysis integrates μ analytically and uses midpoint quadrature over τ from zero to two with spacing 0.0005. Halving the spacing changes reported estimates by less than 0.000001.

| Contrast | Posterior mean | Central 95% credible interval | Central 95% predictive interval |
|---|---:|---:|---:|
| Family minus species | +0.0073 | −0.0419 to +0.0524 | −0.1091 to +0.1183 |
| Family minus matched training subsets | +0.0182 | −0.0279 to +0.0569 | −0.0796 to +0.1055 |

Prediction refers to a latent effect for another exchangeable species, excluding new measurement error. The posterior mean partially pools species according to their estimated precision. The table above it uses equal-species arithmetic means. The sensitivity table changes the prior scale for τ to 0.02 and 0.15, doubles the scale for μ, doubles the scoring standard errors and omits each target species in turn. Every predictive interval spans zero. Omitting a target from this synthesis preserves the earlier fits. The separate goat exclusion experiment retrains after excluding goat records.

Shared training examples, common experimental procedures and related species undermine independent-species assumptions. The estimates condition on the recorded labels, screening and fitted scores. Family results come from only three taxonomic groups, and four paired callers represent Przewalski's horses. These are descriptive checks of sensitivity under explicit assumptions. The data cannot establish a universal transfer effect.

## Reproduction and checks

From the repository root, run `python audit/src/animals.py --check` to verify saved tables. Run `python audit/src/animals.py` to regenerate them. Verification cross-checks the solver against scikit-learn, checks support and matched counts, recalculates summaries from trial and caller tables, independently computes AUC from saved probabilities for the main and sensitivity fits, and checks the training species for each family exclusion. The matched subset fits retain their caller-level results and training composition. Sampling uses recorded calls exclusively. No synthetic calls, inferred identities or missing labels enter the analyses.
