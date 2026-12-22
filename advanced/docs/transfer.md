# What transfers to a new species or experimental procedure?

[Working protocol and sequence of decisions](transfer_plan.md) · [Code](../src/transfer.py) · [Animal results](../tables/transfer_animal.csv) · [Every score](../tables/transfer_scores.csv) · [Predictions](../tables/transfer_predictions.csv.gz)

**The seven-species mean AUC was 0.609 for the within-animal ranker.** Excluding experimental context codes shared with the test species reduced this mean to 0.500. Training on random subsets matched to the remaining animals and call counts gave 0.512. The large unadjusted drop combines several changes in training support. The small matched difference leaves the role of exact context overlap unresolved.

## What the outcome means

The [OpenFARM manifest](../../results/Ungulate_manifest.csv) supplies positive and negative labels assigned by the source protocols. The 15 observed context codes each map to a single label in this screened dataset. This makes a context-specific sound pattern a possible predictor of valence. There is no within-code reversal that could distinguish such a pattern from a response to emotional valence itself.

For example, the goat outcome compares food anticipation with the combined set of isolation and food frustration. It differs from the UK analysis that contrasted isolation with frustration. Italy does not supply compatible valence labels or animal IDs. This part uses only the seven-species archive.

- [Phase 13 features](../../extension/tables/species_features.csv) provide 2,592 retained calls from 167 species-specific IDs. The analysis retains the original screening decisions. WAV digests are unique in this set.
- [Eligibility](../tables/transfer_cohort.csv) requires both labels for the same animal. A total of 104 animals and 2,147 calls qualify. Requiring three calls of each label leaves 71 animals and 1,666 calls. This restriction changes the target population.
- [Context coverage](../tables/transfer_contexts.csv) records the code, broad family, number of calls and number of animals. Holding out a species removes all its animals from training. Every model input is a measured acoustic feature. Neither the context nor the species or caller code is a predictor.

![Animal counts by eligibility and species](../figures/05_transfer_cohort.png)

## Phase 20 · Predicting the order of two calls from the same animal

For each test animal, compare the model scores of every positive-labelled call with every negative-labelled call from that animal. Its AUC is the fraction of correctly ordered pairs, giving a tie one half. An uninformative ordering has expected AUC 0.5. Average these AUCs within species with equal animal weights, then average the seven species equally. The underlying pairs can share calls. They are never counted as independent samples.

### Training on the other six species

Use active duration, amplitude interquartile range and change, zero crossing rate, spectral centroid, 85% rolloff, entropy, flatness and six cepstral coefficients. In each training fold give species equal weight, then animals equal weight within a species, then both labels equal weight within each animal. Within a label, average the available recordings. Compute all feature means and standard deviations with these training weights.

For standardized features $z$, the ranker minimizes the following loss over observed positive and negative calls from the same animal.

$$
L_{pair}(w) = E_{s,i} E_{+, - | i}[(1-w^T(z_+ - z_-))^2] + 0.1\lVert w\rVert^2.
$$

The absolute regression comparator uses the same data, training weights and scaling. It predicts a centered label $y$ of +0.5 or −0.5 for an individual call.

$$
L_{call}(v) = E_{s,i} E_{call | i}[(y-v^Tz)^2] + 0.1\lVert v\rVert^2.
$$

The intercept in the absolute model is zero after centering because the weighting balances both labels. Pairwise comparisons cancel any additive animal-specific feature offset. Other recording differences can persist. Both models produce continuous scores for ordering. They are uncalibrated. The same numerical penalty does not imply equal effective shrinkage, so the analysis also varies the penalty. All terms are evaluated by first and second moments of observed recordings. An independent implementation reconstructs the main fitted scores using all observed call pairs explicitly.

### Results by held species

| Target species | Animals | Calls | Ranker AUC | Absolute AUC | Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cattle | 18 | 593 | 0.468 | 0.416 | +0.052 |
| Goat | 13 | 341 | 0.538 | 0.496 | +0.042 |
| Horse | 12 | 195 | 0.737 | 0.769 | −0.032 |
| Pig | 26 | 516 | 0.445 | 0.368 | +0.077 |
| Przewalski’s horse | 4 | 32 | 0.812 | 0.788 | +0.024 |
| Sheep | 19 | 281 | 0.631 | 0.642 | −0.011 |
| Wild boar | 12 | 189 | 0.633 | 0.655 | −0.021 |
| **Equal-species mean** | **104** | **2,147** | **0.609** | **0.590** | **+0.019** |

Differences use unrounded scores. The mean ranking gain of 0.0188 had a paired 95% refit range of **−0.0323 to +0.0872**. This comparison does not establish a consistent advantage. The ranker scored below 0.5 on cattle and pigs, even though its mean over the seven targets exceeded 0.5.

![Ranker and absolute model results with 2,000 refit ranges](../figures/06_transfer_ranking.png)

### What the ranges cover

Draw eligible animals with replacement within each fixed species, with seed 29741. Keep the observed number of animals per species. Represent repeated selection by integer weights. In one draw use the same multiplicities across all seven held-species fits and both models. Recompute the training means, variances and model coefficients, then recompute the animal-weighted AUC on each target. The 2.5th and 97.5th percentiles across 2,000 draws give the ranges. Draw zero is the original cohort.

The [intervals](../tables/transfer_intervals.csv) and [refit results](../tables/transfer_draws.csv.gz) reflect animal sampling under the observed species and protocols. They require animals to be suitable independent sampling units within each species. They exclude any new-species or new-study uncertainty. Small numbers of animals, related taxa and possible shared recording conditions limit interpretation. The seven folds reuse training species. No p value treats these folds as independent replicates.

### Sensitivity

| Eligible cohort or penalty | Ranker | Absolute regression |
| --- | ---: | ---: |
| Original, penalty 0.1 | 0.6092 | 0.5903 |
| At least three calls of each label | 0.5812 | 0.5940 |
| Omit goat 99030 | 0.6114 | 0.5907 |
| Penalty 0.01 | 0.6008 | 0.5852 |
| Penalty 1 | 0.6150 | 0.6085 |

The small advantage reverses when requiring three calls of each label. Removing goat 99030 took 217 calls out of this analysis, including anticipation calls. In this weighting scheme the seven-species mean changed little. For comparison, rescoring the [earlier Phase 13 predictions](../../extension/tables/species_transfer_predictions.csv) on these same 104 test animals yields 0.5664 for logistic regression and 0.5950 for ExtraTrees. Those models also trained on animals with only one label, so these are descriptive reference points. [Sensitivity table](../tables/transfer_sensitivity.csv)

![Effect of eligibility and regularization strength](../figures/07_transfer_sensitivity.png)

## Phase 21 · Simultaneously withholding the species and its context codes

Take the complete context vocabulary of the held species, including animals with only one label. Remove every occurrence of these codes from the other six species, then retain just those source animals that still have both labels. Score the same target animals as in Phase 20. The vocabulary defines a retrospective split using metadata. It is not an input to the audio model.

### Controls for changes in training composition

For each surviving source animal and label, draw the exact number of remaining calls from that animal’s original pool without replacement, before the code exclusion. This preserves the remaining species, animals and per-label counts. Use 50 allocations from seed 29742 where alternatives exist. Fit the ranker for every allocation and average the resulting AUCs. A single identical allocation is enough when there are no alternative calls.

| Target | Paired training IDs before | IDs after | IDs with alternative calls | Original | Exclusion | Matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cattle | 86 | 86 | 0 | 0.468 | 0.468 | 0.468 |
| Goat | 91 | 40 | 7 | 0.538 | 0.563 | 0.568 |
| Horse | 92 | 90 | 1 | 0.737 | 0.706 | 0.727 |
| Pig | 78 | 56 | 8 | 0.445 | 0.409 | 0.374 |
| Przewalski’s horse | 100 | 74 | 10 | 0.812 | 0.294 | 0.408 |
| Sheep | 85 | 56 | 8 | 0.631 | 0.604 | 0.579 |
| Wild boar | 92 | 75 | 0 | 0.633 | 0.458 | 0.458 |
| **Equal-species mean** | | | | **0.609** | **0.500** | **0.512** |

Cattle have no exact codes in common with the other species. For wild boar, the affected training animals no longer have both signs and therefore disappear from the paired cohort. Neither target permits a distinct matched subset. In the five targets with any alternative calls, mean AUC was 0.5154 after exclusion and 0.5311 in the matched comparison. Excluding entire source animals and species lies outside the within-animal comparison. The surviving IDs with alternative calls are called `exchangeable_ids` in [the support table](../tables/transfer_purge.csv). It counts available choices without assuming statistical exchangeability.

![Exact-code exclusion and matched controls](../figures/08_transfer_exclusion.png)

### Additional refit analysis after seeing the drop

This check was added after inspecting the preceding comparison. It reuses all 2,000 Phase 20 animal draws, refits the excluded model and every recorded matched training subset, and retains paired outcomes for each held species. Source species with no surviving sampled training animals receive no weight. In 137 draws each for the goat and horse targets, fewer source species contributed than in the original exclusion. Every draw permitted a fit. The exact 50 control allocations were fixed across resamples.

| AUC contrast | Point estimate | Central 95% refit range |
| --- | ---: | ---: |
| Exclusion minus original | −0.1088 | −0.1617 to −0.0154 |
| Exclusion minus matched | −0.0112 | −0.0447 to +0.0263 |
| Exclusion minus original, six targets | −0.0407 | −0.0922 to +0.0139 |
| Exclusion minus matched, six targets | +0.0059 | −0.0189 to +0.0213 |

The six-target summary drops only the Przewalski’s horse test score from the mean. Its four test animals accounted for a disproportionate part of the change. It can still contribute to training for other targets. The apparent loss in the seven-species mean is sensitive to that choice. The matched analysis cannot establish either a harmful effect or equivalence of conditions. [Refit intervals](../tables/transfer_purge_intervals.csv) · [Paired draws](../tables/transfer_purge_draws.csv.gz)

### A deliberately broader exclusion

Pool separation and isolation, pool reunion procedures, pool all food-related contexts, and leave affiliative and agonistic interactions as separate categories. This rule ignores many protocol differences and tests a stronger restriction. Six targets retain two or three source species with paired data. The seventh, Przewalski’s horse, leaves only 192 positive-labelled calls and no paired training animals. Its corresponding AUC is undefined. Over the same six targets, mean AUC is 0.5753 before exclusion, 0.5027 after broad exclusion and 0.5382 in matched controls. These broad comparisons are descriptive.

![Broader exclusions remove the last eligible source animals in one target](../figures/09_transfer_families.png)

## Phase 25 · Testing a different procedure in the same species

For each test animal, fit the ranker in one procedure and score it in another. Both training and testing require two labels within an animal. Exclude that entire animal from training even if it appears in both procedures. As a comparison, fit the same model on other animals under the target procedure and score the same calls. Repeat in reverse. Each target animal contributes one AUC.

| Species | Training → test | Test IDs | Training IDs, other procedure | Other procedure AUC | Same procedure AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Cattle | Physical → visual/full | 17 | 4–5 | 0.494 | 0.744 |
| Cattle | Visual/full → physical | 5 | 16 | 0.254 | 0.606 |
| Horse | Individual → group | 10 | 5–6 | 0.646 | 0.694 |
| Horse | Group → individual | 6 | 9–10 | 0.688 | 0.291 |
| Przewalski’s horse | Interactions → food/separation | 3 | 1–2 | 0.967 | 0.983 |
| Przewalski’s horse | Food/separation → interactions | 2 | 2–3 | 0.667 | 1.000 |

In cattle, the physical contrast combines physical reunion and physical separation, while the other combines visual reunion and full separation. For horses, the contrasts combine reunion and separation under group or individual conditions. For Przewalski’s horse, the contrasts combine affiliative and agonistic interactions or food anticipation and group separation. These are analytical pairings of available codes.

The cattle comparison produced lower scores across procedures in both directions. Horse results depended on direction. The final two comparisons have at most three test animals and at least one training arm with fewer than three animals. These are case checks. Different source animals, call counts and training sizes can explain part of every contrast, so no result isolates a procedure effect. [Protocol summaries](../tables/transfer_protocol.csv) · [Fold counts](../tables/transfer_protocol_folds.csv)

![Transfer between procedures in each direction](../figures/10_transfer_procedures.png)

## Reproduction

From the repository root, use the environment in the repository’s root `requirements.txt`. The default command recomputes all models, refits, checks and figures. The verification command reads the released tables without refitting every draw.

```bash
python advanced/src/transfer.py --check
python advanced/src/transfer.py --plots
python advanced/src/transfer.py
```

The [assignment table](../tables/transfer_fits.csv.gz) lists the training rows of the [screened cohort](../tables/transfer_cohort.csv) for each fit. Join to the [predictions](../tables/transfer_predictions.csv.gz) by `fit`. The `file` column identifies the original call. A shared fit key records the two model scores when both are evaluated. The `trial` field distinguishes matched subsets or directions. The checks independently reconstruct the primary model by explicitly forming every observed within-animal feature difference, verify all 644 assignments and recompute all AUCs from 195,691 held-out scores. All estimates use existing observations. Results remain retrospective and conditional on this archive.
