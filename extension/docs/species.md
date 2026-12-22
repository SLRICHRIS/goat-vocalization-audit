# Phase 13 · Seven species and the effect of caller separation

**Question.** Does a file-level estimate of valence classification change when the test set contains only animals absent from training? Within the same seven species, the answer depends on the classifier and how much influence a frequently recorded animal receives.

[Source code](../src/species.py) · [Coverage and conflicts](../tables/species_audit.csv) · [Performance by species](../tables/species_scores.csv) · [Summary](../tables/species_summary.csv) · [Transfer](../tables/species_transfer.csv)

## Main comparison

This experiment uses the **positive and negative valence labels** supplied in the [prepared OpenFARM release](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851). These labels represent study contexts. In goats, short isolation and food frustration share the negative label, while food anticipation is positive. The result here addresses a different question from separating isolation from food frustration.

Across seven species with equal weight per species, file-level splits gave the higher macro F1 in five species for logistic regression and in all seven for ExtraTrees. The largest difference for each classifier occurred in goats.

| Classifier | File split | Unseen IDs | Gap in points | Conditional 95% bootstrap limits | Gap after omitting one species |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 70.52% | 66.98% | +3.54 | +0.01 to +6.83 | +2.32 to +4.45 |
| ExtraTrees | 71.73% | 65.45% | +6.28 | +2.37 to +9.75 | +4.85 to +7.23 |

Gaps use unrounded values. Each gap subtracts the unseen-ID score from the file-split score. The analysis measures sensitivity to the evaluation protocol. It cannot identify a causal effect of animal identity because animals, recording sessions, locations and contexts can be correlated.

![Valence macro F1 gaps from matched file and ID partitions](../figures/31_species_gaps.png)

[Vector PDF](../figures/31_species_gaps.pdf) · [Unrounded results](../tables/species_scores.csv) · [Fold assignments and probabilities](../tables/species_predictions.csv) · [Scores by repetition](../tables/species_by_repeat.csv)

### How much does each animal influence the score?

The primary scoring procedure gives one vote to each file in the confusion matrix. Recalculating that matrix with equal total weight for every animal within its species reduced the mean gap to **+2.63 points for logistic regression and +3.42 for ExtraTrees**. For goats alone, the corresponding gaps fell from +10.87 to +3.76 and from +14.87 to +2.87 points. This [sensitivity check](../tables/species_equal_id.csv) holds the fitted models and predictions fixed. It changes only the weights used for scoring.

### Is information about the individual recoverable?

As a separate diagnostic, each classifier predicts a known animal ID from 14 acoustic measurements. Every eligible ID has at least three files. We use three stratified file folds, repeated five times, and report mean per-ID recall. Among the 14 eligible goats, logistic regression achieved 67.96% balanced accuracy and ExtraTrees achieved 49.23%. Uniform guessing would average 7.14%. Context, session and microphone cues could contribute. No unknown-animal identification is attempted.

![Valence performance and known-caller identification](../figures/32_species_models.png)

[Vector PDF](../figures/32_species_models.pdf) · [Identification results and eligible counts](../tables/species_identity.csv)

## Source audit and exclusions

Every decoded WAV was checked against its supplied SHA-256 and the [source manifest](../../results/Ungulate_manifest.csv). The three source tables contain 3,181 rows with 2,825 distinct hashes. Of 219 repeated hashes, 196 occur under multiple animal IDs and 11 under both valences. These groups overlap. The conflicting valences involve 21 wild boar rows and two Przewalski’s horse rows. We excluded all rows belonging to a repeated hash, including those with consistent labels, to avoid selecting a preferred identity.

| Sequential filter | Rows removed | Rows left |
| --- | ---: | ---: |
| All prepared records | 0 | 3,181 |
| Any repeated WAV hash | 575 | 2,606 |
| Unmatched metadata in wild boar | 10 | 2,596 |
| Four previously identified [goat containment matches](../../results/UK_near_duplicates.csv) | 4 | 2,592 |

The resulting cohort has 167 species-specific IDs and 637 positive and 1,955 negative calls. The same numeric identifier in different species is treated separately. Exact hashing misses partial overlaps, gain changes and altered copies. Only the goat subset had an additional near-duplicate screen. The filtering is consequently conservative about exact duplication and incomplete with respect to other dependence.

![Exact duplicate WAVs and cattle holdout sensitivity](../figures/33_species_repeats.png)

[Vector PDF](../figures/33_species_repeats.pdf) · [Audit by species](../tables/species_audit.csv) · [Rows grouped by repeated WAV hash](../../results/Ungulate_repeated_hashes.csv)

### Separate cattle experiment on the supplied partitions

The source-provided **train_raw** and **test_raw** partitions have 111 test files out of 496 with exact training WAV matches. Cattle account for 109 and domestic horses for two. The 826 files from pigs and wild boars in **pig_family_heldout** have no corresponding train_raw/test_raw partition for this calculation. We make no claim about any model or split used by the original study authors.

Among cattle, the 26 training IDs and six test IDs are disjoint. Nevertheless, 92 shared WAV hashes connect 138 of the 982 training files to 109 of the 272 test files. All these files carry the negative label. We retained the entire cattle test set to measure the effect of removing the overlapping material from training.

- **All** fits on the 982 original training rows.
- **Purged** removes all 138 rows whose WAV hash occurs in the test set. There are 844 training rows left.
- **Control** removes 138 rows from 92 other training hashes that are absent from the test set. Each deletion matches the number of hash groups at each multiplicity and the aggregate context counts of the purged rows. Every deletion removes 122 full-separation and 16 physical-separation examples. The distribution of individual IDs can still change.

Each of 50 draws uses the same model seed across arms. The test rows stay fixed. The gap is the mean control score minus the mean purged score. The draw ranges describe variation in matched deletions and model seeds. They do not estimate uncertainty across farms or animals.

| Classifier | All, macro F1 | Control | Purged | Gap in points | Central 95% of paired gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 44.95% | 45.61% | 40.64% | +4.97 | +3.62 to +6.12 |
| ExtraTrees | 48.91% | 50.20% | 53.42% | −3.22 | −7.53 to +1.94 |

The signs persisted when each of the 248 distinct test hashes was scored once (+4.48 and −3.51 points). The corresponding full-test AUROC gaps were +0.37 and +6.68 points. ExtraTrees improved the ranking of examples with the overlaps retained but had lower macro F1 at the fixed threshold. This shows why the presence of exact duplicates alone cannot determine either the direction or size of a score change.

[Arm measurements](../tables/species_cattle_runs.csv) · [Means and quantiles](../tables/species_cattle_summary.csv) · [Control indices](../tables/species_cattle_controls.csv). Indices are zero-based within the cattle train_raw subset of the source manifest, in its original order.

## Transfer beyond the training species

Training on six species and evaluating on the seventh gave equal-species mean macro F1 scores of **46.49% for logistic regression and 46.85% for ExtraTrees**. Every training species–valence combination gets equal total weight. Each held-out species is evaluated once. The grey-outlined diamonds show a separate within-species analysis that holds out caller IDs.

![Leave-one-species-out scores with uncertainty and within-species comparators](../figures/34_species_transfer.png)

[Vector PDF](../figures/34_species_transfer.pdf) · [Transfer estimates](../tables/species_transfer.csv) · [Individual predictions](../tables/species_transfer_predictions.csv)

The species differ in contexts as well as in acoustics. The always-negative comparator depends on each target’s class distribution. A macro F1 of 50% is not a universal chance level. These results describe transfer within a single assembled collection. They cannot establish replication in an independently collected archive.

## Analysis specification

1. **Audio.** The [feature table](../tables/species_features.csv) includes all source rows with a `kept` flag. The same [signal-processing code](../../analysis/acoustics.py) calculates active duration, amplitude IQR and change, zero-crossing rate, spectral centroid, rolloff, entropy, flatness and six mean cepstral coefficients. The input is the original mono 16-bit PCM waveform. No metadata fields enter the model. All selected features were finite. No samples are synthesised.
2. **Models.** Logistic regression uses training-only standardisation and L2 regularisation with C = 1. ExtraTrees uses 80 trees, two samples per leaf as a minimum, square-root feature subsampling and one thread. Within each species the training weights are balanced by class. A positive prediction requires probability above 0.5. These are fixed specifications with no hyperparameter or threshold optimisation.
3. **Matched evaluation.** Build five folds of whole animal IDs with each valence represented in each fold. Use the first feasible seeded allocation. For the comparison, permute the fold assignments separately within each valence. This keeps the exact positive and negative file counts of every fold unchanged. Each file has one out-of-fold prediction per protocol and repetition. Calculate macro F1 over all out-of-fold predictions per repetition, then average over five repetitions. The repetitions share observations.
4. **Uncertainty.** Resample IDs within a species 10,000 times, retaining all their calls and the same multiplicities across protocols and repetitions. Require both valences in each draw. Use percentile limits for the paired differences. For the equal-species mean, sample seven species with replacement and then a caller-resampled estimate for each selection. These intervals condition on fixed predictions and omit model refitting uncertainty. Shared source studies, a small number of species and unverified recording sessions limit external inference.
5. **Directional check.** As a sensitivity analysis, two-sided exact sign tests across the seven species give p = 0.4531 for logistic regression and p = 0.0156 for ExtraTrees. Holm adjustment over the two models gives 0.4531 and 0.0313. The calculation assumes independent species-level directions with equal probability under the null. Related taxa and shared study procedures can violate this assumption. Treat these checks as descriptive evidence alongside the estimates.

## Reproduction

From the repository root, use the pinned environment listed in [requirements.txt](../../requirements.txt). The [source preparation guide](../../docs/REPRODUCING.md) lists input checksums and exact local filenames.

```bash
python extension/src/species.py --data data
```

The full run verifies all audio hashes and source labels and compares goat features with the earlier publication tables before fitting. Alternatively, use `python extension/src/species.py --from-features` to fit from the published measurements or `python extension/src/species.py --plots-only` to redraw the four figures. Model fitting always reads the published feature precision. The script checks animal separation, paired label counts, prediction coverage and agreement of independently computed macro F1 values.

Source data from [Lefèvre, Sypherd and Briefer](https://doi.org/10.5281/zenodo.14636641), prepared by [OpenFARM](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This analysis derives new features, exclusions, splits, scores and charts.
