# Phases 23–24 · Which training calls change a prediction?

[Fixed choices](donor_plan.md) · [Source and checks](../src/donor.py) · [Phase 17 baseline](../../followup/docs/individual.md) · [Phase 15 source swaps](../../followup/docs/exposure.md)

## Phase 23 · What does one highly represented goat contribute?

One UK goat supplied 146 of the 166 isolation calls among the ten goats with observations in both isolation and food frustration. Earlier, omitting this goat, 99030, reduced equal-animal balanced accuracy from 73.45% to 59.23%. Keeping the original held-out predictions and simply excluding its own test score gives 73.43%. Thus the nine other test animals collectively lost 14.20 points when we removed its training calls. The reduced training sample also lost 17 frustration calls. These data cannot supply a replacement for all 146 isolation recordings. The nine other goats have just 20.

### Hold training call counts fixed

For each of the same nine test animals, we held out every call from that animal. The eight remaining animals other than 99030 formed the training pool. We protected one random recording per animal and context, then withdrew a quota from each context uniformly without replacement among the remaining recordings. We refitted each of three training choices.

- **Reduced** uses the smaller pool after withdrawing the quota.
- **Restore** puts the selected calls back into that pool.
- **Introduce** puts in the same number of calls of each context from 99030 instead.

Introduced and restored training sets have identical raw context counts. Introduction adds a ninth training goat and changes how the weighting rule distributes influence. Each model uses the original 14 acoustic features, scaling fitted only on training recordings, logistic regression with C = 1 and a 0.5 threshold. Inverse cell frequency weights give each training animal the same total weight and split its weight equally across the two contexts. Training weights have mean one. We used the Phase 17 solver tolerance of 0.0000001 after a verification run showed a discrepancy in one of ten omission folds under the library default. Rechecking the original predictions now reproduces the full and all ten single-omission mean accuracies.

Each test score is the mean of the two context recalls. For each goat and quota, we averaged accuracy across 32 paired selections from the actual recordings, then averaged across test goats. The selections are repeated measurements of the same nine recipients.

| Calls exchanged per context | Reduced | Restore | Introduce | Introduce minus restore |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 59.23% | 59.23% | 62.02% | +2.79 points |
| **2** | **59.32%** | **59.23%** | **63.90%** | **+4.67 points** |
| 4 | 60.17% | 59.23% | 63.71% | +4.48 points |
| 6 | 60.00% | 59.23% | 64.71% | +5.48 points |

At the primary two-per-context quota, five goats improved, two were unchanged and two scored lower. A single test goat, 99010, gained 24.48 points, accounting for over half the sum of the nine differences. That goat had one isolation call and three frustration calls. Some individuals have so few calls that one shifted decision can move their score substantially. The changes at larger quotas are sensitivity checks.

![UK matched quota comparison and changes by test animal](../figures/11_donor_quota.png)

[Test animal scores](../tables/donor_uk_scores.csv) · [Quota selections and scores](../tables/donor_uk_trials.csv.gz)

### What happens after refitting?

We drew nine recipient IDs with replacement 500 times. We kept the donor fixed, held out each active recipient in turn and used integer multiplicities for training and test weights. Multiplicity scales an animal's overall contribution. The donor enters with multiplicity one. Within the active pool the quota uses distinct original calls, once per fold, with one protected recording per animal and context. A draw must support both classes and the two-call quota in every test fold. We excluded 92 draws where this failed. In each eligible fold, all three choices use the same recipients and fresh random quota selections, with complete scaling and model refits.

The middle 95% of 408 eligible differences ranged from **−13.47 to +17.48 points**, with a median of +2.15 points. This range describes a single random quota assignment per resampled fold, combining animal and call selection variation. It is conditional on feasibility and on the one donor. It is not a confidence interval for the 32-selection average. Some animals can be absent from training, while others receive more weight.

We also compared 99030 with each of the five other paired goats having at least two calls per context. Both potential donors were excluded from the seven-animal common training set and from the eight test animals. Each model received two calls per context from just one donor. Across these five comparisons, 99030's mean advantage ranged from +0.58 to +7.48 points. These comparisons have overlapping training sets and different recipient panels. They cannot establish a uniquely beneficial donor.

![Refitted quota distribution and matched alternative donors](../figures/12_donor_refits.png)

[Refit draws and eligibility](../tables/donor_refits.csv) · [Matched alternatives](../tables/donor_alternatives.csv)

### All two-animal omissions and the seven-species comparison

We repeated the full training and scoring procedure after removing each of the 45 possible pairs of goats. Each fit tested eight goats, holding them out one at a time. Omitting 99030 and one other animal gave a mean of 60.01% over nine pairs, versus 70.07% over 36 pairs that kept 99030. The range over all 45 pairs was 54.34–81.29%. Omissions change training and test composition together.

The seven-species extension uses the screened [OpenFARM feature table](../../extension/tables/species_features.csv) and protocol-assigned valence. Within each species, retain animals with both labels and choose the paired animal with the most recordings as donor. Repeat the matched two-per-label experiment. Among the UK goats, this changes the outcome, since anticipation is positive while both isolation and frustration are negative.

| Species | Donor ID | Test animals | Introduce minus restore |
| --- | ---: | ---: | ---: |
| Cattle | 2532 | 17 | +0.41 points |
| Goat | 99030 | 12 | −2.96 points |
| Horse | 99055 | 11 | −0.46 points |
| Pig | 19 | 25 | +0.04 points |
| Przewalski’s horse | 99061 | 3 | +0.10 points |
| Sheep | 3943 | 18 | −1.59 points |
| Wild boar | 99048 | 11 | −0.35 points |

![Two-goat omissions and sensitivity across species](../figures/13_donor_sensitivity.png)

[All omissions](../tables/donor_leave_two.csv) · [Species-level recipient scores](../tables/donor_species_scores.csv) · [Full valence quota selections](../tables/donor_species_trials.csv.gz)

These results establish sensitivity to the identity and volume of the training sample. They offer little evidence of a consistent advantage from introducing the most prolific animal. Goat data are reused across the two tasks.

## Phase 24 · A factorial comparison on Italian sources

A question from the earlier source swap study was how much source familiarity matters in combination with the other choices made during training. We constructed a complete four-factor design for each eligible Italian source. A source here is a linked recording group with one numeric token and one context. Drop ambiguous tokens and the mixed-context source. For the main comparison, remove every training component connected to any supplied test file by at least 250 ms of identical samples. Retain sources with test recordings and a clean training call. All 436 such sources contribute to every factorial cell.

### The four choices

For each target, use all its original test files. The other candidate training sources within the same context are ordered by absolute rank distance from its numeric filename token, breaking ties by increasing rank. Select the three nearest sources and four distinct comparison sources at random from the more distant half. A permutation with seed 29267 orders the data selections. Each source has one fixed candidate call, and all four switchable slots always contain the same context. The remaining training sources form the common pool.

| Bit | Choice | Off | On |
| ---: | --- | --- | --- |
| 1 | Familiar source | One call from a distant group | One clean call from the target group |
| 2 | Nearby numbers | One call each from three other distant groups | One call each from the three closest groups |
| 4 | More recordings | One recording per common source | All clean recordings per common source |
| 8 | Class weighting | Equal loss weight per file | Inverse training class frequency |

The volume change preserves common source identities while changing calls per source and potentially class proportions. Class weighting alters the loss without changing file counts. Source and proximity substitutions hold context counts and training size fixed within each volume setting. The remaining training pool can contain other nearby recordings. Numeric rank carries no verified timing information.

We fit all 16 combinations separately for every target source, each time using logistic regression with C = 1, training-only standardisation and the 14 acoustic features. No identifier enters the predictors. The primary score is mean model probability assigned to the recorded label. This is a model score without calibration guarantees. The secondary score is top-one accuracy. Average test calls within source and give each source equal weight. The 16-cell fully crossed design allows us to average the marginal change for each choice over all 24 possible orders of introducing those choices. These Shapley allocations must sum to the joint on-minus-off difference for every individual source. We also measure each two-factor interaction as a difference of differences averaged equally over the four combinations of the other two factors.


### Results across 436 target sources

The small fit used 770 training calls. The large fit used 3,003 to 3,086 depending on the excluded groups. Each fit used 770 distinct training sources. Across all 760 test calls, scores gave one vote per source.

| Training change | Correct-context score, points | Conditional 95% range | Top-one accuracy, points |
| --- | ---: | ---: | ---: |
| Familiar source | +0.57 | +0.49 to +0.66 | +1.29 |
| Three nearer sources | +0.63 | +0.52 to +0.74 | +1.21 |
| More calls per common source | +2.45 | +1.56 to +3.36 | +2.68 |
| Class weighting | −3.16 | −4.16 to −2.17 | −6.05 |
| **Joint difference** | **+0.49** | **−0.74 to +1.74** | **−0.86** |

The average correct-context score changed from 29.07% with all four factors off to 29.56% with all on. Accuracy changed from 42.00% to 41.14%. Each allocation depends on the exact settings. The volume increase is much larger than the single-source exchange. Shapley differences therefore cannot be interpreted as comparable effects per call. Reweighting can trade performance across classes, and a decrease in this group-averaged score does not establish a decrease in macro F1. The independent arithmetic check enumerates all paths for every target and both measures.

![Allocations to four supported training choices](../figures/14_donor_factorial.png)

[Training selections](../tables/donor_factor_plan.csv) · [Recording predictions](../tables/donor_factor_predictions.csv.gz) · [Per-source allocations](../tables/donor_allocations.csv) · [Summary and interactions](../tables/donor_factor_effects.csv)

### The dependence on other choices

A one-call familiarity exchange was less influential in larger training sets. Its average change in correct-label score was 0.64 points smaller at high volume. The corresponding interaction for nearer sources was −0.71 points. The number of changed recordings stays fixed while its fraction of training shrinks. The estimates describe this design and classifier. They cannot be added to the earlier forest results or attributed to particular callers, equipment or sessions.

A direct excerpt exchange requires source familiarity. Only 100 target groups had a clean training example as well as a training file with a detected same-group match to a test file. For each of these, randomly select one direct training match and substitute it for the clean same-source call in all eight familiar-source conditions. This raises the total to 7,776 fits. The average correct-context score rose by **0.34 points** on the 100 test calls directly sharing that chosen excerpt (conditional 95% range +0.20 to +0.50) and 0.31 points when averaging within all 243 test calls in these sources. An identical segment may include background. The matched calls and their clean counterparts may differ elsewhere. This does not isolate the effect of the shared samples themselves.

![Training interactions and the separate within-source excerpt comparison](../figures/15_donor_interactions.png)

Ranges for the Italian scores resample target groups 10,000 times with predictions fixed. The intervals omit uncertainty from new recordings, alternative candidate assignments and shared training data. Each of the 436 target-specific training designs defines a local diagnostic. They do not estimate a deployable model because context labels were used to construct the training sets. The phases cannot support a seven-factor independent decomposition. Caller ID is unavailable in Italy, direct matches require a familiar source, and experimental contexts define the labels. Interactions and allocations are descriptive, with no claim of causality or independent replication.

### Reproduction and data dictionary

From the repository root use `python advanced/src/donor.py --check` for the saved-output checks, `python advanced/src/donor.py --plots` to redraw, or `python advanced/src/donor.py` for a full refit. The UK omission refits reproduce the archived [Phase 17 scores](../../followup/tables/individual_sensitivity.csv). All UK trial and alternative call indices address the 232 paired calls in their screened Phase 17 order. The species trial indices are zero-based within species after retaining screened animals with both valences in input order. Recipient resample multiplicities follow increasing IDs of the nine goats other than 99030. A score in the machine-readable tables is a fraction, with one unit equal to 100 percentage points.

Italian clip indices address the original [Italian acoustic table](../../results/IT_calls.csv), starting at zero. Cells 0 through 15 are sums of the factor bits above. For cell 16 through 23, the clean counterpart is twice the cell number minus 31. Field `matched` identifies a held-out recording that directly shares the selected training excerpt, independent of which arm is scored. The first of the four distant-call indices fills the source slot, and the remaining three are the controls for the proximity slot. The order of the four factors in interaction keys is familiarity (0), proximity (1), volume (2), weighting (3). The `strict` and `joint` score rows denote all switches off and all switches on.
