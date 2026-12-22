# A20 and A26. What information can a recording source provide?

[Design record](../PLAN.md) · [Complementary fits](../src/exposure.py) · [Control models](../src/controls.py) · [Audio measurements](../src/bands.py)

**Even after removing detected waveform overlap, models tended to score a call better when training included other clips from its recording group.** For the Italian random forest, scoring the same test recordings in familiar and unfamiliar conditions changed mean macro F1 by 8.68 percentage points. The unit is a group inferred from the archive. We cannot attribute that change to an individual goat, a particular farm, a microphone or a date.

## A20. Training on a matched alternative

The [original construction](../../followup/docs/exposure.md) identifies 436 eligible groups represented on both sides of the supplied split. The fixed panel takes 432 of those groups in 216 pairs. It retains 754 of 837 test clips, with 20 social isolation clips in seven pairs. We kept the earlier eligibility screen, including exclusion of training components connected to test audio by an identical run of at least 250 milliseconds. This criterion does not detect all forms of dependence. A shared excerpt may contain background.

Each pair contributes either its first or its second training block. Both blocks have equal size and a common context. In addition to 589 backbone clips absent from the panel groups, every fit has 1,200 clips from 216 panel groups. Thus every fit has 1,789 training rows from 556 groups. At no point does a test file enter training. Familiarity here means a different training file belongs to the same linked group.

- Map 0 keeps the archived pairs. Maps 1 through 3 reassign the second member within cells defined by context and candidate count. The remappings change 134, 127 and 134 of the original 216 partnerships. Some cells have no alternative. See [source roles](../../followup/tables/exposure_plan.csv) and [partner maps](../tables/20_pairs.csv).
- For each map we draw 50 independent vectors of 216 binary choices. Each choice selects one observed training block. We fit each learner twice per vector, once on the chosen blocks and once on their complements. Each test source therefore contributes a familiar prediction and an unfamiliar prediction on the very same files. The other pairs change too. With independent binary choices, their inclusion is balanced in expectation.
- The random forest uses 64 trees, balanced classes, minimum leaf size two, and a common algorithm seed within a complementary pair. The second learner uses standardisation fitted on the training set and class-balanced logistic regression with C = 1. Both receive the 14 acoustic measurements in the [source code](../src/exposure.py). Observed labels and file or group identifiers are never predictors in these fits.
- For each file we sum squared probability errors across all eight classes. We average over files in a group, then over groups in a context, then over the eight contexts. A positive Brier change means that unfamiliar loss exceeds familiar loss. Macro F1 instead gives each source equal total weight in the pooled confusion matrix and averages F1 over classes. We assemble each scoring condition from both fits, using the model with the relevant exposure for each source. Neither endpoint describes the performance of a single fixed training set on all 754 calls.

| Learner | Unfamiliar loss | Familiar loss | Loss reduction | Unfamiliar F1 | Familiar F1 | F1 change |
|---|---:|---:|---:|---:|---:|---:|
| Random forest | 0.6216 | 0.5490 | 0.0726 | 52.93% | 61.61% | +8.68 points |
| Logistic regression | 0.6788 | 0.6344 | 0.0444 | 39.93% | 43.48% | +3.55 points |

Figures use unrounded comparisons. For the forest, the four map-specific mean F1 gains range from 8.13 to 9.60 points. For logistic regression they range from 3.21 to 3.73 points. Each row in the [summary](../tables/20_summary.csv) gives empirical quantiles of 50 allocations and the standard error of their mean, computed as the standard deviation divided by the square root of 50. These describe finite allocation and seed variability. They cannot supply a confidence interval for unfamiliar farms. The maps share all panel recordings and the same list of forest seeds. The earlier study's two fixed endpoints and one-allocation Fisher test asked different questions. This analysis does not overturn the inconclusive test.

[All paired allocations](../tables/20_draws.csv) · [Source-level average changes](../tables/20_sources.csv)

## A26. What changes outside the swapped pair?

For the first allocation of each of maps 0 and 1 we exchanged one pair at a time, leaving the remaining blocks in place. We refitted both models and measured the total variation distance between the two probability vectors on each panel file, half the sum of their absolute component changes. Within each group we averaged the file distances. We then averaged the two swapped groups and compared them with the remaining groups in the same context. The table below gives each of the 432 pair-by-map changes equal weight per model.

| Learner | Swapped groups | Other groups in that context |
|---|---:|---:|
| Random forest | 0.1309 | 0.1169 |
| Logistic regression | 0.0211 | 0.0108 |

The response measures magnitude regardless of direction. A shared forest seed can still select different training clips after the row set changes, so the large response outside the swapped groups is important. The other groups serve as an empirical comparison, not a verified independent negative control. Source fits share data. See [every local swap](../tables/26_local.csv).

## Metadata controls and acoustic ablations

We compare the original five linked Italian folds and ten UK leave-one-goat-out folds with file assignments made by shuffling the same fold indices within each class. One matched file partition per task is used here. All 4,147 Italian calls and the 232 UK isolation and frustration calls retain their original context labels. A separate [specification study](curve.md) varies pitch availability and quality. The following table weights each call equally. These scores describe the named controls, not estimates of a particular classifier's reliance on shortcuts.

| Predictor | Italy file F1 | Italy group F1 | UK file F1 | UK caller F1 |
|---|---:|---:|---:|---:|
| Blinded, training prior | 5.59% | 5.59% | 15.93% | 15.93% |
| Group or caller lookup | 93.94% | 5.59% | 77.99% | 15.93% |
| Nearest numeric name | 100.00% | 100.00% | 91.54% | 19.40% |
| Duration alone | 7.79% | 6.53% | 50.79% | 43.00% |
| RMS amplitude alone | 16.95% | 16.54% | 52.64% | 32.98% |
| Fourteen acoustic features | 44.90% | 42.30% | 69.75% | 48.77% |

The displayed values are derived from [the complete table](../tables/26_controls.csv), which also reports group-equal scores, accuracy and summed Brier loss. For names we ignore the folder and use the base-36 token after wav. in Italy and the numeric call suffix in the UK. We average all tied nearest training labels before choosing a class. Alphabetical order resolves remaining prediction ties. The separate Italian segment suffix yields only 9.90% under grouping. Unseen group lookups fall back to the training prior. Under leave-one-goat-out, one goat supplies most isolation calls, so the majority class can switch between folds.

For frequency ablation we added a raw-audio check after locating the original VOCAPRA zip. The plan originally allowed for feature-only analysis. We verified SHA-256 against the released manifest on all 4,147 files, original sampling at 16 kHz, mono 16-bit PCM, and each sample count against the archived duration. An initial uniform-length assertion failed. Ten recordings differ from two seconds. We kept every recording at its measured length. Welch power spectra use 512 samples per Hann window, 256 overlap, constant detrending and density scaling. Each band contributes the natural logarithm of integrated power and its power-weighted centroid. The lower boundary is included and the upper excluded, except for the 8 kHz Nyquist bin.

| Frequency range | That band alone | Other three bands | Loss on removal |
|---|---:|---:|---:|
| 0–500 Hz | 19.15% | 29.31% | 2.92 points |
| 500–1,500 Hz | 15.81% | 28.69% | 3.54 points |
| 1,500–4,000 Hz | 19.57% | 28.75% | 3.48 points |
| 4,000–8,000 Hz | 20.51% | 27.82% | 4.41 points |

The four-band baseline reached 32.23% call-weighted macro F1 on unseen groups. The logistic model was retrained on the remaining features for each ablation. Changes are conditional on this panel, model and split. They do not localise a biological mechanism. Background-only segments were unavailable. Only the [eight new measurements per file](../tables/26_bands.csv.gz) are distributed.

## Context-block exchange

For ten UK goats we enumerated all 1,024 ways to exchange the two complete context blocks within each animal. Each assignment refits all ten training folds, their weighted standardisation and the 14-feature logistic model at fixed total training weight 100. Each animal and each of its two labels receives equal weight. This reuses measured calls solely for a null comparison. No exchanged label is used as observed training evidence outside the test.

The observed balanced accuracy was 70.91%. Fourteen assignments reached at least the same absolute distance from 50%, yielding a two-sided exploratory reference probability of 0.01367. This is a separate sensitivity check on the same data used previously. It was not adjusted across the research programme. It assumes that exchanging the two contexts is defensible under the null. Location, protocol and recording order can violate that assumption. The Brier loss here uses the single isolation probability. See [all exchanges](../tables/26_exchange.csv).

Rebuild in the order given by [the main runner](../run.py). Original audio is optional once the band table is present. The controls and source experiment use measured inputs only.
