# Phases 10–11 • Acoustic features and cross-archive transfer

[Study overview](../../README.md) · [Analysis script](../src/transfer.py) · [Model scores](../tables/transfer_scores.csv) · [Transfer results](../tables/transfer_retrieval.csv)

## What the recordings support

**Isolation recordings retain strong clues about which archive supplied them.** Even with every input restricted to its most energetic 350 ms and every spectrum scaled to unit power, a logistic classifier distinguished Italy from the UK with 92.37% group-weighted macro F1. The 95% interval was 86.80–97.36%. This classification used 50 Italian recording groups and 16 UK animals. Microphone, site, caller, sampling protocol and behaviour can all contribute to this result.

A different question is whether an isolation score transfers between studies. A classifier trained to rank Italian isolation above the other seven Italian contexts achieved AUROC 0.629 against the two UK feeding contexts. In the other direction the corresponding AUROC was 0.373. The archives supply different comparison conditions, so the difference between directions has no simple biological interpretation. Binary score orientation was fixed before evaluation. A result below 0.5 means the scores tended to order isolation and comparison recordings in the wrong direction.

## Phase 10 · What information helps predict context?

The Italian task uses all eight contexts, with the [five linked-group folds](../../results/IT_groups.csv). The UK task compares isolation and frustration in ten animals observed in both contexts. Each UK fold holds out an entire animal. One model fits each training fold. Each observation receives a prediction only while its group is held out.

The UK data contain two [near-duplicate pairs](../../results/UK_near_duplicates.csv), including one pair with conflicting caller IDs. All four members were excluded before defining the primary cohorts. The paired UK comparison therefore uses 232 files, 166 in isolation and 66 in frustration. Italy uses 4,147 files, including repeats kept inside one fold.

| Measurement panel | Italy, eight contexts | UK, isolation vs frustration |
| --- | ---: | ---: |
| Full panel | 49.45% (46.72–52.03) | 55.79% (40.12–69.50) |
| Whole-recording spectral shape | 44.71% (41.95–47.21) | 57.65% (43.22–69.70) |
| Highest-energy 350 ms | 42.17% (39.44–44.72) | 54.10% (39.27–66.49) |
| Lowest-energy 350 ms | 30.40% (27.84–32.83) | 52.25% (41.05–61.37) |
| Praat-voiced frames | 42.31% (39.59–44.78) | 64.12% (51.89–74.92) |

Entries are group-weighted macro F1 with pointwise 95% intervals. The number of classes, caller information and held-out units differ across columns. The voiced panel omits 24 Italian files and one eligible UK file with too few voiced frames. Its matched control uses whole-recording shape on exactly those retained recordings.

![Grouped macro F1 for acoustic feature sets](../figures/21_feature_panels.png)

[Figure 21 PDF](../figures/21_feature_panels.pdf) · [Scores and eligibility](../tables/transfer_scores.csv)

### Which feature families influence the fitted model?

Shuffling all 13 cepstral coefficients together reduced the eight-class Italian score by 28.64 percentage points on average across the five held-out folds. The UK change varied from −16.8 to +40.0 points across goats. A negative change means that the shuffled score was higher. Some UK test folds contain only two observations.

For each of six feature blocks, 25 permutations reorder the observed block within a held-out fold. Other columns retain their observed order and the fitted model stays fixed. These permutations diagnose model reliance. Neither new recordings nor new training rows are created. Correlated features can substitute for one another. Breaking relationships across blocks can create feature combinations absent from the observed calls, so the changes cannot be added or interpreted as causal effects.

![Mean and fold-specific drops in macro F1 when a feature block is shuffled](../figures/22_feature_permutation.png)

[Figure 22 PDF](../figures/22_feature_permutation.pdf) · [Per-fold permutation results](../tables/transfer_permutation.csv)

![Changes after each acoustic feature block is shuffled within an individual goat](../figures/23_goat_stability.png)

[Figure 23 PDF](../figures/23_goat_stability.pdf) · [Per-fold permutation results](../tables/transfer_permutation.csv)

### What survives restricting the recording interval?

The paired change from lowest to highest energy was **+11.76 percentage points** in Italy (95% interval +8.71 to +14.75) and **+1.85** in the UK (−15.88 to +17.28). The same sampled groups contribute to both sides of each difference.

**Quiet intervals can contain vocalisations.** There are no validated background-only annotations in these inputs. No background-only accuracy can be inferred. On short calls, high- and low-energy windows can share audio. Among all recordings the windows overlapped in 47 of 4,147 Italian and 215 of 361 UK files. A sensitivity analysis excluded those files before refitting. The remaining 4,100 Italian recordings yielded 41.83% for the peak interval and 30.46% for the quiet one. Only four eligible UK goats remained, so that sensitivity result is particularly unstable.

![Spectral classification using whole recordings, matched voiced cohorts and observed windows](../figures/24_regions.png)

[Figure 24 PDF](../figures/24_regions.pdf) · [Paired score differences](../tables/transfer_differences.csv) · [Window coordinates and features](../tables/transfer_regions.csv)

### Are predicted probabilities reliable when pitch estimates disagree?

The full model uses no explicit pitch input. Predictions were grouped after evaluation using the [existing pitch checks](../../docs/MEASUREMENTS.md). Within each category, each represented group contributes one mean confidence and accuracy. This is a stratified diagnostic, with possible differences in class composition. The six UK calls missing at least one estimate were all from a single goat.

![Model confidence and observed accuracy by pitch agreement](../figures/25_quality.png)

[Figure 25 PDF](../figures/25_quality.pdf) · [Group counts and accuracy](../tables/transfer_quality.csv)

## Phase 11 · Distinguishing the archive from the behaviour

### Where was this isolation recording collected?

The 330 primary isolation recordings include 146 from Italy and 184 from the UK. For each archive separately, whole groups in descending size order are allocated to the least populated of five folds. Both archives appear in every fold. A single UK goat contributed 146 eligible isolation recordings. They were kept together. Each group carries equal total weight in the pooled confusion matrix.

| Input | Group-weighted macro F1 | File-weighted macro F1 |
| --- | ---: | ---: |
| Duration only | 99.92% | 98.16% |
| Full panel | 99.33% | 99.39% |
| Peak 350 ms spectral shape | 92.37% | 88.66% |
| Quiet 350 ms spectral shape | 84.72% | 78.48% |

A separate sensitivity analysis retained all **334** isolation files, including the four flagged files. The peak-interval score was 90.68% (83.37–96.79%). Its inclusion of a matched excerpt with conflicting identities makes that analysis a weaker test of separation between groups.

![Archive identification using isolation recordings and different acoustic panels](../figures/26_archive_identity.png)

[Figure 26 PDF](../figures/26_archive_identity.pdf) · [Primary and sensitivity estimates](../tables/transfer_scores.csv)

### Distribution shift

For each archive, one median per group is computed for each of the 17 shape descriptors. These are different units in Italy and the UK. Four measures describe the empirical distributions.

| Statistic | Calculation |
| --- | --- |
| Wasserstein distance | Integral of the absolute difference between empirical cumulative distribution functions in native feature units |
| Energy distance | Square root of twice the integral of the squared cumulative difference |
| Jensen–Shannon divergence | Base-2 divergence using six pooled quantile bins, with coincident boundaries collapsed |
| Maximum mean discrepancy (MMD) | Square root of the nonnegative, biased squared discrepancy. Gaussian kernel on all 17 pooled standardised descriptors, with bandwidth equal to the median pairwise Euclidean distance |

The peak-window MMD was 0.713 (0.649–0.815). The same calculation on quiet windows gave 0.396 (0.357–0.544). These are descriptive magnitudes under each panel's own scaling and bandwidth. Finite samples can produce positive discrepancy even with equal underlying distributions. No randomisation claim of joint exchangeability across different grouping units is made. The bootstrap resamples original group medians within each archive with boundaries, scaling and bandwidth fixed.

![Jensen-Shannon divergence by descriptor and joint MMD by panel](../figures/27_distribution_shift.png)

[Figure 27 PDF](../figures/27_distribution_shift.pdf) · [All 208 distances and intervals](../tables/transfer_shifts.csv)

Within each panel, principal component analysis uses both archives jointly after feature standardisation. It uses the same 66 group medians as the distribution analysis. These descriptive projections were excluded from the classification inputs.

![Joint PCA of the two archives, using both full and fixed-window spectral measurements](../figures/28_archive_map.png)

[Figure 28 PDF](../figures/28_archive_map.pdf) · [Group coordinates](../tables/transfer_pca.csv)

### Can an isolation score transfer?

A source model assigns higher scores to isolation. It sees only the source's native comparison contexts during fitting. AUROC is the weighted probability that a target isolation recording scores above a target comparison recording, with ties receiving half credit. Every target group receives equal total weight, distributed across its eligible files. Groups need not have recordings from both classes.

| Input | Train Italy, test UK | Train UK, test Italy |
| --- | ---: | ---: |
| Full panel | 0.629 (0.451–0.783) | 0.373 (0.296–0.454) |
| Peak 350 ms | 0.604 (0.427–0.750) | 0.534 (0.465–0.605) |
| Whole spectral shape | 0.639 (0.456–0.786) | 0.519 (0.440–0.596) |

Italy supplies 4,147 files across 849 groups. The UK supplies 357 files from 19 goats, including anticipation and frustration as comparison conditions. This UK cohort is broader than the paired sample in Phase 10. Fitting, standardisation and weighting use only the training archive. No score threshold, rank direction or panel is selected using the destination archive. The full-panel score below 0.5 in Italy is sensitive to the choice of features. Absolute duration and the recording environment can differ across archives. Any positive claim of transfer requires independently sampled sessions and matched contexts.

![AUROC for both directions of cross-archive isolation retrieval](../figures/29_transfer.png)

[Figure 29 PDF](../figures/29_transfer.pdf) · [AUROC and average precision](../tables/transfer_retrieval.csv) · [All scores](../tables/transfer_rankings.csv)

## Methods and reproducibility

### Signal measurements

The [full-recording tables](../../results/) supply measurements from the primary analysis. [Additional spectral measurements](../tables/transfer_regions.csv) were computed directly from each source WAV after checking its SHA-256. The UK waveforms were converted to 16 kHz with polyphase resampling. No waveforms were generated. Start indices are zero-based 16 kHz sample offsets. Each 350 ms window contains 5,600 real samples. The first maximum or minimum of summed squared amplitude selects the two windows. The peak start is cross-checked against the earlier extraction.

- Each selected interval yields complete 40 ms frames at 10 ms steps. Frame power is normalised before computing spectral descriptors. This removes absolute amplitude from these shape measurements.
- The voiced panel uses complete 40 ms frames centred at the voiced times given by Praat autocorrelation on the 16 kHz waveform, with a 75–800 Hz range and 10 ms step. At least three voiced frames are required. Nearby unvoiced sound can remain in each frame.
- Whole-file spectral shape uses the original activity gate. It contains four spectral summaries and 13 mean mel-frequency cepstral coefficients (MFCCs). The four summaries are centroid, 85% rolloff, entropy and flatness.
- The full 26-feature panel adds three timing measures, five level measures and zero-crossing rate to those 17 features. No IDs, file names, sampling rates, archive labels, quality flags or pitch values enter this panel.
- Timing consists of file length, active time and active fraction. Levels are full and active RMS in dBFS, percentile floor gap, level interquartile range and median change. Relative levels omit the two RMS values. The pitch-only panel uses native-rate Praat median pitch and interquartile range. Missing measurements are excluded only from relevant panels. Matched panels support comparisons on identical rows.

### Evaluation and uncertainty

The fixed logistic regression uses L2 regularisation, C = 0.2, L-BFGS and a maximum of 3,000 iterations. No hyperparameters were searched. Within training, file weights start at the reciprocal of the number of files from their group, then total weight is balanced across classes and rescaled to mean one. Standardisation uses the same weights. Evaluation uses reciprocal group counts without class rebalancing, then averages class-specific F1. File-weighted F1 is reported separately.

Seed 8843 controls the bootstrap and shuffles. Intervals use 10,000 percentile bootstrap draws of entire groups, dropping draws that omit a target class. Archive identification resamples groups separately within each source. The retrieval intervals resample only target groups. Paired differences resample the same units together. These conditional intervals hold fitted predictions fixed and omit uncertainty from refitting models, selecting panels or sampling additional farms. The 10-goat estimates warrant particular caution. Intervals are pointwise, with no family-wide discovery claim. This is an exploratory analysis of previously examined archives.

### Reproduce from the repository root

Use the pinned [project dependencies](../../requirements.txt). Set numerical-library thread limits to one for consistent performance. Full re-extraction requires the unmodified Italian ZIP and the prepared train_raw.parquet and test_raw.parquet files. See [source instructions](../../docs/REPRODUCING.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python extension/src/transfer.py --check
python extension/src/transfer.py --plots
python extension/src/transfer.py
python extension/src/transfer.py --italy /path/to/goat_bleatings.zip --data /path/to/data
```

Each command is an alternative. The first checks the released tables, the second also regenerates figures, the third refits from published measurements and the fourth also processes the original audio. Rebuilding replaces the derived files. Checks compare source labels, held-out group membership, 45 primary F1 scores, 20 transfer AUROCs and average precisions, and 136 univariate distance values against separate metric calculations.

### Join predictions to individual recordings

The [Italy](../tables/transfer_predictions_Italy.csv), [UK](../tables/transfer_predictions_UK.csv) and [archive](../tables/transfer_predictions_Archive.csv) files use `source` and `row_id`. For [cross-archive rankings](../tables/transfer_rankings.csv), use `test` and `row_id`. The index is zero-based in the original, unfiltered [IT_calls.csv](../../results/IT_calls.csv) or [UK_calls.csv](../../results/UK_calls.csv) data rows. Do not sort or filter before assigning indices. A prediction is unique within panel, source and original row. Confidence is the maximum predicted class probability. Isolation ranking scores are uncalibrated model probabilities.

```python
import pandas as pd

meta = pd.concat([
    pd.read_csv(f"results/{tag}_calls.csv").reset_index(names="row_id").assign(source=tag)
    for tag in ["IT", "UK"]
])
pred = pd.read_csv("extension/tables/transfer_predictions_Archive.csv")
joined = pred.merge(meta, on=["source", "row_id"], validate="many_to_one")
assert len(joined) == len(pred)
```

For the UK task 0 means frustration and 1 means isolation. For the archive task 0 means Italy and 1 means UK. The eight Italian class codes, in order from 0 to 7, correspond to feed distribution, heat, injury or death, mother–kid reunion, mother–kid separation, parturition, unknown visitors and social isolation. The fold column uses linked-group folds for Italy, goat IDs for UK and the separate archive-identification folds for the combined task.
