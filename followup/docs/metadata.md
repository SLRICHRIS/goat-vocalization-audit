# Phase 14 · How much can a filename reveal?

[Study guide](../README.md) · [Source](../src/metadata.py) · [Scores](../tables/metadata_scores.csv) · [Paired differences](../tables/metadata_gaps.csv) · [Every prediction](../tables/metadata_predictions.csv.gz)

## Two different routes to the label

The names in VOCAPRA contain a striking pattern. Remove every directory, including the folder that names the context. Sort the eight alphanumeric characters immediately after `wav.` as base-36 numbers. The 848 distinct values form **ten consecutive runs of context labels**. The 146 isolation recordings occupy one run of 50 numbers. These ranges describe the published archive. They reveal neither the recording dates nor the identity of the goats.

![Ranks of filename numbers by context](../figures/01_filename_order.png)

One shortcut uses **exact matches**. Take the filename before its final `.s` segment and look up the most frequent training context for that stem. On the supplied test, 779 of 837 files have a known stem. All 779 are classified correctly. The training majority gets eight further files right, giving 787 correct in total and **94.16% macro F1**. Its 95% linked-group resampling interval is 91.80–95.93%.

A second shortcut uses **neighbouring numbers**. For each test file, find the closest number among distinct training values. Predict the most frequent training context for that value. The rule reads no audio, directory labels, run boundaries or test labels. It gets all 837 supplied test files and all 4,147 out-of-fold recordings in the linked-group protocol right. Even after joining every shared number and linked recording group into 847 components and withholding one component at a time, the result is 4,147 correct. This stricter check removes any exact numeric matches. A separate logistic model using three- to five-character fragments of the basename also makes zero errors under linked-group holdout.

This was discovered by inspecting the same archives. The results demonstrate a shortcut in these names. They provide no evidence that an acoustic classifier actually used it. The earlier acoustic predictors take only measurements or waveform inputs. A future evaluation should blind the basenames, retain a private grouping map, exclude any ordering fields from model inputs, and test generalisation to independently collected recordings.

## Comparison across input fields

The Italian task covers eight contexts. The UK task uses 264 screened calls from 19 goats, with 184 isolation and 80 food-frustration recordings. Food anticipation is outside this binary contrast. The two tasks have different label spaces.

![Field comparison and fixed-prediction group uncertainty](../figures/02_metadata_scores.png)

| Model input | Italy, file folds | Italy, linked groups | UK, file folds | UK, new callers |
| --- | ---: | ---: | ---: | ---: |
| Nearest number | 100.00 | 100.00 | 94.31 | 22.79 |
| Name fragments | 100.00 | 100.00 | 85.29 | 25.86 |
| Exact stem or caller ID | 93.42 | 5.59 | 79.98 | 20.33 |
| Opaque name | 12.38 | 12.77 | 46.67 | 42.69 |
| File duration | 6.82 | 6.53 | 55.67 | 57.34 |
| Level and zeros | 28.27 | 26.21 | 56.85 | 59.75 |
| Acoustic features | 44.95 | 42.30 | 75.91 | 66.62 |
| Combined model | 98.48 | 97.03 | 82.27 | 65.29 |

Cells give pooled macro F1 in percent. The UK nearest-number rule reads the decimal index in `ungulate_call_2207.wav` and similar names. It gets 251/264 correct in file folds and 61/264 correct with entire callers withheld. The gap is 71.52 macro F1 points with a 95% paired goat resampling interval of 30.69–84.07 points. One goat supplies 163 of the 264 calls. Leave-one-goat-out changes the class balance in the remaining training files, so even the majority fallback can change across folds. The low score of an ID lookup on unseen goats is the result of that fallback.

The opaque-name control replaces each basename with the first 15 hex digits of its SHA-256 digest, checks uniqueness within the cohort and applies the same nearest-number procedure. This diagnostic breaks adjacency while keeping one reproducible identifier per real file. No audio or labels were generated. A single choice of opaque identifiers cannot establish a null distribution.

## Excluding training data

![Same test set after removal of related training files](../figures/03_metadata_exclusions.png)

Keeping the supplied test set unchanged, stem lookup scores 92.13% after direct excerpt removal, 92.04% after connected excerpt removal and 4.14% after full linked-source removal. In the last setting no exact stem appears in training. Only 589 training files remain and the fallback switches to feed distribution. Nearest-number accuracy stays at 837/837. The removal conditions are separate experiments, as in the [earlier design](../../extension/docs/methods.md).

![Nearest-number sensitivity across different neighbour ranks](../figures/04_metadata_distance.png)

Skipping the five closest distinct training numbers still gives 100% under linked Italian folds. Skipping 40 gives 76.08%. The UK caller curve varies sharply, including an increase at ten skipped numbers. These are sensitivity settings on a fixed archive. Selecting a rank from these results would require fresh validation.

## Information and interpretation

![Expected and observed information about context](../figures/05_metadata_information.png)

An exact categorical lookup can be misleading. UK duration has 262 distinct values for 264 calls. Treating each value as a separate category gives 0.885 bits of information about context, almost all expected by chance under fixed marginal counts (0.879 bits). Italian stem identity gives 2.707 observed bits against 0.853 expected. The UK caller ID gives 0.372 against 0.058. The UK file number is unique for every call, so its categorical information is entirely expected. Its **order** still predicts labels in file-based folds.

The [information table](../tables/metadata_information.csv) reports empirical entropy, mutual information, its hypergeometric expectation at fixed category sizes and label totals, and the excess in bits. The adjusted fraction divides excess information by context entropy minus expected information. It is blank for a zero denominator and can be unstable for very small denominators. Read the bit differences first. The reference describes cardinality bias. It assumes exchangeable rows and supplies no cluster-aware significance test.

## Audit details and reproduction

- For a key unseen in training, use the training majority. Tied class counts use the first class alphabetically. Equal distances choose the smaller number. Dropping nearby values operates on distinct training numbers. The Italian batch field is the ingestion suffix and the chunk is the integer after the final `.s`. Both have separate training-only majority lookups in the scores table.
- Learned models use class-balanced logistic regression with C = 1, fitted independently inside each training fold. Standardisation and TF-IDF vocabularies are trained on that fold. Character models accept only the last path component. The combined model concatenates character TF-IDF with standardised duration, level and acoustic features. Numeric token lookup, caller ID and split labels are excluded from this combination.
- The WAV header panel uses sample rate, channel count, storage depth, expected samples and the declared-size discrepancy. The size panel uses actual WAV byte count, measured after file digest verification. In Italy 4,137 files have exactly two seconds and 64,044 bytes. Size and duration mostly duplicate one another. Small numerical changes in the nearly tied class scores for these constant inputs can move the predicted majority. The level panel uses peak absolute amplitude, RMS, floor gap, zero and edge-zero fractions, and clipping fraction. It includes waveform information. None of these features identifies verified background-only audio.
- Macro F1 pools predictions across all test folds with one vote per file and equal weighting of classes. The intervals use 5,000 resamples of linked groups or goats with the predictions fixed, seed 14014. The same cluster counts are used in both conditions for the file-minus-holdout gaps. A class with no true or predicted cases contributes zero F1. Resampling cannot reveal new errors if all predictions are correct. A collapsed interval at 100% gives no uncertainty estimate for a future archive. These intervals omit retraining and the effects of exploratory selection.
- Join [input rows](../tables/metadata_inputs.csv) to prediction rows by country and zero-based row. Separate protocols before joining. The truth code is alphabetical within country. The fold column follows the existing [designs](../../extension/src/design.py), with component identifiers for the stricter leave-one-component-out check. Blank method cells indicate unrun comparisons. The [run table](../tables/metadata_runs.csv) is descriptive only. Its context boundaries are never used to fit any classifier.

From the repository root, use the pinned Python environment. The default fit reads [verified byte lengths](../tables/metadata_sizes.csv) and released measurements. The standalone check recomputes every score and independently resolves the nearest training number in the original protocols by binary search.

```bash
python followup/src/metadata.py --check
python followup/src/metadata.py --plots
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python followup/src/metadata.py
```

To remeasure byte lengths directly from the original files and rerun the analysis, pass both raw paths.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python followup/src/metadata.py --italy /path/to/goat_bleatings.zip --data /path/to/parquet_folder
```
