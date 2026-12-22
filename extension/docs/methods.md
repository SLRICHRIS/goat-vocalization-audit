# Follow-up methods and reproduction guide

[Findings](../README.md) · [Working plan](plan.md) · [UK caller analysis](callers.md) · [Transfer](transfer.md) · [Multiple species](species.md)

## Run from a clean checkout

Use the repository root, Python 3.12 and a fresh virtual environment. The original input hashes are in the [source guide](../../docs/REPRODUCING.md). Keep Python assertions enabled. The following offline command verifies the release using the committed measurements and predictions, with no raw audio, external model weights or GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r extension/requirements.txt
python extension/run.py
```

To refit every model in a separate working copy, put the three original OpenFARM files under `data/`. The first command below can obtain them and recreate phases 1–5. The extension can use the released measurements from phases 1–5 if those files are already available. The PyTorch CPU package is installed separately.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu
python reproduce.py --italy "/absolute/path/goat_bleatings.zip" --fetch-uk
python extension/run.py --italy "/absolute/path/goat_bleatings.zip" --data data
```

The full extension run downloads the [YAMNet weights](https://storage.googleapis.com/audioset/yamnet.h5) once. An offline run can use the same file at `data/derived/yamnet.h5`. The programme checks SHA-256 `13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744`. Arrays containing waveform excerpts stay in the ignored data directory. The full run overwrites derived tables and charts. Use `python extension/run.py --plots` to redraw figures, the report and gallery without model fitting. Checksums identify the published bytes. Rebuilt files may differ with platform, package build, compression or PDF metadata. Numerical checks also run after rebuilding.

The original project remains independently executable via `python reproduce.py`. The [earlier report](../../reports/Goat_Vocalization_Findings.pdf) and [original graph directory](../../figures/) retain their original numbering. Neither the work plan nor this retrospective analysis is a preregistered study.

## Input definitions and prediction keys

- Italy includes all 4,147 files. Row IDs in [italy_design.csv](../tables/italy_design.csv) follow the original [file table](../../results/IT_calls.csv) from zero. Label order is feed distribution, heat, injury or death, mother–kid reunion, mother–kid separation, parturition, visitors, social isolation. The binary target is isolation versus all seven alternatives.
- UK starts with 361 files and excludes both members of each of two near-contained pairs from the main analysis. Neural row IDs index the 357 retained rows **after filtering** the [original UK table](../../results/UK_calls.csv) in source order. Class order is anticipation, frustration, isolation. Identifiers remain as provided in the archive. [Caller](callers.md) and [transfer](transfer.md) tables have their own keys. Transfer rows refer to the original, unfiltered file index.
- In prediction files, filter on task, protocol and seed before joining. Columns p0, p1, … give class probabilities. Empty extra probability fields belong to the smaller task. Neural binary scores are derived from multiclass logits. The UK derivation restricts the softmax to frustration and isolation for the 264 eligible files. Its training folds still include anticipation. Compare it with the separately fitted binary classifiers cautiously.
- The seven-species valence target differs from the two UK context tasks. The same UK audio appears in both analyses. Do not add the study counts. The prepared archive is linked in [the species analysis](species.md).

## Protocols and controls

[design.py](../src/design.py) reads the original group and pair tables. It reconstructs the connected components of detected excerpts of at least 250 ms. For Italian cross-validation, `random` uses stratified file splits, `exact` groups WAV digests, `excerpt` groups connected waveform matches, `linked` uses the original five folds of connected filename stems, and `matched` permutes the linked fold labels within each context. This last design fixes each class count in each fold. `supplied` uses the archive test set only. For UK neural models `caller` holds out one goat at a time. The [exposure counts](../tables/italy_exposure.csv) check the resulting splits directly.

### Same 837 test files, different training sets

[bench.py](../src/bench.py) refits models after removing training files under six rules. Rules are separate experiments. Direct and indirect links can involve the same recording. The connected condition removes 215 rows, including 38 reached indirectly. The source rule removes 2,721 training files, leaving 589. It does not establish independence by farm or animal.

| Control | Sampling rule |
| --- | --- |
| Class matched | Remove exactly as many files per context as under the specified targeted rule. |
| Random | Remove the same total count without matching labels. |
| Block sampled | Randomise groups within each class and take contiguous blocks until the count is filled. The last block may be partial. This does not match every group size. |

For all but the broad source rule, controls are drawn from training files without a direct ≥250 ms test link. The connected sensitivity control can include indirect links. The broad rule cannot be matched with 2,721 unexposed alternatives, so its controls draw from the full training set and may overlap the targeted exclusions. The two smaller control designs are run for direct 250 ms and the broad rule. The model seed stays fixed. Controls repeat 20 times for logistic regression and five times for each tree model. Training subset draws quantify sensitivity, not independent evidence.

The [summary](../tables/italy_removal_summary.csv) reports mean control score minus targeted score, the standard deviation across control refits, and a paired group interval. Negative values mean the targeted score was higher. The separate swap diagnostic compares just the first fixed control (seed 8020) with the targeted fit. Its statistic is `swap_comparator_gap`, distinct from the multi-control mean. The Holm family here contains six tests across three models and two removal rules. This diagnostic assumes exchangeable paired predictions within each test group, a strong assumption with overlapping training sets. No causal claim depends on these p-values.

### Predictors and fixed hyperparameters

The conventional models use a fixed 14-dimensional panel defined in [design.py](../src/design.py). It includes active time, two amplitude features, sign changes, spectral centroid, rolloff, entropy, flatness and six MFCCs. Data and acoustic units are in the [measurement dictionary](../../docs/MEASUREMENTS.md). No file paths, identities or split indicators enter these acoustic models. The separate ID-only comparator explicitly uses training caller frequencies.

| Italian benchmark | Setting |
| --- | --- |
| Majority | Most frequent training class |
| Logistic | Standardisation in training, logistic regression with L2 penalty and C = 1 |
| SVM | Training-only standardisation, radial kernel, C = 3, probabilities from internal training calibration |
| Forest | 120 trees, minimum leaf count 2 |
| XGBoost | 80 boosting rounds, depth 4, learning rate 0.1, histogram method |
| Waveform CNN | Highest-energy 350 ms, three 1D convolution stages, 16/32/64 channels, global average pooling |
| Compact ResNet-18 | Log-mel spectrum of that same real excerpt, widths 8/16/32/64, two residual blocks per stage |
| YAMNet + linear | Frozen public weights with a learned linear classifier on mean 1,024-dimensional patch embeddings |

Italian learned classifiers use inverse-frequency training weights. Probabilities are evaluated at their largest class, with no threshold optimisation. SVM probability calibration is internal to the outer training data and does not guarantee group-separated inner calibration. See [callers.md](callers.md) for UK conventional settings. The UK, Italian and species experiments are different tasks with different populations.

[Audio preparation](../src/audio_inputs.py) verifies each WAV digest against the released file list. [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) uses a PyTorch implementation of inference with the public HDF5 weights. Mono 16 kHz input, 25 ms windows, 10 ms hops, 64 log-mel bands and 96-frame patches with a 48-frame step are used. Encoder-only tail padding completes the final patch. The code never creates additional observations. The frozen encoder was not trained in this project. Numerical equivalence to an independent TensorFlow run has not been established.

[Neural models](../src/neural.py) fit the waveform and residual networks for five epochs and the linear head for eight epochs using AdamW, batch size 96 and weight decay 0.01. Learning rates are 0.003 for the CNNs and 0.001 for the head. Seeds 42 and 137 use the same outer splits. Seed 42 is the main summary. Each training subset determines its scaling. Embedding channels with training SD ≤ 0.00001 are zeroed on both sides. Single binary scores in the UK are obtained by softmax over the two relevant logits to avoid underflow. The small neural models are limited-budget baselines. For UK seed 42, the compact ResNet predicted the majority class throughout caller holdout, a failed fit retained in the release.

TreeSHAP contributions were checked against each XGBoost raw output before averaging absolute values across held-out records and classes. Spectrogram occlusion replaces one quarter of the time or frequency axis at a time by the training mean during inference. The output is the mean decrease in probability assigned to the true class. This is a sensitivity test of a fitted predictor. It supplies no background-only ground truth.

## Phase 12 • Controlled split sensitivity

The [stress experiment](../src/stress.py) first creates five linked-group partitions with seeds 17, 31, 42, 67 and 101. In each, 0%, 10%, 25%, 50%, 75% or 100% of recordings within each class become eligible to exchange fold assignments. Only the fold assignment changes. Labels, recordings and per-fold class counts stay intact. Exposed files and matched pair crossings are measured again for each run. [Stress scores](../tables/stress_scores.csv) show how a logistic model and 40-tree forest respond. This secondary experiment was designed after the initial benchmark.

A separate nested logistic comparison searches C in 0.01, 0.1, 1 and 10 via three grouped inner folds for the two extreme protocols. The held-out fold never informs selection. [Tuning results](../tables/stress_inner.csv) store each winning value. [Pitch sensitivity](../tables/stress_pitch.csv) uses only recordings with two available estimates. The [encoder archive task](../tables/stress_encoder_source.csv) uses one held-out prediction per isolation file. Country targets are Italy = 1, UK = 0 for this table. Its evaluation weights give equal total weight to each recording group or goat.

The evaluation framework reports the exposure counts, paired gaps, retention ratio (strict F1 / comparison F1), feature sensitivities and rank changes separately. It is an empirical protocol whose novelty and external utility need independent evaluation. These effects cannot be summed. Baseline classifiers are not calibrated deployment systems.

## Statistics and verification

[scores.py](../src/scores.py) reports macro precision, macro recall (balanced accuracy), macro F1, accuracy, Matthews correlation, macro one-vs-rest AUROC and average precision, summed squared probability error over the classes, and ten-bin top-label expected calibration error. Average precision summarises the precision–recall curve. For per-class AUROC and average precision, see [scores_by_label.csv](../tables/scores_by_label.csv). Analysis is pooled over out-of-fold predictions. A missing class in a single diagnostic fold receives zero F1 in the fixed-label table.

[contrasts.py](../src/contrasts.py) samples 10,000 group multiplicity vectors from the empirical distribution of groups and reuses each vector across paired models. Individual recordings retain equal weight in the main Italian comparison. Confidence limits are percentile bounds conditional on fitted predictions. A further 10,000 paired group swaps give two-sided diagnostic probabilities with a plus-one correction. The Italian random versus grouped Holm family contains seven learned context models. The UK primary logistic comparisons have their own two-test family. Other intervals are pointwise. These are exploratory, dependent comparisons, not independent confirmations.

The archive provides predicted probabilities, training flags, fold assignments and reconstruction scripts. [Verification](../tests/verify_benchmarks.py) independently recomputes central metrics and checks reported bounds. The [release checks](../tests/verify_extension.py) check all figure files, held-out species results, stress splits and documentation. No refit is implied by a successful offline check.
