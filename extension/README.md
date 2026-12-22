# When the same goat or recording appears on both sides of a split

[20-page report](Goat_Vocalization_Phases_6_13.pdf) · [36 figures](figures/) · [64 result files](tables/) · [Methods and reproduction](docs/methods.md) · [Original five phases](../README.md)

**Main finding.** In VOCAPRA, eliminating short, identical excerpts had a smaller measured effect than separating entire recording groups. In the UK data, a classifier that used only which goat called could often predict the context. Evaluation results depend on which animals and sources are allowed to occur in training.

This is an exploratory reanalysis of recorded audio. All labels and calls came from the source collections. No synthetic recordings or augmented training examples were used. We kept failed fits and findings that weakened the original hypothesis. Two checks remain open for [verified background annotations and an independent archive](docs/pending.md).

## Phase 6 · Classifying the eight Italian contexts

We compared eight approaches on 4,147 recordings. Each grouped fold held out entire linked filename groups. Source groups are imperfect proxies for recording provenance. They cannot establish animal or farm independence.

| Model | Random files | Unseen recording groups | Difference in points |
| --- | ---: | ---: | ---: |
| Majority | 5.59% | 5.59% | 0.00 |
| Logistic regression | 44.95% | 42.30% | 2.65 |
| Support vector machine | 62.64% | 55.43% | 7.22 |
| Random forest | 61.48% | 53.09% | 8.39 |
| XGBoost | 56.61% | 50.05% | 6.56 |
| Waveform CNN | 32.78% | 28.78% | 4.01 |
| Compact ResNet-18 | 51.79% | 48.24% | 3.55 |
| Frozen YAMNet + linear head | 51.00% | 46.29% | 4.72 |

The metric is macro F1. Differences use unrounded scores. Seed 42 is shown. The second neural seed, 137, gave 31.15%, 49.78% and 46.53% respectively on the linked-group protocol. The model ranking for binary isolation differs from the eight-class ranking. Only 3.52% of the files are isolation recordings.

![Italian context classification scores and group intervals](figures/01_context_benchmark.png)

[All metrics](tables/scores_benchmark.csv) · [Per-class metrics](tables/scores_by_label.csv) · [Fold scores](tables/scores_folds.csv) · [Model settings](docs/methods.md)

## Phase 7 · What the overlap actually changes

Hold the 837 Italian test files fixed. Remove training recordings that share at least 250 ms of identical samples with test recordings. Compare this with removing the same number per class from training files without a direct match. Then repeat using a broader rule that removes every linked recording group represented in the test set.

| Model | Direct removal, 3,133 training files | Linked-group removal, 589 training files |
| --- | ---: | ---: |
| Logistic | −0.01 [−0.85, +0.83] | +10.86 [+7.46, +13.96] |
| Random forest | +0.86 [−1.52, +3.35] | +8.45 [+4.43, +12.11] |
| XGBoost | +1.37 [−0.78, +3.49] | +9.68 [+5.55, +13.56] |

Entries are class-matched control minus targeted removal in macro F1 percentage points, with conditional 95% group bootstrap intervals. Direct removal intervals include zero. Removing linked sources produced a larger gap for all three classifiers. The broad control must sample from all training rows because only 589 remain unexposed. It also changes the mix of sources. This design does not determine the bias in an earlier published model.

![Paired estimates and intervals for direct and broad removal](figures/11_removal_intervals.png)

[Exact training exclusions](tables/italy_design.csv) · [All removal controls](tables/italy_removal_summary.csv) · [Exposed and unexposed subsets](tables/italy_removal_by_exposure.csv)

## Phase 8 · What remains after waveform deduplication?

The file split put 624 of 4,147 out-of-fold test recordings on the opposite side from an excerpt match. Grouping whole-file hashes reduced the count to 601. Grouping all detected excerpts reduced it to zero, but 3,748 records still shared a linked recording group with training. Grouping the full source graph eliminated both detected exposures.

The random forest scored 61.48% on random files, 61.76% with exact WAVs grouped, 60.25% with excerpt groups and 53.09% with full recording groups. In the eight-way task its isolation F1 alone fell by 23.8 percentage points between the first and final protocols.

[Split exposure counts](tables/italy_exposure.csv) · [Grouped comparison and adjusted tests](tables/scores_gaps.csv) · [Context heatmap](figures/14_context_gap.png)

## Phase 9 · Who is calling?

Among the 357 UK calls left after excluding four files in two contained pairs, the three-class logistic model fell from **64.04% to 49.45%** macro F1 on unseen goats. The gap was 14.59 points [7.40, 18.04], with a two-sided conditional prediction-swap p of 0.00391 after Holm correction across two logistic tasks. A comparison that preserves class counts and training size gave a smaller 9.70-point gap [0.98, 12.51].

An ID-only rule reached **79.98%** on randomly split isolation and frustration files. It used each known caller’s most frequent training context. When no caller was familiar, the fallback reached 20.33%. This shows that sampling patterns alone can carry predictive information.

The two-context logistic model reached 66.96% on withheld callers across 19 goats. Restricting training and evaluation to the ten goats with both contexts reduced it to 48.77%. The seed-42 UK ResNet-18 predicted only the majority class under caller holdout. That unsuccessful run is retained.

![UK performance with familiar and withheld callers](figures/17_context_generalisation.png)

[UK analysis and limits](docs/callers.md) · [All UK scores](tables/callers_scores.csv) · [Within-caller ranking](tables/callers_ranking.csv)

## Phases 10 and 11 · Acoustic shortcuts and transfer

Using group-weighted scoring, the highest-energy Italian 350 ms window outperformed the quietest window by 11.76 points [8.71, 14.75]. The analogous UK difference was 1.85 [−15.88, 17.28]. Low-energy segments may still contain calls. An independent background annotation is necessary to test background-only prediction.

A logistic model identified the archive from power-normalised 350 ms isolation spectra with **92.37% macro F1** [86.80, 97.36]. An independent representation using frozen YAMNet embeddings on full files yielded 92.27%. Only the isolation label is shared. Using each destination’s own negative examples, full-panel isolation AUROC was 0.629 [0.451, 0.783] from Italy to the UK and 0.373 [0.296, 0.454] in reverse. The comparison classes differ, so a universal detector has not been demonstrated.

![Isolation transfer in both directions](figures/29_transfer.png)

[Features, source recognition and transfer](docs/transfer.md) · [Distribution shifts](tables/transfer_shifts.csv) · [TreeSHAP and occlusion](figures/30_attribution.pdf)

## Phase 12 · A controlled way to test sensitivity to splitting

The protocol reports measured waveform exposure, recording-group exposure, caller holdout, matched training controls and measurement sensitivity separately. A post hoc experiment varied how many files could exchange fold assignments **within the same class**. The number of observations of each class in every fold stayed fixed.

Across five seeds, forest macro F1 rose from 53.30% with intact sources to 60.37% with full reassignment. Logistic regression rose from 41.96% to 45.06%. With training-only nested tuning the logistic endpoints were 41.98% and 44.93%. The experiment changes group exposure while preserving class balance and sample size. It does not isolate which source cue drives the change.

![Controlled reassignment of real files across folds](figures/35_split_stress.png)

[Study plan](docs/plan.md) · [Stress test](tables/stress_scores.csv) · [Inner evaluations](tables/stress_inner.csv) · [Pitch tracker sensitivity](tables/stress_pitch.csv)

## Phase 13 · Does the pattern recur across species?

Of 3,181 prepared OpenFARM files, 575 belonged to repeated WAV hashes. Among the 219 repeated hashes, 196 crossed reported individual IDs and 11 crossed valence labels. These sets overlap. Excluding all members of repeated hashes, ten unmatched metadata rows and four contained goat files left **2,592 files across 167 species-specific IDs**. The same UK goats contribute here. The samples must not be added to the earlier goat count.

| Model | Random within-label file splits | Held-out animals | Paired gap and 95% interval | Gap under equal animal weighting |
| --- | ---: | ---: | ---: | ---: |
| ExtraTrees | 71.73% | 65.45% | +6.28 [2.37, 9.75] | +3.42 |
| Logistic | 70.52% | 66.98% | +3.54 [0.01, 6.83] | +2.63 |

These are equal-species means for valence classification. Protocols match fold label counts. The ExtraTrees gap was positive in seven of seven species. Leaving out an entire species yielded only 46.85% mean macro F1 for ExtraTrees. Valence labels encode the source protocols. Closely related species and shared recording procedures limit independence.

In the prepared cattle split, 109 of 272 test recordings had a training hash match despite disjoint reported IDs. Targeted removal compared with matched controls gave opposite macro F1 differences for logistic and ExtraTrees. An overlap count alone does not establish the direction or magnitude of a performance effect.

![Species-level differences between file and held-out animal tests](figures/31_species_gaps.png)

[All species methods and sources](docs/species.md) · [Source audit](tables/species_audit.csv) · [Cattle checks](tables/species_cattle_summary.csv) · [Equal-animal scores](tables/species_equal_id.csv) · [Transfer](tables/species_transfer.csv)

## Reproducibility and data access

Run the following from the root of a fresh checkout, using a Python 3.12 virtual environment. No source audio is needed to check the saved predictions.

```bash
python -m pip install -r extension/requirements.txt
python extension/run.py
```

[Complete rebuild](docs/methods.md) · [Code](src/) · [Tests](tests/) · [Tables](tables/) · [File checksums](SHA256SUMS.txt) · [Data citations](../README.md#data-sources-and-attribution)

The repository distributes measurements, predictions and figures. It does not redistribute source audio or model weights. The separate [input guide](docs/pending.md) records what would be needed for the open tests.
