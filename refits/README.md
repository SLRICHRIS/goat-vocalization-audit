# Phases 31–32 · What happens when the animals in training change?

22 December 2026 · Retrospective analysis of observed calls

[10-page report](Goat_Vocalization_Phases_31_32.pdf) · [14 graphs](figures/README.md) · [24 tables](tables/) · [Source code](src/) · [Earlier A19–A30 audit](../audit/README.md)

**The earlier UK evaluation could never succeed without goat 99030 under the original first partition.** Three inner training sets drew every isolation example from that goat. Rebuilding the folds recovered all 91 previously failed resamples. Prediction on the remaining nine goats was still uncertain.

## Phase 31 · Refit every stage across the seven species

The original selection study compared four candidates on held-out animals. Within each development set, one procedure chose a model and cutoff by validating on whole animals and the other by validating on individual files. We repeated preprocessing, feature ranking, fitting, cutoff choice and final prediction for each feasible composition of observed callers in the scheduled draws. The outer test animals were identical for both procedures. The screened seven-species panel includes the UK goats and has 2,592 calls from 167 animal IDs.

| Change in macro F1, points | Original | Predictions held fixed, middle 95% | Full retraining, middle 95% |
|---|---:|---:|---:|
| One vote per animal | +0.45 | −1.21 to +2.09 | −3.46 to +3.17 |
| One vote per call | −1.22 | −2.49 to +0.75 | −2.70 to +2.49 |
| Difference between the two weighting rules | +1.67 | +0.14 to +2.87 | −2.63 to +2.21 |

Of 5,376 paired attempts, 5,178 were trainable. All 198 failures involved an absent training class. Keeping all seven species and all three partitions together yielded 141 complete draws out of 256. Among these, whole-animal selection scored higher 70 times and file selection 71 times. The central range roughly doubled in width after full retraining. A small observed increase does not establish that one rule consistently improves accuracy.

![Changes on held-out animals after full retraining](figures/03_species_refits.png)

[Analysis decisions](docs/phase31_plan.md) · [Phase 31 methods, findings and data dictionary](docs/phase31.md) · [Full ranges](tables/31_ranges.csv) · [Fit and failure records](tables/31_fits.csv.gz)

## Phase 32 · Rebuild the UK evaluation after dropping one goat

The UK outcome is isolation versus food frustration. Ten goats with 232 calls had both labels. Goat 99030 contributed 146 of 166 isolation calls. Holding each active goat out in turn at both levels makes evaluation possible whenever at least three paired goats remain. The comparison below uses the same nine test goats with the donor excluded entirely.

| Model choice | Macro F1 | Weighted isolation recall | Isolation calls detected | Brier loss |
|---|---:|---:|---:|---:|
| Whole-goat validation | 57.57% | 36.64% | 9/20 | 0.490 |
| File validation | 60.46% | 55.08% | 11/20 | 0.495 |
| Fixed logistic regression | 62.62% | 60.49% | 15/20 | 0.421 |
| Constant probability of 0.5 | 40.74% | 0% | 0/20 | 0.500 |

Each goat has equal total evaluation weight in the scores. The counts give every isolation call one vote. A tie defaults to frustration. Smaller Brier values indicate better forecasts. Fixed logistic regression had the highest observed F1 on these nine goats. The ranges across resamples are wide, and the test set is too small to declare a generally superior classifier.

The revised evaluation succeeded on all 256 original draws, including 89 in which 99030 was absent. It also succeeded after deleting all appearances of 99030 in every draw. The central 95% of the resulting strict-minus-file differences ran from −19.06 to +19.23 F1 points. The mean of individual balanced accuracies reached 59.54%, with a refit range from 45.47% to 75.33% that included 50%.

![The original file-based validation design loses its isolation training examples](figures/07_missing_isolation.png)

[Decision record](docs/phase32_plan.md) · [Phase 32 methods and results](docs/phase32.md) · [Individual goats](tables/32_animals.csv) · [Resample scores](tables/32_ranges.csv)

## Exact check of the fold design

We calculated the fraction of all possible ordered animal resamples that can meet each design’s requirements. This check uses only IDs, labels and partitions. For the original UK split, zero of the 3,486,784,401 possible ordered ten-draw samples without 99030 could support the full comparison. Rebuilding the folds raises that conditional proportion to 99.9989%. Deleting 99030 *after* sampling from all ten goats gives a different probability of 99.9794%. Neither quantity measures prediction accuracy.

The calculation also reproduces every recorded success and failure across the seven species. Its exact probability of fitting all 21 species-by-partition combinations together is 56.0621%. [Derivation and independent enumeration](docs/support.md) · [Exact counts](tables/support_exact.csv) · [Subset checks](tables/support_subsets.csv)

## Reproducibility

From a complete checkout with Python 3.12.16, install the pinned dependencies once. Run from the repository root.

```bash
python -m pip install -r refits/requirements.txt
python refits/run.py
```

The default command checks [input checksums](INPUTS.sha256), [release checksums](SHA256SUMS.txt), exact support probabilities, held-out scores, selected repeat fits, earlier benchmarks, plots, report and relative links. Preserve the checked-in line endings for byte comparisons. The tests confirm that the faster tree code and the public scikit-learn implementation agree on the checked training sets. The earlier analyses remain unchanged. [Inputs at a7d8f576](https://github.com/SLRICHRIS/goat-vocalization-audit/tree/a7d8f57675cb0e8ae9ba2b2dc03a74805a79e9d5)

Use a clean copy for a full rebuild. This replaces the tables, figures and report in this directory. The two refit commands below are alternatives. After rebuilding, use the final command to repeat numerical checks while allowing for rendering and compression differences.

```bash
python refits/run.py --refit --jobs 4
python refits/run.py --refit --jobs 4 --reference
python refits/run.py --rebuilt
```

The default refit uses the scikit-learn 1.8.0 tree builders directly for speed. The reference option uses the original public estimator wrappers for all fits. The narrative describes this release and requires human review if the inputs or methods change. All input rows are derived from recorded calls. Resampling reweights existing observations. No synthetic audio, labels or observations were added.

## Interpretation and sources

The ranges are descriptive sensitivities to resampling a small, fixed set of animals. Their endpoints have limited resolution. Fold counts are repeated measurements and cannot increase the biological sample size. No independent farm was tested. Verified background-only intervals remain unavailable.

Both requested phases use [OpenFARM](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used previously derived features and computed new held-out scores, exact counts and refit summaries. Phase 31 uses the protocol-assigned valence task. Phase 32 uses two specific contexts in its UK goat subset. The Italian VOCAPRA recordings lack the verified animal IDs needed for these questions. Earlier [Italian source analyses](../README.md) remain part of the project.

Sources include the [ungulate vocalization data](https://doi.org/10.5281/zenodo.14636641) by Lefèvre, Sypherd and Briefer, their [original study](https://doi.org/10.1016/j.isci.2025.111834) and the [goat recording study](https://doi.org/10.1016/j.anbehav.2014.11.002) by Briefer, Tettamanti and McElligott.
