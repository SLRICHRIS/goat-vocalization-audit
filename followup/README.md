# How archive order and caller identity affect goat-call classification

[15-page report](Goat_Vocalization_Phases_14_18.pdf) · [All 24 graphs](figures/README.md) · [47 result tables](tables/) · [Code](src/) · [Earlier findings](../README.md) · [Reproduction](#reproduce-the-analysis)

**The Italian filename number alone reveals all eight context labels in this archive.** A second experiment gave the classifiers only acoustic measurements. Holding neighbouring numbers together reduced random-forest macro F1 by 8.79 points, even with class and group sizes matched. Isolation recall changed by just 0.06 points and remained low. In the UK archive, removing one influential goat materially changed the result.

The evidence concerns how to evaluate predictions from these archives. It does not establish a shared acoustic marker for social isolation. All original calls and labels come from the two source collections. No synthetic calls, augmentation or imputation were used. The seven-species study reuses OpenFARM and includes the UK goat recordings.

## 14 · What filenames and recording order reveal

| Test | Result |
| --- | --- |
| Italian stem lookup, original test | 787 of 837 correct, 94.16% macro F1 |
| Nearest filename number, linked-group folds | 4,147 of 4,147 correct, 100% macro F1 |
| Nearest filename number, 847 components held out in turn | 4,147 of 4,147 correct |
| Blinded name control, linked-group folds | 12.77% macro F1 |
| UK filename number, file split versus unseen goats | 94.31% versus 22.79% macro F1 |

![Italian and UK filenames arranged in numeric order](figures/01_filename_order.png)

No directory names enter these checks. The filename pattern was identified retrospectively. Keep original names in a private grouping map, blind model inputs and evaluate on independent recording sessions when available.

For the **audio-only comparison**, 4,142 recordings remain after excluding the single mixed-context source. Keeping consecutive numbers together reduced forest macro F1 from 53.48% to 44.70% and logistic regression from 41.65% to 37.61%. Each blocked score fell below all 99 matched shuffles (one-sided conditional p = 0.010, adjusted p = 0.020 per model). The difference persisted in all 20 alternative alignments. Filename rank has no verified mapping to time or animal identity.

![Audio-only comparison with the same number of files and groups in each class and fold](figures/10_numeric_blocks.png)

[Metadata methods and controls](docs/metadata.md) · [Contiguous splits and alignment checks](docs/blocks.md) · [Class recall](tables/alignment_context.csv)

## 15 · Does an acoustic model benefit from familiar sources?

We fixed 754 Italian test calls in 216 reciprocal pairs of recording groups. Each training set used 1,789 calls in 556 groups. All arms had the same class counts and group sizes and excluded training components sharing detected excerpts of at least 250 ms with the original test.

| Model | 0% of panel sources seen | 100% seen | Change in macro F1 points | Conditional 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Random forest | 55.40% | 61.99% | +6.58 | +1.19 to +12.18 |
| Logistic regression | 41.50% | 42.31% | +0.82 | −2.65 to +4.27 |

![Response to changing source exposure](figures/06_exposure_response.png)

The intervals resample pairs with fitted predictions fixed. A separate single-allocation randomization test on correct-class model probabilities was inconclusive for both classifiers. Only seven pairs concern isolation. [Design and uncertainty](docs/exposure.md) · [Paired results](tables/exposure_summary.csv)

## 16 · Can we predict the score gap across species?

The candidate score combines caller-specific label concentration with excess same-caller acoustic similarity. In a retrospective test on seven species, each prediction used six training species. ExtraTrees error was 7.74 macro F1 points, versus 4.25 for the mean of the other species. Logistic error was 5.65 versus 4.40. **The proposed estimator failed its benchmark.** Direct animal-held-out testing remains the reference. [Equations and alternatives](docs/estimator.md) · [All forecasts](tables/estimator_predictions.csv)

## 17 · How stable is the UK isolation result?

| Paired cohort | Calls | Balanced accuracy | Holm-adjusted p | Within-goat AUC |
| --- | ---: | ---: | ---: | ---: |
| Ten goats | 232 | 73.45% | 0.0234 | 81.42% |
| Nine goats after excluding 99030 | 69 | 59.23% | 0.7266 | 74.20% |

![Influence of excluding one goat](figures/15_goat_logloss.png)

Within each cohort, each animal is held out from training in turn. All 1,024 or 512 within-animal label exchanges refit the models. The adjusted probabilities assume exchangeable context blocks and cover four endpoints per cohort. The sensitivity cohort has less power. Caller-reference calibration and adversarial learning did not demonstrate reliable gains. [Models, assumptions and per-goat results](docs/individual.md)

## 18 · What changes after refitting?

We drew whole recording groups or animals and refit logistic models under the original folds. The middle 95% of refitted, matched file-minus-caller differences spanned −18.06 to +24.40 points for UK isolation versus frustration. Of 1,000 draws, 31 lacked one class in a training fold. All occurred without goat 99030. The broader UK analysis includes 19 animals and uses a different weighting scheme from Phase 17.

The Italian matched difference was 2.66 points. Bootstrap interval conventions disagreed about its sign. In the seven-species analysis, the hierarchical mean ExtraTrees gap was 4.13 points (95% credible interval 1.59 to 7.22), while the predictive interval for another exchangeable species included zero. [Refits, equivalence and species synthesis](docs/uncertainty.md)

## Evidence limits

All phases are exploratory. Reported p values adjust only within the indicated families. The only shared context is social isolation. Calling the remaining Italian and UK contexts the same negative class would change the meaning of the outcome between studies. Filename groups cannot establish distinct farm or animal identities. [Verified background intervals and an independent recording collection](../extension/docs/pending.md) are still needed for those validation steps.

## Reproduce the analysis

Run in the repository root with Python 3.12 and assertions enabled. The default checks use released measurements and predictions. No network or original recordings are required once the dependencies are installed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r extension/requirements.txt
python followup/run.py
```

For a full rerun from the measured features, use a separate checkout. The next command installs CPU PyTorch for the identity experiment. Rebuilding overwrites the derived tables, charts and report. The original file hashes identify the published release. A rerun may change output bytes with platform and package builds. Use the numerical checks with `--rebuilt` after regeneration.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu
python followup/run.py --refit
python followup/run.py --rebuilt
```

The report includes fixed narrative and tables for this release. Changing the source data or study design requires reviewing the text. For waveform extraction, archive identifiers, verified source hashes and original analyses, see [Phases 1–5](../docs/REPRODUCING.md) and [Phases 6–13](../extension/docs/methods.md). The underlying sources are [VOCAPRA](https://doi.org/10.5281/zenodo.7530401) and [OpenFARM](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851). This repository contains derived measurements and predictions only.
