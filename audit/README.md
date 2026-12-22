# Does validation change which model works on unfamiliar animals?

22 December 2026 · A19–A30 · Retrospective analysis of recorded calls

[15-page report](Goat_Model_Selection_Audit_A19_A30.pdf) · [24 vector figures](figures/README.md) · [56 result tables](tables/) · [Analysis plan](PLAN.md) · [Code](src/) · [Verification](run.py)

**Changing how we selected a model often changed the winner. The average benefit on unfamiliar animals was uncertain.** Across seven species, using whole animals during model selection changed 58 of 84 decisions. Both procedures were then scored on exactly the same held-out animals. Giving each animal equal weight within its species and each species equal weight overall, macro F1 moved from 60.73% to 61.17%. The change from unrounded scores was +0.45 points. Its central 95% range was −1.40 to +2.34 points when the predictions were held fixed. Giving each call equal weight within species changed the estimate to −1.22 points.

![Differences in outer macro F1 on the same held-out groups](figures/30a.svg)

**For isolation versus frustration, one goat supplied 146 of 166 isolation calls.** The two selection procedures differed by +1.34 points with equal goat weights and −5.80 with equal call weights. Full retraining was feasible for only 165 of 256 animal resamples under the specified folds. Every feasible draw included goat 99030. The results cannot establish performance on a new farm.

## Reading the evidence

Each row links to the methods and a key result table. The five reports include scores, definitions, assumptions, diagnostics, sensitivity analyses and links to detailed records.

| Phase | Question | Main observation |
|---|---|---|
| [A19](docs/selection.md) | Does inner validation change the choice? | [208 of 504 candidate pairs](tables/19_rank_summary.csv) reversed across the seven valence tasks. The Italian winner stayed the same in all 12 decisions. |
| [A20](docs/exposure.md) | What if training contains other calls from the same inferred source? | Across [four pairing maps](tables/20_summary.csv) and the same 754 Italian test clips, forest macro F1 rose 8.68 points and Brier loss fell 0.0726. |
| [A21](docs/animals.md) | Does familiarity help after balancing labels within callers? | The [UK Brier advantage](tables/21_familiarity.csv) fell from 0.0409 to 0.0216. The seven-species mean rose from 0.0039 to 0.0149. Only six goats qualified for the UK comparison. |
| [A22](docs/stability.md) | Does one goat change the fitted model? | On the same nine test goats the [loss after removing 99030](tables/22_influence.csv) fell from 14.20 balanced accuracy points to 8.33 or 11.42 after matching training weights. |
| [A23](docs/stability.md) | What if several animals are excluded? | Of [637 omissions of one to five goats](tables/23_subsets.csv), 31 scored at or below 50% balanced accuracy. All 31 omitted 99030, as did the highest-scoring cohort. |
| [A24](docs/animals.md) | Is it better to sample more animals at fixed recording cost? | At [four training calls](tables/24_budget.csv), doubling donors raised mean valence balanced accuracy from 56.33% to 59.33%. Both probability forecasts had higher loss than a constant 0.5. |
| [A25](docs/stability.md) | Do acoustic measurements change within goats? | The [UK duration ratio](tables/25_contrasts.csv) was 1.086 pooling calls and 0.977 weighting goats equally. Neither UK feature passed the Holm correction across 16 sign tests. |
| [A26](docs/exposure.md) | What can metadata and acoustic controls predict? | With Italian linked groups held out, [numeric names alone](tables/26_controls.csv) reached 100% macro F1 and 14 acoustic features reached 42.30%. This exposes information in the archive's naming system. |
| [A27](docs/selection.md) | How much does refitting change uncertainty? | On the [same 165 feasible UK context draws](tables/27_paired.csv), the middle 95% of paired changes widened from +0.29 to +9.71 points with frozen predictions to −12.78 to +24.33 with retraining. [All failed draws are recorded.](tables/27_draws.csv) |
| [A28](docs/curve.md) | Does the split gap survive pitch and quality choices? | In the [96 specifications](tables/28_curve.csv), all 24 UK F1 gaps with both pitch measures favoured file splitting. Only two simultaneous lower limits exceeded zero, both weighting calls equally. |
| [A29](docs/animals.md) | Can valence rankings transfer across taxonomic groups? | Across 104 paired animals, mean [within-animal AUC](tables/29_transfer.csv) was 0.5924 holding out a species and 0.5939 holding out its family. Individual species varied. |
| [A30](docs/selection.md) | Does stricter selection improve scores on unseen animals? | The [paired outer scores](tables/30_performance.csv) show different answers by species and weighting. The [earlier correction model](tables/30_legacy.csv) still had larger mean absolute error than either simple baseline. |

## Which conclusions are supported?

- The Italian archive supplies 4,147 recordings across eight context labels and 849 inferred recording groups. Known overlapping waveforms are accounted for in the grouped comparisons. The groups cannot identify individual animals or farms. There are no verified background-only annotations.
- The seven valence tasks use 2,592 screened recordings from 167 species-specific animal IDs. The UK context comparison uses 232 recordings from ten of the goats. UK context and protocol-assigned valence reuse recordings and answer different questions. Recording location and experimental context can vary together.
- The counts of folds, swaps, subsets and resamples describe repeated calculations on the same observations. They do not increase the biological sample size. The A27 refits cover the two UK tasks only. A28 estimates conditional simultaneous bands separately for each of four families of 48 contrasts. There is no project-wide significance claim.
- Score definitions matter. A21 and A24 use one probability for binary Brier loss. A19, A28 and A30 sum the error over classes. The reports state the weighting and loss convention for each experiment.
- The [plan](PLAN.md) records prior knowledge and separates this series from the [earlier archive study](../advanced/README.md). The raw-audio frequency analysis was added after verifying access to the recordings. We expanded A27 from 128 to 256 draws per task after examining initial variation. Both changes are documented. The data were already familiar to the researchers.

## Verify or rebuild

Use the repository root and Python 3.12.16 with the [pinned dependencies](requirements.txt). For byte verification, use the original line endings in the checkout. The first run verifies the [release checksums](SHA256SUMS.txt), [14 source tables](INPUTS.sha256) and [measured band table](BANDS.sha256). It also recomputes selected model fits and score calculations and checks the figures and PDF.

```bash
python -m pip install -r audit/requirements.txt
python audit/run.py
```

To retrain the models and regenerate tables, plots and the report, use a fresh working copy. This replaces derived files. The default refit uses the eight measured frequency features per recording. The optional second form remeasures them from the original zip, checking every waveform against its stored SHA-256 digest. The archive must preserve the paths in [IT_groups.csv](../results/IT_groups.csv).

```bash
python audit/run.py --refit
# Alternatively, with the original audio archive
python audit/run.py --refit --zip /path/to/VOCAPRA.zip
# Check rebuilt results without expecting byte-identical regenerated files
python audit/run.py --rebuilt
```

All observations come from recorded calls and archive metadata. Resampling, complementary training allocations and label exchanges for null comparisons reuse those observations. No synthetic data were added. Numerical and rendering differences may arise across machines. The report text describes this release and must be reviewed if the input data or design change.

To use the [selection protocol](docs/selection.md) on another measured archive, review the grouping and overlap requirements there before running the command below. The CSV must contain file, group, label and the 14 feature columns defined by `PANEL` in [selection.py](src/selection.py).

```bash
python audit/src/selection.py --archive measurements.csv > selection_scores.csv
```

## Data attribution

The [input revision](https://github.com/SLRICHRIS/goat-vocalization-audit/tree/78c07e1fbd4deacbe4173c7508781bbc77fa39b2) contains the original measurement tables. This release adds derived measurements and analyses. It does not redistribute recordings.

- Ntalampiras et al., [VOCAPRA, Goat Bleatings](https://doi.org/10.5281/zenodo.7530401). Follow the scientific, non-commercial use and citation instructions.
- Lefèvre, Sypherd and Briefer, [ungulate vocalization data](https://doi.org/10.5281/zenodo.14636641), via the [prepared OpenFARM release](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We screened calls, selected comparisons and calculated new statistics from measured acoustic features.
