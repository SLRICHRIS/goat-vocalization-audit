# Phases 19–28 · Which patterns survive a change in recordings?

[15-page report](Goat_Vocalization_Phases_19_28.pdf) · [24 figures](figures/README.md) · [56 tables](tables/) · [Methods and decisions](docs/) · [Code](src/) · [Earlier work](../README.md)

**The strongest result concerns which training recordings are available.** In Italy, excluding nearby numbers in the filename sequence reduced acoustic classification by 7.04 macro F1 points even after matching the number of training examples by context, ingestion prefix and group size. The filename sequence has no verified relationship to recording time, individual callers, farms or sessions.

Social isolation is the only context shared between the two goat archives. Differences in the other contexts prevent a common isolation-versus-control experiment. The seven-species analyses use protocol-assigned valence from OpenFARM and include its UK goats. They cannot independently replicate the UK analysis.

## Results and supporting evidence

| Phase | Question | Main result | Evidence |
| --- | --- | --- | --- |
| 19 | Which Italian contexts can be separated from archive prefixes? | 6 of 28 pairs share a prefix. Two more are connected indirectly under additivity. Only unknown visitors share a prefix with isolation. | [Design and bounds](docs/order.md) · [All pairs](tables/order_contrasts.csv) |
| 20 | Can a model order positive and negative calls from one animal in a held-out species? | The paired model scored 0.609 AUC versus 0.590 for individual-call regression. The 95% refit range for the gain was −0.032 to +0.087. | [Animal-level model](docs/transfer.md) · [Refits](tables/transfer_intervals.csv) |
| 21 | Does transfer depend on shared experimental contexts? | Excluding common codes gave 0.500 AUC. Matched subsets gave 0.512. The difference spanned −0.045 to +0.026 across the central 95% of refits. | [Support](tables/transfer_purge.csv) · [Follow-up refits](tables/transfer_purge_intervals.csv) |
| 22 | Do nearby filename numbers help a model that sees only audio features? | Macro F1 fell from 38.05% to 31.01% after excluding 20 ranks on each side. Holm-adjusted one-sided p = 0.003 under restricted exchangeability. | [All three tests](tables/order_tests.csv) · [Matched exclusions](tables/order_buffer.csv) |
| 23 | What does the most frequently recorded UK goat contribute at constant training size? | Adding four calls from 99030 in place of four calls from peers raised balanced accuracy by 4.67 points. Only 408 of 500 resamples supported this exchange. Their range was wide. | [Donor study](docs/donor.md) · [Individual results](tables/donor_uk_scores.csv) |
| 24 | What happens when source familiarity, proximity, volume and class weights change together? | Across 436 Italian sources, the mean probability given to the correct label increased 0.49 points. The conditional range was −0.74 to +1.74 points. | [7,776 fits](tables/donor_factor_plan.csv) · [Allocations and interactions](tables/donor_factor_effects.csv) |
| 25 | Can the model transfer between procedures in a species? | Domestic horse AUC ranged from 0.646 to 0.688 by direction. Cattle AUC ranged from 0.254 to 0.494. Small training or test groups limit interpretation. | [Directions](tables/transfer_protocol.csv) · [Animal folds](tables/transfer_protocol_folds.csv) |
| 26 | How often do file splits score higher? | 94 of 96 comparisons in Italy and 92 of 96 in the UK. After equal goat weighting, none of 48 UK simultaneous lower bounds exceeded zero. | [Choices and uncertainty](docs/statistics.md) · [192 differences](tables/spec_scores.csv) |
| 27 | Which acoustic features change within animals? | The geometric duration ratio for positive versus negative labels was 0.788, with a 95% credible interval of 0.630 to 0.987. A wider prior included one. The goat estimate was about 0.99. | [Prior sensitivity](tables/hierarchy_posterior.csv) · [Species](tables/hierarchy_species.csv) · [Pitch](tables/hierarchy_pitch.csv) |
| 28 | How can a reviewer check a new archive? | The manifest tool reports overlap, label coverage, concentration and supported contrasts separately. We checked 20 overlapping study designs and 132 contrast rows. | [Command and examples](docs/audit.md) · [Audit](tables/audit_studies.csv) |

![The effect of keeping nearby recordings out of training](figures/04_rank_buffer.png)

## Reading the results

- **Italian recordings.** The full 4,147-file cohort supports the split comparison. The order study removes one five-file group with two contexts, then uses 846 distinct filename numbers. Its 7.04-point drop is a separate test from the [earlier 8.79-point forest result](../followup/README.md). Here the number of recovered isolation tokens changed from 25/50 to 23/50. The larger eight-class loss cannot be attributed solely to isolation.
- **UK goats.** We retained 357 of 361 recordings under the earlier containment screen. In the isolation versus food-frustration subset, one of ten animals supplies 146 of 166 isolation recordings. The nine others provide only 20, which rules out a full one-for-one replacement. The four-call comparison conditions on this donor, and its eligible refit range is −13.47 to +17.48 points.
- **Seven species.** The 2,592 screened calls represent 167 animals. The primary paired test uses 104 animals and 2,147 calls. Requiring at least three calls per label leaves 71 animals and reverses the small model advantage (0.581 versus 0.594). All 15 context codes determine the valence label here. This study cannot distinguish acoustic changes caused by emotional state from those associated with protocol.
- **Interpretation.** The strongest evidence is conditional on the archive. The permutation test adjusts three related statistics. Animal refits, conditional score bands and posterior intervals answer different questions. The 192 model comparisons reuse observations. They do not provide 192 independent replications.

![The change in results when sampling units receive equal weight](figures/17_unit_weighting.png)

## What could be tested

Our decisions are recorded in the [order](docs/order_plan.md), [transfer](docs/transfer_plan.md), [donor](docs/donor_plan.md) and [statistical](docs/core_plan.md) plans. This work is retrospective. We knew the earlier results. The additional matched context-exclusion refits followed inspection of the primary comparison. No new data were reserved for confirmation.

Some factors cannot be varied independently in these recordings. A detected excerpt match in the Italian experiment requires a familiar source, so we evaluated it separately on 100 eligible groups. Italian caller IDs are unavailable. One broad context exclusion left no paired training animals, and two exact-code exclusions offered no alternative matched selection. These limitations are recorded in the relevant tables. [Verified background-only intervals and an independent third goat collection](../extension/docs/pending.md) remain unavailable. We did not substitute low-energy windows or repeated partitions for either.

## Reproduce offline

Use a complete repository checkout and Python 3.12. Install the dependencies once. Run the following from the repository root.

```bash
python -m pip install -r advanced/requirements.txt
python advanced/run.py
```

The default command checks the [22 earlier input files](INPUTS.sha256) and [release checksums](SHA256SUMS.txt). It then runs the numerical checks, including independent probability calculations, an explicit reconstruction from observed call pairs, label support, agreement with earlier scores, the public manifest command on measured Italian data, and the placement of all 24 charts in the report. It does not refit every resample. Use a checkout preserving the committed line endings for byte-level verification.

To repeat every fit and regenerate the figures and report, use a clean copy. This overwrites the outputs under this directory. Subsequent checks with `--rebuilt` compare numerical evidence and input checksums while allowing for rendering and compression differences from the release.

```bash
python advanced/run.py --refit
python advanced/run.py --rebuilt
```

All analyses use real archived measurements from [revision 7a004348](https://github.com/SLRICHRIS/goat-vocalization-audit/tree/7a00434834622c29d2beddce880bc9e29e1faaa2). The pipeline starts from existing measurements, metadata and earlier predictions. It does not download raw WAV files, require a GPU, infer missing labels or generate synthetic examples. Reweighting, resampling and permutations reuse observed data. Run [the original measurement pipeline](../docs/MEASUREMENTS.md) separately for audio extraction. The report text is written for this release and must be reviewed if inputs or methods change.

## Original sources

- Ntalampiras et al. [VOCAPRA goat bleatings](https://doi.org/10.5281/zenodo.7530401) and [farm monitoring study](https://doi.org/10.1016/j.ecoinf.2023.102043). Respect the archive’s scientific, non-commercial use and citation instructions.
- Lefèvre, Sypherd and Briefer. [Ungulate vocalization data](https://doi.org/10.5281/zenodo.14636641) and [study](https://doi.org/10.1016/j.isci.2025.111834). We analyzed the [prepared OpenFARM release](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), reusing derived features and computing new comparisons and statistics.
- Briefer, Tettamanti and McElligott. [Original goat recording study](https://doi.org/10.1016/j.anbehav.2014.11.002).
