# Reproducing the goat vocalization analysis

[Study overview](../README.md) · [Measurement dictionary](MEASUREMENTS.md) · [Figures and source tables](../figures/) · [Findings](../reports/Goat_Vocalization_Findings.pdf)

This release covers the analysis of 22 December 2026. There are two routes. The first checks published measurements without audio. The second decodes the recordings and reruns the analysis. Both use the repository root as the working directory. Python 3.12.16 was used for this release. Leave Python optimisation off so assertion checks run.

## 1. Check the released files

```bash
git clone https://github.com/SLRICHRIS/goat-vocalization-audit.git
cd goat-vocalization-audit
python -m venv .venv
source .venv/bin/activate
python -m pip install -r verify-requirements.txt
python reproduce.py
python tests/check_release.py
```

In Windows PowerShell, replace the activation line with `.venv\Scripts\Activate.ps1`. To verify the file checksums and local documentation links alone, run `python tests/check_release.py` with the standard library.

- [Independent UK calculations](../tests/checks_uk.py) recompute 135 paired sign tests, Holm adjustments, reference rankings, all eight-goat reference permutations and the context swaps. The default route reads the released swap tables without modifying them.
- [Numerical checks](../tests/validate.py) verify the study totals, overlap thresholds, fold grouping, isolation contrasts, nearest matches, exact tail probabilities, consistency inputs and figure cohorts.
- [Distribution checks](../tests/check_release.py) verify the [SHA-256 manifest](../SHA256SUMS.txt) for the released results and graphics. These checks apply to a fresh checkout. A regenerated PDF can differ at the byte level because of its creation time or fonts.

## 2. Rebuild from the source recordings

Use a fresh clone for this step. The full run replaces the derived results, figures and report in the working copy. Obtain the original unmodified ZIP from [Zenodo 7530401](https://doi.org/10.5281/zenodo.7530401) and follow its scientific-use terms. Point to the ZIP itself, without extracting or recompressing it.

```bash
python -m pip install -r requirements.txt
python reproduce.py --italy "/absolute/path/goat_bleatings.zip" --fetch-uk
```

The fetch option obtains only missing files from the [pinned OpenFARM revision](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851/data). The three Parquet files total approximately 328 MB. For an offline rebuild, download the exact files beforehand, rename them to the local names below under `data/`, then omit `--fetch-uk`. The full run checks all four digests before extraction. The two raw splits supply the UK goat rows. The pig file completes the integrity audit of 3,181 records across seven species. Do not append the prepared balanced subsets, which overlap these rows.

| Input | Expected SHA-256 |
| --- | --- |
| goat_bleatings.zip | `e6c8e41398b7cacf275562526f362735df582c4d2ea9958e709a4efa6923dc16` |
| data/train_raw.parquet | `ba7ddc273306aa28bb130a91b60d603a0d9fee29803728f0a1fea4ee4eb317ad` |
| data/test_raw.parquet | `359554d2636b88162f1513860e2969ac8c945746ab3c9b82723d01dd5fb447a4` |
| data/pig_family_heldout.parquet | `a728aef657986011d4d8ffea66f08004de9b0b528122296556b3b9430d196acd` |

The [entry point](../reproduce.py) runs all analysis stages, the numerical checks and report generation. UMAP uses seed 42 and one thread. Numerical libraries, fonts and systems can affect the final digits or placement of points. Graphs use DejaVu Sans. The report uses Inter if available, with a DejaVu Sans fallback. The narrative in [report.py](../analysis/report.py) describes this specific release. Review it manually if any inputs or methods change.

## 3. Inspect individual stages

| Stage | Entry points and constraints |
| --- | --- |
| Decode files | [extract.py](../analysis/extract.py) and [acoustics.py](../analysis/acoustics.py) generate the per-file tables and quality flags. |
| Check integrity | [headers.py](../analysis/headers.py), [near_duplicates.py](../analysis/near_duplicates.py), [italy_integrity.py](../analysis/italy_integrity.py) and [group_audit.py](../analysis/group_audit.py) use source recordings. |
| Standardise duration | [fixed_window.py](../analysis/fixed_window.py) selects real excerpts. [envelope.py](../analysis/envelope.py) calculates modulation on the same intervals. |
| Explore and test | [patterns.py](../analysis/patterns.py), [statistics_goats.py](../analysis/statistics_goats.py), [compare.py](../analysis/compare.py), [sensitivity.py](../analysis/sensitivity.py) and [linkage.py](../analysis/linkage.py) use derived tables. |
| Draw figures | [graphs.py](../analysis/graphs.py) requires the Italian archive for the waveform in Figure 2. [supplemental_figures.py](../analysis/supplemental_figures.py) uses the released tables for Figures 8–11. |
| Generate the report | [report.py](../analysis/report.py) reads the tables and eleven vector figures. |

## Where to look

| Input or result | Contents |
| --- | --- |
| [results/IT_calls.csv](../results/IT_calls.csv) and [results/UK_calls.csv](../results/UK_calls.csv) | One row per source WAV, features, hashes and flags. Empty cells mean unavailable, never an imputed zero. |
| [results/context_summary.csv](../results/context_summary.csv) and [results/quality_audit.csv](../results/quality_audit.csv) | All 11 context rows across two studies, counts, medians, quartiles and exclusions by measurement and window. |
| [results/IT_integrity_pairs.csv](../results/IT_integrity_pairs.csv) | Matched file names, sample positions and duration of longest detected identical segment per pair, waveform similarity and split status. Sample positions are zero based. |
| [results/IT_groups.csv](../results/IT_groups.csv) | Original split and five recommended fold assignments. Each filename stem stays in one fold. The two linked conflicting stems stay together. This controls observed overlap only. |
| [results/UK_near_duplicates.csv](../results/UK_near_duplicates.csv) | The strongest screen candidates. The two contained_flag hits were omitted in the linkage analysis and in the separate overlap sensitivity run. |
| [results/IT_peak350.csv](../results/IT_peak350.csv) and [results/UK_peak350.csv](../results/UK_peak350.csv) | Measurements on one recorded excerpt per file. Start is inclusive and end exclusive at 16 kHz. The SHA-256 field points to the original file. Storage bits in these two tables describe the in-memory analysis representation. |
| [results/envelope_350ms.csv](../results/envelope_350ms.csv) | Fast 30–150 Hz amplitude modulation as a share of 2–200 Hz power, based on the Hilbert envelope of the selected segment. It has no validated perceptual interpretation for goats. |
| [results/IT_isolation_contrasts.csv](../results/IT_isolation_contrasts.csv) and [results/UK_within_goat_ranks.csv](../results/UK_within_goat_ranks.csv) | Context contrasts and effect sizes. MACRO_7 weights each other Italian context equally. MEAN in the UK table weights eligible goats equally. |
| [results/isolation_between_studies.csv](../results/isolation_between_studies.csv) | Only the shared isolation label. Grouped comparisons use one median per Italian stem or UK animal, different observational units. |
| [results/linkage_results.csv](../results/linkage_results.csv) | Table underlying figure 1. Also see linkage_neighbours.csv and linkage_exact_null.csv for every assignment target and null histogram. |
| [results/UK_paired_tests.csv](../results/UK_paired_tests.csv) | Two-sided exact sign tests, intervals and Holm correction over 8 or 24 hypotheses. The tests are exploratory. The eight-feature panel has NSDF pitch. Praat pitch is an additional sensitivity analysis. |
| [results/UK_consistency.csv](../results/UK_consistency.csv) and [results/UK_mixed.csv](../results/UK_mixed.csv) | Balanced two-way ICC on context medians, shares of squared variation and REML models with caller random intercepts. Negative moment estimates are left visible. |
| [results/UK_reference_tests.csv](../results/UK_reference_tests.csv) and [results/UK_tracker_checks.csv](../results/UK_tracker_checks.csv) | Complete, leave-one-goat-out, alternate tracker, same files and quality-filtered reference comparisons. |
| results/UK_reference_permutations*.csv | All 40,320 mappings per tracker. Donor positions follow the sorted goat IDs in UK_reference_tests.csv. |
| results/UK_context_swaps*.csv | Each of the 256 ways to exchange entire isolation and frustration blocks for the eight eligible goats. Columns with 1 indicate an exchanged block. |
| results/*_patterns.json and results/*_embedding.csv | Standardisation, feature names, PCA loadings and two separate PCA and UMAP maps. Correlation CSVs contain pairwise Spearman correlations and available counts. |
| figures | Eleven vector PDF graphs and high-resolution PNG copies. |

## Analysis choices

Audio was decoded at native rate. No artificial calls, interpolation of missing observations, augmentation, generated labels, fabricated identifiers or oversampling enter the results. Resampling and windowing transform the measured signal. Permutations rearrange observed labels to evaluate a specified null.

The two archives do not supply a common negative-control context. Food distribution in Italy cannot stand in for anticipation or frustration in the UK. The UK source labels isolation and food frustration as negative, so the target comparison is context within a valence category. Anticipation is a separate positive reference. There is no neutral baseline in the UK files used here. Location and context are entangled.

**Phase 1** Read headers.py, italy_integrity.py, near_duplicates.py and group_audit.py for the file checks. The IT screen verifies that every 4,000-sample window in this archive contains a whole 281-sample fingerprint. Equality was checked directly. The UK containment screen uses correlations with an allowed time shift and gain difference. Its threshold differs from Italy's, so rates of overlap cannot be compared directly. The UK split contains different goat IDs. The descriptive analyses pool its splits and do not claim evaluation on unseen animals. The new folds were constructed after the audit and were not used for a classifier score.

**Phases 2 and 3** See acoustics.py and extract.py for the full feature dictionary, parameters and missingness. Praat uses 75–800 Hz at a 10 ms step with at least three voiced frames. Strict comparisons require both estimators within one semitone, at least 0.10 s voiced, at least 30% of active time voiced, at most 10% of pitch steps exceeding six semitones and at most 10% of frames near pitch limits. These are diagnostic cutoffs. Features with weaker pitch reliability were retained for the main analysis and screened separately. The 4.5 kHz Burg ceiling estimates resonance candidates and has no caller-specific tuning. Amplitude is digital level, not sound pressure. Units and thresholds are in source comments. Exact audio duration and support, active time and voiced time are different quantities.

**Phase 4** For non-pitch matching, use 14 acoustic measures with no identifier, context, filename or split in the feature vector. Measurements may still encode recording conditions. Within each Italian label, match test stem medians to the closest training stem median among eligible groups present on both sides. Remove 158 overlapping test files and two conflicted stems first. Scale by training standard deviations. UK queries are held-out contexts within the same eight known goats. Match to anticipation medians scaled by the reference calls. The self-match count has an exact upper tail under uniform reassignment of identities within each task. The code derives the distribution by counting compatible assignments and enumerates all eight-goat assignments independently as a check. The reported linkage p values are exploratory and unadjusted. Do not equate stem matching to animal recognition. IT_filename_similarity.csv gives a separate file-level diagnostic removing only exact copies and including within-context train candidates. Its denominator differs from the main grouping test.

**Phase 5** The principal contrast is the median of within-goat differences in context medians. In the exact sign test, ties leave the denominator. The interval is the narrowest symmetric order-statistic interval with nominal coverage at least 95%. For fewer than six eligible goats there is no finite interval at this level, so bounds are blank. An unbalanced random-intercept sensitivity fit estimates a different target and can differ in sign. In UK_mixed.csv, the context coefficient for pitch using all calls is +18.91 Hz for NSDF. A few animals supply most observations and the model assumes a common shift. It should not be substituted for an equal-goat median contrast.

The ranking statistic uses lower pitch as the exploratory isolation direction. For each ordered pair of different goats, compute the share of all isolation and frustration call comparisons won in that direction, awarding a half for ties. Average equally over the 56 goat pairs. Pitch is in semitones relative to 1 Hz. Subtract a constant population reference or the median of observed anticipation log-pitches assigned to that goat. Same-goat rankings cannot change under constant offsets. UK_reference_tests.csv also integrates over every possible single recorded reference per goat pair. The assignment test measures how unusual the correct reference labels are among 8! mappings. The two-sided block-swap test evaluates absolute gain under exchangeable context labels. Neither is a prospective test of generalisation. Within a study, bouts, microphones and housing can remain confounded.

## Sources and attribution

- Ntalampiras, Ludovico, Presti, Vena, Fantini, Ogel, Celozzi, Battini and Mattiello (2023). [Goat Bleatings v1.0.0](https://doi.org/10.5281/zenodo.7530401). The archive matches the published MD5 781f02500d82ed8a0d90fdb97dc46cdf. The record requests scientific and non-commercial use and citation of the following article.
- Ntalampiras, Ludovico, Presti, Celozzi, Battini and Mattiello (2023). [An integrated system for the acoustic monitoring of goat farms](https://doi.org/10.1016/j.ecoinf.2023.102043), Ecological Informatics 75, 102043.
- Lefèvre, Sypherd and Briefer (2025). [Machine learning algorithms can predict emotional valence across ungulate vocalizations](https://doi.org/10.1016/j.isci.2025.111834). [Original data](https://doi.org/10.5281/zenodo.14636641). [OpenFARM prepared release](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851), CC BY 4.0. Source rows and feature measurements are attributed to the data providers and the present reanalysis respectively.
- Briefer, Tettamanti and McElligott (2015). [Emotions in goats: mapping physiological, behavioural and vocal profiles](https://doi.org/10.1016/j.anbehav.2014.11.002). Context and recording protocol.
- Arnal et al. (2015). [Human screams occupy a privileged niche in the communication soundscape](https://www.sciencedirect.com/science/article/pii/S096098221500737X). Inspiration for the supplemental modulation band only.

A direct comparison of study medians describes these samples. Unknown Italian identities, very small matched UK cohorts, unequal reference counts and exploratory analytical choices limit biological interpretation.
