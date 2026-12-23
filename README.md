# Can a goat’s voice help identify social isolation?

**A study of recording overlap, caller identity and transfer across two goat archives, with an additional seven-species analysis.**

## Phases 39 and 41 · What changes when an animal is left out?

[Detailed findings](validation/README.md) · [Eight graphs](validation/figures/README.md) · [Numerical results](validation/tables/README.md) · [Code and checks](validation/docs/reproduce.md) · [Phase 36 and 37 source review](validation/docs/evidence.md)

**The apparent UK prediction advantage was sensitive to refitting.** With original predictions held fixed, the optimized design had lower Brier loss than GroupKFold in all ten single-goat omissions on the first layout. Rebuilding validation folds and retraining retained the advantage in five cases, produced three ties and reversed it in two. The full-panel gap was −0.09794. The average gap after two omissions was −0.00205. The [retraining report](validation/docs/jackknife.md) provides the checked, rounded results and describes the complete exports that still need regeneration.

Across three external applications, optimizing the probability of keeping both training classes gave no consistent held-out prediction gain. The [finite-panel interval analysis](validation/docs/finite.md) evaluates known targets under a specified sampling design. Independent herd coverage is unverified. Neither of the two outstanding goat checks has a biological result. A [blinded worklist](validation/screening/README.md) covers all 4,493 distinct recording hashes.

![Average difference in Brier loss after one or two animal omissions](validation/figures/39b_means.svg)

## Phases 38 and 40 · Full retraining, multiple classes and species hierarchies

[13-page report](generalization/Goat_Vocalization_Phases_38_40.pdf) · [Results, code and reproduction](generalization/README.md) · [18 graphs](generalization/figures/README.md) · [31 tables](generalization/tables/) · [Refitting protocol](generalization/docs/phase38.md) · [Multiclass method](generalization/docs/multiclass.md) · [Hierarchical design](generalization/docs/hierarchy.md)

**Whether the optimized rule completed more evaluations than GroupKFold depended on how the validation folds were handled.** On 256 matched whole-animal draws, the optimized rule completed all seven species 225 times versus 208 when keeping the original validation assignments. Rebuilding from the active animals reversed those counts to 181 versus 218. Fresh constrained folds require three distinct contributors to each class in every development panel.

Both fresh rules worked on 167 draws. The median difference in animal-weighted macro F1 was +0.69 percentage points. The central 95% ranged from −4.53 to +5.70 points. These conditional results leave the predictive advantage unresolved.

The multiclass analysis counted feasible assignments for three UK and eight Italian contexts. Under a separate fixed-design check, the optimized rule’s mean 98.24% feasibility fell to 74.30% when requiring all seven species and all three layouts to run on the same sampled animals. These analyses retain their original phase numbers. See the later Phase 39 results above.

## Phases 33–35 · When does validation depend on one animal?

[10-page report](partitions/Goat_Vocalization_Phases_33_35.pdf) · [Methods and reproduction](partitions/README.md) · [14 figures](partitions/figures/README.md) · [23 tables](partitions/tables/) · [Assignment algorithm](partitions/src/assignment.py) · [Prior work](partitions/docs/prior_work.md)

**The UK dependency on goat 99030 changed with the layout.** All three earlier layouts required that goat. Under the original assignment rule, 48.19% of layouts make the paired comparison impossible on every resample without it. Whole-goat selection alone can run with all nine other goats together in every layout. In a separate valence task, seven of 512 new Przewalski’s horse layouts required one particular animal.

Across seven species, optimizing three whole-animal validation folds raised average nested feasibility from 97.15% to 98.24% versus GroupKFold. Held-out macro F1 changed by +0.25 points, with a central 95% range from −1.65 to +1.94 points when reweighting animals with predictions fixed. The clearest improvement concerns whether training can proceed. A consistent prediction advantage remains unproven.

## Phases 31–32 · Full retraining and evaluation without the dominant goat

[10-page report](refits/Goat_Vocalization_Phases_31_32.pdf) · [Findings and reproduction](refits/README.md) · [14 graphs](refits/figures/README.md) · [24 tables](refits/tables/) · [Exact fold calculations](refits/docs/support.md)

**The earlier UK evaluation was structurally dependent on goat 99030.** In three inner training sets, every isolation example came from that goat. Rebuilding the folds recovered all 91 previously failed resamples. On the nine remaining goats, choosing models by whole-goat validation reached 57.57% macro F1. The chosen models missed every isolation call from four goats.

In seven species, the earlier +0.45-point macro F1 change from selecting by animal had a central 95% range of −3.46 to +3.17 points after full retraining. Of 256 attempted draws, 141 supported all three partitions in all seven species. The release retains the failures, per-animal scores and matched frozen-prediction comparison.

## A19–A30 · Does validation change which model works on unfamiliar animals?

[15-page audit](audit/Goat_Model_Selection_Audit_A19_A30.pdf) · [Twelve analyses and methods](audit/README.md) · [24 vector figures](audit/figures/README.md) · [56 tables](audit/tables/) · [Analysis plan](audit/PLAN.md) · [Verify or refit](audit/run.py)

**Holding out whole animals during model selection changed the chosen configuration in 58 of 84 decisions across seven species.** On the same unseen animals, the average change was +0.45 macro F1 points with equal animal weights. The conditional 95% range with fixed predictions was −1.40 to +2.34. Weighting calls equally changed the estimate to −1.22 points. The repeated decisions share animals and training data.

For the ten UK goats recorded in both isolation and frustration, only 165 of 256 resamples supported full retraining. All 165 included one prolific goat. In Italy, exposing the forest to other clips from the same inferred recording groups raised macro F1 by 8.68 points on a fixed panel after removing known waveform overlap. The archive does not identify individual Italian goats.

This retrospective series uses the prefix **A** to distinguish it from the earlier ten analyses below. Both series use the same archives. The [study guide](audit/README.md) explains which conclusions depend on the split, the training population and the scoring weights.

## Phases 19–28 · What changes when the training recordings change?

[15-page report](advanced/Goat_Vocalization_Phases_19_28.pdf) · [All ten analyses](advanced/README.md) · [24 graphs](advanced/figures/README.md) · [56 tables](advanced/tables/) · [Reproduce](advanced/run.py)

**Excluding nearby filename numbers reduced Italian acoustic classification from 38.05% to 31.01% macro F1.** Training counts were matched by context, ingestion prefix and number of clips per filename number. The Holm-adjusted p value was 0.003 across three restricted permutation tests. The archive does not establish whether neighbouring numbers represent the same animal, session or recording conditions.

Only 8 of 28 Italian context pairs can be compared after accounting for additive prefix effects. The UK difference between file splits and unseen-goat splits weakened under equal animal weighting. Across seven species, removing shared experimental contexts gave an AUC of 0.500 versus 0.512 in matched training subsets. The [statistical evidence](advanced/README.md) supports an association with recording structure. Reliable detection of isolation on new farms remains untested.

## Phases 14–18 · Filename order and the influence of individual goats

[15-page report](followup/Goat_Vocalization_Phases_14_18.pdf) · [Full findings](followup/README.md) · [24 figures](followup/figures/README.md) · [47 tables](followup/tables/) · [Reproduce](followup/run.py)

**The number in the Italian filename classified all 4,147 recordings correctly across grouped folds without reading audio.** In a separate audio-only experiment, holding consecutive filename numbers together reduced forest macro F1 by 8.79 points compared with 99 matched shuffles. Recall for social isolation remained near 24.7%. The archive’s numeric order has no verified link to a particular animal or recording time.

For the ten UK goats with both isolation and food-frustration calls, equal-weighted balanced accuracy reached 73.45%. Omitting one goat that contributed 163 of 232 calls reduced accuracy to 59.23%. The [source swap experiment](followup/docs/exposure.md), [failed correction model](followup/docs/estimator.md) and [refit intervals](followup/docs/uncertainty.md) explain why direct tests on unseen animals and recording groups matter.

## Phases 6–13 · Source overlap and caller identity

[Phases 6–13](extension/README.md) · [20-page follow-up report](extension/Goat_Vocalization_Phases_6_13.pdf) · [36 follow-up figures](extension/figures/) · [Prediction tables](extension/tables/) · [Reproduce](extension/docs/methods.md)

## Follow-up findings

**Removing shared audio alone left much of the apparent advantage of familiar recording groups intact.** Holding the 837 Italian test files fixed, targeted removal of directly matching audio produced gaps from −0.01 to +1.37 macro F1 points versus class-matched controls. The 95% intervals included zero. Excluding linked recording groups produced larger gaps of 8.45 to 10.86 points. Source composition also changed.

In the UK data, a rule based on caller ID alone reached 79.98% macro F1 for randomly split isolation and frustration recordings. Across seven species, mean ExtraTrees valence macro F1 fell from 71.73% to 65.45% when testing on unseen animals. The difference shrank to 3.42 points when animals were weighted equally. These findings limit the conclusions that can be drawn from randomly split recordings.

[View the matched experiment](extension/figures/11_removal_intervals.png) · [Inspect caller holdout](extension/figures/17_context_generalisation.png) · [See all seven species](extension/figures/31_species_gaps.png) · [Open validation questions](extension/docs/pending.md)

## Original audit · Phases 1–5

**An exploratory analysis of 4,508 recordings from VOCAPRA and the UK goat subset of OpenFARM**

[Read the 12-page report](reports/Goat_Vocalization_Findings.pdf) · [Browse the original 11 figures](figures/) · [Inspect the results](results/) · [Look up a measurement](docs/MEASUREMENTS.md) · [Reproduce the analysis](docs/REPRODUCING.md)

The recordings carry information about both the caller and the recording source. In the Italian archive, **158 of 837 test files** shared at least 250 milliseconds of identical audio with training files. In the UK collection, acoustic measurements matched **five of eight isolated goats** to their own food-anticipation calls, with one match expected by chance.

Could a goat’s earlier calls help distinguish isolation from food frustration? The estimated benefit depended on how pitch was measured. Neither pitch method showed a convincing gain in a two-sided test that exchanged the two contexts within each goat. These recordings leave the existence of a general isolation signature unresolved.

> All measurements come from real recordings. The analysis uses no synthetic calls, generated labels, augmentation, oversampling or imputed observations. Exact tests rearrange the observed labels. Original audio remains with the data providers.

## Study design

| Archive | Goat files | Isolation files | Other contexts | Unit available for grouping |
| --- | ---: | ---: | --- | --- |
| [VOCAPRA, Italy](https://doi.org/10.5281/zenodo.7530401) | 4,147 | 146 | Seven farm contexts | 850 filename stems, animal IDs unavailable |
| [OpenFARM, UK goat subset](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851) | 361 | 188 | 80 food frustration and 93 food anticipation | 19 reported animals |

**Social isolation is the only shared label.** The comparison across studies therefore asks how similar isolation recordings sound. Italy’s feed distribution and the UK’s anticipation and frustration are different procedures. Pooling the remaining labels into one control group would give that group a different meaning in each study.

The UK records support a second question. With isolation and frustration both labelled negative, can the two contexts be distinguished within animals? Food anticipation supplies a separate positive reference. It is an active emotional condition. The protocol also links isolation to outdoor recording and feeding to indoor recording, so location can contribute to any acoustic difference.

| Phase | Question | Main evidence |
| --- | --- | --- |
| [1. Recording integrity](#1-recording-integrity) | How much evidence is independent? | Shared waveforms, proposed folds and call counts |
| [2. Measurement quality](#2-measurement-quality) | Do two methods agree on pitch? | Usable measurements, agreement and quality flags |
| [3. Isolation across studies](#3-isolation-across-studies) | Do isolation recordings sound alike after matching duration? | Distributions, effect sizes and acoustic maps |
| [4. Caller and source information](#4-caller-and-source-information) | Can acoustic features link recordings from the same source? | Exact matching tests and consistency across contexts |
| [5. Paired evidence and personal references](#5-paired-evidence-and-personal-references) | Do goats change pitch consistently, and does a reference help? | Paired tests, exhaustive reassignment and sensitivity analyses |

## 1. Recording integrity

### The same sound occurs in different files

![Two real Italian isolation waveforms aligned on a shared 1.214-second excerpt](figures/02_exact_overlap.png)

**Figure 2** · [Vector PDF](figures/02_exact_overlap.pdf) · [All matched pairs and offsets](results/IT_integrity_pairs.csv) · [Detection method](analysis/italy_integrity.py)

The highlighted interval contains **19,419 identical samples** at 16 kHz. Comparing file hashes alone misses a shared interval when either file also contains different material. An identical interval may include background sound. Its presence establishes audio reuse without identifying the goat.

| Italian training–test check | Affected test files out of 837 | Isolation test files out of 25 |
| --- | ---: | ---: |
| Same filename stem | 779 (93.1%) | 21 (84%) |
| Byte-identical WAV | 15 (1.8%) | 0 |
| At least 250 ms of identical audio | 158 (18.9%) | 4 (16%) |
| At least 500 ms | 95 (11.4%) | 3 (12%) |
| At least 1 second | 42 (5.0%) | 3 (12%) |

The duration thresholds are nested. Across the entire Italian archive, 437 file pairs shared at least 250 ms. Of these, 178 crossed the training–test boundary. Multiple pairs may involve the same test file. The 15 whole-file copies were all in the unknown-visitors category.

![Share of the test set with shared audio in each of the eight Italian contexts](figures/08_italy_overlap.png)

**Figure 8** · [Vector PDF](figures/08_italy_overlap.pdf) · [Context counts](results/IT_integrity_contexts.csv) · [Proposed folds](results/IT_groups.csv) · [Fold checks](results/group_checks.txt)

**A practical split for follow-up work.** The five proposed folds keep each filename stem together and merge two stems linked across labels. This yields 849 groups with 829 or 830 files per fold. All 437 detected pairs stay within a single fold. The split cannot guarantee separation by animal, session or farm. No model performance is claimed for these folds.

The UK data had 361 distinct WAV hashes. A separate time-alignment screen found [two near-identical contained excerpts](results/UK_near_duplicates.csv), one involving different animal IDs. The matching analysis excluded all four files. The two studies use different overlap screens, which prevents a direct comparison of their overlap rates.

### Who contributed the recordings?

![UK recordings by animal and context. Goat 99030 contributed 220 of 361 files](figures/09_uk_call_counts.png)

**Figure 9** · [Vector PDF](figures/09_uk_call_counts.pdf) · [Counts for every animal](results/UK_counts.csv) · [Metadata queries](analysis/Goat_Vocalization_Audit.sql)

Goat 99030 supplied **79.3% of UK isolation calls** and 60.9% of UK calls overall. Ten animals have both isolation and frustration recordings, eight appear in all three contexts, and only three have at least three calls per context. A pooled file-level comparison would give one animal much more influence than the rest.

## 2. Measurement quality

Both archives contain mono 16-bit PCM audio. The Italian sampling rate is 16 kHz and the UK rate is 44.1 kHz. All 4,508 files decoded. In each Italian file the RIFF length overstated the file size by eight bytes. The declared audio samples were present. The [header checks](results/header_checks.txt), [Italian headers](results/IT_headers.csv) and [UK headers](results/UK_headers.csv) preserve the evidence.

![Pitch agreement for every recording context with strict and permissive quality criteria](figures/10_pitch_agreement.png)

**Figure 10** · [Vector PDF](figures/10_pitch_agreement.pdf) · [Quality counts](results/quality_audit.csv) · [Feature definitions and quality rules](docs/MEASUREMENTS.md)

Two algorithms estimate fundamental frequency, commonly called pitch. One uses the normalised square difference function (NSDF) and the other uses Praat autocorrelation. Both search 75–800 Hz. Agreement means a gap of at most one semitone. The strict filter also requires adequate voicing, few large pitch jumps and few estimates near the search limits.

| Check | Italy | UK |
| --- | ---: | ---: |
| Both return a pitch estimate | 4,047 / 4,147 | 349 / 361 |
| Agree among recordings with both estimates | 2,647 / 4,047 (65.4%) | 276 / 349 (79.1%) |
| Pass the strict filter among all files | 1,173 / 4,147 (28.3%) | 189 / 361 (52.4%) |
| Pass among isolation files | 46 / 146 (31.5%) | 79 / 188 (42.0%) |

Figure 10 divides agreement counts by all files in a row. The second row of the table conditions on both trackers returning an estimate. Agreement is a diagnostic. Neither algorithm has been validated against manually annotated pitch here. Filtering changes which recordings and animals remain.

## 3. Isolation across studies

Every UK recording was shorter than the shortest Italian recording. A model could use duration alone to identify the archive. To check whether duration explains the observed difference in spectral balance, the analysis also selects the highest-energy 350 ms of every recording, without padding.

![Cumulative distributions of spectral centroid in full and duration-matched isolation recordings](figures/03_isolation_centroid.png)

**Figure 3** · [Vector PDF](figures/03_isolation_centroid.pdf) · [All cross-study estimates](results/isolation_between_studies.csv) · [Window selection](analysis/fixed_window.py)

The spectral centroid measures where the frequency spectrum is centred. Higher values mean that more energy lies at higher frequencies. It measures a different property from pitch.

| Isolation files only | Italy median | UK median | Cliff’s δ |
| --- | ---: | ---: | ---: |
| Full recording length | 2.000 s | 0.839 s | 1.000 |
| Full recording centroid | 903.7 Hz | 418.5 Hz | 0.700 |
| 350 ms centroid | 1,123.8 Hz | 459.4 Hz | 0.879 |

Cliff’s δ is the proportion of Italy–UK pairs with a higher value in Italy minus the proportion with a lower value. It ranges from −1 to +1. Giving one vote to each Italian stem and UK animal produced centroid effects of 0.872 and 0.950 respectively for full files and excerpts. The units differ across archives. These are descriptive comparisons, with repeated calls and recording conditions limiting biological interpretation.

![Separate PCA and UMAP views of Italian and UK recordings with isolation calls highlighted](figures/04_call_maps.png)

**Figure 4** · [Vector PDF](figures/04_call_maps.pdf) · [Italian coordinates](results/IT_embedding.csv) · [UK coordinates](results/UK_embedding.csv) · [Italian contrasts](results/IT_isolation_contrasts.csv)

The first two principal components retained 54.85% of variance in Italy and 54.43% in the UK. Both PCA and UMAP were fitted separately using 14 standardised acoustic features. The axes have no shared scale. These maps show how recordings vary within each collection. They cannot establish transfer between farms.

**The choice of comparison matters.** In Italy, isolation pitch measured with Praat was higher than in injury or death recordings (δ = +0.426) and lower than in heat recordings (δ = −0.231). A single pooled comparison would hide that reversal. [All context summaries](results/context_summary.csv) and [amplitude modulation results](results/envelope_summary.csv) are available for further inspection.

## 4. Caller and source information

![Nearest-reference matching of Italian filename groups and known UK animals against random assignment](figures/01_match_rates.png)

**Figure 1** · [Vector PDF](figures/01_match_rates.pdf) · [Match rates](results/linkage_results.csv) · [Every nearest match](results/linkage_neighbours.csv) · [Exact null counts](results/linkage_exact_null.csv)

The test uses 14 acoustic features without explicit pitch, filename, identity or context as predictors. It scales the measurements using the reference set and selects the nearest median feature vector. Removing pitch does not remove possible effects of recording equipment or environment.

| Full-recording task | Correct | Expected under reassignment | Exact one-sided p |
| --- | ---: | ---: | ---: |
| Italy, match test to training stem within each label | 149 / 394 | 8 | < 0.001 |
| Italy, isolation subset of the previous row | 6 / 12 | 1 | 0.000163 |
| UK, match isolation to the goat’s anticipation recordings | 5 / 8 | 1 | 0.002877 |
| UK, match frustration to the goat’s anticipation recordings | 6 / 8 | 1 | 0.000198 |

The Italian task excludes the 158 test files with detected overlap and the two stems linked across labels. It measures source information because the stems lack verified animal identities. The UK analysis matches known individuals across contexts. Restricting calls to 350 ms retained five and six UK matches respectively. The exact p values condition on observed distances and assume exchangeable reference labels. They are exploratory and unadjusted.

![Caller consistency with nominal intervals and the breakdown of variation across goats and contexts](figures/05_caller_consistency.png)

**Figure 5** · [Vector PDF](figures/05_caller_consistency.pdf) · [Consistency estimates](results/UK_consistency.csv) · [Animal-by-context medians](results/UK_goat_context.csv) · [Call-level models](results/UK_mixed.csv)

For the eight goats in all three contexts, the 24 goat-by-context medians yield the following consistency estimates. ICC(C,1) measures how consistently animals retain their relative ordering across contexts. The intervals use the additive model documented in the [measurement dictionary](docs/MEASUREMENTS.md).

| Feature | ICC(C,1) | Nominal 95% interval | Share of squared variation associated with goats |
| --- | ---: | ---: | ---: |
| Active time | 0.814 | 0.515 to 0.955 | 86.7% |
| Spectral centroid | 0.751 | 0.397 to 0.938 | 82.5% |
| NSDF pitch | 0.543 | 0.105 to 0.870 | 65.0% |

These shares describe the 24 observed medians. Some cells contain only one call, and shared conditions can contribute to apparent consistency.

## 5. Paired evidence and personal references

### Does pitch change in the same direction for each goat?

![Paired pitch medians of ten UK goats in short isolation and food frustration](figures/06_paired_pitch.png)

**Figure 6** · [Vector PDF](figures/06_paired_pitch.pdf) · [Paired tests and corrections](results/UK_paired_tests.csv) · [Individual differences](results/UK_differences.csv) · [Pooled estimates](results/UK_pooled.csv)

Pooling the recordings gives median NSDF pitch of 216.68 Hz in isolation and 206.05 Hz in frustration. Pairing the same ten animals changes the direction. Six had lower pitch in isolation, and the median within-goat difference was **−3.41 Hz**. The two-sided exact sign test gave **p = 0.754**. The rank interval ran from **−24.29 to +30.41 Hz**. With ten goats, the narrowest symmetric order-statistic interval attaining at least 95% coverage has 97.85% coverage.

Centroid, entropy and spectral rolloff each decreased in eight of ten animals. The smallest unadjusted p was 0.109 and the smallest Holm-adjusted p across the eight features was 0.875. A wide interval leaves both biologically meaningful increases and decreases plausible.

### Does a familiar voice provide a better reference?

For each goat, subtract its median food-anticipation pitch in semitones. For each pair of different goats, compare isolation calls from the first with frustration calls from the second, counting lower pitch as favouring isolation and ties as half. The average gives equal weight to the 56 ordered goat pairs. The direction is exploratory. A constant offset cannot alter the order of calls within one goat.

![Distribution of ranking scores for all 40,320 assignments of personal references, by pitch tracker](figures/07_reference_assignments.png)

**Figure 7** · [Vector PDF](figures/07_reference_assignments.pdf) · [Scores](results/UK_reference_tests.csv) · [NSDF assignments](results/UK_reference_permutations.csv) · [Praat assignments](results/UK_reference_permutations_praat.csv)

| Tracker | Raw score | Own reference | Gain in percentage points | Assignment p | Gain p |
| --- | ---: | ---: | ---: | ---: | ---: |
| NSDF | 54.05% | 54.33% | +0.28 | 0.25404 | 0.945 |
| Praat | 58.98% | 65.10% | +6.11 | 0.00174 | 0.172 |

Gains use unrounded scores. The two tests address different questions.

1. **Does the reference belong to the right goat?** Among all 40,320 reference assignments, 70 reached or exceeded the correctly assigned Praat score. This tests whether the correct mapping is unusual under exchangeable reference identities.
2. **Is the improvement over the raw score unusual?** Exchanging complete isolation and frustration blocks within goats gives 256 assignments. Absolute gains at least as large occurred for 242 NSDF assignments and 44 Praat assignments. The two-sided check assumes exchangeability of the context blocks, a strong assumption given unequal call counts and different locations.

![Change in ranking gain after removing each goat once, using both pitch trackers](figures/11_reference_sensitivity.png)

**Figure 11** · [Vector PDF](figures/11_reference_sensitivity.pdf) · [Leave-one-goat-out results](results/UK_reference_tests.csv) · [Quality sensitivity](results/UK_tracker_checks.csv) · [NSDF swaps](results/UK_context_swaps_f0_hz.csv) · [Praat swaps](results/UK_context_swaps_praat_hz.csv)

Dropping one goat at a time gave gains from **−2.03 to +3.30** percentage points for NSDF and **+3.25 to +8.34** for Praat. When both methods used the same recordings, gains were +0.28 and +6.08 points. Under the strictest quality filter only five goats remained, with gains of +6.13 and +5.06 points. These overlapping analyses are checks on robustness. They cannot establish accuracy on a new animal or farm.

## Research implications

The clearest contribution is the documented recording overlap and a way to keep matched excerpts together. The UK data also support investigating how individual calls differ across contexts. A reliable isolation detector or welfare diagnosis would require additional evidence.

A stronger prospective study would record the same goats across several sessions, balance calls per animal and context, match recording locations, and reserve independent farms for evaluation. The pitch method, ranking direction and use of reference calls should be specified before inspecting the evaluation data.

## Reproduce and inspect

The default check needs only Python 3.12 and three pinned scientific packages. It reads the published measurements without downloading audio.

```bash
git clone https://github.com/SLRICHRIS/goat-vocalization-audit.git
cd goat-vocalization-audit
python -m venv .venv
source .venv/bin/activate
python -m pip install -r verify-requirements.txt
python reproduce.py
python tests/check_release.py
```

| Directory or file | What it contains |
| --- | --- |
| [reports/](reports/) | Twelve-page report and one-page summary image |
| [figures/](figures/) | Eleven figures in PNG and vector PDF with links to source tables |
| [results/](results/) | Per-file measurements, overlaps, folds, contrasts, exact null distributions and validation logs |
| [analysis/](analysis/) | Signal processing, statistical analysis, figure generation, report rendering and metadata SQL |
| [tests/](tests/) | Numerical cross-checks, rank calculations, file integrity and link checks |
| [docs/REPRODUCING.md](docs/REPRODUCING.md) | Full audio rebuild, source checksums, analytical choices and data attribution |
| [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md) | Column definitions, units, signal-processing parameters, flags and assumptions |

## Data sources and attribution

- Ntalampiras et al. (2023). [Goat Bleatings v1.0.0](https://doi.org/10.5281/zenodo.7530401) and [An integrated system for the acoustic monitoring of goat farms](https://doi.org/10.1016/j.ecoinf.2023.102043). Please follow the archive’s scientific, non-commercial use and citation instructions.
- Lefèvre, Sypherd and Briefer (2025). [Ungulate vocalization data](https://doi.org/10.5281/zenodo.14636641) and [iScience article](https://doi.org/10.1016/j.isci.2025.111834). The [prepared OpenFARM release](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851) is attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This analysis selected goat rows and computed new acoustic measurements and statistics.
- Briefer, Tettamanti and McElligott (2015). [Original goat recording protocol](https://doi.org/10.1016/j.anbehav.2014.11.002).

For reproducible citation, record the Git commit alongside the original dataset citations. This repository contains an exploratory reanalysis. Source rights remain with their respective holders.
