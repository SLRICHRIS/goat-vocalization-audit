# Research index

[Project overview](../README.md) · [Recording audit](#recording-audit) · [Source and caller effects](#source-and-caller-effects) · [Archive order and transfer](#archive-order-and-transfer) · [Model selection audit](#model-selection-audit) · [Retraining and validation](#retraining-and-validation)

**Social isolation is the only context shared by the two goat archives.** Italy supplies 4,147 recordings with inferred source groups. The UK supplies 361 recordings from 19 reported goats. The seven-species valence analysis reuses the UK recordings. Each linked question below opens its evidence.

The original series runs through Phase 28. A separate audit uses **A19–A30**. Look under A29 and A30 for phases 29 and 30. Both series retain their published IDs. Phases 31–41 follow the audit. **36 and 37 remain open.** Folds, subsets and repeated fits reuse observations.

## Recording audit

| Phase | Question and evidence | Main observation |
| --- | --- | --- |
| 1 | [How much audio crosses the Italian split?](../results/IT_integrity_contexts.csv) | 158 of 837 test files share at least 250 ms of audio with training files. |
| 2 | [How many files pass pitch checks?](../results/quality_audit.csv) | 28.3% of Italian and 52.4% of UK files passed the strict quality filter. |
| 3 | [Does matching duration remove archive differences?](../results/isolation_between_studies.csv) | In 350 ms isolation excerpts, median spectral centroid was 1,123.8 Hz in Italy and 459.4 Hz in the UK. |
| 4 | [Can recordings identify callers across contexts?](../results/linkage_results.csv) | Isolation calls matched the correct food-anticipation reference for five of eight UK goats. One match was expected by chance. |
| 5 | [Does pitch shift consistently within goats?](../results/UK_paired_tests.csv) | The median paired difference was −3.41 Hz across ten goats, with exact sign-test p = 0.754. [Personal pitch references](../results/UK_reference_tests.csv) gave tracker-dependent results. |

## Source and caller effects

[Phases 6–13](../extension/README.md) · [Phases 14–18](../followup/README.md)

| Phase | Question and evidence | Main observation |
| --- | --- | --- |
| 6 | [Do unseen sources change eight-class scores?](../extension/tables/scores_benchmark.csv) | Italian random-forest macro F1 fell from 61.48% on random files to 53.09% on held-out recording groups. |
| 7 | [How much does removing matches change scores?](../extension/tables/italy_removal_summary.csv) | Against class-matched controls, all direct-removal intervals included zero. Removing linked sources gave gaps of 8.45–10.86 F1 points. |
| 8 | [Does grouping identical excerpts prevent source overlap?](../extension/tables/italy_exposure.csv) | 3,748 out-of-fold recordings still shared a linked group with training. |
| 9 | [How much does caller familiarity matter?](../extension/docs/callers.md) | UK three-context logistic macro F1 fell from 64.04% to 49.45% on unseen goats. |
| 10 | [Which recording regions aid classification?](../extension/tables/transfer_differences.csv) | Highest-energy windows outscored quietest windows by 11.76 F1 points in Italy. Quiet windows may still contain calls. |
| 11 | [Does the isolation score transfer?](../extension/docs/transfer.md) | AUROC was 0.629 from Italy to the UK and 0.373 in reverse. The comparison contexts differ. |
| 12 | [What if class counts stay fixed across splits?](../extension/tables/stress_scores.csv) | Within-class reassignment raised Italian forest macro F1 from 53.30% to 60.37% across five seeds. |
| 13 | [Does the file-split advantage recur across species?](../extension/docs/species.md) | ExtraTrees scored higher in all seven species, by 6.28 macro F1 points on average for valence. |
| 14 | [What can filenames reveal?](../followup/docs/metadata.md) | Nearest filename numbers classified all 4,147 Italian files correctly. [Blocking nearby numbers](../followup/docs/blocks.md) reduced audio-only forest F1 by 8.79 points. |
| 15 | [Does familiar source audio help on fixed test calls?](../followup/docs/exposure.md) | Forest macro F1 rose 6.58 points on 754 Italian calls. The logistic interval included zero. |
| 16 | [Can we forecast the split gap in another species?](../followup/docs/estimator.md) | The proposed estimator had larger errors than the mean of the other species for both classifiers. |
| 17 | [How influential is goat 99030?](../followup/docs/individual.md) | UK balanced accuracy was 73.45% with ten goats and 59.23% after excluding 99030. |
| 18 | [What changes after refitting?](../followup/docs/uncertainty.md) | The middle 95% of refitted UK file-minus-caller macro F1 differences ranged from −18.06 to +24.40 points. |

## Archive order and transfer

[Original Phases 19–28](../advanced/README.md) · [Figures](../advanced/figures/README.md)

| Phase | Question and evidence | Main observation |
| --- | --- | --- |
| 19 | [Which Italian contexts share archive prefixes?](../advanced/tables/order_contrasts.csv) | Six of 28 pairs shared a prefix. Only unknown visitors shared one with isolation. |
| 20 | [Can paired training improve valence ranking?](../advanced/docs/transfer.md) | Held-out species AUC rose from 0.590 to 0.609. The 95% refit range for the gain included zero. |
| 21 | [Does transfer depend on shared context codes?](../advanced/tables/transfer_purge_intervals.csv) | AUC was 0.500 after excluding shared codes and 0.512 on matched subsets. The difference was uncertain. |
| 22 | [Does proximity in filenames affect audio-only models?](../advanced/tables/order_tests.csv) | Excluding 20 ranks on either side reduced macro F1 by 7.04 points. Filename order has no verified time mapping. |
| 23 | [What does 99030 contribute at fixed training size?](../advanced/docs/donor.md) | Replacing four peer calls with four donor calls raised balanced accuracy by 4.67 points. Only 408 of 500 resamples allowed the swap. |
| 24 | [What if four training factors change together?](../advanced/tables/donor_factor_effects.csv) | Across 436 Italian sources, mean probability assigned to the correct label rose 0.49 percentage points. The conditional range included zero. |
| 25 | [Does prediction transfer between procedures?](../advanced/tables/transfer_protocol.csv) | By direction, AUC ranged from 0.646 to 0.688 in domestic horses and 0.254 to 0.494 in cattle. |
| 26 | [How often did file splits score higher?](../advanced/docs/statistics.md) | They scored higher in 94 of 96 Italian and 92 of 96 UK comparisons. No simultaneous UK lower bound exceeded zero under equal goat weights. |
| 27 | [Do call durations change within animals?](../advanced/tables/hierarchy_posterior.csv) | The positive-to-negative duration ratio was 0.788 across species. A wider prior gave an interval including one. |
| 28 | [What can be checked before model fitting?](../advanced/docs/audit.md) | The manifest audit examined 20 overlapping designs and 132 contrasts for overlap, coverage and concentration. |

## Model selection audit

[Audit A19–A30](../audit/README.md) · [Analysis plan](../audit/PLAN.md) · [Figures](../audit/figures/README.md)

| ID | Question and evidence | Main observation |
| --- | --- | --- |
| A19 | [Does inner validation change model ranking?](../audit/tables/19_rank_summary.csv) | 208 of 504 candidate pairs reversed order across seven valence tasks. |
| A20 | [Does source exposure matter across pairing schemes?](../audit/tables/20_summary.csv) | Across four pairing maps, forest macro F1 rose 8.68 points on the same 754 Italian clips. |
| A21 | [Can caller-specific label counts explain familiarity?](../audit/tables/21_familiarity.csv) | Balancing labels reduced the UK Brier advantage from 0.0409 to 0.0216. Six goats qualified. |
| A22 | [Do training weights explain the effect of 99030?](../audit/tables/22_influence.csv) | Matching weights reduced a 14.20-point balanced accuracy loss to 8.33 or 11.42 points. |
| A23 | [What if several goats are excluded?](../audit/tables/23_subsets.csv) | All 31 subsets at or below 50% balanced accuracy excluded 99030. The highest-scoring subset did too. |
| A24 | [Can more donors help at a fixed call budget?](../audit/tables/24_budget.csv) | With four training calls, doubling donors raised mean balanced accuracy from 56.33% to 59.33%. A constant 0.5 gave lower Brier loss than either forecast. |
| A25 | [Do within-goat differences survive equal weighting?](../audit/tables/25_contrasts.csv) | The UK duration ratio changed from 1.086 with pooled calls to 0.977 with equal goat weights. |
| A26 | [What can metadata predict without audio?](../audit/tables/26_controls.csv) | On held-out Italian groups, numeric names reached 100% macro F1 and acoustic features reached 42.30%. |
| A27 | [Does retraining widen uncertainty?](../audit/tables/27_paired.csv) | Across 165 feasible UK draws, the middle 95% of F1 changes spanned [+0.29, +9.71] points with fixed predictions and [−12.78, +24.33] after retraining. |
| A28 | [Does the split gap depend on pitch choices?](../audit/tables/28_curve.csv) | All 24 UK F1 comparisons using both pitch measures favored file splits. Only two simultaneous lower limits exceeded zero. |
| A29 | [Does valence ranking transfer across families?](../audit/tables/29_transfer.csv) | Across 104 paired animals, mean AUC was 0.5924 holding out a species and 0.5939 holding out a family. |
| A30 | [Does whole-animal selection improve held-out scores?](../audit/tables/30_performance.csv) | Mean macro F1 changed by +0.45 points with equal animal weights and −1.22 with equal call weights. |

## Retraining and validation

[Refits](../refits/README.md) · [Partition design](../partitions/README.md) · [Generalization](../generalization/README.md) · [Coverage and external tests](../validation/README.md)

**Feasibility** means that every required training set retains the needed labels. Prediction quality is evaluated separately. Lower Brier loss indicates better probability forecasts.

| Phase | Question and evidence | Main observation or status |
| --- | --- | --- |
| 31 | [Does the seven-species result survive full refitting?](../refits/docs/phase31.md) | 141 of 256 draws supported all layouts in all species. The central 95% of refitted F1 changes spanned −3.46 to +3.17 points. |
| 32 | [Can validation proceed without 99030?](../refits/docs/phase32.md) | Rebuilding the evaluation recovered all 91 failed draws. Performance on the remaining nine goats was uncertain. |
| 33 | [How often does the design require 99030?](../partitions/docs/phase33.md) | In 48.19% of layouts, no subset excluding 99030 allowed both procedures to run. |
| 34 | [Can one animal block validation in another species?](../partitions/docs/phase34.md) | Of 512 layouts per species, single deletions blocked 17 Przewalski’s horse layouts and one goat valence layout. |
| 35 | [Can optimizing folds improve feasibility?](../partitions/docs/phase35.md) | Mean nested feasibility was 98.24% for optimized folds and 97.15% for GroupKFold. The observed macro F1 gain was 0.25 points. |
| 36 | [Can background audio predict context?](../validation/screening/README.md) | **Open.** The blank review list covers 4,493 distinct file hashes. No verified call-free intervals were available. |
| 37 | [Does isolation transfer to an independent goat cohort?](../validation/docs/evidence.md) | **Open.** No qualifying independent collection with caller IDs and comparable acoustic data was verified. |
| 38 | [Does rebuilding the folds matter?](../generalization/docs/phase38.md) | With preserved folds, optimization completed 225 of 256 draws and GroupKFold 208. Rebuilding changed the counts to 181 and 218. |
| 39a | [Do intervals cover the known panel mean?](../validation/docs/finite.md) | Nominal 95% intervals covered the fixed loss gap in 348/360 cases retaining 7 of 10 goats and 224/252 retaining 6 of 9. Future-herd coverage is unknown. |
| 39b | [Does the UK loss advantage survive retraining?](../validation/docs/jackknife.md) | On the first layout with rebuilt folds, one-goat deletions yielded five wins, three ties and two losses for the optimized rule. |
| 40 | [What if all species and layouts must work together?](../generalization/docs/hierarchy.md) | Joint feasibility was 74.30% for optimized folds and 60.91% for GroupKFold. [Multiclass tests](../generalization/docs/multiclass.md) use different denominators. |
| 41 | [Does the validation method transfer across domains?](../validation/docs/external.md) | On three external panels, improved training feasibility did not consistently improve [held-out prediction](../validation/docs/prediction.md). These panels provide no independent goat replication. |
