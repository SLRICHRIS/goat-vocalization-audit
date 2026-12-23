# Findings from the later analyses

[Project overview](../README.md) · [Original recording audit](original-study.md) · [Research index](phase-index.md) · [Reproduction guide](reproduction.md)

Read the results below from the most recent validation checks back to the original follow-up. The numbered series and the A-prefixed series overlap in numbering and answer different questions.

## Phases 39 and 41 · What changes when an animal is left out?

[Detailed findings](../validation/README.md) · [Eight graphs](../validation/figures/README.md) · [Numerical results](../validation/tables/README.md) · [Code and checks](../validation/docs/reproduce.md) · [Phase 36 and 37 source review](../validation/docs/evidence.md)

**The apparent UK prediction advantage was sensitive to refitting.** With original predictions held fixed, the optimized design had lower Brier loss than GroupKFold in all ten single-goat omissions on the first layout. Rebuilding validation folds and retraining retained the advantage in five cases, produced three ties and reversed it in two. The full-panel gap was −0.09794. The average gap after two omissions was −0.00205. The [retraining report](../validation/docs/jackknife.md) links to the full deletion results and their independent numerical checks.

Across three external applications, optimizing the probability of keeping both training classes gave no consistent held-out prediction gain. The [finite-panel interval analysis](../validation/docs/finite.md) evaluates known targets under a specified sampling design. Independent herd coverage is unverified. Neither of the two outstanding goat checks has a biological result. A [blinded worklist](../validation/screening/README.md) covers all 4,493 distinct recording hashes.

![Average difference in Brier loss after one or two animal omissions](../validation/figures/39b_means.svg)

## Phases 38 and 40 · Full retraining, multiple classes and species hierarchies

[13-page report](../generalization/Goat_Vocalization_Phases_38_40.pdf) · [Results, code and reproduction](../generalization/README.md) · [18 graphs](../generalization/figures/README.md) · [31 tables](../generalization/tables/) · [Refitting protocol](../generalization/docs/phase38.md) · [Multiclass method](../generalization/docs/multiclass.md) · [Hierarchical design](../generalization/docs/hierarchy.md)

**Whether the optimized rule completed more evaluations than GroupKFold depended on how the validation folds were handled.** On 256 matched whole-animal draws, the optimized rule completed all seven species 225 times versus 208 when keeping the original validation assignments. Rebuilding from the active animals reversed those counts to 181 versus 218. Fresh constrained folds require three distinct contributors to each class in every development panel.

Both fresh rules worked on 167 draws. The median difference in animal-weighted macro F1 was +0.69 percentage points. The central 95% ranged from −4.53 to +5.70 points. These conditional results leave the predictive advantage unresolved.

The multiclass analysis counted feasible assignments for three UK and eight Italian contexts. Under a separate fixed-design check, the optimized rule’s mean 98.24% feasibility fell to 74.30% when requiring all seven species and all three layouts to run on the same sampled animals. These analyses retain their original phase numbers. See the later Phase 39 results above.

## Phases 33–35 · When does validation depend on one animal?

[10-page report](../partitions/Goat_Vocalization_Phases_33_35.pdf) · [Methods and reproduction](../partitions/README.md) · [14 figures](../partitions/figures/README.md) · [23 tables](../partitions/tables/) · [Assignment algorithm](../partitions/src/assignment.py) · [Prior work](../partitions/docs/prior_work.md)

**The UK dependency on goat 99030 changed with the layout.** All three earlier layouts required that goat. Under the original assignment rule, 48.19% of layouts make the paired comparison impossible on every resample without it. Whole-goat selection alone can run with all nine other goats together in every layout. In a separate valence task, seven of 512 new Przewalski’s horse layouts required one particular animal.

Across seven species, optimizing three whole-animal validation folds raised average nested feasibility from 97.15% to 98.24% versus GroupKFold. Held-out macro F1 changed by +0.25 points, with a central 95% range from −1.65 to +1.94 points when reweighting animals with predictions fixed. The clearest improvement concerns whether training can proceed. A consistent prediction advantage remains unproven.

## Phases 31–32 · Full retraining and evaluation without the dominant goat

[10-page report](../refits/Goat_Vocalization_Phases_31_32.pdf) · [Findings and reproduction](../refits/README.md) · [14 graphs](../refits/figures/README.md) · [24 tables](../refits/tables/) · [Exact fold calculations](../refits/docs/support.md)

**The earlier UK evaluation was structurally dependent on goat 99030.** In three inner training sets, every isolation example came from that goat. Rebuilding the folds recovered all 91 previously failed resamples. On the nine remaining goats, choosing models by whole-goat validation reached 57.57% macro F1. The chosen models missed every isolation call from four goats.

In seven species, the earlier +0.45-point macro F1 change from selecting by animal had a central 95% range of −3.46 to +3.17 points after full retraining. Of 256 attempted draws, 141 supported all three partitions in all seven species. The release retains the failures, per-animal scores and matched frozen-prediction comparison.

## A19–A30 · Does validation change which model works on unfamiliar animals?

[15-page audit](../audit/Goat_Model_Selection_Audit_A19_A30.pdf) · [Twelve analyses and methods](../audit/README.md) · [24 vector figures](../audit/figures/README.md) · [56 tables](../audit/tables/) · [Analysis plan](../audit/PLAN.md) · [Verify or refit](../audit/run.py)

**Holding out whole animals during model selection changed the chosen configuration in 58 of 84 decisions across seven species.** On the same unseen animals, the average change was +0.45 macro F1 points with equal animal weights. The conditional 95% range with fixed predictions was −1.40 to +2.34. Weighting calls equally changed the estimate to −1.22 points. The repeated decisions share animals and training data.

For the ten UK goats recorded in both isolation and frustration, only 165 of 256 resamples supported full retraining. All 165 included one prolific goat. In Italy, exposing the forest to other clips from the same inferred recording groups raised macro F1 by 8.68 points on a fixed panel after removing known waveform overlap. The archive does not identify individual Italian goats.

This retrospective series uses the prefix **A** to distinguish it from the earlier ten analyses below. Both series use the same archives. The [study guide](../audit/README.md) explains which conclusions depend on the split, the training population and the scoring weights.

## Phases 19–28 · What changes when the training recordings change?

[15-page report](../advanced/Goat_Vocalization_Phases_19_28.pdf) · [All ten analyses](../advanced/README.md) · [24 graphs](../advanced/figures/README.md) · [56 tables](../advanced/tables/) · [Reproduce](../advanced/run.py)

**Excluding nearby filename numbers reduced Italian acoustic classification from 38.05% to 31.01% macro F1.** Training counts were matched by context, ingestion prefix and number of clips per filename number. The Holm-adjusted p value was 0.003 across three restricted permutation tests. The archive does not establish whether neighbouring numbers represent the same animal, session or recording conditions.

Only 8 of 28 Italian context pairs can be compared after accounting for additive prefix effects. The UK difference between file splits and unseen-goat splits weakened under equal animal weighting. Across seven species, removing shared experimental contexts gave an AUC of 0.500 versus 0.512 in matched training subsets. The [statistical evidence](../advanced/README.md) supports an association with recording structure. Reliable detection of isolation on new farms remains untested.

## Phases 14–18 · Filename order and the influence of individual goats

[15-page report](../followup/Goat_Vocalization_Phases_14_18.pdf) · [Full findings](../followup/README.md) · [24 figures](../followup/figures/README.md) · [47 tables](../followup/tables/) · [Reproduce](../followup/run.py)

**The number in the Italian filename classified all 4,147 recordings correctly across grouped folds without reading audio.** In a separate audio-only experiment, holding consecutive filename numbers together reduced forest macro F1 by 8.79 points compared with 99 matched shuffles. Recall for social isolation remained near 24.7%. The archive’s numeric order has no verified link to a particular animal or recording time.

For the ten UK goats with both isolation and food-frustration calls, equal-weighted balanced accuracy reached 73.45%. Omitting one goat that contributed 163 of 232 calls reduced accuracy to 59.23%. The [source swap experiment](../followup/docs/exposure.md), [failed correction model](../followup/docs/estimator.md) and [refit intervals](../followup/docs/uncertainty.md) explain why direct tests on unseen animals and recording groups matter.

## Phases 6–13 · Source overlap and caller identity

[Phases 6–13](../extension/README.md) · [20-page follow-up report](../extension/Goat_Vocalization_Phases_6_13.pdf) · [36 follow-up figures](../extension/figures/) · [Prediction tables](../extension/tables/) · [Reproduce](../extension/docs/methods.md)

## Follow-up findings

**Removing shared audio alone left much of the apparent advantage of familiar recording groups intact.** Holding the 837 Italian test files fixed, targeted removal of directly matching audio produced gaps from −0.01 to +1.37 macro F1 points versus class-matched controls. The 95% intervals included zero. Excluding linked recording groups produced larger gaps of 8.45 to 10.86 points. Source composition also changed.

In the UK data, a rule based on caller ID alone reached 79.98% macro F1 for randomly split isolation and frustration recordings. Across seven species, mean ExtraTrees valence macro F1 fell from 71.73% to 65.45% when testing on unseen animals. The difference shrank to 3.42 points when animals were weighted equally. These findings limit the conclusions that can be drawn from randomly split recordings.

[View the matched experiment](../extension/figures/11_removal_intervals.png) · [Inspect caller holdout](../extension/figures/17_context_generalisation.png) · [See all seven species](../extension/figures/31_species_gaps.png) · [Open validation questions](../extension/docs/pending.md)
