# What survives full retraining?

**Phases 38 and 40** · 23 December 2026

[13-page report](Goat_Vocalization_Phases_38_40.pdf) · [18 graphs with vector PDFs](figures/README.md) · [31 tables](tables/) · [All source code](src/) · [Checks](tests/) · [Previous benchmark](../partitions/README.md)

**The comparison reverses when the validation folds must be rebuilt.** On the same 256 whole-animal draws, the optimized rule completed all seven species more often than GroupKFold when the original validation folds were retained. When asked to construct new folds from the remaining animals, it completed fewer draws. Neither comparison established an improvement in held-out macro F1.

The release contains full prediction refits in Phase 38 and exact calculations of training-class availability in Phase 40. We used only observed measurements, animal IDs and recorded labels. Resampling changes the weights of observed animals. No synthetic recordings, animals, features or labels were added. Every repeated copy of an ID remains on the same side of a split.

## Phase 38 · Full retraining

An outer test holds out animals for evaluation. An inner validation fold selects the classifier and cutoff from the animals remaining in training. Each draw uses one of the three archived outer assignments, shared across rules. The seven-species result requires all seven tasks to finish on the same draw. A successful paired comparison also requires both rules to finish. The two UK context panels are evaluated separately.

| Inner validation | Optimized | GroupKFold | Both completed | Median F1 difference | Middle 95% of paired differences |
|---|---:|---:|---:|---:|---:|
| Rebuild from active animals | 181/256 | 218/256 | 167 | +0.69 points | −4.53 to +5.70 |
| Preserve original membership | 225/256 | 208/256 | 192 | +0.07 points | −5.19 to +5.95 |

The optimized design needs three distinct animals carrying each class in every active development panel to construct three new mixed-label folds. A preserved layout may still work when some validation folds contain only one class or are empty, provided all required training sets retain both classes. GroupKFold uses its own allocation criteria. The comparison includes differences in construction requirements.

![Matched completion and failure counts across rules](figures/03_paired_support.png)

### Where the difference comes from

- **Fresh versus preserved assignments.** For the optimized rule, 181 draws completed both ways, 44 completed only with the original folds and 31 failed both ways. In the seven-species aggregate no draw completed only with new folds. That last observation is specific to these draws. It does not hold for both UK tasks.
- **Concentration of failures.** Przewalski’s horse failed 64 of the 256 fresh optimized attempts, wild boar 12 and goat valence one. Some failures occurred on the same draw. For Przewalski’s horse, 57 attempts lacked the third contributor needed by the fresh design and seven lacked even the second.
- **Exact follow-up.** After observing early failures we derived a separate count for the existence of an admissible rebuilt assignment. With one scheduled layout per draw, the exact seven-species probabilities are 72.9856% for fresh constrained folds and 87.9822% for preserving the optimized folds. These probabilities refer to the observed subjects, labels and sampling rule.
- **Rerunning selection matters.** On the 167 paired fresh draws, reweighting archived predictions alone gave a central F1 difference range of −3.37 to +5.31 points. Full refitting widened it to −4.53 to +5.70. The optimized rule scored higher on 100 and lower on 67 draws. Those counts are observations on overlapping resamples, with no independent-trial significance test.
- **Probability error.** With animal weights, the median optimized-minus-GroupKFold difference in summed Brier loss was −0.0013 and the central range was −0.0421 to +0.0387. Smaller loss is better. Equal call weighting gave a mean macro F1 change of −0.16 points, compared with +0.38 points for equal animal weighting.

### All comparators on the same test draws

The mean F1 column uses the 167 fresh draws where **all nine rules** finished. The two completion columns each count every one of the 256 scheduled draws. The other comparisons in the [paired table](tables/38_contrasts.csv) use separate pairwise intersections and should not be read as common-set rankings.

| Selection rule | Rebuilt complete | Preserved complete | Mean animal-weighted F1 on common fresh draws |
|---|---:|---:|---:|
| Optimized | 181 | 225 | 59.33% |
| Optimal types before call balancing | 181 | 222 | 59.37% |
| Balance only | 181 | 209 | 59.30% |
| One grouped shuffle | 181 | 215 | 59.00% |
| GroupKFold | 218 | 208 | 58.95% |
| StratifiedGroupKFold | 245 | 197 | 59.27% |
| Five grouped repeats | 181 | 124 | 59.53% |
| Inner leave-one-animal-out | 245 | 245 | 59.19% |
| Fixed logistic regression | 256 | 256 | 60.93% |

Fixed logistic regression has no inner model-selection requirement. Inner leave-one-out changes the training fraction and fit budget. The reported percentages describe recorded animals in successful draws. The highest observed mean provides no evidence of a universal winner. In the preserved arm only 93 draws supported all nine methods, below the planned minimum of 100 for a central 95% range.

### UK isolation versus food frustration

Ten paired goats contributed 232 recordings. Goat 99030 contributed 146 of the 166 isolation calls in this panel. Fresh optimized validation succeeded in 162 of 167 draws containing that goat and 79 of 89 draws omitting it. We also removed this goat before creating any folds or animal draws, leaving nine paired goats and 69 recordings. On that panel 228 of 256 fresh comparisons against GroupKFold succeeded. The paired F1 range ran from −10.15 to +7.61 points. Both UK panels overlap with the goat valence sample.

[Phase 38 decision record](docs/phase38_plan.md) · [Training methods, exact counts and table dictionary](docs/phase38.md) · [All completion counts](tables/38_outcomes.csv) · [Failure reasons](tables/38_reasons.csv) · [Common draws](tables/38_common.csv) · [Animal-level held-out totals](tables/38_held.csv.gz)

## Phase 40 · Multiclass and hierarchical validation

The question here is mathematical. Can every required training set retain every class under a specified sampling design? Each experiment has its own denominator. The calculated probabilities do not measure prediction accuracy.

| Experiment | Main finding | Scope |
|---|---|---|
| UK, three contexts, 357 calls from 19 goats | Optimized 99.992235%, GroupKFold 99.891292%, eligible shuffle mean 99.977257% | One grouped validation assignment |
| Italy, eight contexts, 4,147 calls in 849 linked groups | Certified optimum failure probability 5.71 × 10⁻¹⁵, GroupKFold 2.07 × 10⁻¹⁴ | Recording-source proxies without verified animal identities |
| Seven species and three fixed outer layouts | Optimized 74.30%, GroupKFold 60.91%, both jointly 53.12% | All 21 task-layout combinations on shared animal draws |
| Hold out a whole species and group the remaining six into validation pairs | Coordinated pairs 98.14%, independent pairs 95.93%, inner leave-one-species-out 99.68% | Two-stage species and animal resampling for pooled valence prediction |

**Three UK contexts.** The exact search covered 46,551,648 eligible assignments through 4,519 distinct patterns of label availability. Only 420 assignments attain the optimum. Yet 153 of 184 isolation calls occur in one validation fold of the selected assignment. These counts include food anticipation and all screened goats. The eight goats with all three contexts gave a useful check. All 560 balanced assignments for that subset tied.

![Similar goat counts conceal differences in call counts](figures/12_goats_and_calls.png)

**Eight Italian contexts.** Balancing the number of groups supplying each label gives a provable optimum for this particular group structure under three-fold resampling. The difference from GroupKFold is negligible. The existing five-fold design has a lower failure probability at a different training fraction. No calculation here provides verified caller identities for Italy.

**Species hierarchy.** The mean of the 21 optimized feasibility probabilities is 98.24%. Requiring simultaneous success reduces the probability to 74.30%. Under a different law that resamples species first and tests only those represented, it is 89.39%. This increase partly reflects the omission of difficult tasks. Przewalski’s horse occurs in 66.01% of unconditional species draws and 63.04% of successful draws under the optimizer.

**Coordinating holdouts.** A validation pair plus its outer test species removes a triple from training. A coordinated arrangement reuses only seven such triples across the seven outer tests. A counting bound plus the enumeration of 30 systems certifies the best paired feasibility over 170,859,375 possible paired layouts. The planned arrangement is within 2.26 × 10⁻³⁷ of that optimum. This almost entirely reflects which species remain present. It does not demonstrate better transfer of emotion recognition.

[Three-class plan](docs/multiclass_plan.md) · [Multiclass mathematics](docs/multiclass.md) · [Italy plan](docs/italy_plan.md) · [Eight-class certificate](docs/italy.md) · [Hierarchy plan](docs/hierarchy_plan.md) · [Hierarchical derivation and limitations](docs/hierarchy.md)

## Verification and reproduction

The full run completed 2,331 task designs, including 27 original controls. We retained 41,958 method-by-mode attempts, including 1,363 failures. The 256 resamples per panel required 469,387 distinct four-candidate fitting operations counted within outer folds. The control runs used another 4,709. No fit count is an animal sample size.

- The checks reconstruct structural eligibility and 162,380 scores from 551,588 animal-level held-out records. Five complete task draws were rerun with the public scikit-learn estimators. The full experimental run used the previously verified accelerated estimators.
- The multiclass counts were checked by enumerating 6,293,480 design–subset combinations across the three overlapping UK panels. A second calculation reproduces all four Italian design counts. The hierarchy checks reproduce 168 earlier single-layout numerators and the independent combinatorial certificate.
- Read large integer numerator and denominator fields as text before converting them to arbitrary-precision integers. Rows containing blank empirical limits have fewer than 100 eligible pairs. These ranges are conditional sensitivity summaries and have no established population coverage.

Use Python 3.12.16 in a clean checkout. From the repository root, install the pinned dependencies and verify the release.

```sh
python -m pip install -r generalization/requirements.txt
python generalization/run.py
```

To retrain and regenerate in place, run `python generalization/run.py --refit --jobs 8`. The full run can take substantially longer than verification. Use `python generalization/run.py --rebuilt` to repeat numerical checks on local rebuilds that differ in serialization. All inputs are existing repository files listed in [INPUTS.sha256](INPUTS.sha256). No network access or original audio is needed once the environment and archived measurements are available.

## Sources and remaining limits

[Original audit and licensing](../README.md) · [Phase 35 protocol](../partitions/docs/phase35.md) · [Prior work](../partitions/docs/prior_work.md) · [VOCAPRA](https://doi.org/10.5281/zenodo.7530401) · [OpenFARM prepared data](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851) · [Ungulate data](https://doi.org/10.5281/zenodo.14636641) · [Ungulate study](https://doi.org/10.1016/j.isci.2025.111834) · [UK protocol](https://doi.org/10.1016/j.anbehav.2014.11.002)

The phase numbers preserve the original research plan. This release covers 38 and 40 only. Independent background annotations, external herds, formal bias and coverage validation and cross-domain testing remain open. The analyses do not establish a universal acoustic signature of isolation, a causal welfare effect or higher prediction accuracy on new farms.
