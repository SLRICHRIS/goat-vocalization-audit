# How much does the result depend on which animals were recorded?

**23 December 2026** · [Goat study](../README.md) · [Findings for fixed predictions](docs/finite.md) · [Retraining report](docs/jackknife.md) · [Exact external comparisons](docs/external.md) · [External prediction results](docs/prediction.md) · [All eight graphs](figures/README.md)

**A prediction advantage in the full UK panel was sensitive to retraining.** In the first layout, the optimized rule had lower loss than GroupKFold after every single-goat omission when predictions were held fixed. With models reselected and retrained using rebuilt validation folds, the advantage persisted in five cases, disappeared in three and reversed in two. The archive offers weak evidence for recommending one selection method on predictive grounds.

![UK single-goat omissions and interval hits](figures/39b_deletions.svg)

## Findings and release status

| Phase | Evidence in this release | Scope |
|---|---|---|
| 36 | [Blinded review kit](screening/README.md), 4,493 unique file hashes and 4,508 original paths | No verified call-free intervals. No background-only fit. |
| 37 | [Candidate archives and study links](docs/evidence.md) and [intake fields](screening/independent.csv) | No qualifying independent goat archive verified. |
| 39a | [102,234 subset and layout combinations](docs/finite.md) with exact eligibility checks | Coverage of known finite averages under a specified design. |
| 39b | [177 deletion and full panels](docs/jackknife.md) on the first layout | Computed and checked. Rounded extracts retained. Complete exports need regeneration. |
| 41 | [3,998 distinct allocation patterns](docs/external.md) and [216 outer evaluations](docs/prediction.md) | External assessment of validation design only. |

The original phases [38 and 40](../generalization/README.md) remain unchanged. New results use measured recordings, existing out-of-fold predictions, observed group counts and actual external data. No synthetic records, simulated features, imputed callers or inferred background labels were added. Enumeration, omission and permutation change which recorded groups are used. They do not create new subjects.

## Phase 39 · Known targets and refitting

Three layouts produced mean optimized minus GroupKFold Brier losses of −0.09794, −0.12342 and −0.04546 in the ten-goat panel. The equivalent nine-goat analysis, which excludes the goat contributing 146 of 166 isolation calls, gave −0.00143, +0.01110 and +0.00059. The models and layouts change between these analyses. The result does not isolate the cause of that dependence.

At the main subset size a nominal 95% t interval covered the known fixed-score difference in 348/360 paired UK cases, 224/252 UK nine cases and 8,114/9,009 Przewalski’s horse cases. Requiring both saved rules to remain feasible lowered joint issuance and coverage to 347/360, 222/252 and 7,275/9,009. Only 10, 9 and 15 animals, respectively, supplied these overlapping subsets.

![Finite coverage and availability](figures/39a_coverage.svg)

On the first UK layout, rebuilding and refitting after omitting one goat changed the average loss difference from −0.09794 to −0.01886. After two omissions the average was −0.00205. The finite-corrected jackknife interval contained the original difference in five of ten single omissions. The ordinary interval covered in ten of ten and was more than three times as wide on average. The correction derived for sampling fixed quantities can understate the effects of retraining.

![Retraining gap by number of deleted animals](figures/39b_means.svg)

The finite averages are known because the observed panels are fully enumerated. A future herd's true risk is unknown. Coverage for that population remains unmeasured. No p-values treating overlapping subsets as independent are presented.

## Phase 41 · Testing the method on other data

An exact balancing procedure also maximized training feasibility in the voice panel. On seizure visits, assignment ties permitted a small improvement without sacrificing class balance. In the historical O-ring panel, maximum feasibility required a less balanced allocation of records. The exact gain of 0.618 percentage points had very little effect on mean held-out Brier loss. No single method achieved the lowest mean loss in all three panels.

![Exact support compared with predictive changes](figures/41_tradeoff.svg)

The counts use 32 voice-name prefixes, 59 seizure-study participants and 23 missions. The voice catalogue describes 31 people. We have no verified crosswalk, so this panel is a grouping sensitivity exercise. External panels test feasibility and model selection. Phase 37 still requires independent goat recordings.

## How to reproduce and audit

Use [reproduction instructions and limitations](docs/reproduce.md), [all figures](figures/README.md), [result files](tables/README.md), [code](src/), [checks](tests/) and [input revisions](inputs.csv). The [source review](docs/evidence.md) links directly to the original archive records and potential follow-up studies.

**Recovery note.** The Python workspace disconnected after the deletion experiment and its four estimator replays. We recovered the displayed source and rounded console outputs. The seven complete Phase 39b exports could not be recovered during this session. Their regeneration from the restored script and verification are outstanding. The finite calculations and external models were executed separately in V8. Their full published tables passed numerical and in-memory replay checks. The standalone Node filesystem commands were not executed in the disconnected workspace.
