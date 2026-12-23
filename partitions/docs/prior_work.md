# What is new in the validation analysis?

**The research question concerns the probability that a planned animal-level uncertainty analysis can run.** Grouping calls by animal, balancing classes and optimizing data splits already have substantial precedent. A new name for any of those steps would overstate the evidence.

This targeted review, last checked 23 December 2026, informed the interpretation of [Phase 35](phase35.md). Searches covered bioacoustic sequence leakage, class-balanced grouped folds, optimal subject-wise train and test partitions, similarity-aware biological data splitting, and optimizing bootstrap class availability in grouped validation. The review does not establish publication priority. The software and papers below were compared conceptually. The executed benchmark is identified separately.

| Prior method or study | Established contribution | Relationship to this analysis |
|---|---|---|
| [Arnaud et al., PLOS Computational Biology (2023)](https://doi.org/10.1371/journal.pcbi.1010325) | The bonobo study examines sequence overlap in bioacoustics and designs splits to control it alongside balance. | A direct precedent for treating allocation itself as a scientific issue. Phase 33 asks whether two selectors share any feasible animal samples after a specified ID disappears. |
| [StratifiedGroupKFold, scikit-learn 1.8](https://scikit-learn.org/1.8/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) and [GroupKFold](https://scikit-learn.org/1.8/modules/generated/sklearn.model_selection.GroupKFold.html) | Preserve group boundaries, with the former seeking similar class proportions. | Both were run on the same development sets. Their numbers of animals per fold can differ from our constrained design. |
| [blockCV, cv_group](https://cran.r-project.org/web/packages/blockCV/blockCV.pdf) | Searches multiple grouped assignments for record or class balance. | Our balance-only rule is a local exchange heuristic implemented here. We did not run the R package or claim an identical implementation. |
| [Joeres et al., Nature Communications (2025)](https://doi.org/10.1038/s41467-025-58606-8) | DataSAIL uses optimization to reduce similarity leakage in biological data splits. | The present objective uses only label availability by animal. It cannot assess similarity leakage across animals or sites. |

## Defensible claim

Within an explicitly bounded three-fold design for binary data, the counts of animals bearing the first label, the second label or both determine local resampling feasibility. We can therefore enumerate admissible type allocations and compute the exact best probability before any model is trained. Separately, we can count nested feasibility on a common draw and benchmark prediction on actual held-out calls. The two outcomes can move in opposite directions. These analyses use the same recordings as the earlier validation audit.

## Limits to priority and generalization

- We have no basis for a claim of being the first to optimize grouped cross-validation, ensure label coverage, apply inclusion–exclusion, or audit recording dependence.
- Class balance uses attributed numbers of calls, while availability depends on distinct contributors. Equal feasibility can coexist with different model selections. On both UK tasks there is no local feasibility gain over any other admissible balanced three-fold design.
- The optimum is conditional on fixed fold sizes, binary labels, validation coverage and the stated animal resampling rule. Other objectives, unrestricted holdout sizes, correlated animals, farms and time blocks require separate evaluation.
- The [fully nested ceiling](ceiling.md) is an additional mathematical comparison. It changes both levels of validation. We have no new external data to test predictive transport or a biological mechanism.
