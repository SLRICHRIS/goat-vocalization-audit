# Result tables

Numerical precision is retained for reproduction. Reporting many decimals does not imply precise population estimates. Use an integer-aware reader or strings for exact counts larger than 2⁵³. Blank ratios have no valid denominator or do not apply.

## Phase 39a · Enumeration

- [Animal scores](39a_units.csv) give one row per animal and layout. A negative delta favors Optimized. A strict win excludes ties.
- [Layouts](39a_layouts.csv) retain each finite target, numerator, denominator, signed error, interval width and correction. The loss contrast is `delta`. The fixed logistic control is `control`.
- [Pooled counts and errors](39a_summary.csv) combine the three layouts with equal weight before eligibility, and weight conditional results by the number eligible. The main size has `primary=1`. The primary filter is `preserve_both`. The `joint` field gives hits over all attempts. The `conditional` field gives hits over issued intervals.
- [Inclusion](39a_inclusion.csv) shows eligibility-conditioned inclusion probabilities for each animal. The `ht_issued` field in the summary counts cases where all animals have positive probability and the Horvitz–Thompson correction exists.
- [Reconciliation](39a_audit.csv) uses with-replacement weights only to check the counting method against Phases 35 and 38.

## Phase 39b · Complete deletion experiment

| Data | Contents |
|---|---|
| [Work](39b_work.csv) | 177 subsets, omitted IDs and fit counts |
| [Fits](39b_fits.csv.gz) | 3,186 rule attempts including assignment mode and status |
| [Held-out animals](39b_held.csv.gz) | 36,887 animal-level score contributions |
| [Estimates](39b_estimates.csv.gz) | Full, frozen and refitted scores with error decomposition |
| [Bias](39b_bias.csv) | Signed error and root mean squared error by omission size |
| [Intervals](39b_intervals.csv) | Endpoints, child counts and target containment |
| [Coverage](39b_coverage.csv) | Issuance, coverage and width summaries |

### Earlier rounded excerpts

- [Paired gaps](39b_gap_excerpt.csv) include every primary deletion size, task and fold mode. [Individual rules](39b_rules_excerpt.csv) supply a second arithmetic check.
- [UK single omissions](39b_uk_excerpt.csv) give the animal left out, the difference with predictions held fixed, and both refitted differences.
- [Coverage](39b_coverage_excerpt.csv) gives containment counts and mean widths for the paired comparison.
- The [comparison script](../tests/check_deletions.py) checks the earlier excerpts against the new full tables. See [interpretation and methods](../docs/jackknife.md).

## Phase 41 · Exact assignment comparison

- [Counts](41s_counts.csv) are the observed binary-class totals per anonymized group. [Strata](41s_strata.csv) give each repeated count signature and fold widths.
- [Summary](41s_summary.csv) weights each layout by its multiplicity. [Exact counts](41s_exact.csv) retain the underlying integers. [Frontier](41s_frontier.csv) identifies allocations for which one design aim cannot be improved without sacrificing the other.
- [Definitions](../docs/external.md) describe data sources, assumptions and verification.

## Phase 41 · Nested prediction

- [Outer tests](41p_folds.csv) include training and test group counts, attempts needed for qualifying assignments, losses at each C, selected C and test outcomes. An empty C denotes the prevalence reference.
- [Layouts](41p_layouts.csv) calculate macro F1 after combining all held-out groups. [Means](41p_summary.csv) average over the complete layouts of each panel.
- [Paired differences](41p_paired.csv) subtract the named comparator from OptimizedExact within each layout. Wins refer to lower Brier loss. One macro F1 unit equals 100 percentage points. Fixed references do not undergo inner tuning.
