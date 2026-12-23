# Result tables

Numerical precision is retained for reproduction. Reporting many decimals does not imply precise population estimates. Use an integer-aware reader or strings for exact counts larger than 2⁵³. Blank ratios have no valid denominator or do not apply.

## Phase 39a · Enumeration

- [Animal scores](39a_units.csv) give one row per animal and layout. A negative delta favors Optimized. A strict win excludes ties.
- [Layouts](39a_layouts.csv) retain each finite target, numerator, denominator, signed error, interval width and correction. The loss contrast is `delta`. The fixed logistic control is `control`.
- [Pooled counts and errors](39a_summary.csv) combine the three layouts with equal weight before eligibility, and weight conditional results by the number eligible. The main size has `primary=1`. The primary filter is `preserve_both`. The `joint` field gives hits over all attempts. The `conditional` field gives hits over issued intervals.
- [Inclusion](39a_inclusion.csv) shows eligibility-conditioned inclusion probabilities for each animal. The `ht_issued` field in the summary counts cases where all animals have positive probability and the Horvitz–Thompson correction exists.
- [Reconciliation](39a_audit.csv) uses with-replacement weights only to check the counting method against Phases 35 and 38.

## Phase 39b · Recovered numerical excerpts

- [Paired gaps](39b_gap_excerpt.csv) include every primary deletion size, task and fold mode. [Individual rules](39b_rules_excerpt.csv) supply a second arithmetic check.
- [UK single omissions](39b_uk_excerpt.csv) give the animal left out, the difference with predictions held fixed, and both refitted differences.
- [Coverage](39b_coverage_excerpt.csv) gives containment counts and mean widths for the paired comparison.
- These are rounded console extracts. See [recovery status and the seven rerun output definitions](../docs/jackknife.md).

## Phase 41 · Exact assignment comparison

- [Counts](41s_counts.csv) are the observed binary-class totals per anonymized group. [Strata](41s_strata.csv) give each repeated count signature and fold widths.
- [Summary](41s_summary.csv) weights each layout by its multiplicity. [Exact counts](41s_exact.csv) retain the underlying integers. [Frontier](41s_frontier.csv) identifies allocations for which one design aim cannot be improved without sacrificing the other.
- [Definitions](../docs/external.md) describe data sources, assumptions and verification.

## Phase 41 · Nested prediction

- [Outer tests](41p_folds.csv) include training and test group counts, attempts needed for qualifying assignments, losses at each C, selected C and test outcomes. An empty C denotes the prevalence reference.
- [Layouts](41p_layouts.csv) calculate macro F1 after combining all held-out groups. [Means](41p_summary.csv) average over the complete layouts of each panel.
- [Paired differences](41p_paired.csv) subtract the named comparator from OptimizedExact within each layout. Wins refer to lower Brier loss. One macro F1 unit equals 100 percentage points. Fixed references do not undergo inner tuning.
