# Phase 33 · Decision record

This retrospective study uses the ten recorded UK goats with both isolation and frustration calls. The failure of the first A27 partition when goat 99030 is absent was known. This decision record precedes the new UK partition calculations. The seed range below was chosen without examining its outcomes. No classifier is fitted and no measurements or labels are generated.

## Primary question

How often does a fresh A19 partition make the **paired** whole-goat and file selection comparison structurally impossible on **every** ten-ID resample omitting goat 99030? The sampling law is ideal uniform A19 randomization of four outer groups of sizes 3, 3, 2 and 2 and three nearly equal inner groups in each development set. Apply independent within-label permutations of inner fold indices for file selection. Retain the original design’s rule that empty outer tests are skipped. An inner procedure must have at least two active folds and both classes in every required training set. Animals and their calls are observed and fixed throughout.

## Analysis

- Derive the partition probability by averaging over all distinct outer groupings, the possible inner grouped allocations and the conditional within-label file allocation law. A feasible active set stays feasible if we add IDs in already active outer groups. For zero support it therefore suffices to consider all unions of active outer groups after removing 99030. Compute the probability that no feasible union remains under the independent inner assignments. Use finite sums with numerical checks and state the arithmetic precision.
- Check against 4,096 independent seeded A19 assignments, seeds 330000 through 334095. Keep every attempt. Independently tabulate the 1,023 nonempty active-ID subsets and weight them by counts of ordered ten-ID sequences. Verify the agreed A27 first-partition results separately. Report the 95% Wilson interval for zero support across assignments and the Monte Carlo standard error of each estimated design mean. Neither measures sampling error across goats or farms.
- Separately calculate mean probability of evaluation when the caller is absent from ten draws, when all nine other goats are present, when the caller is removed from a ten-goat resample, when the caller is present, and without conditioning. Include a paired control retaining only the original whole-goat selector. Report scientific implications as conditional on this assignment scheme. Do not select individual assignments based on predictive performance or treat the number of assignments as biological sample size.

No independent farm, externally confirmed caller labels for Italy or background-only annotations enter this calculation.
