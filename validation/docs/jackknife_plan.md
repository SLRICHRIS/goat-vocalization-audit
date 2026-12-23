# Phase 39b · Decision record for full-pipeline deletion diagnostics

23 December 2026. Written before computing the new deletion fits. This is a retrospective internal analysis. The previous Phase 35 scores and the Phase 38 resampling comparison, including the concentration of failures in Przewalski’s horse and the influence of UK goat 99030, were known when choosing the two panels. The archive does not provide an independent target population.

## Design

Hold the first archived outer layout fixed (rep 0, seed 190037) and retain its original candidate menu, cutoffs, fit weights and tree seeds. Study the ten UK goats recorded in both food frustration and short isolation, and the fifteen Przewalski’s horses in the valence task. No added animals, labels, calls or imputed data. Enumerate every possible omission of one or two distinct animals. Treat each subset of a given size as equally likely. Use every surviving animal once. Compute one full-panel control per task. The resulting 177 panels include 175 deletions.

On every panel run both validation-assignment modes of Phase 38. In one mode preserve the original validation membership. In the other rebuild it using active development animals only. Outer assignments are fixed in both modes. Empty outer tests are skipped. Rerun all nine rules for a common sensitivity record, including fixed logistic regression. The main outcomes are Optimized, GroupKFold, Optimized minus GroupKFold, and Fixed logistic. Candidate or cutoff selection is always performed inside active development sets. Failure of any required fit makes a rule unavailable for that panel. A paired difference needs both rules on that panel.

## Targets

The primary scalar is animal-weighted summed binary Brier loss, with animal-weighted macro F1 as a sensitivity measure. The known target for each rule is the original full-panel out-of-fold statistic on layout 0. The product of interest is the difference between the refitted estimate on a smaller panel and that finite target. It is a design-specific stability measure, affected by changing training size and model selection. It does not estimate performance on a new farm.

For each deletion size and each method, report the total feasible fraction, conditional mean error, root mean square error and maximum absolute error. Decompose error on every feasible subset into (i) the effect of removing subjects from the evaluation while holding all archived predictions fixed and (ii) the additional change from running the training procedure again. Report the frozen statistic on all subsets even if fresh fitting fails. Under equal weighting the average ungated frozen Brier error must be zero. The corresponding F1 check need not vanish because F1 is nonlinear. The mean signed differences for loss and F1 have opposite preferred directions. No superiority test treats overlapping subsets as independent.

## Interval diagnostic

For each feasible one-deletion panel with m = N − 1 animals, use its m child fits omitting one further animal each. Issue an interval only if every child fit is available. Center the interval at the parent estimate. Use the ordinary delete-one jackknife variance of the child statistics multiplied by the finite-population factor 1 − m/N, and the two-sided 97.5th percentile of Student’s t with m − 1 degrees of freedom. Include the ordinary uncorrected jackknife as a sensitivity check. Report a parallel interval using fixed predictions, both ungated and restricted to the same complete child sets. No clipping. A zero-width interval is counted and endpoints are inclusive with a 10⁻¹² tolerance.

Report the number issued, the number containing the finite target among those issued, the fraction of all possible parent panels issuing a covering interval, and mean width. Coverage conditional on issuance is undefined when no intervals are issued. These are exact frequencies over 10 or 15 overlapping panels for a specified interval rule. Nominal 95% labels are tuning levels only. The finite-population multiplier is exact for design variance estimation of an ordinary fixed-value sample mean. There is no such guarantee for reselected classifiers or macro F1. The parent estimates and intervals must use no full-panel scores, except for the separate frozen-prediction controls and the final containment comparison.

## Reproduction checks

Compare every full-panel score with the archived Phase 35 control. Recalculate scores from held-out animal-level totals, verify animal IDs, label counts, multiplicities and outer membership, recompute the frozen Brier variance by the sample-variance identity, compare the full refit and frozen effect decomposition and the paired differences, and repeat selected deletions with public scikit-learn estimators. Retain failures and their first recorded reason. No significance thresholds will be chosen after examining the results.
