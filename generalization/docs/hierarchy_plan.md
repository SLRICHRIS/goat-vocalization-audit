# Phase 40 · Hierarchical feasibility decision record

23 December 2026. Retrospective mathematical analysis. The Phase 35 layouts, scores and single-layout probabilities were available before this work. This record fixes the new calculations before computing their outcomes. It is not an external registration.

## Data and endpoints

Use the 2,592 kept OpenFARM calls from the seven valence panels with species-specific animal IDs. Do not add the two overlapping UK subsets. The class labels are the recorded negative and positive protocol labels. Keep all calls from any sampled animal and all copies of an animal in its recorded group. Empty tests are skipped. Every required training set must contain both classes. Test classes are pooled where needed. We count eligibility only. No acoustic prediction, confidence coverage test, fresh observations or synthetic labels enter this analysis.

Use a fixed panel of seven species, each sampled once, as the benchmark. Compare it with seven independent uniform species draws with replacement. At every occurrence of species s sample as many IDs as its original number of animals, uniformly with replacement. If a species appears repeatedly, combine all its selections and keep its animal and species IDs intact across all folds. Never place extra copies in another fold. Also consider a sensitivity law under which repeated species occurrences reuse the same ID sample. These are finite-design stress tests. Species exchangeability as a population model is not assumed.

## A. Separate models for distinct species

Use the eight archived Phase 35 animal-level validation rules, four common outer tests and three outer layouts per species. Include fixed logistic regression as an outer-only, untuned reference. First compare the equal-species mean of individual-layout probabilities with the probability that **every represented species and all three layouts** can run on the same ID draw. Report each rule and the intersection of each comparator with Optimized. Conditional on all requested fits passing, measure whether some species become less likely to be represented. Check all archived single-layout numerators and verify selected small panels by explicit enumeration.

## B. One pooled model with species held out

Hold out one whole species per outer test. For each outer test assign the other six species to three inner pairs. Keep assignments fixed through both levels of sampling. Each original species contributes both labels. With paired inner validation a label needs at least three active carrier species. If it has exactly three, none of the outer-species and inner-pair triples may remove those three carriers together.

Our planned coordination strategy uses seven triples covering each species pair once. In every outer test pair the other six species according to the three triples containing that test species. Use the lexicographically first such system in archived species order, fixed without inspecting outcomes. Compare with the expected probability across all independent uniform pairings, pairing to minimize class-count imbalance separately within each development set and leaving one species out at both levels. Report the whole collection of seven-triple designs and its exact maximum as a retrospective structural diagnostic. Do not interpret that maximum as a valid held-out choice of a predictive model.

Certify optimality within the family of three paired inner folds if possible. A layout excluding eight or more distinct triples must fail whenever there are at most two represented species or exactly three and they equal one of these triples. If the best seven-triple layout exceeds that bound, evaluating every seven-triple layout suffices. Check the eligibility rule by direct fold tests and the probabilities by independent counting. Separate the effects of missing species and missing labels among sampled animals.

## Interpretation

Keep the two targets separate. A within-species test can run with just one species represented. Pooled transfer to a held-out species cannot. Include failures in all denominators. Neither probability demonstrates prediction quality, transport to new herds or empirical coverage of intervals. Use exact integer or rational calculations and no Monte Carlo approximation.
