# Holding neighbouring Italian filename numbers together

[Phase 14](metadata.md) · [Block construction](../src/blocks.py) · [Alignment sensitivity](../src/alignment.py) · [Fold map](../tables/blocks_folds.csv) · [Predictions](../tables/blocks_predictions.csv.gz)

## Question

An Italian context can be read from the order of the filename numbers. Could this ordering also be associated with the difficulty of an **audio-only** prediction? We evaluated eight-way context classification. The classifiers receive the published 14 acoustic features. They have no access to paths, filenames, sample indices, fold assignments, animal IDs or archive fields.

## Construction

1. Start with all 4,147 original Italian files. Omit the five files from the one linked group spanning two contexts. There are 4,142 remaining recordings in 848 linked source groups. Extract the numeric token from the basename. Keeping identical numeric values together yields 846 units. Every remaining linked group belongs to one unit and each unit has one context.
2. Within each context, sort by token and form five contiguous blocks. A unit belongs to the quintile of its midpoint in the cumulative file count. Keep all its recordings together. Each of five folds withholds one block per context. Fit logistic regression and the 120-tree random forest on the other four folds. Use the [earlier model settings](../../extension/src/bench.py) and seed 42. Pool all held-out predictions before computing macro F1.
3. Compare with 99 shuffles (seed 84176) of the block assignments. A unit may exchange its assignment only with units of the **same context, file count and linked-group count**. This preserves those counts in each fold exactly. Units without exchange partners remain fixed. On average 47.67% of files move. The median rank distance from a test file to the nearest training number changes from five to one. Rank uses the 846 distinct numbers across all contexts.
4. Use the lower tail of the shuffled scores as a conditional reference. The p value is one plus the number of shuffled scores no higher than the blocked score, divided by 100. Bonferroni adjustment covers two model families. The reference assumes that assignment is exchangeable within the matching cells under the null. Archive order was observed rather than randomized. This exploratory analysis followed discovery of the filename pattern. The reference is conditional on this design, and cannot establish a randomized causal effect.

![Audio-only scores under matched block assignment](../figures/10_numeric_blocks.png)

| Audio model | Consecutive | Shuffled mean | Shuffled central 95% | Loss in points | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 37.61% | 41.65% | 40.69–42.34% | 4.03 | 0.020 |
| Random forest | 44.70% | 53.48% | 52.43–54.58% | 8.79 | 0.020 |

The shuffled ranges are empirical score quantiles across assignments on the same calls. They describe split sensitivity. Both blocked scores were lower than all 99 matched shuffles, the smallest attainable one-sided reference probability with this many shuffles. Differences are computed before rounding. [All scores](../tables/blocks_scores.csv) and [summary](../tables/blocks_summary.csv).

## Does the fold alignment matter?

The first arrangement tests the lowest ranked block of every context together, then the second block, and so on. For 20 additional comparisons, randomly permute the five fold labels separately by context. Apply the same relabelling to each corresponding comparison shuffle, using shuffles 1 through 20. This changes which contexts’ blocks occur together while retaining exact class and size matching. No estimates in this sensitivity analysis are treated as independent replications.

The deficit persisted for both models in every alternative arrangement. The forest lost 6.55–9.53 points (mean 8.23). Logistic regression lost 3.37–5.57 (mean 4.31). [Paired scores](../tables/alignment_scores.csv) · [Assignments](../tables/alignment_folds.csv.gz) · [Predictions](../tables/alignment_predictions.csv.gz)

![Class recall and sensitivity to fold alignment](../figures/24_block_sensitivity.png)

Under the original alignment, the largest forest recall differences were for mother–kid separation (15.98 points), parturition (14.46) and heat (13.49). For social isolation, forest recall was 36/146 or 24.66% under blocking versus a shuffled mean of 24.72%. Logistic recall was 39.73% versus 39.89%. These are descriptive [context-specific recall values](../tables/alignment_context.csv). A small difference between two low recalls cannot establish robustness. The ordering tells us neither whether two files are neighbours in time nor whether they come from the same animal, microphone, farm or event. The acoustic association could have several causes. Independent provenance would be needed to distinguish them.

## Reproduce

Run `python followup/src/blocks.py` followed by `python followup/src/alignment.py` from the repository root. The first uses three worker processes and the second uses four. In the original prediction matrix, suffix 0 denotes the consecutive assignment, followed by shuffles 1–99. In the alignment matrices, each trial has arm 0 for consecutive and arm 1 for shuffled. All row indices map to [the Italian calls](../../results/IT_calls.csv), starting at zero. Class codes use alphabetical context order.
