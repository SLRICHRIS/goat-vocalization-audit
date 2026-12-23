# Phase 39a · How often does a nominal 95% interval work here?

[Methods and assumptions](finite_plan.md) · [Reproduction code](../src/finite.mjs) · [Full results](../tables/39a_summary.csv) · [Layout results](../tables/39a_layouts.csv)

The UK panel of ten paired goats produced 96.7% coverage at its main subset size. The nine-goat analysis produced 88.9%. The difference cannot be attributed to a single goat alone. Excluding 99030 also changes the number of animals sampled, the fitted models and the outer assignments.

## The target can change before taking a subset

The signed quantity is optimized loss minus GroupKFold loss. A negative value means the optimized design has lower loss. The known target in each layout is the average of all held-out animal differences in that layout.

| Panel | Animals | Retained | Layout 0 | Layout 1 | Layout 2 |
|---|---:|---:|---:|---:|---:|
| UK paired | 10 | 7 | −0.09794 | −0.12342 | −0.04546 |
| UK excluding 99030 | 9 | 6 | −0.00143 | +0.01110 | +0.00059 |
| Przewalski’s horse | 15 | 10 | +0.05313 | −0.13632 | +0.02566 |

![Animal-weighted Brier difference by outer layout](../figures/39a_targets.svg)

The paired UK panel favors optimization in each observed layout. The other two panels change direction. UK paired uses 232 recorded calls, including 146 of 166 isolation calls from 99030. UK nine uses 69 calls. The separate horse panel addresses valence. The [unit-level data](../tables/39a_units.csv) include ID, call counts, outer fold, rule losses and within-animal differences.

## A conditional percentage can hide unavailable intervals

Each sampled set is a subset of distinct recorded animals. The primary subset size rounds up two thirds of the panel. Every subset is crossed with all three layouts. The comparison below first uses every subset. It then requires both original inner designs to retain both training labels wherever needed.

| Panel | No filter, hits / total | Filtered, issued / total | Hits / issued | Hits / all attempts |
|---|---:|---:|---:|---:|
| UK paired | 348/360 (96.67%) | 359/360 | 347/359 (96.66%) | 96.39% |
| UK excluding 99030 | 224/252 (88.89%) | 250/252 | 222/250 (88.80%) | 88.10% |
| Przewalski’s horse | 8,114/9,009 (90.07%) | 8,075/9,009 | 7,275/8,075 (90.09%) | 80.75% |

![Unfiltered, conditional and joint coverage](../figures/39a_coverage.svg)

In the horse panel, the two preserved procedures excluded 934 of 9,009 cases. The coverage rate among the survivors stayed close to 90%. However, the chance of both getting an interval and containing the true finite target was only 80.75%. Requiring a new mixed three-fold design gave 7,255 hits among 8,016 eligible cases, or 80.53% of all attempts. These exact counts come from just 15 distinct animals.

## Small subsets and bias

![Interval coverage over every subset size](../figures/39a_size.svg)

We evaluated **102,234** distinct panel, layout and subset combinations from size three to one below the full panel. This counts each once before testing multiple gates and outcomes. At size three both saved designs worked on 44 of 360 paired UK cases, 37 of 252 UK nine cases and 2 of 1,365 horse cases. A conditional rate of one hit in two horse cases is especially uninformative on its own.

| Main size with both gates | Bias | RMSE | Inclusion-weighted RMSE |
|---|---:|---:|---:|
| UK paired | +0.000117 | 0.033387 | 0.033430 |
| UK excluding 99030 | +0.000026 | 0.014603 | 0.014617 |
| Przewalski’s horse | +0.000360 | 0.049959 | 0.049938 |

The unfiltered fixed-score mean is unbiased by construction. Requiring joint feasibility introduces small bias at these sizes. The inclusion-weighted correction removes mean bias where every animal can appear. RMSE moves in both directions. At size three in the horse panel some animals have zero inclusion probability, so the correction cannot be used. [Inclusion probabilities](../tables/39a_inclusion.csv) retain these failures.

## Controls and limits

With fixed logistic loss as the target, unfiltered interval coverage was 347/360, 240/252 and 8,561/9,009. An exact hypergeometric reference for a different target, the number of animals with lower optimized loss, covered in 359/360, 251/252 and 8,855/9,009. The latter check passed its 95% lower bound for every unfiltered layout and size. Neither result guarantees that the mean difference has 95% coverage.

[All 36 reconciliation checks](../tables/39a_audit.csv) passed for sample enumeration and prior feasibility calculations. The [separate numerical checks](../tests/results.mjs) recover the unfiltered mean squared error from the finite-population variance identity. Every probability refers to this specific sample design. An exact frequency for this panel gives no estimate of confidence interval coverage on a future farm. See [the retraining comparison](jackknife.md) for an additional source of instability.
