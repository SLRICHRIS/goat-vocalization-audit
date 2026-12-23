# Phase 38 · What survives full retraining?

[Decision record](phase38_plan.md) · [Final findings and figures](../README.md) · [Full refit code](../src/refit38.py) · [Scores and denominators](../tables/38_contrasts.csv) · [Independent checks](../tests/check38.py)

## What is estimated

We asked whether optimizing the grouped validation assignment in [Phase 35](../../partitions/docs/phase35.md) improved prediction after fitting the entire pipeline again. The primary contrast is optimized minus GroupKFold in animal-weighted macro F1. Each species has equal weight. The separate UK tasks compare isolation with food frustration. They reuse animals in the goat valence task. They are never included in the seven-species mean.

We used 2,592 screened recordings from 167 animals for seven valence tasks. The UK panels have 232 calls from ten paired goats and 69 from the nine remaining goats when animal 99030 is removed. We retained the original measurements, class assignments, 14 features and four-candidate menu. No acoustic values or labels were generated. The study is retrospective, and the investigators had access to the previous findings.

For each species and each of 256 scheduled draws, sample as many animals as were recorded with replacement. Keep all calls of an animal together. Its multiplicity enters as a weight. We reused the [Phase 31 species samples](../../refits/tables/31_weights.csv.gz) and [Phase 32 ten-goat samples](../../refits/tables/32_draw_support.csv). The nine-goat design redraws nine times on its own panel. Its outcomes differ from those of ten draws conditioned on the absence of 99030.

The animal draw with index j uses archived outer assignment j modulo 3. This gives 86, 85 and 85 draws across the three layouts, with four animal-held-out outer tests per assignment. All methods see the same outer test animals within each task and draw. This includes both animal-composition and layout variability. The resulting distribution is distinct from the uncertainty of an estimate averaged over three layouts. In addition, we recomputed the unresampled panel under all three layouts. It reproduces the observed Phase 35 choices and scores. The unresampled records have draw −1 and are excluded from all resampling denominators.

## Two ways of handling the validation folds

1. **Rebuild** is primary. For each active outer development panel, rebuild the inner validation design. Each distinct ID counts once for incidence and fold width. Its call counts include the number of copies drawn for record balancing. The optimizer re-enumerates feasible class-incidence allocations for the active panel, reusing exact solutions for identical type totals. It maximizes future local feasibility under uniform resampling of those active IDs, then worst absence, then uses within-type exchanges to reduce imbalance. Its exact objective does not maximize prediction or full nested feasibility.
2. **Preserve** keeps the prior full-panel inner assignment and drops inactive IDs. An empty validation fold needs no fit. All remaining complementary training sets must have both classes. This permits a single-label validation fold. A fresh assignment that requires both labels in all three validation folds can therefore fail even when the archived design works.

Both routes refit all required models. Duplicate copies of an animal cannot leak into its own test fold. GroupKFold and StratifiedGroupKFold use the actual multiplicities to determine their call loads. The constrained rules require both labels in each of three original validation folds with counts of distinct animals differing by at most one. These rules are Optimized, Types, Balance, Shuffled and Repeated. Repeated requires five complete partitions on one sample. The unconstrained comparators impose different requirements. An inner leave-one-out procedure needs at least two distinct contributors per label in each active development panel. Fixed logistic needs only one and skips inner selection. All training-class requirements are checked directly, including when scikit-learn warns that a rare class has fewer members than folds.

## Full training and scoring

Within each fit we calculate class-balanced weights using observed multiplicities, standardize the features, rank features by standardized between-class separation, and fit two logistic regressions, a random forest and an extremely randomized tree ensemble. The two reduced candidates keep the seven leading features. The forests use 16 trees each and no internal bootstrap. Tree leaf size counts distinct rows, while fitted class weights reflect resampled multiplicities. A common deterministic tree seed avoids variation due solely to fold numbering. The [estimator definitions](../../audit/src/selection.py) and [accelerated implementation](../../refits/src/engines.py) are unchanged.

Within each candidate we search cutoffs 0.50, 0.35 and 0.65 in that order. A tie at the cutoff predicts the first class. Score the pooled inner predictions using equal total weight per drawn animal copy. Choose the highest macro F1, then lower summed Brier loss, then earlier index. Repeated averages validation scores before selecting. Fit the candidates on the complete active development set for final evaluation. Identical training and validation sets within one outer test share a fit. All other training sets are fit separately. Successful scores pool the four outer tests, skipping empty ones.

For ID i with multiplicity $m_i$ and $c_i$ calls, the per-call weight is $m_i/c_i$ for animal weighting and $m_i$ for call weighting. The weighted confusion counts define

$$
F_{macro}=\frac{TN}{2TN+FP+FN}+\frac{TP}{2TP+FP+FN}.
$$

Summed binary Brier loss averages $2(p-y)^2$ over the same weights. Smaller Brier is better. A single-class scoring sample fails. The first missing class, infeasible construction or inadequate inner layout stops that method for that task. Failures have no imputed score. The serialized choices for a failed task can contain earlier completed outer folds. Those choices never enter the reported change fractions.

## Denominators and uncertainty

For each comparator and mode we retain all four paired feasibility outcomes. A seven-species score requires successful fits for all seven tasks. One species cannot be dropped opportunistically. Paired comparisons require both methods on the same draw. Common-set summaries require every method on the same draw. Different successful subsets represent different compositions of animals. Pairwise deltas should not be ranked against each other as though they used a common sample.

On each matched sample we recompute the scores obtained by simply reweighting the archived [Phase 35 predictions](../../partitions/tables/35_predictions.csv.gz). These use the same selected outer layout, animals and multiplicities as the full refits. The archived hard decisions resolve any numerical tie in exported probabilities. The fixed logistic comparator is still trained again in the refit arm. Its name refers to its preselected model and cutoff.

We report medians and central 95% empirical ranges for at least 100 matched draws, with minima and maxima also available. Where fewer than 100 survive, the central limits are deliberately blank. The 100-draw threshold is an analysis choice, not a guarantee of precise tail estimation. No range is a calibrated population confidence interval. The number of usable draws describes repeated analyses of observed subjects. It adds no independent animals. No test treats folds as replicates, and no significance or simultaneous coverage claims are made.

## Additional exact check after observing partial failures

Early refits suggested that **constructing** a new valid design and **retaining** an old one answer different questions. We therefore added a finite count after the study plan. [Code](../src/bounds38.py) · [Fractions](../tables/38_exact.csv)

For binary labels an equally sized, up to rounding, mixed-label three-fold validation design exists if and only if each label has at least three distinct contributing animals. Necessity follows by counting validation folds. To prove sufficiency, if at least three animals supply both labels, put one in each fold. If d < 3 do so, use them for d folds. The remaining 3 − d folds each receive one contributor of each single-label type. The required starting sizes are either one or two, so their capacities fit the balanced widths after ordering. Assign all remaining animals to the open slots. This proof concerns two labels.

For an outer assignment and active subset, let $a_h$ count active carriers of one class in fold h. The minimum remaining after any one outer holdout is $\sum_h a_h - \max_h a_h$. An empty test cannot reduce this quantity. Apply this formula to both labels. The smaller remaining count must be at least 1 for fixed logistic, 2 for inner leave-one-out and 3 for rebuilding the constrained designs. GroupKFold and its stratified variant use their own rules and have no fresh-layout probability claimed here.

The counting algorithm processes the four outer folds sequentially. Within each, enumerate how many negative-only, positive-only and dual-label IDs are active, weighting by the three binomial coefficients. Keep the number of selected IDs and the total and minimum remaining count for each class, capped at three. If the previous total was t and previous minimum was b, adding x carriers gives a new minimum of $\min(t,b+x)$. Each active subset of size u represents

$$
\sum_{j=0}^{u}(-1)^{u-j}{u\choose j}j^n
$$

ordered length-n draws onto those IDs. Each size has exactly $\binom{n}{u}$ subsets. All weights sum to $n^n$. Direct subset enumeration checks the small tasks. The two-carrier count must equal the archived leave-one-out probability for all 27 task-layout combinations. For a fixed layout we multiply the seven species probabilities because animal streams are independent. Only then do we average using the scheduled 86/85/85 layout weights.

The check predicts **72.9856%** feasibility when all seven tasks need a fresh constrained design, versus **87.9822%** for preserving the optimized assignments. These are exact under the specified empirical sampling rule. For randomized searches they describe existence of a valid layout, ignoring search exhaustion. We check all observed statuses directly against the criterion. The three-carrier condition is shared by all five constrained methods. It cannot distinguish their predictive performance.

## Files

| Table | What it contains |
|---|---|
| [Weights](../tables/38_weights.csv.gz) | ID multiplicities including zeros, original panel and scheduled layouts |
| [Work](../tables/38_work.csv.gz) | Active outer fits and unique calls to the four-candidate fitting routine |
| [Fit records](../tables/38_fits.csv.gz) | Every task and method, first failure reason and outer index, choices and scores |
| [Held-out summaries](../tables/38_held.csv.gz) | Per-animal confusion counts and loss before multiplying by draw weights |
| [Fixed predictions](../tables/38_frozen.csv.gz) | Phase 35 decision scores reweighted on each sample |
| [Outcomes](../tables/38_outcomes.csv) | Complete draws, pairwise eligibility and all-rule counts |
| [Failures](../tables/38_reasons.csv) | Status counts for each individual task, including successes |
| [Paired draws](../tables/38_paired.csv.gz) | Aggregate full and fixed scores, draw by draw |
| [Paired comparisons](../tables/38_contrasts.csv) | Observed scores, matched differences, sign counts and empirical ranges |
| [Common draws](../tables/38_common.csv) | All-rule intersection for each task, mode and metric |
| [Mode comparisons](../tables/38_modes.csv) | Rebuild minus preserve F1 for the same rule on matching draws |
| [Selections](../tables/38_selection.csv) | Changes in candidate or cutoff relative to the original layout |
| [Exact feasibility](../tables/38_exact.csv) | Per-layout probabilities and exact weighted support for eligible rules |

In the contrast table, positive and negative count arithmetic differences beyond ±10⁻¹². For loss, negative differences favor the optimizer. Internal indices are zero-based. The unresampled panel uses draw −1. Class names, layouts, labels and candidate order follow the [Phase 35 definitions](../../partitions/docs/phase35.md). See the [overview](../README.md) for reproduction commands.
