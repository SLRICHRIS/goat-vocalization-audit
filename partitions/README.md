# When does validation depend on one animal?

[10-page report](Goat_Vocalization_Phases_33_35.pdf) · [14 figures with vector PDFs](figures/README.md) · [23 data tables](tables/) · [Code](src/) · [Prior work](docs/prior_work.md) · [Independent checks](tests/)

**A validation rule can make it easier to train every required model without improving the predictions.** Across seven species the optimized three-fold design raised average nested feasibility by 1.10 percentage points versus GroupKFold. The observed macro F1 difference was +0.25 points. The central 95% of paired differences ranged from −1.65 to +1.94 points when reweighting animals with the fitted predictions held fixed.

These are retrospective analyses of existing recordings. We created no synthetic animals, calls, labels or feature vectors. All reported assignment frequencies and resampling probabilities condition on the observed data. A layout assigns calls or animals to validation folds. Feasibility means every required training set retains both classes. This criterion does not guarantee an accurate model or a valid population confidence interval.

## Phase 33 · UK isolation and food frustration

Goat 99030 supplied 146 of 166 isolation calls. All three original validation layouts made it impossible to compare file-based and animal-based selection on **any** resample without this goat. We calculated the exact frequency of this failure over the original assignment rule and checked it on 4,096 new layouts. We preserved the original ten-goat folds when examining absent animals.

| What works without goat 99030? | Exact share of layouts | New layouts |
|---|---:|---:|
| No nonempty subset permits both procedures | 48.1870% | 1,934 |
| Some smaller subset works, all nine together fail | 26.8243% | 1,126 |
| All nine work together | 24.9887% | 1,036 |

A smaller subset can work because empty outer tests are skipped. Across assignments, the chance that ten draws conditional on the goat’s absence allow both procedures is 13.04%. Requiring only the grouped procedure raises this to 97.11%. With all nine other goats present together the grouped procedure works on every layout. These different probabilities answer different questions.

[Decision record](docs/phase33_plan.md) · [Exact derivation and checks](docs/phase33.md) · [Exact fractions](tables/33_exact.csv) · [Assignment summaries](tables/33_summary.csv)

## Phase 34 · Seven species

All three earlier layouts for each species tolerated removing any one animal. Among 512 new layouts per species, a single deletion blocked the comparison in 17 Przewalski’s horse layouts and one goat valence layout. Seven of those 17 horse layouts were impossible on **every** resample missing a particular ID. The seven cases involved three different horses. The six other species yielded zero complete dependencies in their 512 layouts each. Zero observed cases cannot establish that such layouts are impossible.

In one horse layout each procedure could run on some samples without the animal, yet no sample worked for both. Direct enumeration confirmed all 18 flagged cases. A separate count-based bound rules out single-deletion failures for 130 of the 167 animals under every admissible original assignment.

[Decision record](docs/phase34_plan.md) · [Derivation and species findings](docs/phase34.md) · [Species](tables/34_species.csv) · [Animal-level results](tables/34_animals.csv)

## Phase 35 · Which validation rule should we use?

All eight selection rules hold out entire animals. The fixed logistic model provides a prediction-only reference. Inner feasibility concerns one development set. Nested feasibility requires all applicable training sets across four outer folds to retain both classes on the same animal sample. The percentages below average the three original outer layouts within each species and weight the seven species equally.

| Selection rule | Inner feasibility | Nested feasibility | Held-out macro F1 | Summed Brier loss |
|---|---:|---:|---:|---:|
| Optimized | 99.65% | 98.24% | 60.29% | 0.4376 |
| Optimal types before balancing calls | 99.65% | 98.23% | 61.16% | 0.4448 |
| Balance only | 99.35% | 97.14% | 61.68% | 0.4337 |
| One shuffled partition | 99.44% | 97.41% | 61.06% | 0.4419 |
| GroupKFold | 99.37% | 97.15% | 60.04% | 0.4375 |
| StratifiedGroupKFold | 99.10% | 96.58% | 61.63% | 0.4354 |
| Five grouped repeats required together | 97.88% | 92.08% | 61.57% | 0.4351 |
| Inner leave-one-animal-out | 99.93% | 99.50% | 60.62% | 0.4358 |
| Fixed logistic | — | — | 61.93% | 0.4334 |

The optimizer considers three inner folds with animal counts differing by at most one and both labels in every original validation fold. It maximizes exact local feasibility. Balancing the number of calls within the resulting animal types is heuristic. Other rules can have different constraints and fit budgets. Leave-one-out used 17.9 inner fits per candidate on average, compared with three for the optimized design. In both UK panels every animal contributed both labels, so every admissible balanced three-fold design tied for local feasibility.

![Changes in feasibility and held-out classification by species](figures/13_feasibility_and_f1.png)

**Sensitivity to one species matters.** Compared with the balance-only rule, Przewalski’s horse accounted for 81.0% of the summed nested feasibility gain. Removing that species leaves a mean advantage of 0.24 points. Against GroupKFold, feasibility in that species went from 85.00% to 90.46%, while observed macro F1 went from 53.46% to 48.46%.

[Decision record](docs/phase35_plan.md) · [Methods, scores, ranges and table dictionary](docs/phase35.md) · [Additional feasibility bound](docs/ceiling.md) · [Structural comparison](tables/35_benchmark.csv) · [Performance and paired ranges](tables/35_performance.csv)

## Reproduce and audit

From the repository root, use Python 3.12.16 and the pinned dependencies. The first check validates the input and release hashes, repeats the UK calculations, checks the seven-species exports, recomputes scores and verifies the report.

```sh
python -m pip install -r partitions/requirements.txt
python partitions/run.py
```

Rebuild in a fresh checkout. These commands write the tables, figures and report in place. Select either the accelerated route or the standard estimator implementation.

```sh
python partitions/run.py --refit --jobs 4
python partitions/run.py --refit --reference --jobs 4
```

After a local rebuild, `python partitions/run.py --rebuilt` repeats the numerical tests without requiring byte-identical release files. The seven core Phase 35 tables matched byte for byte between the two implementations in this environment. The checks use integer counts, explicit enumeration on small tasks, and score reconstruction from every held-out record. Treat large CSV numerators and denominators as strings before converting to arbitrary-precision integers.

To allocate a separate development set, run `python partitions/src/assignment.py --manifest calls.csv --out folds.csv`. Supply one record per call with unique file identifier `file`, animal identifier `unit` and either of two observed values in `label`. The output path must be new. Keep outer test animals entirely outside this step.

## Sources and unresolved questions

The seven valence tasks use the [screened measurements](../extension/tables/species_features.csv) from [OpenFARM](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851), prepared from the [Lefèvre, Sypherd and Briefer data](https://doi.org/10.5281/zenodo.14636641) and described in [iScience](https://doi.org/10.1016/j.isci.2025.111834). The [UK measurements](../results/UK_calls.csv) follow the [earlier screening](../audit/docs/selection.md) and [goat recording protocol](https://doi.org/10.1016/j.anbehav.2014.11.002). This work adds allocations and statistics to the archived measurements. See [project attribution and licensing](../README.md) and [prior full retraining](../refits/README.md).

The UK ten-goat panel (232 calls) and its reduced subset (69 calls) overlap each other and the goat valence task. They are reported separately. We excluded Italy’s [VOCAPRA](https://doi.org/10.5281/zenodo.7530401) from these animal-level tests because it lacks verified caller IDs. The 2,048 paired reweightings per task retain fixed predictions. They do not measure training variation, constitute new herds or support formal discovery claims across the many comparisons.

Verified background-only labels and an independent third archive with comparable contexts and animal IDs remain outstanding. Neither is inferred from filenames, low energy or unsupervised clusters.
