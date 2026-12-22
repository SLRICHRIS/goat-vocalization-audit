# Phase 17 · What survives when the model has never heard the test goat?

[Earlier caller study](../../extension/docs/callers.md) · [Source](../src/individual.py) · [Per-call predictions](../tables/individual_predictions.csv) · [Goat-level scores](../tables/individual_by_goat.csv) · [Summary](../tables/individual_summary.csv)

**The answer depends on which animals are available.** A model that gave each goat and each context equal training weight distinguished isolation from food frustration at **73.45% mean balanced accuracy** in ten goats. Excluding the goat with 163 of the 232 calls reduced this to **59.23%**. The full-sample exchange test gave evidence of alignment between the scores and the labels. The sensitivity analysis leaves generalisation to new animals uncertain.

## Which calls were compared?

The [UK measurements](../../results/UK_calls.csv) have 361 calls. Removing both members of each of two [near-contained pairs](../../results/UK_near_duplicates.csv) leaves 357 calls from 19 goats. Among the 264 isolation and frustration calls, 232 come from ten goats represented in both contexts. These ten supply 166 isolation calls and 66 frustration calls. Nine other goats lack one of the two target contexts. Their exclusion changes the population that this estimate describes.

The model uses the [same 14 acoustic measurements](../../extension/docs/methods.md) as the conventional benchmark. Each outer fold withholds one entire goat. In training, each observation receives inverse frequency weight within its goat and context, normalised to a mean weight of one. Standardisation and L2 logistic regression (C = 1) both use these weights. Animal IDs identify blocks and determine weights. Features contain no IDs or file paths. This differs from the earlier class-weighted analysis. Equal weighting gives a rare call substantial influence and cannot replace missing goats.

## Ordering, decisions and probability quality

AUC is the fraction of isolation–frustration pairs from the same held-out goat ordered correctly, giving ties half credit. Balanced accuracy averages the two context recalls at a fixed cutoff of 0.5. All metrics are computed within each goat, then averaged over goats. A goat contributes once even if it supplies thousands of possible pairs. Nine of ten goats have AUC above 0.5. Only three goats supply at least three calls in each context.

![Individual ranking and classification](../figures/11_goat_ranking.png)

[Vector figure 11](../figures/11_goat_ranking.pdf) · Counts in parentheses show why apparently perfect rankings can rely on very little evidence.

| Measure | Observed | Conditional 95% interval | Extreme assignments | Two-sided p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Within-goat AUC | 81.42% | 63.87 to 93.89% | 28 / 1,024 | 0.02734 | 0.08203 |
| Balanced accuracy | 73.45% | 62.75 to 84.36% | 6 / 1,024 | 0.00586 | 0.02344 |
| Gain per pair in bits | +0.243 | −0.570 to +0.732 | 796 / 1,024 | 0.77734 | 1.00000 |
| Gain per call in bits | −0.240 | −1.012 to +0.324 | 898 / 1,024 | 0.87695 | 1.00000 |

The gain over assigning a probability of one half equals one minus mean base-two log loss. For a pair known to contain one call of each kind, the probability of correct ordering is modelled by applying the logistic function to the isolation logit minus the frustration logit. A shared additive caller offset cancels. Single-call gain averages the two context-specific gains equally and uses each call’s own logit. Gains describe this model’s probability forecasts under these sampling rules. They do not measure conditional mutual information. Negative values indicate worse log loss than even odds.

All intervals resample the observed goats as whole units 10,000 times with fixed held-out predictions. The limits are the 2.5th and 97.5th percentiles. They omit model refitting uncertainty and may be unstable with so few goats. The exchange tests do refit. They answer a different question.

![Distribution of full-refit scores after exchanging context blocks](../figures/12_goat_exchange.png)

[Vector figure 12](../figures/12_goat_exchange.pdf) · [All assignments](../tables/individual_exchanges.csv) · [Test statistics](../tables/individual_tests.csv)

Each of ten bits indicates whether to exchange the two observed context blocks for that goat, in ascending ID order. All 1,024 patterns include the recorded assignment. Each pattern refits all ten outer logistic models. Exchanging a goat’s labels leaves cell sizes for each call and the training scaler unchanged. We therefore reuse those quantities. The two-sided test counts absolute deviations at least as large as observed from 0.5 for AUC and accuracy, or zero for gain. Gain under exchanged labels can be strongly negative because poorly calibrated models make costly mistakes. For these asymmetric distributions the absolute-deviation test treats large losses as extreme too. Its p value is unsuitable for interpreting the probability of improvement alone.

Holm correction covers the four outcomes shown together. These exact enumerations assume that each goat’s recorded context blocks can be exchanged under the null. Recording sequence, protocol, background or differing conditions may break that assumption. This is an exploratory analysis after inspecting the archive. Adjustment within the table leaves the wider project’s model and endpoint choices unaccounted for.

## Can prior calls anchor a decision threshold?

Eight of the ten goats have 81 food-anticipation calls between them and 221 target calls. We retrained the models on this subset for every arm. The held-out goat contributes no target calls to fitting or calibration. The reference arm assumes the recording system can separately supply anticipation calls from that goat. Actual availability before prediction has not been established.

The global calibration adds one offset to each target logit. The personal calibration subtracts the median anticipation logit for the same goat and adds its own fitted offset. Each offset minimises equally weighted goat–context log loss on the seven development goats using inner leave-one-goat-out predictions. The final model fits all seven before scoring the eighth. Offset fitting never uses the held-out goat’s target prevalence. The reference count ranges from one to 54 per goat. Within a goat, both rules preserve the ordering exactly.

![Personal reference calibration versus global offsets](../figures/13_goat_reference.png)

[Vector figure 13](../figures/13_goat_reference.pdf) · [Training identifiers and offsets](../tables/individual_folds.csv) · [Paired differences](../tables/individual_comparisons.csv)

Mean balanced accuracy was 79.63% with a global offset and 80.50% with the goat’s own reference. The change of **+0.87 percentage points** had a paired conditional interval of **−9.90 to +11.98 points** and a two-sided paired sign-exchange p of 0.875. Three goats improved. The gain in single-call log score was +0.224 bits, with an interval of −0.118 to +0.644 and p of 0.414. These results leave the value of personal calibration unresolved. Comparing the eight-goat score with the ten-goat score would confound the intervention with sample selection.

## Can an identity adversary hide the caller?

The encoder maps 14 features through two tanh layers with 16 and six units. Separate linear heads predict context and training identity. The ID head trains normally. A reversal layer multiplies its gradient to the encoder by zero, −0.5 or −1. With zero strength, only the context loss trains the encoder. The network capacity and seed are matched for every comparison. Full-batch AdamW uses 60 steps, learning rate 0.01 and weight decay 0.01 with equal goat–context weights. We average metrics across seeds 17, 31, 42, 67 and 101 within each goat before calculating intervals.

The separate probe fits an encoder to both target contexts of the eight goats with anticipation calls. It then fits a new weighted logistic ID classifier on standardised frozen embeddings of those target calls. Its test set consists of the 81 anticipation calls, which were withheld throughout. This tests identification of **known** goats across contexts. The context result uses ten unseen-goat folds. The two tasks use separate trained encoders.

| Reversal strength | Within-goat AUC | Balanced accuracy | ID probe mean recall |
| --- | ---: | ---: | ---: |
| 0 | 84.65% | 67.65% | 29.51% |
| 0.5 | 78.39% | 68.05% | 42.29% |
| 1 | 70.44% | 66.72% | 34.55% |

![Caller adversary and independent ID probe](../figures/14_goat_adversary.png)

[Vector figure 14](../figures/14_goat_adversary.pdf) · [Probe predictions](../tables/individual_probe.csv)

Stronger reversal reduced mean AUC without consistently reducing ID recall. The full-strength change in AUC was −14.20 points, with unadjusted paired p of 0.0156 and adjusted p of 0.156. The ten secondary contrasts cover two calibration comparisons on two metrics each and two adversary strengths on three metrics each. Paired sign exchanges hold predictions fixed, assume exchangeability of model outcomes within goat and include all sign patterns. Shared training folds limit interpretation. No secondary contrast passed the 0.05 threshold after Holm adjustment. The probe’s equal-goat chance reference is 12.5%. The results do not establish removal of identity information.

## Does one animal drive the effect?

![Log score by goat and results of refitting after each goat was removed](../figures/15_goat_logloss.png)

[Vector figure 15](../figures/15_goat_logloss.pdf) · [Refits](../tables/individual_sensitivity.csv) · [Nine-goat assignments](../tables/individual_exchanges_without_99030.csv) · [Nine-goat tests](../tables/individual_tests_without_99030.csv)

Removing one goat from fitting and evaluation at a time gives balanced accuracies from 59.23% to 76.09%. Excluding goat 99030 leaves 69 calls. The new mean AUC is 74.20% (60 of 512 exchanges, p = 0.1172, Holm p = 0.4688). Balanced accuracy is 59.23% (124 of 512 exchanges, p = 0.2422, Holm p = 0.7266). This separate four-outcome sensitivity family has lower power. Refitting on only the three animals with at least three calls per context gives 61.09% balanced accuracy. Each of those folds trains on just two goats.

Goat 99070 has a single isolation call. Its single-call gain of −3.21 bits shows how a large error in a tiny context cell can dominate a mean. Excluding that animal and refitting gives roughly zero average single-call gain. The next independent study should balance the number of animals and repeat both contexts within each animal across sessions. Blinded background annotations would help separate vocal cues from shared recording conditions.

## Reproduction

Run from the repository root with the [extension dependencies](../../extension/requirements.txt) installed. Checking and plotting use the deposited results. A full refit additionally uses PyTorch 2.7.1 CPU. No raw audio or external weights are required for this phase. Original labels are exchanged only in the null tests. The analysis uses no generated recordings, imputed measurements or augmented examples.

```bash
python followup/src/individual.py --check
python followup/src/individual.py --plots
python followup/src/individual.py
```

The check traces the call labels to the UK table, verifies caller exclusion and calibration offsets, recomputes the main metrics and comparisons, and checks both complete sets of exchange masks. The refit command regenerates all models and null scores. Exact numerical equality across platforms is not guaranteed.
