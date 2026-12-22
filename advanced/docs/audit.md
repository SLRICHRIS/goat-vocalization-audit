# Phase 28 · What can a collection of recordings support?

[Run the audit](../src/audit.py) · [20 designs](../tables/audit_studies.csv) · [132 design-specific comparisons](../tables/audit_contrasts.csv) · [Earlier refits](../tables/audit_gaps.csv) · [Prediction errors](../tables/audit_estimator.csv)

One archive can answer several questions. A split that keeps callers separate may still share recordings across partitions. A clean split may still lack the comparisons needed to separate context from recording conditions. The audit reports these checks individually.

## Results on the published manifests

| Check | Observation | Implication |
| --- | --- | --- |
| VOCAPRA supplied test files | Of 837, 779 have a linked training source, 158 have a detected shared segment of at least 250 ms and 15 have an identical file digest. | These categories overlap. Adding them would double-count test recordings. |
| Italian context versus prefix | Six of 28 contrasts are direct and two more are connected through a third context. | The remaining 20 require further assumptions under the [additive model](order.md). |
| UK caller balance | One of 19 goats provides 60.8% of the screened 357 files. Eight goats have recordings in all three contexts. | Giving each call one vote places much more weight on one animal. |
| OpenFARM supplied splits | No reported test ID overlaps a training ID within species. Identical training digests occur in 109 of 272 cattle test files, 2 of 79 horse files and 0 of 59 goat files. | Check both identity fields and recordings. Only the five species with supplied train/test partitions enter this split check. |
| OpenFARM supplied files | 575 of 3,181 rows belong to 219 repeated digests. Eleven digests carry conflicting outcome labels. | Retain the [previous screening decisions](../../extension/tables/species_audit.csv). Conflicts are unresolved. |
| Screened OpenFARM | All 2,592 retained file digests are distinct. Each of 15 context codes has a single valence label. | No within-code reversal is available to identify a valence effect independently of protocol. |

![Recording concentration in each sample](../figures/22_concentration.png)

The reciprocal of the sum of squared file shares gives the number of equally represented units that would have the same concentration. For the UK goats this equals 2.61 even though there are 19 distinct IDs. It describes unequal representation. It cannot determine sampling error, degrees of freedom or the number of independent animals.

![Repeated digests and screening](../figures/23_screening.png)

The two case studies and their subsets reuse observations. The 20 rows are design checks. The 132 rows enumerate pairs of outcomes within each design. Neither count describes independent datasets.

## Applying the check to another manifest

Run from the repository root. Supply a new output directory. The optional pairs argument can be omitted.

```bash
python advanced/src/audit.py --manifest recordings.csv --pairs links.csv --out review
```

- Give one row per recording. Required columns are `file` (unique ID), `outcome` (at least two observed classes) and `marker` (the grouping factor to adjust for, such as an ingestion prefix). Preserve leading zeros. Use unique animal codes across species.
- Optional fields are `unit` for the sampling unit, `context` for the protocol, `sha256` for a full 64-character hexadecimal file digest and `split` with both `train` and `test`. Every supplied field used by the audit must be complete. Omit fields whose values are unknown.
- The optional pairs table has `file_a` and `file_b`. Supply only links meeting the chosen detection criterion. The program counts distinct undirected links and test recordings with at least one direct link to a training file. For a transitive grouping, provide component IDs as the unit field.
- The outputs are `audit.csv` and `contrasts.csv`. The first gives counts and flags. The second gives shared-marker counts and estimability under additive outcome and marker effects. Run once per marker definition. Missing optional fields leave those questions unanswered.
- This program reads tables. It does not detect excerpts in new audio, resolve metadata errors, fit a classifier on a custom manifest or infer the magnitude of bias. A clean result is conditional on supplied fields and links.

![Limits of overlap diagnostics](../figures/24_audit_limits.png)

## Validation and limits

The [verification script](../tests/verify.py) runs the public command on the measured Italian manifest and its screened pair list. The built-in checks independently compare graph results with the rank calculations from Phase 19 and reproduce the earlier raw split counts. They also match the primary file-weighted logistic gaps to Phase 18. In the earlier [held-species experiment](../../followup/docs/estimator.md) the graph-based correction had greater mean absolute error than the simple mean for every reported classifier. A structural warning provides a reason to run a direct holdout experiment. These data provide no validated formula to convert an overlap count into an adjusted accuracy.

No verified background-only intervals or independent third goat archive were supplied. A short or low-energy window may still contain part of a call. Neither serves as ground truth for a background control.
