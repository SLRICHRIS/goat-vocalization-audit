# Reports, figures and result tables

[Project overview](../README.md) · [Find a phase](phase-index.md) · [Reproduce an analysis](reproduction.md)

Use the study links for interpretation, the figure galleries for individual graphs and the last column for numeric evidence. The collection contains **eight research PDFs and 173 figures**. Each PNG with a vector PDF counts as one figure. The latest validation studies are maintained as linked Markdown reports.

| Phases | Report | Figures | Tables |
|---|---|---|---|
| 1–5 | [Original findings · PDF](../reports/Goat_Vocalization_Findings.pdf) · [Summary image](../reports/Goat_Vocalization_Summary.png) | [11 figures](../figures/README.md) | [Measurements and tests](../results/) |
| 6–13 | [Source overlap and callers · PDF](../extension/Goat_Vocalization_Phases_6_13.pdf) | [36 figures](../extension/figures/README.md) | [Extension tables](../extension/tables/) |
| 14–18 | [Recording order and individual influence · PDF](../followup/Goat_Vocalization_Phases_14_18.pdf) | [24 figures](../followup/figures/README.md) | [Follow-up tables](../followup/tables/) |
| 19–28 | [Training composition and transfer · PDF](../advanced/Goat_Vocalization_Phases_19_28.pdf) | [24 figures](../advanced/figures/README.md) | [Sensitivity tables](../advanced/tables/) |
| A19–A30 | [Model selection audit · PDF](../audit/Goat_Model_Selection_Audit_A19_A30.pdf) | [24 figures](../audit/figures/README.md) | [Selection tables](../audit/tables/) |
| 31–32 | [Full retraining · PDF](../refits/Goat_Vocalization_Phases_31_32.pdf) | [14 figures](../refits/figures/README.md) | [Refit tables](../refits/tables/) |
| 33–35 | [Grouped validation · PDF](../partitions/Goat_Vocalization_Phases_33_35.pdf) | [14 figures](../partitions/figures/README.md) | [Assignment tables](../partitions/tables/) |
| 38 and 40 | [Refits, multiple classes and species · PDF](../generalization/Goat_Vocalization_Phases_38_40.pdf) | [18 figures](../generalization/figures/README.md) | [Generalization tables](../generalization/tables/) |
| 39 and 41 | [Finite coverage](../validation/docs/finite.md) · [Deletion analysis](../validation/docs/jackknife.md) · [External methods](../validation/docs/external.md) · [Predictions](../validation/docs/prediction.md) | [8 figures](../validation/figures/README.md) | [Validation tables](../validation/tables/README.md) |

Phases 36 and 37 have [source screening and eligibility criteria](../validation/docs/evidence.md). The [blank review worklist](../validation/screening/worklist.csv) contains no observed background labels.

## Trace four central findings

| Finding | Interpretation | Primary data |
|---|---|---|
| Identical samples crossing training and test sets | [Original integrity analysis](original-study.md#1-recording-integrity) | [File pairs](../results/IT_integrity_pairs.csv) · [Counts](../results/IT_integrity_contexts.csv) |
| Caller information transfers between contexts | [Caller matching](original-study.md#4-caller-and-source-information) | [Observed matches](../results/linkage_results.csv) · [Exact null counts](../results/linkage_exact_null.csv) |
| One goat dominates a screened isolation panel | [Nine-goat sensitivity](../refits/docs/phase32.md) | [Screened counts and scores](../validation/tables/39a_units.csv) |
| Omission and refitting change the apparent advantage | [Deletion study](../validation/docs/jackknife.md) | [Subset composition](../validation/tables/39b_work.csv) · [Loss gaps](../validation/tables/39b_bias.csv) · [Coverage](../validation/tables/39b_coverage.csv) |
