# Figure index

[Full illustrated analysis](../README.md) · [Report](../reports/Goat_Vocalization_Findings.pdf) · [Measurement definitions](../docs/MEASUREMENTS.md)

Each figure is available as a high-resolution PNG for screen use and a vector PDF for print. Figure numbers follow the report. Figures 8–11 provide supplementary checks.

| Figure | PNG | Vector PDF | Source measurements |
| --- | --- | --- | --- |
| 1. Source and caller matching | [PNG](01_match_rates.png) | [PDF](01_match_rates.pdf) | [Match rates](../results/linkage_results.csv), [null distribution](../results/linkage_exact_null.csv) |
| 2. Shared isolation waveform | [PNG](02_exact_overlap.png) | [PDF](02_exact_overlap.pdf) | [Verified pair offsets](../results/IT_integrity_pairs.csv) and the original Italian WAVs |
| 3. Isolation frequency balance | [PNG](03_isolation_centroid.png) | [PDF](03_isolation_centroid.pdf) | [Italy vs UK](../results/isolation_between_studies.csv), [Italy excerpts](../results/IT_peak350.csv), [UK excerpts](../results/UK_peak350.csv) |
| 4. PCA and UMAP maps | [PNG](04_call_maps.png) | [PDF](04_call_maps.pdf) | [Italy](../results/IT_embedding.csv), [UK](../results/UK_embedding.csv) |
| 5. Consistency across contexts | [PNG](05_caller_consistency.png) | [PDF](05_caller_consistency.pdf) | [ICC and variance shares](../results/UK_consistency.csv) |
| 6. Paired pitch | [PNG](06_paired_pitch.png) | [PDF](06_paired_pitch.pdf) | [Goat medians](../results/UK_goat_context.csv), [tests](../results/UK_paired_tests.csv) |
| 7. Reference assignments | [PNG](07_reference_assignments.png) | [PDF](07_reference_assignments.pdf) | [NSDF](../results/UK_reference_permutations.csv), [Praat](../results/UK_reference_permutations_praat.csv) |
| 8. Overlap by Italian context | [PNG](08_italy_overlap.png) | [PDF](08_italy_overlap.pdf) | [Context counts](../results/IT_integrity_contexts.csv) |
| 9. Calls per animal | [PNG](09_uk_call_counts.png) | [PDF](09_uk_call_counts.pdf) | [UK counts](../results/UK_counts.csv) |
| 10. Agreement between pitch methods | [PNG](10_pitch_agreement.png) | [PDF](10_pitch_agreement.pdf) | [Quality audit](../results/quality_audit.csv) |
| 11. Sensitivity to each goat | [PNG](11_reference_sensitivity.png) | [PDF](11_reference_sensitivity.pdf) | [Reference tests](../results/UK_reference_tests.csv) |

For Figures 1–7 see [graphs.py](../analysis/graphs.py). For Figures 8–11 see [supplemental_figures.py](../analysis/supplemental_figures.py). The [reproduction guide](../docs/REPRODUCING.md) lists the dependencies and source files.
