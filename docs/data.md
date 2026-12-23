# Data, attribution and reuse

[Study overview](../README.md) · [Measurement dictionary](MEASUREMENTS.md) · [Source reconstruction](REPRODUCING.md) · [Software citation](../CITATION.cff)

## Goat archives

| Source | Contents used | Grouping and limitations |
|---|---|---|
| [VOCAPRA · Italy](https://doi.org/10.5281/zenodo.7530401) | 4,147 two-second WAV files, including 146 social-isolation examples across an eight-context archive | 850 filename stems and 849 linked recording groups. Neither is a verified goat ID. [File-to-group map](../results/IT_groups.csv) |
| [OpenFARM · UK subset](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851) | 361 calls from 19 reported goats. The archive contains 188 short-isolation calls, 80 food-frustration calls and 93 food-anticipation calls. | Individual IDs are available. Calls are unevenly distributed across animals, and recording location varies with context. [Counts by goat](../results/UK_counts.csv) |

Only social isolation is shared. The Italian controls and UK feeding contexts describe different procedures. Keep the task, cohort and unit of analysis attached to every comparison.

**Why do the counts change?** The original inventory contains 4,508 file paths. The [screening manifest](../validation/screening/manifest.csv) groups them into 4,493 distinct file hashes. Byte-level deduplication cannot remove partial waveform overlap. After additional screening, the UK isolation versus frustration analysis uses 232 calls from ten paired goats. Goat 99030 contributes 146 of 166 isolation calls in that panel. Excluding this goat leaves 69 calls. The [selection methods](../audit/docs/selection.md) and [deletion analysis](../validation/docs/jackknife.md) define these cohorts.

## Other analyses

- [Seven-species valence analysis](../extension/docs/species.md) uses the wider ungulate collection. The UK goats occur in that source as well. Its endpoint is emotional valence.
- [External validation design](../validation/docs/external.md) uses [UCI voice measurements](https://doi.org/10.24432/C59C74), [MASS epilepsy data](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/epil.html) and [OpenIntro O-ring data](https://openintrostat.github.io/openintro/reference/orings.html). The [input manifest](../validation/inputs.csv) gives pinned sources and digests. The 32 recorded voice prefixes disagree with the catalogue's 31 participants. The analysis treats prefixes as grouping labels only.
- [Independent goat replication and background controls](../validation/docs/evidence.md) remain open. The external method benchmarks cannot answer either biological question.

## Source acknowledgments

1. Ntalampiras and colleagues (2023), [Goat Bleatings](https://doi.org/10.5281/zenodo.7530401) and [An integrated system for the acoustic monitoring of goat farms](https://doi.org/10.1016/j.ecoinf.2023.102043). Follow the archive's scientific, non-commercial use and citation instructions.
2. Lefèvre, Sypherd and Briefer (2025), [ungulate vocalization data](https://doi.org/10.5281/zenodo.14636641) and [associated article](https://doi.org/10.1016/j.isci.2025.111834). The [pinned OpenFARM preparation](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851) is attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project selected rows, screened recordings, extracted acoustic features and computed new comparisons.
3. Briefer, Tettamanti and McElligott (2015), [original UK protocol](https://doi.org/10.1016/j.anbehav.2014.11.002).

## Cite the exact analysis

Use [CITATION.cff](../CITATION.cff) for software metadata. Include the phase or audit ID, file path and the full commit from `git rev-parse HEAD`. A [historical example](https://github.com/SLRICHRIS/goat-vocalization-audit/blob/9c4475119646ce700dfbc74d3b72a7f513b2a9a5/validation/tables/39b_gap_excerpt.csv) shows how a commit-specific link preserves a table. Cite the relevant data providers and articles separately.

This repository distributes code, derived measurements and reports. Original recordings and raw external clinical files stay with their providers. Source terms apply to their respective materials. See [rights and reuse](../LICENSE) for the scope of software permissions. Cite the source datasets independently of the analysis software.
