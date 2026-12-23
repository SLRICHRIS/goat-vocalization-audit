# Research documentation

[Interactive study](https://slrichris.github.io/goat-vocalization-audit/) · [Project overview](../README.md) · [Research index](phase-index.md) · [All reports and figures](atlas.md)

## Choose a starting point

| I want to… | Start with | Next |
|---|---|---|
| Check an equation, denominator or assumption | [Methods and mathematics](methodology.md) | [Measurement dictionary](MEASUREMENTS.md) |
| Repeat the computational checks | [One-command verification](reproduction.md#one-command-verification) | [Environment lock](../environment/README.md) |
| Cite a snapshot or build the site | [Versions and citation](releases.md) | [Offline guide](releases.md#build-or-publish-the-research-site) |
| Understand the biological question | [Original study](original-study.md) | [Follow-up findings](findings.md) |
| Trace a claim to the underlying evidence | [Phase index](phase-index.md) | [Table and figure directory](atlas.md) |
| Check the provenance of an observation | [Data and attribution](data.md) | [Measurement dictionary](MEASUREMENTS.md) |
| Verify a clean checkout | [Reproduction guide](reproduction.md) | [Repository checker](../scripts/check_repository.py) |
| Rebuild the first five phases from audio | [Recording guide](REPRODUCING.md) | [Signal processing code](../analysis/) |
| Evaluate transfer to new animals | [Selection audit](../audit/) | [Refitting](../refits/) and [grouped validation](../partitions/) |
| Understand what is still missing | [Evidence review](../validation/docs/evidence.md) | [Blinded review protocol](../validation/screening/) |
| Report a discrepancy or add a replication | [Contribution guide](../CONTRIBUTING.md) | [Change history](../CHANGELOG.md) |

## How the project is organized

The first study keeps its original root paths. The later research packages each contain a study guide, analysis code, figures, tables and checks. The shared folders in the first row support all later work. The studies reuse observations, and each package documents its own exclusions.

| Location | Responsibility |
|---|---|
| [analysis](../analysis/), [results](../results/), [figures](../figures/), [reports](../reports/), [tests](../tests/) | Original extraction, measurements and report |
| [extension](../extension/) and [followup](../followup/) | Caller identity, source overlap, recording order and uncertainty |
| [advanced](../advanced/) and [audit](../audit/) | Parallel investigations of training composition and model selection |
| [refits](../refits/), [partitions](../partitions/) and [generalization](../generalization/) | Full refits, grouped folds, multiclass and species-level comparisons |
| [validation](../validation/) | Background review, external evidence search, finite coverage and external method checks |
| [scripts](../scripts/) and [research_tools](../research_tools/) | Verification, publication and [shared chapter logic](shared-tools.md) |
| [environment](../environment/) and [site](../site/) | Software lock and source for the interactive report |
