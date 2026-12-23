# Goat vocalization audit

[![Research checks](https://github.com/SLRICHRIS/goat-vocalization-audit/actions/workflows/research-checks.yml/badge.svg?branch=main)](https://github.com/SLRICHRIS/goat-vocalization-audit/actions/workflows/research-checks.yml) · [**Explore the interactive study**](https://slrichris.github.io/goat-vocalization-audit/) · [Version 1.0.0](https://github.com/SLRICHRIS/goat-vocalization-audit/releases/tag/v1.0.0) · [Verification report](https://github.com/SLRICHRIS/goat-vocalization-audit/releases/download/v1.0.0/verification.json)

**Can a goat’s voice identify social isolation across recording conditions?**

[Research index](docs/phase-index.md) · [Methods and mathematics](docs/methodology.md) · [Reports and figures](docs/atlas.md) · [Reproduce the results](docs/reproduction.md) · [Data sources](docs/data.md) · [Citation](CITATION.cff)

The study compares 4,508 recordings from two archives. The calls carry information about individual goats and the recordings they came from. **A reliable acoustic signature of isolation across farms remains unproven.** Social isolation is the only shared context, and neither archive supplies an independent test of a classifier trained for the other archive’s full set of conditions.

[![Two Italian isolation files share a 1.214-second waveform across the training and test split.](figures/02_exact_overlap.png)](docs/original-study.md#1-recording-integrity)

*Two files from different splits share 19,419 identical samples at 16 kHz. [View matched pairs and offsets](results/IT_integrity_pairs.csv) · [Open the vector figure](figures/02_exact_overlap.pdf)*

## What the recordings show

| Question | Result | Evidence |
|---|---|---|
| How independent was the Italian test set? | 158 of 837 test files shared at least 250 ms of audio with training files. | [Overlap by context](results/IT_integrity_contexts.csv) |
| Can calls reveal the caller? | Isolation calls matched five of eight UK goats to their own food-anticipation reference. One match was expected by chance. | [Exact matching analysis](docs/original-study.md#4-caller-and-source-information) |
| How concentrated was the UK comparison? | One goat supplied 146 of the 166 isolation calls in the screened, ten-goat comparison with food frustration. | [Animal-level evidence](refits/docs/phase32.md) |
| Did the optimized validation design reliably lower prediction loss? | After omitting each UK goat in turn and retraining on the first layout, it beat GroupKFold five times, tied three times and lost twice. | [Deletion experiment](validation/docs/jackknife.md) |

The study reuses measured observations. Animal subsets, folds and repeated fits do not add new animals. The [background control and independent goat replication](validation/docs/evidence.md) remain open.

## Navigate the research

| Study | Research focus | Start here |
|---|---|---|
| 1–5 | Recording integrity, pitch, caller identity and paired evidence | [Original study](docs/original-study.md) |
| 6–13 | Source overlap, caller holdout and seven-species comparisons | [Extension](extension/) |
| 14–18 | File order, metadata and individual influence | [Follow-up](followup/) |
| 19–28 | Training composition and transfer sensitivity | [Sensitivity analyses](advanced/) |
| A19–A30 | Model selection on unfamiliar animals | [Parallel audit](audit/) |
| 31–35 | Retraining and feasibility of grouped validation | [Refits](refits/) · [Fold assignments](partitions/) |
| 36–41 | Evidence gaps, multiple classes, interval coverage and external methods tests | [38 and 40](generalization/) · [36, 37, 39 and 41](validation/) |

The **A** prefix identifies a separate series. Use the [phase-by-phase index](docs/phase-index.md) to find a specific claim or [read the later findings](docs/findings.md) for the results in context.

## Reproduce the study

[Download the source archive](https://github.com/SLRICHRIS/goat-vocalization-audit/releases/download/v1.0.0/goat-vocalization-audit-v1.0.0.zip) · [Read the site offline](https://github.com/SLRICHRIS/goat-vocalization-audit/releases/download/v1.0.0/goat-vocalization-audit-v1.0.0-site.zip) · [SHA-256 checksums](https://github.com/SLRICHRIS/goat-vocalization-audit/releases/download/v1.0.0/SHA256SUMS) · [Build the research site](docs/releases.md#build-or-publish-the-research-site)

From a clean checkout, run all 13 verification groups with Docker Compose.

```sh
docker compose run --build --rm verify
```

On Linux x86-64 with Python 3.12 and Node.js 20+, use `python scripts/study.py`. Both routes check published measurements and repeat selected model fits. Three external datasets are downloaded and checked by SHA-256 for the validation experiments. See the [locked environment and offline route](environment/README.md) or the [separate raw-audio workflow](docs/reproduction.md#rebuild-from-recordings).

### Quick integrity check

Python 3.12 can verify the files, local links and figure pairs without audio, downloads or third-party packages after checkout.

```sh
git clone https://github.com/SLRICHRIS/goat-vocalization-audit.git
cd goat-vocalization-audit
python scripts/check_repository.py
```

For statistical checks, refitting or extraction from audio, follow the [reproduction guide](docs/reproduction.md). See the [measurement dictionary](docs/MEASUREMENTS.md) for units, filters and definitions.

## Data sources and attribution

The Italian [VOCAPRA archive](https://doi.org/10.5281/zenodo.7530401) provides 4,147 files. The UK goat subset of the [ungulate database](https://doi.org/10.5281/zenodo.14636641), accessed through [OpenFARM](https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/tree/9fd70b71c9f2bfa5058b9480f587f365bfd82851), provides 361 files from 19 reported animals. Audio stays with the providers. Cite the [original studies and data](docs/data.md) alongside this repository and the exact commit used.

[Rights and reuse](LICENSE) · [Versions and archiving](docs/releases.md) · [How to contribute](CONTRIBUTING.md) · [Change history](CHANGELOG.md) · [Research documentation](docs/README.md)
