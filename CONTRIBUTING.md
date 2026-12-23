# Contributing to the goat vocalization audit

[Research index](docs/phase-index.md) · [Data sources](docs/data.md) · [Verification guide](docs/reproduction.md)

## Report a problem

For a reproducibility issue, include the commit, phase or audit ID, table and row keys, exact command, environment versions, expected result and observed result. Explain whether a number changed or only its serialization. For an interpretation concern, link to the claim and the relevant evidence. Keep sensitive data, restricted audio and private correspondence out of public issues.

## Propose a change

1. Work from a clean checkout and keep one scientific or documentation change per pull request.
2. Preserve published phase IDs, stable paths and old inputs. Add evidence for any changed cohort, grouping rule, weighting or outcome. Document the rationale before fitting a new model and distinguish exploratory choices from earlier plans.
3. Keep original observations traceable to a source and revision. Exclude raw WAVs, downloaded archives, private identifiers and local environments. Describe any proposed independent data using [the intake fields](validation/screening/independent.csv). Never turn an unreviewed interval into a negative label.
4. Run `python scripts/check_repository.py` from the repository root and the relevant [numerical checks](docs/reproduction.md). Run `python tests/check_release.py` for changes to the original figures or their documentation.
5. Include exact commands and outcomes in the pull request. Describe failed fits, changes to denominators and uncertainty, including null findings. Link new reports and tables from the relevant chapter.

## Checksums and corrections

A checksum mismatch is evidence that bytes changed. Inspect the diff and determine why before updating an affected manifest. Never refresh input hashes to hide a failed reproduction. Preserve prior evidence with a commit-specific link and explain any correction in [the change history](CHANGELOG.md).

For the validation package, `validation/SHA256SUMS.txt` covers the published files within that directory except itself. When maintaining an intentional change, update the affected entries after numerical verification. The repository checker only reads files.
