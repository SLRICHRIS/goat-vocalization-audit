# Shared chapter runners

[Research index](phase-index.md) · [Verification guide](reproduction.md) · [Implementation](../research_tools/chapter.py) · [Regression tests](../research_tools/tests/test_chapter.py)

Four Python runners use the same release checks, argument handling, process isolation and error handling. Their analysis plans still live in the chapter directories. Model selection, weighting, resampling, estimator code and input data were unchanged by this refactor.

| Chapter | Default workers for a full refit | Optional reference mode |
|---|---:|---|
| [19–28](../advanced/run.py) | Chapter script controls execution | No |
| [31–32](../refits/run.py) | 4 | `--refit --reference` |
| [33–35](../partitions/run.py) | 4, with a maximum of 2 for Phase 34 | `--refit --reference` for Phase 35 |
| [38 and 40](../generalization/run.py) | 6 | No |

## Execution rules

1. The runner requires Python assertions and rejects incompatible options. Use positive worker counts on chapters with a `--jobs` option.
2. Every mode verifies the chapter's `INPUTS.sha256` before it launches a scientific step. File paths are relative to the repository root. Missing, duplicated, malformed and mismatched entries stop the run.
3. The default mode also verifies `SHA256SUMS.txt`. This manifest includes the chapter runner and the shared Python module. Use `--rebuilt` only for numerical checks after deliberate regeneration. The `--refit` option overwrites chapter outputs before checking the results.
4. Each step runs in a separate process using the calling Python interpreter and the repository root as the working directory. Plotting uses the Agg backend. Each numerical library is given one thread per worker. A failed step stops the chapter.
5. Chapter-specific numerical and report checks run in the order shown in each chapter's source.

## Check the runner contract

From the repository root with Python 3.12, run the following offline tests.

```sh
python -m unittest discover -s research_tools/tests -v
```

The tests verify real release manifests, inspect command sequences without fitting models, and exercise rejected combinations and actual subprocess failures. Separate numerical checks are required for the scientific outputs. See the [reproduction guide](reproduction.md).

A change to either shared module affects all four chapters. Review the changes, repeat numerical verification, and update the corresponding entries in all four release manifests together. Preserve the pinned input manifests when the scientific inputs are unchanged.
