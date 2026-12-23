# Reproduction and verification

The base revision is [98427ac](https://github.com/SLRICHRIS/goat-vocalization-audit/commit/98427ac6e20101788c8b8b9895ffac21639956b2). The [input manifest](../inputs.csv) identifies the files in this repository by Git object and the external inputs by pinned URL, object and SHA-256. The original analyses and all prior files except the root index are unchanged. The following commands assume the project root in the updated checkout.

## Offline calculations

Node.js 20 or newer suffices. No third-party JavaScript package is required.

```sh
node validation/screening/build.mjs
node validation/src/finite.mjs --check
node validation/src/external.mjs --check
node validation/src/figures.mjs --check
node validation/tests/results.mjs
```

The first script verifies or creates the blank review files. The second reads Phase 35 gzip files, verifies eligibility and checks five output tables. The third uses published count matrices to reproduce the structural comparison. The fourth checks seven SVGs. The separate 39b deletion figure is an illustration of the retained numerical excerpts, with its values in the [UK table](../tables/39b_uk_excerpt.csv) and [coverage table](../tables/39b_coverage_excerpt.csv). The numerical test performs 3,830 checks on the released values, including the finite population variance identity, all 10 UK frozen omissions, refit summary arithmetic, group counts and selected penalties. Omit `--check` from the three calculation commands to write their outputs again.

## External prediction from the original rows

The first command below fetches the pinned public CSVs into a sibling directory, checks the SHA-256 digests and verifies that their counts give the structural results. A prepopulated directory with matching files also works. Do not add source rows to the repository.

```sh
node validation/src/external.mjs --external ../external41 --download --check
node validation/src/predict.mjs --external ../external41 --check
node validation/tests/solver.mjs ../external41
```

Use the [original source citations](external.md) alongside the mirrored inputs. The prediction script uses only aggregate exports and a maximum absolute difference below 10⁻⁸ when checking numeric fields. The verification script independently solves each Newton step with pivoting and a tighter stopping rule. See [the prediction audit](prediction.md).

## Deletion experiment and recovery limits

The Python run used the [Phase 38 environment](../../generalization/requirements.txt). Use Python 3.12 in a clean environment. Regenerate before using the standalone check.

```sh
python -m pip install -r generalization/requirements.txt
python validation/src/jackknife.py --jobs 4
python validation/src/jackknife.py --check
```

The first full calculation, summary checks and four public-estimator comparisons succeeded before a workspace interruption. The complete seven outputs became inaccessible. [The restored script](../src/jackknife.py) comes from the displayed source, and full equivalence of this copy remains to be verified. Do not infer that the excerpt checks reran the model fits. Keep regenerated tables separate from the rounded excerpts and compare the [reported gaps](../tables/39b_gap_excerpt.csv) and coverage counts before using fine-scale results.

## What ran in this release

The JavaScript analyses and checks ran in V8. The gzip inputs passed CRC verification. The structural counts were independently checked by inclusion–exclusion. We replayed the calculations against the released tables and the numerical test suite with in-memory file reads. We also ran the second linear solver. The Node command-line environment and network-download wrapper were not run on the disconnected machine. The complete set of external files was retrieved via the GitHub connector and its hashes verified before analysis. These calculations neither require nor redistribute the original WAVs. The background review step still requires access to audio with matching file hashes.
