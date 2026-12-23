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

## Deletion experiment

The [Phase 38 environment](../../generalization/requirements.txt) uses Python 3.12. The full tables are checked in. Verify them without rewriting the results.

```sh
python -m pip install -r generalization/requirements.txt
python validation/src/jackknife.py --check
python validation/tests/check_deletions.py
```

For a full rerun in a clean working copy, run `python validation/src/jackknife.py --jobs 4` before the two checks. This writes seven files. See the [output definitions](jackknife.md) and [result tables](../tables/README.md). The replacement exports were computed from the public script at the input revision, then compared to all earlier reported excerpt values. Each rounded decimal must agree to half of the last printed unit. Integer counts must match exactly.

## Verification record

Node.js 24.24.0 ran the screening, enumeration, structural comparison, figure, prediction and numerical test commands. All published tables matched. The three external CSVs were obtained from the pinned GitHub revisions and their SHA-256 values checked locally, so the optional network fetch in the script was not exercised. The primary and alternate linear solvers each completed 1,589 fits.

Python 3.12.16 ran all 177 Phase 39b panels, the standalone verification, four reference-estimator replays and the comparison to 38 previously reported rows. The earlier rounded results and new tables agree. None of these checks requires audio. Reviewing background intervals still requires source recordings with matching hashes.
