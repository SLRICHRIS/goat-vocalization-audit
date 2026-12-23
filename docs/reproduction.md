# Reproduce and verify the research

[Study overview](../README.md) · [Phase index](phase-index.md) · [Measurement dictionary](MEASUREMENTS.md) · [Original recording guide](REPRODUCING.md)

Start with a clean checkout. You can verify the published files and recompute many statistics without downloading recordings. To repeat feature extraction, see [Rebuild from recordings](#rebuild-from-recordings). To repeat model selection on released measurements, see [Refit from measured tables](#refit-from-measured-tables).

## One-command verification

From a clean checkout with Docker Compose, run the following.

```sh
docker compose run --build --rm verify
```

With CPython 3.12 and Node.js 20+ on Linux x86-64, the equivalent local command is `python scripts/study.py`. It installs the [locked verification environment](../environment/README.md) in the user cache. For an offline check after provisioning, use the locked interpreter and supply the three unmodified external CSV files.

```sh
python scripts/study.py --installed --external ../external41 --report ../verification.json
```

Use `python scripts/study.py --list` to see the exact calls. The 13 groups include integrity, the original study, all seven Python packages, finite enumeration, deletion checks, the blank screening worklist and external verification. The last group uses three hash-verified public files and reruns the prediction comparison with an independent solver. Some checks refit selected models. The default workflow uses the released measurements and archived predictions for the remaining checks. It does not repeat every training run or extract audio. A successful run cannot supply missing biological evidence.

See the [unified methods](methodology.md) for the statistical targets and [release documentation](releases.md) for checksums and archival instructions. The remaining sections describe individual commands.

## 1. Check the checkout

Use Python 3.12 with assertions enabled. The study used Python 3.12.16. Run commands from the repository root. Record the commit printed by Git and keep the original line endings for byte comparisons.

```sh
git clone https://github.com/SLRICHRIS/goat-vocalization-audit.git
cd goat-vocalization-audit
git rev-parse HEAD
python scripts/check_repository.py
```

The [repository check](../scripts/check_repository.py) uses the Python standard library. It checks file integrity against published manifests and checks local documentation links. Matching bytes establish that the listed files are intact. Numerical verification is a separate step.

## 2. Recalculate the original statistics

For Phases 1–5, the following checks use only the released tables and three pinned numerical dependencies. After installation they run offline. On Windows PowerShell, use `.venv\Scripts\Activate.ps1` for activation.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r verify-requirements.txt
python reproduce.py
python tests/check_release.py
```

[The default runner](../reproduce.py) checks the recorded study totals, group splits and UK paired comparisons, including all eight-goat reference permutations. [The distribution check](../tests/check_release.py) verifies the initial release files and figure pairs. These commands leave the raw recordings untouched.

## 3. Verify a later analysis

Choose a row and install its dependencies in a fresh Python environment. For example, to check Phases 38 and 40 from saved inputs, run the following.

```sh
python -m pip install -r generalization/requirements.txt
python generalization/run.py
```

Each default runner checks its own analysis. Some repeat selected fits or combinatorial calculations, so a check can involve substantial CPU work. The complete checkout already contains the earlier inputs used by these runners. They require no original WAVs.

| Research package | Dependency file | Verification command |
|---|---|---|
| [6–13 · Leakage, callers and transfer](../extension/README.md) | [extension/requirements.txt](../extension/requirements.txt) | `python extension/run.py` |
| [14–18 · Archive order and identity](../followup/README.md) | [extension/requirements.txt](../extension/requirements.txt) | `python followup/run.py` |
| [19–28 · Sensitivity analyses](../advanced/README.md) | [advanced/requirements.txt](../advanced/requirements.txt) | `python advanced/run.py` |
| [A19–A30 · Model selection audit](../audit/README.md) | [audit/requirements.txt](../audit/requirements.txt) | `python audit/run.py` |
| [31–32 · Full retraining](../refits/README.md) | [refits/requirements.txt](../refits/requirements.txt) | `python refits/run.py` |
| [33–35 · Group allocation](../partitions/README.md) | [partitions/requirements.txt](../partitions/requirements.txt) | `python partitions/run.py` |
| [38 and 40 · Rebuilding folds and multiclass feasibility](../generalization/README.md) | [generalization/requirements.txt](../generalization/requirements.txt) | `python generalization/run.py` |

The A-prefixed audit is a separate series. Cite the package name with its number to distinguish, for example, [Phase 19](../advanced/README.md) from [A19](../audit/docs/selection.md).

### Validation checks with Node.js

Use Node.js 20 or later. No npm packages, raw audio or external downloads are needed for this block.

```sh
node validation/screening/build.mjs
node validation/src/finite.mjs --check
node validation/src/external.mjs --check
node validation/src/figures.mjs --check
node validation/tests/results.mjs
```

The first command verifies or creates the blank [review worklist](../validation/screening/README.md). The others check the Phase 39a subset enumeration, the Phase 41 allocation results, graphs and numerical identities. The [validation guide](../validation/docs/reproduce.md) explains how to repeat prediction on three external datasets using pinned input files and an independent solver. [Phases 36 and 37](../validation/docs/evidence.md) still need new evidence. A successful worklist check establishes no biological result.

## Refit from measured tables

Use a separate clean checkout for each package you regenerate. Refit commands overwrite results. A downstream package can reject regenerated upstream inputs because it checks the published bytes. Keep these input checks in place when verifying the published study.

- For Phases 14–18, install the [CPU PyTorch build described in the follow-up guide](../followup/README.md#reproduce-the-analysis) and run `python followup/run.py --refit`.
- For Phases 19–28 or A19–A30, use `python advanced/run.py --refit` or `python audit/run.py --refit`. The audit uses archived band measurements unless supplied the original ZIP.
- For Phases 31–32, 33–35, or 38 and 40, use the corresponding command in the table with `--refit --jobs 4`. Reduce the worker count on memory-constrained machines. The [refits](../refits/run.py) and [partitions](../partitions/run.py) runners also support the slower `--reference` option with `--refit`.
- For Phase 39b, install [generalization/requirements.txt](../generalization/requirements.txt). Run `python validation/src/jackknife.py --jobs 4` to fit the 177 panels, then `python validation/src/jackknife.py --check` to verify them. See the [deletion experiment](../validation/docs/jackknife.md) for the scope of the exports.

Full refitting can be much more expensive than checking existing predictions. Phase 31 alone evaluates 5,376 paired attempts. Phase 38 compares two validation strategies on 256 whole-animal draws. These counts describe computational work on overlapping samples. They do not increase the number of recorded animals.

For the seven Python runners in the table **except** `extension/run.py`, `--rebuilt` repeats checks on regenerated outputs while allowing differences in output serialization. Use that flag only after rebuilding. It does not perform the original clean-checkout byte check.

## Rebuild from recordings

The [original input guide](REPRODUCING.md) lists digests and offline filenames for the unmodified [VOCAPRA ZIP](https://zenodo.org/records/7530401) and three pinned OpenFARM Parquet files. Supply the local ZIP path below. The UK fetch flag downloads missing files, about 328 MB in total. Follow the archive terms and keep raw data outside version control.

```sh
python -m pip install -r requirements.txt
python reproduce.py --italy "/absolute/path/goat_bleatings.zip" --fetch-uk
```

This rebuilds Phases 1–5. The [Phases 6–13 guide](../extension/docs/methods.md) gives the additional requirements for the audio benchmark, including CPU PyTorch and checksum-verified YAMNet weights. After installing them and preparing the three Parquet files, run `python extension/run.py --italy "/absolute/path/goat_bleatings.zip" --data data`. To redraw that package's plots and report from saved results, use `python extension/run.py --plots`.

### Orchestrate extraction and training

Use a full, clean Git clone with CPython 3.12 and Node.js 20 or later. Keep the original input files outside the checkout. Install the [CPU build of PyTorch 2.7.1](../followup/README.md#reproduce-the-analysis) and the requirements below in a separate environment. The UK directory must contain `train_raw.parquet`, `test_raw.parquet`, `pig_family_heldout.parquet` and `derived/yamnet.h5`. The external directory holds `epil.csv`, `rings.csv` and `voice.csv` (see the [input hashes](../validation/inputs.csv)).

```sh
python -m pip install -r extension/requirements.txt -r advanced/requirements.txt
python scripts/rebuild.py --italy ../goat_bleatings.zip --data ../uk --external ../external41 --destination ../reruns --jobs 4
```

Use `--plan` to inspect the steps before running. The [orchestrator](../scripts/rebuild.py) checks versions and hashes before starting. It creates nine separate working copies in a new destination and records the original revision and completed stages. Each stage reads its own pinned upstream inputs. This permits numerical comparisons even when regenerated files have different serialization. It does not feed unverified changes into subsequent stages. Allow storage for these copies, inputs and training outputs. The static deletion illustration stays in the release.

When reporting a discrepancy, include the commit, package, exact command, Python or Node version, first failed check and observed value. Distinguish changes in a numerical estimate from differences in PDF metadata, fonts or compressed output bytes.
