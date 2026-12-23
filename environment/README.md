# Reproduction environment

[All verification routes](../docs/reproduction.md) · [Numerical runner](../scripts/study.py) · [Container definition](../Dockerfile)

## Run from a clean checkout

```sh
docker compose run --build --rm verify
```

This uses the locked Linux x86-64 verification environment. The default command checks published data, runs all chapter check modes, repeats selected reference fits, recomputes the finite and external validation analyses and compares results with the released tables. It takes the three Phase 41 CSVs from their pinned public URLs and verifies their SHA-256 digests before reading them. The project checkout stays read-only. The results concern existing measurements. Background labels, an independent goat archive and unrecorded animals cannot be recovered by running the software.

The image uses Python 3.12.16 and Node.js 24.24.0 from the pinned Debian Bookworm images in the Dockerfile. The system libraries come from Debian repositories at build time. The Python lock is wheel-specific, so the Compose service requests Linux amd64. Allocate at least two CPUs, allow space for the image and expect several minutes for the full default verification. Building requires network access. No credentials or original WAVs are needed.

## Run locally

On Linux x86-64 with CPython 3.12, its venv module and Node 20 or newer, run the following.

```sh
python scripts/study.py
```

The runner creates a lock-specific environment below the user's cache directory and installs the 22 pinned wheels. The `--installed` option instead checks an already provisioned environment. Use `--list` for the exact steps without installing packages or running experiments. Set `--jobs 1` on memory-constrained systems. An optional `--report /path/to/new.json` saves software versions, lock digest, pass or fail and elapsed time for each group. The report path must be new.

To run offline after provisioning, supply `--external /path/to/external41`. This directory must contain the original `voice.csv`, `epil.csv` and `rings.csv` with the [published digests](../validation/inputs.csv). No generated examples are substituted for missing files.

```sh
docker compose build verify
docker compose run --rm -v "$PWD/../external41:/inputs:ro" verify --external /inputs
```

## Maintain the lock

[verify.in](verify.in) includes the numerical requirements used by all verification commands. [verify.lock](verify.lock) fixes every direct and transitive wheel by version and digest. To audit a proposed change, run in a fresh Linux x86-64 CPython 3.12 environment using an empty wheel directory.

```sh
python -m pip download --only-binary=:all: -r environment/verify.in -d ../review-wheels
python environment/lock.py ../review-wheels > ../candidate.lock
diff -u environment/verify.lock ../candidate.lock
```

Inspect origin, versions and hashes before updating any lock. Repeat the complete numerical checks before accepting a change. The container supports verification of archived measurements and selected fits. Full audio extraction and the longer training pipelines require the [separate scientific dependencies and original inputs](../docs/reproduction.md#rebuild-from-recordings).
