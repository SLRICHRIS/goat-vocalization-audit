"""Check or reproduce Phases 33 to 35 from the existing A19 measurement tables."""

import argparse
import os
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "partitions"


def verify(name):
    rows = (HERE / name).read_text(encoding="utf-8").splitlines()
    for record in rows:
        checksum, path = record.split("  ", 1)
        with (ROOT / path).open("rb") as handle:
            if checksum != file_digest(handle, "sha256").hexdigest():
                raise RuntimeError("File differs from the release: " + path)
    print(f"{name} verified {len(rows)} files", flush=True)


def invoke(name, *args):
    print("Running", name, *args, flush=True)
    subprocess.run(
        [sys.executable, "partitions/" + name + ".py", *args], cwd=ROOT, check=True
    )


def main():
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise RuntimeError("Python assertions must be enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--refit",
        action="store_true",
        help="Rebuild the tables, figures and report in place before running numerical checks.",
    )
    group.add_argument(
        "--rebuilt",
        action="store_true",
        help="Check locally rebuilt outputs without requiring original output checksums.",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Use the original public estimator wrappers for all fits (slower).",
    )
    args = parser.parse_args()
    if args.jobs < 1 or (args.reference and not args.refit):
        parser.error("Use --jobs >= 1 and use --reference only with --refit")
    for k in [
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ]:
        os.environ[k] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    verify("INPUTS.sha256")
    if not (args.refit or args.rebuilt):
        verify("SHA256SUMS.txt")
    if args.refit:
        for name in ("tables", "figures"):
            (HERE / name).mkdir(exist_ok=True)
        extra = ["--reference"] if args.reference else []
        invoke("src/phase33")
        invoke("src/phase34", "--jobs", str(min(args.jobs, 2)))
        invoke("src/phase35", "--jobs", str(args.jobs), *extra)
        invoke("src/ceiling")
        invoke("src/summary35")
        invoke("src/figures")
        invoke("src/report")
    for name in ("phase33", "phase34", "ceiling", "summary35"):
        invoke("src/" + name, "--check")
    invoke("tests/check35")
    invoke("tests/release")
    print("Phases 33 to 35 passed all checks.", flush=True)


if __name__ == "__main__":
    main()
