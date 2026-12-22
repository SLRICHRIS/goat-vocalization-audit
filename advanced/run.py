"""Check or regenerate the analyses from repository tables. No network needed."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "advanced"
SCRIPTS = ("order", "transfer", "donor", "specifications", "hierarchy", "audit")


def verify(manifest):
    rows = (A / manifest).read_text(encoding="utf8").splitlines()
    for row in rows:
        digest, name = row.split("  ", 1)
        with (ROOT / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Content differs from {manifest} for {name}")
    print(f"Verified {len(rows)} files in {manifest}", flush=True)


def run(name, *options):
    print("Running", name, *options, flush=True)
    subprocess.run(
        [sys.executable, str(A / (name + ".py")), *options], check=True, cwd=ROOT
    )


def main():
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise RuntimeError("Enable Python assertions to verify results.")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--refit",
        action="store_true",
        help="Recompute and overwrite outputs, then test.",
    )
    mode.add_argument(
        "--rebuilt",
        action="store_true",
        help="Verify local rebuild without matching release bytes.",
    )
    args = parser.parse_args()
    for key in [
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ]:
        os.environ[key] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    verify("INPUTS.sha256")
    if not (args.refit or args.rebuilt):
        verify("SHA256SUMS.txt")
    for folder in [A / "tables", A / "figures"]:
        folder.mkdir(exist_ok=True)
    if args.refit:
        for name in SCRIPTS + ("charts", "report"):
            run("src/" + name)
    for name in SCRIPTS:
        run("src/" + name, "--check")
    run("tests/verify")
    print("Phases 19–28 verified.")


if __name__ == "__main__":
    main()
