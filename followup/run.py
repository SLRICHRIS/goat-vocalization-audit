"""Run the audit from a clean checkout. Default uses released data and verifies file integrity."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"


def run(name, *args):
    print("Running", name, *args, flush=True)
    subprocess.run(
        [sys.executable, str(ROOT / "followup" / (name + ".py")), *args], cwd=ROOT, check=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refit", action="store_true")
    mode.add_argument("--rebuilt", action="store_true")
    args = parser.parse_args()
    if args.refit:
        for s in [
            "metadata",
            "blocks",
            "alignment",
            "exposure",
            "estimator",
            "individual",
            "uncertainty",
            "charts",
            "report",
        ]:
            run("src/" + s)
    run("tests/verify", *([] if args.refit or args.rebuilt else ["--release"]))
    for s in ["metadata", "individual", "uncertainty"]:
        run("src/" + s, "--check")
    print("All checks passed.")
