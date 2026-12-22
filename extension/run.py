"""Run the extension in the root of a checkout. No arguments trigger offline checks."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[key] = "1"


def run(name, *args):
    file = ROOT / "extension" / ("tests" if name.startswith("verify_") else "src") / (name + ".py")
    print("Running", file.name, *args, flush=True)
    subprocess.run([sys.executable, file, *args], cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--italy", type=Path, help="Run all fits, providing the original ZIP")
    p.add_argument("--data", type=Path, default=ROOT / "data", help="Prepared OpenFARM directory")
    p.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "data/derived",
        help="Unpublished waveform arrays and encoder weights",
    )
    p.add_argument(
        "--plots",
        action="store_true",
        help="Only redraw figures, report and gallery using measured outputs",
    )
    a = p.parse_args()
    if not __debug__:
        p.error("Assertions must be enabled.")
    if a.plots and a.italy:
        p.error("Choose one rebuild mode.")
    if a.italy:
        audio = ["--italy", a.italy.resolve(), "--data", a.data.resolve()]
        cache = ["--cache", a.cache.resolve()]
        run("bench")
        run("contrasts")
        run("audio_inputs", *audio, *cache)
        run("neural", *cache)
        run("stress", *cache)
        run("scores")
        run("callers")
        run("transfer", *audio)
        run("species", "--data", a.data.resolve())
    elif a.plots:
        run("callers", "--plots")
        run("transfer", "--plots")
        run("species", "--plots-only")
    else:
        run("callers", "--check")
        run("transfer", "--check")
    if a.plots or a.italy:
        run("charts")
        run("report_extension")
    run("verify_benchmarks")
    run("verify_extension", *(["--rebuilt"] if a.plots or a.italy else []))


if __name__ == "__main__":
    main()
