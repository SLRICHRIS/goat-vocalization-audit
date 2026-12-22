"""Rebuild full results, or verify the released estimates without reloading audio."""

import argparse
import hashlib
import os
import shutil
import subprocess as sp
import sys
import urllib.request
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for key in ["NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
rev = "9fd70b71c9f2bfa5058b9480f587f365bfd82851"
sha256s = {
    "train_raw": "ba7ddc273306aa28bb130a91b60d603a0d9fee29803728f0a1fea4ee4eb317ad",
    "test_raw": "359554d2636b88162f1513860e2969ac8c945746ab3c9b82723d01dd5fb447a4",
    "pig_family_heldout": "a728aef657986011d4d8ffea66f08004de9b0b528122296556b3b9430d196acd",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(*args, log=None):
    script = args[0]
    folder = "tests" if script in ("checks_uk.py", "validate.py") else "analysis"
    args = (str(Path(folder) / script), *args[1:])
    print("Running", args[0], flush=True)
    if log:
        with open("results/" + log, "w") as f:
            sp.run([sys.executable, *args], check=True, stdout=f)
    else:
        sp.run([sys.executable, *args], check=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O. This project relies on assertion checks.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--italy", type=Path, help="Path to the unmodified Zenodo 7530401 ZIP")
    ap.add_argument(
        "--fetch-uk", action="store_true", help="Download only missing prepared data files"
    )
    args = ap.parse_args()
    if args.italy:
        it = args.italy.resolve()
        assert digest(it) == "e6c8e41398b7cacf275562526f362735df582c4d2ea9958e709a4efa6923dc16", (
            "Wrong Italian source file"
        )
        Path("data").mkdir(exist_ok=True)
        for key, sha in sha256s.items():
            loc = Path("data") / (key + ".parquet")
            if args.fetch_uk and not loc.exists():
                url = f"https://huggingface.co/datasets/oliveirabruno01/openfarm-ungulate-valence/resolve/{rev}/data/{key}-00000-of-00001.parquet"
                temp = loc.with_suffix(".download")
                with urllib.request.urlopen(url, timeout=180) as resp, temp.open("wb") as f:
                    shutil.copyfileobj(resp, f)
                assert digest(temp) == sha, "Unexpected OpenFARM file"
                temp.replace(loc)
            assert loc.is_file() and digest(loc) == sha, (
                f"Missing or changed file {loc}. Supply originals or use --fetch-uk."
            )
        run("extract.py", "--uk", "--italy", it)
        run("near_duplicates.py")
        run("italy_integrity.py", it)
        run("headers.py", it, log="header_checks.txt")
        run("group_audit.py", it, log="group_checks.txt")
        run("fixed_window.py", it)
        run("envelope.py", it)
        for db in ["UK", "IT"]:
            run("patterns.py", "--dataset", db, "--directory", "results")
        run("statistics_goats.py")
        run("compare.py")
        run("sensitivity.py")
        run("linkage.py")
        run("checks_uk.py", "--write-swaps", log="UK_validation.txt")
        run("graphs.py", it)
        run("supplemental_figures.py")
    else:
        if args.fetch_uk:
            ap.error("--fetch-uk requires --italy")
        run("checks_uk.py")
    run("validate.py")
    if args.italy:
        run("report.py")
