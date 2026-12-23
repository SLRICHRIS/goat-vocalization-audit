"""Run original raw-data and training workflows in independent, fresh working copies.

Each chapter starts from its versioned upstream inputs. No check is disabled
when a newly written PDF, compressed file or feature table has different bytes.
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = {
    "train_raw.parquet": "ba7ddc273306aa28bb130a91b60d603a0d9fee29803728f0a1fea4ee4eb317ad",
    "test_raw.parquet": "359554d2636b88162f1513860e2969ac8c945746ab3c9b82723d01dd5fb447a4",
    "pig_family_heldout.parquet": "a728aef657986011d4d8ffea66f08004de9b0b528122296556b3b9430d196acd",
    "derived/yamnet.h5": "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744",
}
ZIP_HASH = "e6c8e41398b7cacf275562526f362735df582c4d2ea9958e709a4efa6923dc16"


def check_environment():
    if sys.version_info[:2] != (3, 12) or sys.implementation.name != "cpython":
        raise SystemExit("Use CPython 3.12 for the extraction and refit environment")
    files = [ROOT / "requirements.txt", *sorted(ROOT.glob("*/requirements.txt"))]
    for req in files:
        for row in req.read_text(encoding="utf-8").splitlines():
            if not row or row.startswith(("#", "-r ")):
                continue
            name, expected = row.split("==")
            if metadata.version(name) != expected:
                raise SystemExit(f"Expected {row} from {req.relative_to(ROOT)}")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    version = subprocess.check_output(["node", "--version"], text=True)
    if int(version.lstrip("v").split(".")[0]) < 20:
        raise SystemExit("Use Node.js 20 or newer")


def check(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Wrong source checksum for {path}")


def commands(italy, external, jobs):
    return {
        "original": [["reproduce.py", "--italy", str(italy)]],
        "extension": [["extension/run.py", "--italy", str(italy), "--data", "data"]],
        "followup": [["followup/run.py", "--refit"]],
        "advanced": [["advanced/run.py", "--refit"]],
        "audit": [["audit/run.py", "--refit", "--zip", str(italy)]],
        **{
            p: [[p + "/run.py", "--refit", "--jobs", str(jobs)]]
            for p in ("refits", "partitions", "generalization")
        },
        "validation": [
            ["node", "validation/screening/build.mjs"],
            ["node", "validation/src/finite.mjs"],
            ["validation/src/jackknife.py", "--jobs", str(jobs)],
            ["validation/tests/check_deletions.py"],
            ["node", "validation/src/external.mjs", "--external", str(external)],
            ["node", "validation/src/predict.mjs", "--external", str(external)],
            ["node", "validation/src/figures.mjs"],
            ["node", "validation/tests/results.mjs"],
            ["node", "validation/tests/solver.mjs", str(external)],
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--italy", type=Path, required=True)
    p.add_argument(
        "--data", type=Path, required=True, help="Three UK parquet files and derived/yamnet.h5"
    )
    p.add_argument("--external", type=Path, required=True, help="Original Phase 41 CSVs")
    p.add_argument(
        "--destination", type=Path, required=True, help="New folder outside the checkout"
    )
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument(
        "--plan",
        action="store_true",
        help="Print commands without reading or writing experimental files",
    )
    args = p.parse_args()
    if not __debug__ or os.getenv("PYTHONOPTIMIZE") or args.jobs < 1:
        p.error("Use a positive worker count and enable assertions")
    dest = args.destination.resolve()
    if dest.exists() or dest.is_relative_to(ROOT):
        p.error("Destination must be a new directory outside the checkout")
    tasks = commands(args.italy.resolve(), args.external.resolve(), args.jobs)
    if args.plan:
        for name, steps in tasks.items():
            for step in steps:
                print(name, step)
        return
    check_environment()
    check(args.italy, ZIP_HASH)
    for f, digest in UPSTREAM.items():
        check(args.data / f, digest)
    subprocess.run([sys.executable, "scripts/check_repository.py"], cwd=ROOT, check=True)
    subprocess.run(
        [
            "node",
            "validation/src/external.mjs",
            "--external",
            str(args.external.resolve()),
            "--check",
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, parselmouth, pyarrow, umap, h5py, statsmodels, xgboost; assert torch.__version__=='2.7.1+cpu'",
        ],
        check=True,
    )
    files = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        .decode()
        .strip("\0")
        .split("\0")
    )
    if not files or not files[0]:
        p.error("Run from a complete Git checkout")
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT
    )
    if dirty:
        p.error("Use a clean checkout with no edits to tracked files")
    dest.mkdir(parents=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
    (dest / "REVISION").write_text(commit + "\n")
    for name, steps in tasks.items():
        work = dest / name
        for rel in files:
            path = work / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, path)
        if name in ("original", "extension"):
            for rel in UPSTREAM:
                if rel.startswith("derived/") and name == "original":
                    continue
                path = work / "data" / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(args.data / rel, path)
        for step in steps:
            print(name, step, flush=True)
            subprocess.run(
                step if step[0] == "node" else [sys.executable, *step], cwd=work, check=True
            )
        with (dest / "completed.txt").open("a", encoding="utf-8") as record:
            print(name, file=record)
    print("All experimental workflows finished. See", dest)


if __name__ == "__main__":
    main()
