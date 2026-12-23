"""Common release checks and execution policy for independent chapter runners."""

import argparse
import hashlib
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREAD_LIMITS = {
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


def verify_manifest(manifest: Path) -> int:
    """Check an existing release manifest. All entries are relative to the project root."""
    entries = set()
    for line, row in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        expected, sep, name = row.partition("  ")
        if not sep or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError(f"{manifest}:{line} invalid SHA-256 record")
        target = (ROOT / name).resolve()
        if Path(name).is_absolute() or not target.is_relative_to(ROOT) or target in entries:
            raise ValueError(f"{manifest}:{line} unsafe or repeated path {name}")
        if not target.is_file():
            raise FileNotFoundError(f"{manifest}:{line} missing file {name}")
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise RuntimeError(f"{manifest}:{line} checksum mismatch for {name}")
        entries.add(target)
    if not entries:
        raise ValueError(f"Empty manifest: {manifest}")
    return len(entries)


@dataclass(frozen=True)
class Chapter:
    """A chapter's script directory and CLI. Scientific steps stay in the chapter."""

    directory: Path

    def arguments(
        self,
        description: str,
        *,
        jobs: int | None = None,
        reference: bool = False,
        argv: list[str] | None = None,
    ) -> argparse.Namespace:
        if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
            raise RuntimeError("Python assertions must be enabled.")
        parser = argparse.ArgumentParser(description=description)
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument(
            "--refit",
            action="store_true",
            help="Rebuild the tables, figures and report in place before running numerical checks.",
        )
        mode.add_argument(
            "--rebuilt",
            action="store_true",
            help="Check locally rebuilt outputs without requiring original output checksums.",
        )
        if jobs is not None:
            parser.add_argument("--jobs", type=int, default=jobs)
        if reference:
            parser.add_argument(
                "--reference",
                action="store_true",
                help="Use the original public estimator wrappers for all fits (slower).",
            )
        args = parser.parse_args(argv)
        if jobs is not None and args.jobs < 1:
            parser.error("Use a positive job count.")
        if reference and args.reference and not args.refit:
            parser.error("Use --reference only with --refit.")
        return args

    def prepare(self, args: argparse.Namespace) -> None:
        """Always check pinned inputs, including before any output can be overwritten."""
        manifests = ["INPUTS.sha256"]
        if not (args.refit or args.rebuilt):
            manifests.append("SHA256SUMS.txt")
        for name in manifests:
            count = verify_manifest(self.directory / name)
            print(f"{name} verified {count} files", flush=True)
        if args.refit:
            for folder in ("tables", "figures"):
                (self.directory / folder).mkdir(exist_ok=True)

    def run(self, name: str, *args: str) -> None:
        """Use this interpreter and a fixed working directory. Stop on the first failure."""
        script = (self.directory / (name + ".py")).resolve()
        if not script.is_relative_to(self.directory) or not script.is_file():
            raise ValueError(f"Unknown chapter script: {name}")
        print("Running", name, *args, flush=True)
        subprocess.run(
            [sys.executable, str(script), *args],
            cwd=ROOT,
            env={**os.environ, **THREAD_LIMITS, "MPLBACKEND": "Agg"},
            check=True,
        )
