"""Verify all research packages with a single entry point and isolated dependencies."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import venv
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "environment/verify.lock"
CHAPTERS = ["extension", "followup", "advanced", "audit", "refits", "partitions", "generalization"]


def prepare():
    """Keep the lock-specific environment outside the research tree."""
    if (
        sys.version_info[:2] != (3, 12)
        or platform.system() != "Linux"
        or platform.machine() != "x86_64"
    ):
        raise SystemExit(
            "Use Docker Compose or a Linux x86-64 CPython 3.12 installation. See environment/README.md."
        )
    key = hashlib.sha256(LOCK.read_bytes()).hexdigest()[:16]
    home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "goat-audit" / key
    py = home / "bin/python"
    if not py.is_file():
        venv.EnvBuilder(with_pip=True).create(home)
    subprocess.run(
        [
            str(py),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--require-hashes",
            "--only-binary=:all:",
            "--no-deps",
            "-r",
            str(LOCK),
        ],
        check=True,
    )
    subprocess.run([str(py), "-m", "pip", "check"], check=True)
    os.execv(str(py), [str(py), str(Path(__file__).resolve()), "--installed", *sys.argv[1:]])


def environment():
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12.")
    versions = {}
    for row in LOCK.read_text().splitlines():
        if not row or row.startswith("#"):
            continue
        name, expected = row.split()[0].split("==")
        observed = metadata.version(name)
        if observed != expected:
            raise SystemExit(f"{name} {observed} differs from pinned version {expected}")
        versions[name] = observed
    node = shutil.which("node")
    if not node:
        raise SystemExit("Node 20+ is required. See environment/README.md.")
    version = subprocess.check_output([node, "--version"], text=True).strip()
    if int(version.lstrip("v").split(".")[0]) < 20:
        raise SystemExit("Node 20+ is required.")
    return {
        "python": platform.python_version(),
        "node": version,
        "packages": versions,
        "lock_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
    }


def plan(external, download):
    """Every recipe runs from the same checkout and consumes published inputs."""
    sources = ["--external", str(external)]
    return {
        "integrity": [
            ["scripts/check_repository.py"],
            ["tests/check_release.py"],
            ["-m", "unittest", "discover", "-s", "research_tools/tests", "-v"],
        ],
        "original": [["reproduce.py"]],
        **{name: [[f"{name}/run.py"]] for name in CHAPTERS},
        "finite": [
            ["node", "validation/src/finite.mjs", "--check"],
            ["node", "validation/src/figures.mjs", "--check"],
            ["node", "validation/tests/results.mjs"],
        ],
        "deletions": [
            ["validation/src/jackknife.py", "--check"],
            ["validation/tests/check_deletions.py"],
        ],
        "screening": [["node", "validation/screening/build.mjs"]],
        "external": [
            ["node", "validation/src/external.mjs", "--check"],
            [
                "node",
                "validation/src/external.mjs",
                *sources,
                *(["--download"] if download else []),
                "--check",
            ],
            ["node", "validation/src/predict.mjs", *sources, "--check"],
            ["node", "validation/tests/solver.mjs", str(external)],
        ],
    }


def run_group(group, commands, work):
    started = time.monotonic()
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(work / group),
        "PYTHONUNBUFFERED": "1",
        **{
            key: "1"
            for key in [
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "MKL_NUM_THREADS",
            ]
        },
    }
    for recipe in commands:
        command = recipe if recipe[0] == "node" else [sys.executable, *recipe]
        print(f"[{group}] {' '.join(recipe)}", flush=True)
        result = subprocess.run(
            command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        if result.returncode:
            print(result.stdout[-6000:], file=sys.stderr, flush=True)
            return {
                "group": group,
                "status": "failed",
                "failed_command": recipe[0],
                "exit_code": result.returncode,
                "seconds": round(time.monotonic() - started, 2),
            }
        print(f"[{group}] {result.stdout.strip().splitlines()[-1:]} ", flush=True)
    return {
        "group": group,
        "status": "passed",
        "checks": len(commands),
        "seconds": round(time.monotonic() - started, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--installed", action="store_true", help="Use the current locked environment"
    )
    parser.add_argument(
        "--external",
        type=Path,
        help="Existing SHA-256 verified Phase 41 CSV directory. For offline use include --installed.",
    )
    parser.add_argument(
        "--jobs", type=int, default=2, choices=range(1, 9), help="Concurrent chapter processes"
    )
    parser.add_argument("--report", type=Path, help="Optional machine-readable run summary")
    parser.add_argument(
        "--list", action="store_true", help="List the exact checks without installing or executing"
    )
    args = parser.parse_args()
    if args.list:
        for key, items in plan(args.external or "TEMPORARY_INPUTS", not args.external).items():
            for cmd in items:
                print(f"{key:14}", " ".join(cmd if cmd[0] == "node" else ["python", *cmd]))
        return 0
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        parser.error("Assertions must be active")
    if args.report and args.report.exists():
        parser.error("Choose a new report file. Existing paths are preserved.")
    if not args.installed:
        prepare()
    meta = environment()
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="goat-audit-") as folder:
        work = Path(folder)
        ext = args.external.resolve() if args.external else work / "external"
        groups = plan(ext, not args.external)
        results = [run_group("integrity", groups.pop("integrity"), work)]
        if results[0]["status"] == "passed":
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
                futures = [pool.submit(run_group, key, cmd, work) for key, cmd in groups.items()]
                results.extend(f.result() for f in futures)
    success = len(results) == len(groups) + 1 and all(r["status"] == "passed" for r in results)
    meta.update(
        groups=results,
        seconds=round(time.monotonic() - start, 2),
        passed=success,
        source="published measurements and three hash-verified external inputs",
        raw_audio_rebuilt=False,
        revision=os.getenv("STUDY_REVISION"),
        background_labels_verified=False,
        independent_goat_replication=False,
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as out:
            json.dump(meta, out, indent=2)
            out.write("\n")
    print(
        "PASS" if success else "FAIL",
        f"({sum(r['status'] == 'passed' for r in results)}/{len(groups) + 1} groups)",
    )
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
