"""Assemble a citable snapshot and an offline site from a verified Git revision."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from build_site import build
from study import LOCK, ROOT, plan


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def validate(report, revision):
    # Fail closed if a chapter is missing, duplicated or only partially checked.
    data = json.loads(report.read_text(encoding="utf-8"))
    checks = plan("external41", True)
    expected = {name: len(items) for name, items in checks.items()}
    observed = {row["group"]: row["checks"] for row in data["groups"] if row["status"] == "passed"}
    if not (
        data["passed"] is True
        and data["revision"] == revision
        and data["lock_sha256"] == digest(LOCK)
        and len(data["groups"]) == len(checks)
        and observed == expected
    ):
        raise ValueError("Verification report does not match this revision, lock and full check plan")
    return data


def package(report):
    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use an unmodified checkout")
    version = (ROOT / "VERSION").read_text().strip()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Use a numeric semantic version")
    data = validate(report, revision)
    output = ROOT / "build/release"
    output.mkdir(parents=True, exist_ok=False)
    name = f"goat-vocalization-audit-v{version}"
    # Use only Git objects for the source archive, excluding caches and local data.
    source = output / (name + ".zip")
    git("archive", "--format=zip", f"--prefix={name}/", f"--output={source}", revision)
    site = ROOT / "build/review-site"
    build(site, revision)
    with ZipFile(output / (name + "-site.zip"), "x") as archive:
        for item in sorted(site.rglob("*")):
            if item.is_file():
                entry = ZipInfo(item.relative_to(site).as_posix())
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, item.read_bytes(), compress_type=ZIP_DEFLATED)
    shutil.copyfile(report, output / "verification.json")
    shutil.copyfile(ROOT / "VERSION", output / "VERSION")
    (output / "REVISION").write_text(revision + "\n")
    count = len(data["groups"])
    notes = (ROOT / "docs/release-notes.md").read_text(encoding="utf-8")
    notes += f"\nVerified revision `{revision}` passed all {count} groups.\n"
    (output / "NOTES.md").write_text(notes, encoding="utf-8")
    sums = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(output.iterdir()))
    (output / "SHA256SUMS").write_text(sums)
    print(sums)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Supply the path to the numerical verification JSON file")
    package(Path(sys.argv[1]))
