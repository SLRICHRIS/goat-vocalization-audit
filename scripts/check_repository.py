"""Verify the published research tree without downloads or third-party packages.

Run from any directory with Python 3.12. The numerical checks are separate.
"""

import csv
import hashlib
import re
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    "extension",
    "followup",
    "advanced",
    "audit",
    "refits",
    "partitions",
    "generalization",
    "validation",
)
SCOPES = [ROOT, *(ROOT / p for p in PACKAGES)]
INPUTS = [
    "advanced/INPUTS.sha256",
    "audit/INPUTS.sha256",
    "audit/BANDS.sha256",
    "refits/INPUTS.sha256",
    "partitions/INPUTS.sha256",
    "generalization/INPUTS.sha256",
]
REQUIRED = [
    "README.md",
    "docs/README.md",
    "docs/original-study.md",
    "docs/findings.md",
    "docs/reproduction.md",
    "docs/phase-index.md",
    "docs/data.md",
    "docs/atlas.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "docs/methodology.md",
    "docs/shared-tools.md",
    "docs/releases.md",
    "docs/release-notes.md",
    "VERSION",
    "LICENSE",
    "Dockerfile",
    "compose.yaml",
    "environment/verify.lock",
    "scripts/study.py",
    "scripts/rebuild.py",
    "scripts/build_site.py",
    "scripts/package_release.py",
    "site/index.html",
    ".github/workflows/research-checks.yml",
    ".github/workflows/pages.yml",
]
SKIP = {
    ".git",
    "build",
    ".venv",
    ".ruff_cache",
    ".pytest_cache",
    "data",
    "upload",
    "external41",
    "node_modules",
    "venv",
    "__pycache__",
}


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def local(base, rel):
    """Reject paths outside the checkout, including symlink escapes."""
    path = (base / rel).resolve()
    require(path.is_relative_to(ROOT) and path.exists(), f"Missing or unsafe path: {base} / {rel}")
    return path


@cache
def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_manifests():
    checked = set()
    manifests = [p / "SHA256SUMS.txt" for p in SCOPES] + [ROOT / f for f in INPUTS]
    for manifest in manifests:
        entries = set()
        for i, row in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
            expected, sep, name = row.partition("  ")
            require(
                re.fullmatch("[0-9a-f]{64}", expected) and sep and name, f"{manifest}:{i} malformed"
            )
            target = local(ROOT, name)
            require(target not in entries, f"{manifest}:{i} repeated path {name}")
            require(digest(target) == expected, f"{manifest}:{i} checksum mismatch for {name}")
            entries.add(target)
        require(entries, f"Empty manifest: {manifest}")
        checked.update(entries)
    for scope in SCOPES:
        folders = ["results", "figures", "reports"] if scope == ROOT else ["figures", "tables"]
        for folder in folders:
            for path in (scope / folder).glob("*"):
                if path.is_file() and path.suffix != ".md" and not path.name.startswith("."):
                    require(path in checked, f"Unlisted result: {path.relative_to(ROOT)}")
    return len(manifests), len(checked)


def verify_derived_inputs():
    """Match local Phase 39/41 inputs to their Git blobs, including CSV line endings."""
    count = 0
    with (ROOT / "validation/inputs.csv").open(encoding="utf-8", newline="") as stream:
        for entry in csv.DictReader(stream):
            name = entry["path_or_url"]
            if name.startswith("https://"):
                require(re.fullmatch("[0-9a-f]{64}", entry["external_sha256"]), name)
                continue
            data = local(ROOT, name).read_bytes()
            header = f"blob {len(data)}\0".encode("ascii")
            require(
                hashlib.sha1(header + data, usedforsecurity=False).hexdigest() == entry["git_blob"],
                f"Changed pinned input: {name}",
            )
            count += 1
    require(count > 0, "No local inputs")
    return count


@cache
def markdown(doc):
    data = doc.read_text(encoding="utf-8")
    return re.sub(r"^(`{3,}|~{3,})[^\n]*\n.*?^\1[ \t]*$", "", data, flags=re.M | re.S)


@cache
def headings(doc):
    # This repository uses plain ATX headings for its internal section links.
    return {
        re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        for title in re.findall(r"^#{1,6}\s+(.+)$", markdown(doc), flags=re.M)
    }


def verify_docs():
    for name in REQUIRED:
        require(local(ROOT, name).is_file(), name)
    count = links = 0
    for base, dirs, filenames in ROOT.walk():
        dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith(".venv-")]
        for name in filenames:
            if not name.endswith(".md"):
                continue
            doc = base / name
            count += 1
            for ref in re.findall(r"\]\(([^)\n]+)\)", markdown(doc)):
                url = urlsplit(ref)
                if url.scheme or url.netloc:
                    continue
                target = local(base, unquote(url.path)) if url.path else doc
                if url.fragment and target.suffix == ".md":
                    require(
                        unquote(url.fragment) in headings(target), f"Broken heading: {doc} -> {ref}"
                    )
                links += 1
    return count, links


def verify_figures():
    pairs = vector = 0
    for scope in SCOPES:
        gallery = scope / "figures"
        require((gallery / "README.md").is_file(), f"Missing gallery: {gallery}")
        stems = {p.stem for p in gallery.glob("*.png")}
        require(stems == {p.stem for p in gallery.glob("*.pdf")}, f"Unpaired figure in {gallery}")
        for stem in stems:
            for ext, signature in [(".png", b"\x89PNG\r\n\x1a\n"), (".pdf", b"%PDF-")]:
                with (gallery / (stem + ext)).open("rb") as f:
                    require(f.read(len(signature)) == signature, f"Bad header: {stem}{ext}")
            pairs += 1
        charts = list(gallery.glob("*.svg"))
        for path in charts:
            require(
                ElementTree.parse(path).getroot().tag == "{http://www.w3.org/2000/svg}svg", path
            )
            vector += 1
        require(stems or charts, f"Empty gallery: {gallery}")
    atlas = markdown(ROOT / "docs/atlas.md")
    reports = list((ROOT / "reports").glob("*.pdf"))
    for scope in SCOPES[1:]:
        reports.extend(scope.glob("*.pdf"))
    for report in reports:
        require(report.relative_to(ROOT).as_posix() in atlas, f"Report absent from atlas: {report}")
    require(f"{pairs + vector} figures" in atlas, "Update the atlas figure count")
    return pairs, vector, len(reports)


def verify_version():
    version = (ROOT / "VERSION").read_text().strip()
    require(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version), "Bad version")
    metadata = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    require(f'version: "{version}"' in metadata.splitlines(), "Citation version mismatch")
    require("## " + version + " " in markdown(ROOT / "CHANGELOG.md"), "Missing changelog")
    for item in re.findall(r"^\s+orcid:\s*(.+)$", metadata, re.MULTILINE):
        orcid = item.strip('"').removeprefix("https://orcid.org/").replace("-", "")
        require(re.fullmatch(r"[0-9]{15}[0-9X]", orcid), "Bad ORCID")
        state = 0
        for digit in orcid[:-1]:
            state = (state + int(digit)) * 2
        require("0123456789X"[(12 - state % 11) % 11] == orcid[-1], "Bad ORCID checksum")
    print(f"Verified citation and change history for version {version}.")


def main():
    verify_version()
    manifests, paths = verify_manifests()
    print(f"Verified {paths} distinct files across {manifests} SHA-256 manifests.")
    print(f"Verified {verify_derived_inputs()} pinned local inputs against Git blob IDs.")
    pages, links = verify_docs()
    print(f"Checked {links} relative links across {pages} Markdown files.")
    pairs, vector, reports = verify_figures()
    print(f"Verified {pairs} PNG/PDF pairs, {vector} SVGs and {reports} indexed reports.")


if __name__ == "__main__":
    main()
